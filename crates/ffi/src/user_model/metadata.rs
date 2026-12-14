//! Rust-owned GGUF metadata handles. A caller may drop the source file or
//! bytes immediately after parsing. The registry lock never spans a callback.
use crate::*;
use llama_gguf::{Limits, RawGguf, RawValue};
use llama_quant::DType;
use std::{
    collections::BTreeMap,
    ffi::c_void,
    fs::File,
    io::{Cursor, Read, Seek},
    sync::{Arc, Mutex},
};

#[derive(Clone, Copy)]
#[repr(C)]
pub struct GgufInitParams {
    pub no_alloc: u8,
    pub ctx: *mut *mut c_void,
}
impl GgufInitParams {
    fn validate(self) -> Result<()> {
        boolean(self.no_alloc)?;
        if !self.ctx.is_null() {
            return Err("allocating a companion ggml_context is unsupported".into());
        }
        Ok(())
    }
}

#[derive(Default)]
pub(super) struct Metadata {
    order: Vec<Vec<u8>>,
    values: BTreeMap<Vec<u8>, RawValue>,
    types: BTreeMap<Vec<u8>, DType>,
    written_bytes: usize,
    written_values: usize,
}
pub(super) fn limits() -> Limits {
    Limits {
        max_metadata_bytes: 32 * 1024 * 1024,
        max_tensors: 8192,
        max_metadata_entries: 32768,
        max_total_values: 1_000_000,
        ..Limits::default()
    }
}
static HANDLES: Mutex<BTreeMap<usize, Arc<Metadata>>> = Mutex::new(BTreeMap::new());
pub(super) fn get(p: *mut c_void) -> Result<Arc<Metadata>> {
    HANDLES
        .lock()
        .map_err(|_| "GGUF registry unavailable")?
        .get(&(p as usize))
        .cloned()
        .ok_or_else(|| "unknown Rust GGUF metadata handle".into())
}
impl Metadata {
    fn register(self) -> Result<*mut c_void> {
        let owned = Arc::new(self);
        let p = Arc::as_ptr(&owned).cast_mut().cast();
        HANDLES
            .lock()
            .map_err(|_| "GGUF registry unavailable")?
            .insert(p as usize, owned);
        Ok(p)
    }
    fn read<R: Read + Seek>(r: R) -> Result<Self> {
        let f = RawGguf::read_header(r, limits()).map_err(|e| e.to_string())?;
        let mut order = Vec::new();
        order
            .try_reserve_exact(f.metadata.len())
            .map_err(|_| "GGUF key order allocation")?;
        for key in f.metadata_order() {
            if key.contains(&0) {
                return Err("embedded NUL in user metadata key".into());
            }
            order.push(key.to_vec());
        }
        let mut types = BTreeMap::new();
        for t in f.tensors {
            if t.name.contains(&0) {
                return Err("embedded NUL in tensor name".into());
            }
            types.insert(t.name, t.dtype);
        }
        Ok(Self {
            order,
            values: f.metadata,
            types,
            ..Default::default()
        })
    }
    pub(super) fn value(&self, key: &str) -> Option<&RawValue> {
        self.values.get(key.as_bytes())
    }
    pub(super) fn dtype(&self, name: &str) -> DType {
        self.types
            .get(name.as_bytes())
            .copied()
            .unwrap_or(DType::F32)
    }
    pub(super) fn fields(&self) -> Vec<(&[u8], &RawValue)> {
        self.order
            .iter()
            .map(|k| (k.as_slice(), &self.values[k]))
            .collect()
    }
}

ffi!(
    gguf_init_from_file(path: *const c_char, p: GgufInitParams) -> *mut c_void,
    ptr::null_mut(),
    {
        p.validate()?;
        let file = File::open(unsafe { c_string(path)? }).map_err(|e| e.to_string())?;
        Metadata::read(file)?.register()
    }
);

ffi!(
    gguf_init_from_buffer(data: *const c_void, len: usize, p: GgufInitParams) -> *mut c_void,
    ptr::null_mut(),
    {
        p.validate()?;
        if data.is_null() || len == 0 || len > isize::MAX as usize {
            return Err("invalid GGUF buffer range".into());
        }
        // SAFETY: caller lends the indicated readable bytes only until return.
        let bytes = unsafe { slice::from_raw_parts(data.cast::<u8>(), len) };
        Metadata::read(Cursor::new(bytes))?.register()
    }
);

ffi!(gguf_free(p: *mut c_void) -> (), (), {
    if !p.is_null() {
        let value = HANDLES
            .lock()
            .map_err(|_| "GGUF registry unavailable")?
            .remove(&(p as usize))
            .ok_or("unknown Rust GGUF metadata handle")?;
        drop(value);
    }
    Ok(())
});

ffi!(gguf_init_empty()->*mut c_void,ptr::null_mut(),{
    Metadata::default().register()
});

fn change<T>(p: *mut c_void, f: impl FnOnce(&mut Metadata) -> Result<T>) -> Result<T> {
    let mut h = HANDLES.lock().map_err(|_| "GGUF registry unavailable")?;
    let meta = h
        .get_mut(&(p as usize))
        .ok_or("unknown Rust GGUF metadata handle")?;
    let data = Arc::get_mut(meta).ok_or("cannot modify GGUF metadata during model construction")?;
    f(data)
}
unsafe fn wire(p: *const c_char) -> Result<Vec<u8>> {
    if p.is_null() {
        return Err("null GGUF string".into());
    }
    let s = unsafe { CStr::from_ptr(p) }.to_bytes();
    if s.len() > limits().max_string_bytes {
        return Err("GGUF string exceeds size limit".into());
    }
    Ok(s.to_vec())
}
fn set(p: *mut c_void, key: Vec<u8>, value: RawValue) -> Result<()> {
    let values = value.as_array().unwrap_or_else(|| slice::from_ref(&value));
    let count = values.len();
    let bytes = values
        .iter()
        .try_fold(key.len() + 24, |n, v| {
            n.checked_add(8 + v.as_bytes().map_or(0, |s| s.len()))
        })
        .ok_or("GGUF setter size overflow")?;
    change(p, |meta| {
        let new_bytes = meta
            .written_bytes
            .checked_add(bytes)
            .ok_or("GGUF setter budget")?;
        let new_count = meta
            .written_values
            .checked_add(count)
            .ok_or("GGUF setter budget")?;
        let limit = limits();
        if new_bytes > limit.max_metadata_bytes as usize
            || new_count > limit.max_total_values
            || count > limit.max_array_values
        {
            return Err("cumulative GGUF setter budget exceeded".into());
        }
        // Replacement moves a field to the end, as in gguf_remove_key
        // followed by emplace_back. Charge repeated writes cumulatively.
        if meta.values.contains_key(&key) {
            meta.order.retain(|k| k != &key);
        } else {
            if meta.order.len() >= limit.max_metadata_entries {
                return Err("GGUF setter key limit".into());
            }
            meta.order
                .try_reserve(1)
                .map_err(|_| "GGUF setter key allocation")?;
        }
        meta.order.push(key.clone());
        meta.values.insert(key, value);
        meta.written_bytes = new_bytes;
        meta.written_values = new_count;
        Ok(())
    })
}

macro_rules! setter {
    ($name:ident,$ty:ty,$variant:ident) => {
        ffi!(
            $name(p: *mut c_void, key: *const c_char, v: $ty) -> (),
            (),
            { set(p, unsafe { wire(key)? }, RawValue::$variant(v)) }
        );
    };
}
setter!(gguf_set_val_u8, u8, U8);
setter!(gguf_set_val_i8, i8, I8);
setter!(gguf_set_val_u16, u16, U16);
setter!(gguf_set_val_i16, i16, I16);
setter!(gguf_set_val_u32, u32, U32);
setter!(gguf_set_val_i32, i32, I32);
setter!(gguf_set_val_u64, u64, U64);
setter!(gguf_set_val_i64, i64, I64);
setter!(gguf_set_val_f32, f32, F32);
setter!(gguf_set_val_f64, f64, F64);
ffi!(
    gguf_set_val_bool(p: *mut c_void, key: *const c_char, v: u8) -> (),
    (),
    { set(p, unsafe { wire(key)? }, RawValue::Bool(boolean(v)?)) }
);
ffi!(
    gguf_set_val_str(p: *mut c_void, key: *const c_char, v: *const c_char) -> (),
    (),
    {
        set(
            p,
            unsafe { wire(key)? },
            RawValue::String(unsafe { wire(v)? }),
        )
    }
);
ffi!(
    gguf_set_arr_str(
        p: *mut c_void,
        key: *const c_char,
        data: *const *const c_char,
        n: usize,
    ) -> (),
    (),
    {
        if n > limits().max_array_values {
            return Err("GGUF string array limit".into());
        }
        let names = unsafe { input_slice(data, n)? };
        let mut values = Vec::new();
        values
            .try_reserve_exact(n)
            .map_err(|_| "GGUF array allocation")?;
        let mut total = 0usize;
        for &p in names {
            let s = unsafe { wire(p)? };
            total = total
                .checked_add(s.len() + 8)
                .ok_or("GGUF array size overflow")?;
            if total > limits().max_metadata_bytes as usize {
                return Err("GGUF string array byte limit".into());
            }
            values.push(RawValue::String(s));
        }
        set(
            p,
            unsafe { wire(key)? },
            RawValue::Array {
                element_type: 8,
                values,
            },
        )
    }
);
ffi!(
    gguf_set_arr_data(
        p: *mut c_void,
        key: *const c_char,
        kind: i32,
        data: *const c_void,
        n: usize,
    ) -> (),
    (),
    {
        if n > limits().max_array_values {
            return Err("GGUF scalar array limit".into());
        }
        let width = match kind {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            _ => return Err("invalid GGUF primitive array type".into()),
        };
        let payload = unsafe { input_slice(data.cast::<u8>(), n * width)? };
        let mut values = Vec::new();
        values
            .try_reserve_exact(n)
            .map_err(|_| "GGUF scalar array allocation")?;
        for bytes in payload.chunks_exact(width) {
            // kind determines width above. Byte copies also admit unaligned
            // primitive arrays supplied by the header's const void pointer.
            macro_rules! read {
                ($ty:ty,$variant:ident) => {
                    RawValue::$variant(<$ty>::from_ne_bytes(
                        bytes.try_into().map_err(|_| "GGUF scalar width")?,
                    ))
                };
            }
            values.push(match kind {
                0 => read!(u8, U8),
                1 => read!(i8, I8),
                2 => read!(u16, U16),
                3 => read!(i16, I16),
                4 => read!(u32, U32),
                5 => read!(i32, I32),
                6 => read!(f32, F32),
                7 => RawValue::Bool(boolean(bytes[0])?),
                10 => read!(u64, U64),
                11 => read!(i64, I64),
                12 => read!(f64, F64),
                _ => return Err("invalid GGUF primitive array type".into()),
            });
        }
        set(
            p,
            unsafe { wire(key)? },
            RawValue::Array {
                element_type: kind as u32,
                values,
            },
        )
    }
);
ffi!(
    gguf_set_tensor_type(p: *mut c_void, name: *const c_char, kind: i32) -> (),
    (),
    {
        let name = unsafe { wire(name)? };
        let dtype = DType::from_id(kind as u32).map_err(|e| e.to_string())?;
        change(p, |meta| {
            let current = meta
                .types
                .get_mut(&name)
                .ok_or("virtual type override requires an existing tensor")?;
            *current = dtype;
            Ok(())
        })
    }
);

ffi!(gguf_get_n_kv(p: *const c_void) -> i64, -1, {
    Ok(get(p.cast_mut())?.order.len() as i64)
});
ffi!(
    gguf_find_key(p: *const c_void, key: *const c_char) -> i64,
    -1,
    {
        let name = unsafe { wire(key)? };
        Ok(get(p.cast_mut())?
            .order
            .iter()
            .position(|k| k == &name)
            .map_or(-1, |i| i as i64))
    }
);
ffi!(
    gguf_remove_key(p: *mut c_void, key: *const c_char) -> i64,
    -1,
    {
        let name = unsafe { wire(key)? };
        change(p, |meta| {
            if let Some(i) = meta.order.iter().position(|k| k == &name) {
                meta.order.remove(i);
                meta.values.remove(&name);
                Ok(i as i64)
            } else {
                Ok(-1)
            }
        })
    }
);
