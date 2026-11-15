//! Frozen GGUF owned header C helpers. This owner has no C++ object layout.
use crate::*;
use llama_gguf::RawValue;
use llama_gguf::context::{
    MetadataContext, MetadataEntry, TensorEntry, numeric_array, numeric_width,
};
use llama_gguf::tensor::TensorGeometry;
use std::ffi::c_void;

/// Opaque context produced only by this Rust library's GGUF constructors.
pub struct GgufContext {
    inner: MetadataContext,
    // One owned descriptor per directory entry, with borrowed payload storage.
    // Parsed entries start fully initialized with null data/backend pointers.
    borrowed: Vec<GgmlTensor>,
}

impl GgufContext {
    fn new(inner: MetadataContext) -> Result<Self> {
        let mut borrowed = Vec::new();
        borrowed
            .try_reserve_exact(inner.tensors().len())
            .map_err(|_| "GGUF tensor descriptor allocation failed")?;
        for entry in inner.tensors() {
            let mut descriptor = GgmlTensor {
                type_: entry.dtype().id() as i32,
                ne: *entry.dimensions(),
                nb: *entry.geometry().strides(),
                ..GgmlTensor::default()
            };
            let name = entry.name_c_bytes();
            if name.len() > descriptor.name.len() {
                return Err("GGML tensor name must terminate within 64 bytes".into());
            }
            for (destination, &byte) in descriptor.name.iter_mut().zip(name) {
                *destination = byte as c_char;
            }
            borrowed.push(descriptor);
        }
        // The frozen parser leaves its private backend pointer indeterminate.
        // Rust initializes it, so attaching live caller data to parsed tensors
        // also has a deterministic, checked full-write contract.
        Ok(Self { inner, borrowed })
    }
    pub(crate) fn metadata(&self) -> &MetadataContext {
        &self.inner
    }
}

/// Frozen `gguf_init_params` layout. The byte representation of C `bool` permits
/// checking an invalid foreign flag before converting it to a Rust boolean.
#[repr(C)]
pub struct GgufInitParams {
    pub no_alloc: u8,
    pub ctx: *mut *mut c_void,
}

/// Frozen reader callback. The caller owns `userdata` and the callback must
/// return the number of bytes placed in the requested output span.
pub type GgufReaderCallback = unsafe extern "C" fn(*mut c_void, *mut c_void, u64, usize) -> usize;

fn header_params(params: GgufInitParams) -> Result<()> {
    boolean(params.no_alloc)?;
    if !params.ctx.is_null() {
        return Err("GGUF GGML context allocation is unsupported; params.ctx must be null".into());
    }
    Ok(())
}

fn gguf<T>(result: llama_gguf::Result<T>) -> Result<T> {
    result.map_err(|error| error.to_string())
}
unsafe fn entry<'a>(ctx: *const GgufContext, key_id: i64) -> Result<&'a MetadataEntry> {
    let ctx = unsafe { reference(ctx)? };
    let index = usize::try_from(key_id).map_err(|_| "negative GGUF key index")?;
    gguf(ctx.inner.entry(index))
}
unsafe fn tensor<'a>(ctx: *const GgufContext, tensor_id: i64) -> Result<&'a TensorEntry> {
    let ctx = unsafe { reference(ctx)? };
    let index = usize::try_from(tensor_id).map_err(|_| "negative GGUF tensor index")?;
    gguf(ctx.inner.tensor(index))
}
unsafe fn string_bytes<'a>(value: *const c_char) -> Result<&'a [u8]> {
    if value.is_null() {
        return Err("null GGUF C string".into());
    }
    // SAFETY: the foreign contract requires a live NUL-terminated string.
    let bytes = unsafe { CStr::from_ptr(value) }.to_bytes();
    if bytes.len() > llama_gguf::Limits::default().max_string_bytes {
        return Err("GGUF C string exceeds byte limit".into());
    }
    Ok(bytes)
}
fn owned_bytes(bytes: &[u8]) -> Result<Vec<u8>> {
    let mut owned = Vec::new();
    owned
        .try_reserve_exact(bytes.len())
        .map_err(|_| "GGUF string allocation failed")?;
    owned.extend_from_slice(bytes);
    Ok(owned)
}
unsafe fn owned_string(value: *const c_char) -> Result<Vec<u8>> {
    owned_bytes(unsafe { string_bytes(value)? })
}

ffi!(gguf_init_empty() -> *mut GgufContext, ptr::null_mut(), {
    Ok(Box::into_raw(Box::new(GgufContext::new(MetadataContext::new())?)))
});
ffi!(
    gguf_init_from_buffer(
        data: *const c_void,
        size: usize,
        params: GgufInitParams,
    ) -> *mut GgufContext,
    ptr::null_mut(),
    {
        header_params(params)?;
        if data.is_null() || size == 0 {
            return Err("GGUF buffer must be non-null and nonempty".into());
        }
        if size > isize::MAX as usize {
            return Err("GGUF buffer exceeds the addressable slice size".into());
        }
        // This API accepts a whole model buffer, whose payload can exceed the
        // generic foreign-element limit. The safe parser separately bounds all
        // header reads/allocations and does not materialize tensor payloads.
        // SAFETY: size is addressable; the caller supplies that many live bytes.
        let bytes = unsafe { slice::from_raw_parts(data.cast::<u8>(), size) };
        let inner = gguf(MetadataContext::from_buffer(bytes))?;
        Ok(Box::into_raw(Box::new(GgufContext::new(inner)?)))
    }
);
ffi!(
    gguf_init_from_callback(
        callback: Option<GgufReaderCallback>,
        userdata: *mut c_void,
        max_chunk_read: usize,
        max_expected_size: u64,
        params: GgufInitParams,
    ) -> *mut GgufContext,
    ptr::null_mut(),
    {
        header_params(params)?;
        let callback = callback.ok_or("null GGUF reader callback")?;
        let inner = gguf(MetadataContext::from_source(
            |offset, output| {
                // SAFETY: the caller supplies a live C callback/userdata pair.
                // The output span is writable and valid only for this call.
                Ok(unsafe { callback(userdata, output.as_mut_ptr().cast(), offset, output.len()) })
            },
            max_chunk_read,
            max_expected_size,
            0,
        ))?;
        Ok(Box::into_raw(Box::new(GgufContext::new(inner)?)))
    }
);
ffi!(
    gguf_init_from_file_ptr(file: *mut c_void, params: GgufInitParams) -> *mut GgufContext,
    ptr::null_mut(),
    {
        header_params(params)?;
        // SAFETY: the caller supplies an exclusive live FILE from this CRT.
        let inner = unsafe { crate::gguf_io::Stream::borrow(file)? }.read_header()?;
        Ok(Box::into_raw(Box::new(GgufContext::new(inner)?)))
    }
);
ffi!(
    gguf_init_from_file(fname: *const c_char, params: GgufInitParams) -> *mut GgufContext,
    ptr::null_mut(),
    {
        header_params(params)?;
        unsafe { string_bytes(fname)? };
        // SAFETY: string_bytes checked null/length; the caller owns termination.
        let name = unsafe { CStr::from_ptr(fname) };
        let inner = crate::gguf_io::Stream::open(name, false)?.read_header()?;
        Ok(Box::into_raw(Box::new(GgufContext::new(inner)?)))
    }
);

pub(crate) struct PreparedWrite<'a> {
    header: Vec<u8>,
    tensors: &'a [GgmlTensor],
    entries: &'a [TensorEntry],
    alignment: usize,
}

impl PreparedWrite<'_> {
    /// The foreign payload spans must remain live and immutable for the call.
    pub(crate) unsafe fn emit(&self, mut write: impl FnMut(&[u8]) -> Result<()>) -> Result<()> {
        write(&self.header)?;
        const ZERO: [u8; 4096] = [0; 4096];
        for (tensor, entry) in self.tensors.iter().zip(self.entries) {
            // SAFETY: prepare_write checked a non-null addressable positive
            // span; the foreign caller owns its allocation and lifetime.
            let bytes = unsafe { slice::from_raw_parts(tensor.data.cast::<u8>(), entry.size()) };
            write(bytes)?;
            let mut padding = (self.alignment - entry.size() % self.alignment) % self.alignment;
            while padding != 0 {
                let count = padding.min(ZERO.len());
                write(&ZERO[..count])?;
                padding -= count;
            }
        }
        Ok(())
    }
}

pub(crate) fn prepare_write(context: &GgufContext, only_meta: bool) -> Result<PreparedWrite<'_>> {
    let metadata = context.metadata();
    let mut tensors = &[][..];
    let mut entries = &[][..];
    if !only_meta && !metadata.tensors().is_empty() {
        if context.borrowed.len() != metadata.tensors().len() {
            return Err("GGUF tensor descriptor inventory disagrees with its metadata".into());
        }
        let mut offset = 0usize;
        for (tensor, entry) in context.borrowed.iter().zip(metadata.tensors()) {
            if entry.offset() != offset {
                return Err("GGUF tensor storage offset disagrees with the writer position".into());
            }
            if !gguf(entry.geometry().is_contiguous())? {
                return Err("full GGUF writes require contiguous tensor storage".into());
            }
            if !tensor.buffer.is_null() {
                return Err("GGUF writes from non-null backend buffers are unsupported".into());
            }
            if tensor.data.is_null() {
                return Err("full GGUF tensor writes require initialized payload-backed tensor storage with non-null data".into());
            }
            let size = entry.size();
            if size == 0 {
                return Err(
                    "zero-length full GGUF tensor writes are outside the defined storage contract"
                        .into(),
                );
            }
            if size > isize::MAX as usize || (tensor.data as usize).checked_add(size).is_none() {
                return Err("GGUF tensor data exceeds the addressable span".into());
            }
            let padded = size
                .checked_add(metadata.alignment() - 1)
                .map(|value| value / metadata.alignment() * metadata.alignment())
                .ok_or("GGUF tensor padding overflow")?;
            offset = offset
                .checked_add(padded)
                .ok_or("GGUF tensor writer offset overflow")?;
        }
        metadata
            .metadata_size()
            .checked_add(offset)
            .ok_or("GGUF output size overflow")?;
        tensors = &context.borrowed;
        entries = metadata.tensors();
    }
    Ok(PreparedWrite {
        header: gguf(metadata.metadata_bytes())?,
        tensors,
        entries,
        alignment: metadata.alignment(),
    })
}
ffi!(
    gguf_write_to_file_ptr(ctx: *const GgufContext, file: *mut c_void, only_meta: u8) -> bool,
    false,
    {
        // Validate every storage span before touching the caller's stream.
        let context = unsafe { reference(ctx)? };
        let prepared = prepare_write(context, boolean(only_meta)?)?;
        let mut stream = unsafe { crate::gguf_io::Stream::borrow(file)? };
        unsafe { prepared.emit(|bytes| stream.write_bytes(bytes))? };
        Ok(true)
    }
);
ffi!(
    gguf_write_to_file(ctx: *const GgufContext, fname: *const c_char, only_meta: u8) -> bool,
    false,
    {
        // Reject absent/unsupported storage before opening or truncating.
        let context = unsafe { reference(ctx)? };
        let prepared = prepare_write(context, boolean(only_meta)?)?;
        unsafe { string_bytes(fname)? };
        let name = unsafe { CStr::from_ptr(fname) };
        let mut stream = crate::gguf_io::Stream::open(name, true)?;
        unsafe { prepared.emit(|bytes| stream.write_bytes(bytes))? };
        Ok(true)
    }
);
ffi!(
    gguf_add_tensor(ctx: *mut GgufContext, tensor: *const GgmlTensor) -> (),
    (),
    {
        let descriptor = *unsafe { reference(tensor)? };
        let length = descriptor
            .name
            .iter()
            .position(|&byte| byte == 0)
            .ok_or("GGML tensor name must terminate within 64 bytes")?;
        // SAFETY: c_char is one byte and the checked fixed public array is live.
        let name = unsafe { slice::from_raw_parts(descriptor.name.as_ptr().cast::<u8>(), length) };
        let dtype = llama_quant::DType::from_id(
            u32::try_from(descriptor.type_).map_err(|_| "negative GGML tensor type")?,
        )
        .map_err(|error| error.to_string())?;
        let geometry = gguf(TensorGeometry::new(dtype, descriptor.ne, descriptor.nb))?;
        let context = unsafe { reference_mut(ctx)? };
        context
            .borrowed
            .try_reserve_exact(1)
            .map_err(|_| "GGUF tensor descriptor allocation failed")?;
        gguf(context.inner.add_tensor(name, geometry))?;
        context.borrowed.push(descriptor);
        Ok(())
    }
);

ffi!(
    gguf_set_tensor_type(ctx: *mut GgufContext, name: *const c_char, kind: i32) -> (),
    (),
    {
        let name = unsafe { owned_string(name)? };
        let context = unsafe { reference_mut(ctx)? };
        if context.inner.find_tensor(&name).is_none() {
            return Err("tensor not found".into());
        }
        let dtype = llama_quant::DType::from_id(
            u32::try_from(kind).map_err(|_| "negative GGML tensor type")?,
        )
        .map_err(|error| error.to_string())?;
        let index = gguf(context.inner.set_tensor_type(&name, dtype))?;
        let stored = context
            .borrowed
            .get_mut(index)
            .expect("every directory entry has an owned descriptor");
        stored.type_ = kind;
        stored.nb = *context
            .inner
            .tensor(index)
            .expect("updated tensor index remains valid")
            .geometry()
            .strides();
        Ok(())
    }
);

ffi!(
    gguf_set_tensor_data(ctx: *mut GgufContext, name: *const c_char, data: *const c_void) -> (),
    (),
    {
        let name = unsafe { owned_string(name)? };
        let context = unsafe { reference_mut(ctx)? };
        let index = context.inner.find_tensor(&name).ok_or("tensor not found")?;
        let stored = context
            .borrowed
            .get_mut(index)
            .expect("every directory entry has an owned descriptor");
        stored.data = data.cast_mut();
        Ok(())
    }
);

ffi!(gguf_free(ctx: *mut GgufContext) -> (), (), {
    if !ctx.is_null() {
        // Validate non-null/alignment before reclaiming the once-owned handle.
        unsafe { reference(ctx)? };
        // SAFETY: only live owning handles from this library may be freed once.
        drop(unsafe { Box::from_raw(ctx) });
    }
    Ok(())
});
ffi!(gguf_type_name(kind: i32) -> *const c_char, ptr::null(), {
    Ok(match kind {
        0 => c"u8".as_ptr(),
        1 => c"i8".as_ptr(),
        2 => c"u16".as_ptr(),
        3 => c"i16".as_ptr(),
        4 => c"u32".as_ptr(),
        5 => c"i32".as_ptr(),
        6 => c"f32".as_ptr(),
        7 => c"bool".as_ptr(),
        8 => c"str".as_ptr(),
        9 => c"arr".as_ptr(),
        10 => c"u64".as_ptr(),
        11 => c"i64".as_ptr(),
        12 => c"f64".as_ptr(),
        _ => ptr::null(),
    })
});
ffi!(gguf_get_version(ctx: *const GgufContext) -> u32, 0, {
    Ok(unsafe { reference(ctx)? }.inner.version())
});
ffi!(gguf_get_alignment(ctx: *const GgufContext) -> usize, 0, {
    Ok(unsafe { reference(ctx)? }.inner.alignment())
});
ffi!(gguf_get_data_offset(ctx: *const GgufContext) -> usize, 0, {
    Ok(unsafe { reference(ctx)? }.inner.data_offset())
});
ffi!(gguf_get_n_tensors(ctx: *const GgufContext) -> i64, 0, {
    i64::try_from(unsafe { reference(ctx)? }.inner.tensors().len())
        .map_err(|_| "GGUF tensor count exceeds INT64_MAX".into())
});
ffi!(
    gguf_find_tensor(ctx: *const GgufContext, name: *const c_char) -> i64,
    -1,
    {
        let name = unsafe { string_bytes(name)? };
        let found = unsafe { reference(ctx)? }.inner.find_tensor(name);
        Ok(found.map_or(-1, |index| index as i64))
    }
);
ffi!(
    gguf_get_tensor_offset(ctx: *const GgufContext, tensor_id: i64) -> usize,
    0,
    { Ok(unsafe { tensor(ctx, tensor_id)? }.offset()) }
);
ffi!(
    gguf_get_tensor_name(ctx: *const GgufContext, tensor_id: i64) -> *const c_char,
    ptr::null(),
    {
        Ok(unsafe { tensor(ctx, tensor_id)? }
            .name_c_bytes()
            .as_ptr()
            .cast())
    }
);
ffi!(
    gguf_get_tensor_ne(ctx: *const GgufContext, tensor_id: i64) -> *const i64,
    ptr::null(),
    { Ok(unsafe { tensor(ctx, tensor_id)? }.dimensions().as_ptr()) }
);
ffi!(
    gguf_get_tensor_type(ctx: *const GgufContext, tensor_id: i64) -> i32,
    44,
    { Ok(unsafe { tensor(ctx, tensor_id)? }.dtype().id() as i32) }
);
ffi!(
    gguf_get_tensor_size(ctx: *const GgufContext, tensor_id: i64) -> usize,
    0,
    { Ok(unsafe { tensor(ctx, tensor_id)? }.size()) }
);
ffi!(gguf_get_n_kv(ctx: *const GgufContext) -> i64, 0, {
    i64::try_from(unsafe { reference(ctx)? }.inner.entries().len())
        .map_err(|_| "GGUF key count exceeds INT64_MAX".into())
});
ffi!(
    gguf_find_key(ctx: *const GgufContext, key: *const c_char) -> i64,
    -1,
    {
        let key = unsafe { string_bytes(key)? };
        let found = unsafe { reference(ctx)? }.inner.find(key);
        Ok(found.map_or(-1, |index| index as i64))
    }
);
ffi!(
    gguf_get_key(ctx: *const GgufContext, key_id: i64) -> *const c_char,
    ptr::null(),
    { Ok(unsafe { entry(ctx, key_id)? }.key_c_bytes().as_ptr().cast()) }
);
ffi!(
    gguf_get_kv_type(ctx: *const GgufContext, key_id: i64) -> i32,
    13,
    { Ok(unsafe { entry(ctx, key_id)? }.kind() as i32) }
);
ffi!(
    gguf_get_arr_type(ctx: *const GgufContext, key_id: i64) -> i32,
    13,
    { Ok(gguf(unsafe { entry(ctx, key_id)? }.array_kind())? as i32) }
);

macro_rules! scalar_api {
    ($set:ident, $get:ident, $ty:ty, $kind:expr, $variant:ident) => {
        ffi!(
            $set(ctx: *mut GgufContext, key: *const c_char, value: $ty) -> (),
            (),
            {
                // Copy foreign bytes before taking exclusive access to the context.
                let key = unsafe { owned_string(key)? };
                gguf(
                    unsafe { reference_mut(ctx)? }
                        .inner
                        .set(&key, RawValue::$variant(value)),
                )
            }
        );
        ffi!(
            $get(ctx: *const GgufContext, key_id: i64) -> $ty,
            <$ty>::default(),
            {
                let bytes =
                    gguf(unsafe { entry(ctx, key_id)? }.scalar::<{ size_of::<$ty>() }>($kind))?;
                Ok(<$ty>::from_ne_bytes(bytes))
            }
        );
    };
}
scalar_api!(gguf_set_val_u8, gguf_get_val_u8, u8, 0, U8);
scalar_api!(gguf_set_val_i8, gguf_get_val_i8, i8, 1, I8);
scalar_api!(gguf_set_val_u16, gguf_get_val_u16, u16, 2, U16);
scalar_api!(gguf_set_val_i16, gguf_get_val_i16, i16, 3, I16);
scalar_api!(gguf_set_val_u32, gguf_get_val_u32, u32, 4, U32);
scalar_api!(gguf_set_val_i32, gguf_get_val_i32, i32, 5, I32);
scalar_api!(gguf_set_val_f32, gguf_get_val_f32, f32, 6, F32);
scalar_api!(gguf_set_val_u64, gguf_get_val_u64, u64, 10, U64);
scalar_api!(gguf_set_val_i64, gguf_get_val_i64, i64, 11, I64);
scalar_api!(gguf_set_val_f64, gguf_get_val_f64, f64, 12, F64);

ffi!(
    gguf_set_val_bool(ctx: *mut GgufContext, key: *const c_char, value: u8) -> (),
    (),
    {
        let key = unsafe { owned_string(key)? };
        let value = boolean(value)?;
        gguf(
            unsafe { reference_mut(ctx)? }
                .inner
                .set(&key, RawValue::Bool(value)),
        )
    }
);
ffi!(
    gguf_get_val_bool(ctx: *const GgufContext, key_id: i64) -> bool,
    false,
    {
        let bytes = gguf(unsafe { entry(ctx, key_id)? }.scalar::<1>(7))?;
        boolean(bytes[0])
    }
);
ffi!(
    gguf_set_val_str(ctx: *mut GgufContext, key: *const c_char, value: *const c_char) -> (),
    (),
    {
        let key = unsafe { owned_string(key)? };
        let value = unsafe { owned_string(value)? };
        gguf(
            unsafe { reference_mut(ctx)? }
                .inner
                .set(&key, RawValue::String(value)),
        )
    }
);
ffi!(
    gguf_get_val_str(ctx: *const GgufContext, key_id: i64) -> *const c_char,
    ptr::null(),
    {
        Ok(
            gguf(unsafe { entry(ctx, key_id)? }.scalar_string_c_bytes())?
                .as_ptr()
                .cast(),
        )
    }
);
ffi!(
    gguf_get_val_data(ctx: *const GgufContext, key_id: i64) -> *const c_void,
    ptr::null(),
    { Ok(gguf(unsafe { entry(ctx, key_id)? }.scalar_pointer())?.cast()) }
);
ffi!(
    gguf_get_arr_n(ctx: *const GgufContext, key_id: i64) -> usize,
    0,
    { Ok(unsafe { entry(ctx, key_id)? }.elements()) }
);
ffi!(
    gguf_get_arr_data(ctx: *const GgufContext, key_id: i64) -> *const c_void,
    ptr::null(),
    { Ok(gguf(unsafe { entry(ctx, key_id)? }.numeric_pointer())?.cast()) }
);
ffi!(
    gguf_get_arr_str(ctx: *const GgufContext, key_id: i64, index: usize) -> *const c_char,
    ptr::null(),
    {
        Ok(gguf(unsafe { entry(ctx, key_id)? }.string_c_bytes(index))?
            .as_ptr()
            .cast())
    }
);
ffi!(
    gguf_remove_key(ctx: *mut GgufContext, key: *const c_char) -> i64,
    -1,
    {
        let key = unsafe { owned_string(key)? };
        Ok(unsafe { reference_mut(ctx)? }
            .inner
            .remove(&key)
            .map_or(-1, |index| index as i64))
    }
);
ffi!(
    gguf_set_arr_data(
        ctx: *mut GgufContext,
        key: *const c_char,
        kind: i32,
        data: *const c_void,
        count: usize,
    ) -> (),
    (),
    {
        let key = unsafe { owned_string(key)? };
        let limits = unsafe { reference(ctx)? }.inner.limits().clone();
        if count > limits.max_array_values {
            return Err("GGUF array exceeds element limit".into());
        }
        let kind = u32::try_from(kind).map_err(|_| "negative GGUF array type")?;
        let width = gguf(numeric_width(kind))?;
        let length = count
            .checked_mul(width)
            .ok_or("GGUF array byte count overflow")?;
        // The original setter copies bytes and accepts unaligned numeric inputs.
        let bytes = unsafe { input_slice(data.cast::<u8>(), length)? };
        let value = gguf(numeric_array(kind, bytes, count, &limits))?;
        gguf(unsafe { reference_mut(ctx)? }.inner.set(&key, value))
    }
);
ffi!(
    gguf_set_arr_str(
        ctx: *mut GgufContext,
        key: *const c_char,
        data: *const *const c_char,
        count: usize,
    ) -> (),
    (),
    {
        let key = unsafe { owned_string(key)? };
        let limits = unsafe { reference(ctx)? }.inner.limits().clone();
        if count > limits.max_array_values {
            return Err("GGUF string array exceeds element limit".into());
        }
        let strings = unsafe { input_slice(data, count)? };
        let mut values = Vec::new();
        values
            .try_reserve_exact(count)
            .map_err(|_| "GGUF array allocation failed")?;
        let mut total_bytes = 12u64;
        for &string in strings {
            let bytes = unsafe { string_bytes(string)? };
            total_bytes = total_bytes
                .checked_add(8)
                .and_then(|sum| sum.checked_add(bytes.len() as u64))
                .ok_or("GGUF string array byte count overflow")?;
            if total_bytes > limits.max_metadata_bytes {
                return Err("GGUF string array exceeds byte budget".into());
            }
            values.push(RawValue::String(owned_bytes(bytes)?));
        }
        gguf(unsafe { reference_mut(ctx)? }.inner.set(
            &key,
            RawValue::Array {
                element_type: 8,
                values,
            },
        ))
    }
);
ffi!(
    gguf_set_kv(ctx: *mut GgufContext, source: *const GgufContext) -> (),
    (),
    {
        if ptr::eq(ctx.cast_const(), source) {
            return Err(
                "GGUF metadata copy requires distinct source and destination handles".into(),
            );
        }
        let source = unsafe { reference(source)? };
        let destination = unsafe { reference_mut(ctx)? };
        gguf(destination.inner.copy_from(&source.inner))
    }
);
ffi!(gguf_get_meta_size(ctx: *const GgufContext) -> usize, 0, {
    Ok(unsafe { reference(ctx)? }.inner.metadata_size())
});
ffi!(
    gguf_get_meta_data(ctx: *const GgufContext, data: *mut c_void) -> (),
    (),
    {
        let bytes = gguf(unsafe { reference(ctx)? }.inner.metadata_bytes())?;
        unsafe { reference_mut(data.cast::<u8>())? };
        // SAFETY: the caller supplies at least gguf_get_meta_size writable bytes,
        // disjoint from context storage; alignment one matches the byte API.
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), data.cast::<u8>(), bytes.len()) };
        Ok(())
    }
);

#[cfg(test)]
#[path = "gguf_reference_tests.rs"]
mod reference_tests;

#[cfg(test)]
#[path = "gguf_buffer_reference_tests.rs"]
mod buffer_reference_tests;

#[cfg(test)]
#[path = "gguf_io_reference_tests.rs"]
mod io_reference_tests;

#[cfg(test)]
#[path = "gguf_tensor_reference_tests.rs"]
mod tensor_reference_tests;
