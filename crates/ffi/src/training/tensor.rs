//! Own each payload independently of the descriptor given to C. Look up
//! transfers by exact descriptor identity; never trust a foreign data field,
//! dtype, shape or stride to address Rust memory.
use super::*;
use std::{cell::UnsafeCell, collections::BTreeMap, sync::Mutex};

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Block([u8; 64]);

struct Storage {
    blocks: Vec<Block>,
    name: Box<[c_char; 64]>,
    bytes: usize,
    elements: i64,
    writable: bool,
    failed: bool,
}
impl Storage {
    fn data(&mut self) -> *mut u8 {
        self.blocks.as_mut_ptr().cast()
    }
}

// Unlike a short user-model callback, training datasets can live across
// calls and be moved between caller threads. No pointer is reconstructed
// from an integer: the map owns the bytes, the key is identity only.
static LIVE: Mutex<BTreeMap<usize, Storage>> = Mutex::new(BTreeMap::new());

pub(crate) struct Access {
    pub data: *mut u8,
    pub bytes: usize,
    pub elements: i64,
    pub name: *const c_char,
    pub writable: bool,
}

/// Return the independent, immutable extent for a registered tensor.
/// A miss does not grant read or write access to any data field.
pub(crate) fn extent(tensor: *const GgmlTensor) -> Result<Option<(usize, i64)>> {
    let live = LIVE
        .lock()
        .map_err(|_| "training tensor registry poisoned")?;
    Ok(live.get(&tensor.addr()).map(|s| (s.bytes, s.elements)))
}

pub(crate) fn checked<T>(
    tensor: *const GgmlTensor,
    f: impl FnOnce(Access) -> Result<T>,
) -> Result<T> {
    let mut live = LIVE
        .lock()
        .map_err(|_| "training tensor registry poisoned")?;
    let storage = live
        .get_mut(&tensor.addr())
        .ok_or("tensor is not a live Rust training tensor")?;
    let name = storage.name.as_ptr();
    let ret = f(Access {
        data: storage.data(),
        bytes: storage.bytes,
        elements: storage.elements,
        name,
        writable: storage.writable,
    });
    if ret.is_err() {
        storage.failed = true;
    }
    ret
}

enum Contents<'a> {
    Dataset,
    Integers(&'a [u32]),
    Floats(&'a [f32]),
    Count(i64),
}
pub(super) struct Tensor {
    header: Box<UnsafeCell<GgmlTensor>>,
    expected: GgmlTensor,
}
impl Drop for Tensor {
    fn drop(&mut self) {
        LIVE.lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&self.ptr().addr());
    }
}
impl Tensor {
    pub fn ptr(&self) -> *mut GgmlTensor {
        self.header.get()
    }
    pub fn check(&self) -> Result<()> {
        let live = LIVE
            .lock()
            .map_err(|_| "training tensor registry poisoned")?;
        let s = live
            .get(&self.ptr().addr())
            .ok_or("unregistered training tensor")?;
        // SAFETY: callbacks and caller writes have ended. This allocation
        // remains live; no field supplied by C is ever dereferenced.
        if unsafe { self.ptr().read() } != self.expected || s.failed {
            return Err("training descriptor modified or tensor transfer failed".into());
        }
        Ok(())
    }
    fn make(name: &str, columns: usize, rows: usize, contents: Contents<'_>) -> Result<Self> {
        let n = columns
            .checked_mul(rows)
            .ok_or("training tensor size overflow")?;
        if n == 0 || n > MAX_FOREIGN_ELEMENTS || name.len() >= 64 {
            return Err("training tensor exceeds supported dimensions or name".into());
        }
        let writable = matches!(contents, Contents::Dataset);
        let (dtype, source): (_, *const u8) = match &contents {
            Contents::Dataset => (I32, ptr::null()),
            Contents::Integers(v) if v.len() == n => (I32, v.as_ptr().cast()),
            Contents::Floats(v) if v.len() == n => (0, v.as_ptr().cast()),
            Contents::Count(v) if n == 1 => (I64, ptr::from_ref(v).cast()),
            _ => return Err("inconsistent tensor contents".into()),
        };
        let width = if dtype == I64 { 8 } else { 4 };
        let bytes = n * width;
        let count = bytes.div_ceil(64);
        let mut blocks = Vec::new();
        blocks
            .try_reserve_exact(count)
            .map_err(|_| "training tensor allocation")?;
        blocks.resize(count, Block([0; 64]));
        let mut s = Storage {
            blocks,
            name: Box::new([0; 64]),
            bytes,
            elements: n as i64,
            writable,
            failed: false,
        };
        if !source.is_null() {
            // SAFETY: private constructors below pass a live slice with the
            // exact matching extent, copied before any callback can run.
            unsafe { ptr::copy_nonoverlapping(source, s.data(), bytes) };
        }
        let mut descriptor = GgmlTensor {
            dtype,
            buffer: ptr::null_mut(),
            ne: [columns as i64, rows as i64, 1, 1],
            nb: [width, columns * width, bytes, bytes],
            op: 0,
            op_params: [0; 16],
            flags: 0,
            src: [ptr::null_mut(); 10],
            view_src: ptr::null_mut(),
            view_offs: 0,
            data: s.data().cast(),
            name: [0; 64],
            extra: ptr::null_mut(),
            padding: [0; 8],
        };
        for (dst, ch) in descriptor.name.iter_mut().zip(name.bytes()) {
            *dst = ch as c_char;
        }
        *s.name = descriptor.name;
        let header = Box::new(UnsafeCell::new(descriptor));
        let id = header.get().addr();
        let mut live = LIVE
            .lock()
            .map_err(|_| "training tensor registry poisoned")?;
        if live.contains_key(&id) {
            return Err("duplicate training descriptor".into());
        }
        live.insert(id, s);
        Ok(Self {
            expected: descriptor,
            header,
        })
    }
    pub fn dataset(name: &str, columns: usize, rows: usize) -> Result<Self> {
        Self::make(name, columns, rows, Contents::Dataset)
    }
    pub fn integers(name: &str, values: &[u32]) -> Result<Self> {
        Self::make(name, values.len(), 1, Contents::Integers(values))
    }
    pub fn count(value: i64) -> Result<Self> {
        Self::make("ncorrect", 1, 1, Contents::Count(value))
    }
    pub fn floats(name: &str, columns: usize, values: &[f32]) -> Result<Self> {
        if columns == 0 || !values.len().is_multiple_of(columns) {
            return Err("inconsistent training tensor".into());
        }
        Self::make(
            name,
            columns,
            values.len() / columns,
            Contents::Floats(values),
        )
    }
    pub fn tokens(&self) -> Result<Vec<u32>> {
        self.check()?;
        checked(self.ptr(), |a| {
            if !a.writable || a.bytes != 4 * a.elements as usize {
                return Err("expected I32 dataset tensor".into());
            }
            // SAFETY: initialized aligned storage, exact length checked;
            // use a copy so the registry lock never spans a callback.
            Ok(
                unsafe { slice::from_raw_parts(a.data.cast::<u32>(), a.elements as usize) }
                    .to_vec(),
            )
        })
    }
}

#[cfg(test)]
mod descriptor_guards {
    use super::*;
    use crate::ggml_geometry::ggml_nbytes_pad;
    use crate::user_model::callback::{ggml_backend_tensor_get, ggml_nbytes, ggml_nelements};
    #[test]
    fn descriptor_queries_preserve_registered_extents_and_refuse_foreign_transfers() {
        let tensor = Tensor::dataset("bounded", 3, 2).unwrap();
        let raw = tensor.ptr();
        // SAFETY: the test owns this live descriptor exclusively; the private
        // storage stays alive for every query and all output buffers are local.
        unsafe {
            let original = raw.read();
            (*raw).dtype = -1;
            (*raw).ne = [i64::MAX; 4];
            (*raw).nb = [usize::MAX; 4];
            (*raw).data = ptr::null_mut();
            assert_eq!(ggml_nbytes(raw), 24);
            assert_eq!(ggml_nelements(raw), 6);
            if usize::BITS == 64 {
                assert_eq!(ggml_nbytes_pad(raw), 32);
            }
            assert!(tensor.check().is_err());
            raw.write(original);
            tensor.check().unwrap();
            // Even an exact descriptor copy cannot impersonate its owner.
            let copy = original;
            let mut out = [83u8; 4];
            assert_eq!(ggml_nbytes(&copy), 24);
            assert_eq!(ggml_nelements(&copy), 6);
            crate::llama_rust_clear_error();
            ggml_backend_tensor_get(&copy, out.as_mut_ptr().cast(), 0, 4);
            assert_eq!(out, [83; 4]);
            assert_ne!(*crate::llama_rust_last_error(), 0);
            crate::llama_rust_clear_error();
            tensor.check().unwrap();
        }
    }
}
