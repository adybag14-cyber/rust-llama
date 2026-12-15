//! Frozen struct layout and bounded backend transfers during a synchronous
//! user-model callback. Helpers use the checked span, never caller-edited
//! dimensions or a foreign backend object.
use crate::*;
use llama_quant::DType;
use std::{cell::Cell, ffi::c_void};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GgmlTensor {
    pub dtype: i32,
    pub buffer: *mut c_void,
    pub ne: [i64; 4],
    pub nb: [usize; 4],
    pub op: i32,
    pub op_params: [i32; 16],
    pub flags: i32,
    pub src: [*mut GgmlTensor; 10],
    pub view_src: *mut GgmlTensor,
    pub view_offs: usize,
    pub data: *mut c_void,
    pub name: [c_char; 64],
    pub extra: *mut c_void,
    pub padding: [u8; 8],
}

impl Default for GgmlTensor {
    fn default() -> Self {
        Self {
            dtype: 0,
            buffer: ptr::null_mut(),
            ne: [0; 4],
            nb: [0; 4],
            op: 0,
            op_params: [0; 16],
            flags: 0,
            src: [ptr::null_mut(); 10],
            view_src: ptr::null_mut(),
            view_offs: 0,
            data: ptr::null_mut(),
            name: [0; 64],
            extra: ptr::null_mut(),
            padding: [0; 8],
        }
    }
}

pub type SetTensorData = unsafe extern "C" fn(*mut GgmlTensor, *mut c_void);

#[derive(Clone, Copy)]
struct Active {
    tensor: *mut GgmlTensor,
    name: *const c_char,
    data: *mut u8,
    bytes: usize,
    elements: i64,
    failed: bool,
    writable: bool,
}
thread_local! {
    static CURRENT:Cell<Option<Active>>=const{Cell::new(None)};
}
struct Guard;
impl Drop for Guard {
    fn drop(&mut self) {
        CURRENT.set(None);
    }
}
fn checked<T>(tensor: *const GgmlTensor, f: impl FnOnce(Active) -> Result<T>) -> Result<T> {
    let Some(mut a) = CURRENT.get() else {
        return crate::training::tensor::checked(tensor, |access| {
            f(Active {
                tensor: tensor.cast_mut(),
                name: access.name,
                data: access.data,
                bytes: access.bytes,
                elements: access.elements,
                writable: access.writable,
                failed: false,
            })
        });
    };
    let ret = if !ptr::eq(tensor, a.tensor) {
        Err("tensor is not the active Rust callback tensor".into())
    } else {
        f(a)
    };
    if ret.is_err() {
        a.failed = true;
        CURRENT.set(Some(a));
    }
    ret
}

// Callback tensors remain scoped to the current callback. A different
// descriptor during a callback is a failure, not an ordinary raw query.
// For registered training tensors only use the private validated span.
fn registered_extent(t: *const GgmlTensor) -> Result<Option<(usize, i64)>> {
    if CURRENT.get().is_some() {
        return checked(t, |a| Ok(Some((a.bytes, a.elements))));
    }
    crate::training::tensor::extent(t)
}

/// Caller must provide a live, initialized tensor, not a retired handle.
pub(crate) unsafe fn byte_count(t: *const GgmlTensor) -> Result<usize> {
    if let Some((len, _)) = registered_extent(t)? {
        return Ok(len);
    }
    // SAFETY: the C contract covers this descriptor. No pointer field is
    // dereferenced. A byte count is not authorization to access a payload.
    crate::ggml_geometry::bytes(unsafe { reference(t)? })
}

ffi!(ggml_nbytes(t: *const GgmlTensor) -> usize, 0, {
    // SAFETY: the public call requires a live descriptor for this query.
    unsafe { byte_count(t) }
});
ffi!(ggml_nelements(t: *const GgmlTensor) -> i64, 0, {
    if let Some((_, count)) = registered_extent(t)? {
        return Ok(count);
    }
    // SAFETY: read dimensions only, never data or source pointers.
    crate::ggml_geometry::elements(&unsafe { reference(t)? }.ne)
});
ffi!(
    ggml_get_name(t: *const GgmlTensor) -> *const c_char,
    ptr::null(),
    { checked(t, |a| Ok(a.name)) }
);

fn range(a: Active, p: *const c_void, offset: usize, len: usize) -> Result<()> {
    if offset > a.bytes || len > a.bytes - offset || (len != 0 && p.is_null()) {
        return Err("tensor transfer is null or exceeds the active callback range".into());
    }
    Ok(())
}
ffi!(
    ggml_backend_tensor_set(
        t: *mut GgmlTensor,
        src: *const c_void,
        offset: usize,
        len: usize,
    ) -> (),
    (),
    {
        checked(t, |a| {
            if !a.writable {
                return Err("read-only training callback tensor".into());
            }
            range(a, src, offset, len)?;
            if len != 0 {
                // SAFETY: active allocation and offset are checked, caller
                // supplies a readable input region; overlap is permitted.
                unsafe { ptr::copy(src.cast::<u8>(), a.data.add(offset), len) };
            }
            Ok(())
        })
    }
);
ffi!(
    ggml_backend_tensor_get(
        t: *const GgmlTensor,
        dst: *mut c_void,
        offset: usize,
        len: usize,
    ) -> (),
    (),
    {
        checked(t, |a| {
            range(a, dst, offset, len)?;
            if len != 0 {
                // SAFETY: active allocation and offset are checked, caller
                // supplies a writable output region; overlap is permitted.
                unsafe { ptr::copy(a.data.add(offset), dst.cast::<u8>(), len) };
            }
            Ok(())
        })
    }
);

// Each payload is aligned independently of its eventual GGUF wire offset.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Block([u8; 64]);
pub(super) struct Staging {
    data: Vec<Block>,
    set: SetTensorData,
    user: *mut c_void,
}
impl Staging {
    pub(super) fn new(max_bytes: usize, set: SetTensorData, user: *mut c_void) -> Result<Self> {
        let mut data = Vec::new();
        let blocks = max_bytes.div_ceil(64);
        data.try_reserve_exact(blocks)
            .map_err(|_| "callback scratch allocation")?;
        data.resize(blocks, Block([0; 64]));
        Ok(Self { data, set, user })
    }
    pub(super) unsafe fn fill(
        &mut self,
        name: &str,
        dtype: DType,
        shape: &[u64],
        bytes: usize,
    ) -> Result<&[u8]> {
        if CURRENT.get().is_some() {
            return Err("nested user tensor callback".into());
        }
        if bytes == 0
            || bytes > self.data.len() * 64
            || name.len() >= 64
            || !(1..=2).contains(&shape.len())
        {
            return Err("invalid user tensor descriptor".into());
        }
        let data = self.data.as_mut_ptr().cast::<u8>();
        // SAFETY: each Block is exactly 64 initialized bytes, with no
        // padding. No Rust reference to the payload spans the callback.
        unsafe { data.write_bytes(0, bytes) };
        let mut ne = [1i64; 4];
        let mut elements = 1i64;
        for (n, v) in ne.iter_mut().zip(shape) {
            *n = i64::try_from(*v).map_err(|_| "tensor extent")?;
            elements = elements.checked_mul(*n).ok_or("tensor element overflow")?;
        }
        let row = dtype.row_bytes(ne[0] as usize).map_err(|e| e.to_string())?;
        if row.checked_mul(ne[1] as usize) != Some(bytes) {
            return Err("user tensor span mismatch".into());
        }
        let mut opaque = 0u8;
        let mut t = GgmlTensor {
            dtype: dtype.id() as i32,
            buffer: ptr::from_mut(&mut opaque).cast(),
            ne,
            nb: [dtype.type_size(), row, bytes, bytes],
            op: 0,
            op_params: [0; 16],
            flags: 0,
            src: [ptr::null_mut(); 10],
            view_src: ptr::null_mut(),
            view_offs: 0,
            data: data.cast(),
            name: [0; 64],
            extra: ptr::null_mut(),
            padding: [0; 8],
        };
        for (dst, c) in t.name.iter_mut().zip(name.bytes()) {
            *dst = c as c_char;
        }
        let original = t;
        let tensor = ptr::from_mut(&mut t);
        CURRENT.set(Some(Active {
            tensor,
            name: t.name.as_ptr(),
            data,
            bytes,
            elements,
            failed: false,
            writable: true,
        }));
        let guard = Guard;
        // SAFETY: the foreign function and user pointer are the caller's,
        // and the descriptor and its exclusive byte allocation remain live.
        unsafe { (self.set)(tensor, self.user) };
        checked(tensor, |a| {
            if a.failed {
                Err("user tensor transfer failed".into())
            } else {
                Ok(())
            }
        })?;
        drop(guard);
        if t != original {
            return Err("a tensor callback changed its descriptor".into());
        }
        // SAFETY: the callback has returned and may not retain any pointer.
        Ok(unsafe { slice::from_raw_parts(data, bytes) })
    }
}

#[cfg(test)]
mod descriptor_guards {
    use super::*;
    unsafe extern "C" fn query(t: *mut GgmlTensor, out: *mut c_void) {
        // SAFETY: the test supplies a valid destination for the duration
        // of this callback. Use neither descriptor nor output afterwards.
        unsafe {
            let copy = t.read();
            let result = [ggml_nbytes(t), ggml_nbytes(&copy), ggml_nbytes(t)];
            out.cast::<[usize; 3]>().write(result);
        }
    }
    #[test]
    fn callback_extent_keeps_identity_and_marks_failed_queries() {
        let mut report = [99usize; 3];
        let mut staging = Staging::new(16, query, ptr::from_mut(&mut report).cast()).unwrap();
        // SAFETY: query has a valid writable output alive across fill.
        let err = unsafe { staging.fill("g", DType::F32, &[2, 2], 16) }.unwrap_err();
        assert_eq!(err, "user tensor transfer failed");
        assert_eq!(report, [16, 0, 16]);
        assert!(CURRENT.get().is_none());
    }
}
