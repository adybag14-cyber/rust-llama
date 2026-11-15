//! Frozen public GGML tensor layout, separate from allocation and ownership.
//!
//! Original MSVC/GNU captures measure 336 bytes, alignment 8, and every field
//! offset on x64. Enum fields use integer representations so invalid foreign
//! tags can be checked before constructing a Rust enum. Pointer fields do not
//! transfer ownership; their allocation and lifetime belong to the relevant API.

use std::ffi::{c_char, c_void};
use std::ptr;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GgmlTensor {
    pub type_: i32,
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
    pub padding: [c_char; 8],
}

impl Default for GgmlTensor {
    fn default() -> Self {
        Self {
            type_: 0,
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
