//! Frozen context work buffers, strided views and maximum tensor byte queries.
//!
//! Source: ggml/src/ggml.c from the frozen MIT-licensed snapshot.
//! Copyright (c) 2023-2026 ggml authors.
//! View construction preserves raw metadata; executable storage admission is
//! separate. Work buffers share the context pool and its reset/free lifetime.

use crate::ggml_context::GgmlContext;
use crate::{GgmlTensor, ffi, reference, reference_mut};
use std::ffi::c_void;
use std::ptr;

ffi!(
    ggml_new_buffer(context: *mut GgmlContext, bytes: usize) -> *mut c_void,
    ptr::null_mut(),
    { unsafe { reference_mut(context)? }.work_buffer(bytes) }
);

ffi!(
    ggml_get_max_tensor_size(context: *const GgmlContext) -> usize,
    0,
    {
        let context = unsafe { reference(context)? };
        let mut largest = 0;
        for &pointer in context.tensors() {
            let bytes = crate::ggml_geometry::bytes(unsafe { reference(pointer)? })?;
            largest = largest.max(bytes);
        }
        Ok(largest)
    }
);

ffi!(
    ggml_view_2d(
        context: *mut GgmlContext,
        source: *mut GgmlTensor,
        n0: i64,
        n1: i64,
        nb1: usize,
        offset: usize,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let width = crate::ggml_metadata::type_layout(unsafe { reference(source)? }.type_)?.0;
        let next = nb1.wrapping_mul(n1 as usize);
        unsafe {
            reference_mut(context)?.tensor_metadata_strided_view(
                source,
                [n0, n1, 1, 1],
                [width, nb1, next, next],
                offset,
            )
        }
    }
);

ffi!(
    ggml_view_3d(
        context: *mut GgmlContext,
        source: *mut GgmlTensor,
        n0: i64,
        n1: i64,
        n2: i64,
        nb1: usize,
        nb2: usize,
        offset: usize,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let width = crate::ggml_metadata::type_layout(unsafe { reference(source)? }.type_)?.0;
        unsafe {
            reference_mut(context)?.tensor_metadata_strided_view(
                source,
                [n0, n1, n2, 1],
                [width, nb1, nb2, nb2.wrapping_mul(n2 as usize)],
                offset,
            )
        }
    }
);

#[cfg(test)]
#[path = "ggml_context_views_tests.rs"]
mod tests;
