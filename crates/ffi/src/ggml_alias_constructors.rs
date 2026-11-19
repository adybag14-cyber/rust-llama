//! Frozen public metadata views and in-place diagonal-mask constructors.
//!
//! Source: ggml/src/ggml.c from the frozen MIT-licensed snapshot.
//! Copyright (c) 2023-2026 ggml authors.
//! Construction reads no payload and keeps the original raw parameter words.
//! The existing graph path separately checks executable geometry and types.

use crate::ggml_context::GgmlContext;
use crate::{GgmlTensor, Result, ffi, reference_mut};
use llama_tensor::OpCode;
use std::ptr;

/// # Safety
/// The context and source descriptor remain live and exclusively used for this
/// construction. The metadata-view helper retains the source's base storage.
unsafe fn diagonal_mask(
    context: *mut GgmlContext,
    source: *mut GgmlTensor,
    past: i32,
    zero: bool,
) -> Result<*mut GgmlTensor> {
    let result = unsafe { reference_mut(context)?.tensor_metadata_view(source)? };
    let output = unsafe { reference_mut(result)? };
    output.op = if zero {
        OpCode::DIAG_MASK_ZERO.id() as i32
    } else {
        OpCode::DIAG_MASK_INF.id() as i32
    };
    output.op_params[0] = past;
    output.src[0] = source;
    Ok(result)
}

ffi!(
    ggml_view_tensor(context: *mut GgmlContext, source: *mut GgmlTensor) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { reference_mut(context)?.tensor_metadata_view(source) } }
);

ffi!(
    ggml_diag_mask_inf_inplace(
        context: *mut GgmlContext,
        source: *mut GgmlTensor,
        past: i32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { diagonal_mask(context, source, past, false) } }
);

ffi!(
    ggml_diag_mask_zero_inplace(
        context: *mut GgmlContext,
        source: *mut GgmlTensor,
        past: i32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { diagonal_mask(context, source, past, true) } }
);

#[cfg(test)]
#[path = "ggml_alias_constructors_tests.rs"]
mod tests;
