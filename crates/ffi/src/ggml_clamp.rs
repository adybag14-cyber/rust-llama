//! Frozen CLAMP metadata constructors; execution uses the checked tensor kernel.
use crate::ggml_context::GgmlContext;
use crate::{GgmlTensor, Result, ffi, reference_mut};
use llama_tensor::OpCode;
use std::ptr;

/// # Safety
/// The context and source descriptor must remain live and exclusively used
/// during construction. The view helper retains the source storage alias.
unsafe fn clamp(
    context: *mut GgmlContext,
    source: *mut GgmlTensor,
    min: f32,
    max: f32,
    inplace: bool,
) -> Result<*mut GgmlTensor> {
    let context = unsafe { reference_mut(context)? };
    let result = if inplace {
        unsafe { context.tensor_metadata_view(source)? }
    } else {
        unsafe { context.tensor_metadata_duplicate(source)? }
    };
    let output = unsafe { reference_mut(result)? };
    output.op = OpCode::CLAMP.id() as i32;
    output.op_params[0] = min.to_bits() as i32;
    output.op_params[1] = max.to_bits() as i32;
    output.src[0] = source;
    Ok(result)
}

ffi!(
    ggml_clamp(
        context: *mut GgmlContext,
        source: *mut GgmlTensor,
        min: f32,
        max: f32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { clamp(context, source, min, max, false) } }
);

ffi!(
    ggml_clamp_inplace(
        context: *mut GgmlContext,
        source: *mut GgmlTensor,
        min: f32,
        max: f32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { clamp(context, source, min, max, true) } }
);

#[cfg(test)]
#[path = "ggml_clamp_tests.rs"]
mod tests;
