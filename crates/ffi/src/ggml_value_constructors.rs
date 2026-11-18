//! Frozen cumulative-sum, diagonal and fill metadata constructors.
//!
//! These functions preserve the original separation between constructing a
//! descriptor and executing it. Construction reads no tensor payload. The
//! existing checked graph path independently admits executable geometry.

use crate::ggml_context::GgmlContext;
use crate::{GgmlTensor, Result, ffi, reference, reference_mut};
use llama_tensor::OpCode;
use std::ptr;

/// # Safety
/// The context and source descriptor are live and exclusively used for this
/// construction. Any alias created by the view helper retains its base storage.
unsafe fn fill(
    context: *mut GgmlContext,
    a: *mut GgmlTensor,
    value: f32,
    inplace: bool,
) -> Result<*mut GgmlTensor> {
    let source = unsafe { reference(a)? };
    if !matches!(source.type_, 0 | 1) {
        return Err("FILL construction requires F32 or F16".into());
    }
    if !crate::ggml_layout::contiguous(source, 0, 4)? {
        return Err("FILL construction requires a contiguous descriptor".into());
    }
    let context = unsafe { reference_mut(context)? };
    let result = if inplace {
        unsafe { context.tensor_metadata_view(a)? }
    } else {
        unsafe { context.tensor_metadata_duplicate(a)? }
    };
    let output = unsafe { reference_mut(result)? };
    output.op = OpCode::FILL.id() as i32;
    output.op_params[0] = value.to_bits() as i32;
    output.src[0] = a;
    Ok(result)
}

ffi!(
    ggml_cumsum(context: *mut GgmlContext, a: *mut GgmlTensor) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        if unsafe { reference(a)? }.type_ != 0 {
            return Err("CUMSUM construction requires F32".into());
        }
        let result = unsafe { reference_mut(context)?.tensor_metadata_duplicate(a)? };
        let output = unsafe { reference_mut(result)? };
        output.op = OpCode::CUMSUM.id() as i32;
        output.src[0] = a;
        Ok(result)
    }
);

ffi!(
    ggml_diag(context: *mut GgmlContext, a: *mut GgmlTensor) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let source = unsafe { reference(a)? };
        if source.ne[1] != 1 {
            return Err("DIAG construction requires ne1 == 1".into());
        }
        // The source preserves type and dimensions and does not inspect the
        // source's strides, payload, name or alias metadata.
        let mut descriptor = GgmlTensor {
            type_: source.type_,
            ne: [source.ne[0], source.ne[0], source.ne[2], source.ne[3]],
            ..GgmlTensor::default()
        };
        let result = unsafe { reference_mut(context)?.tensor_metadata_duplicate(&mut descriptor)? };
        let output = unsafe { reference_mut(result)? };
        output.op = OpCode::DIAG.id() as i32;
        output.src[0] = a;
        Ok(result)
    }
);

ffi!(
    ggml_fill(context: *mut GgmlContext, a: *mut GgmlTensor, value: f32) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { fill(context, a, value, false) } }
);

ffi!(
    ggml_fill_inplace(context: *mut GgmlContext, a: *mut GgmlTensor, value: f32) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { fill(context, a, value, true) } }
);

#[cfg(test)]
#[path = "ggml_value_constructors_tests.rs"]
mod tests;
