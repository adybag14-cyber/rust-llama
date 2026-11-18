//! Frozen softmax, row-gather and pooling backward constructors.
//!
//! Source: ggml/src/ggml.c from the frozen MIT-licensed snapshot.
//! Copyright (c) 2023-2026 ggml authors.
//! Construction preserves descriptor and parameter semantics without reading
//! payloads. The existing graph path separately checks executable inputs.

use crate::ggml_context::GgmlContext;
use crate::{GgmlTensor, Result, ffi, reference, reference_mut};
use llama_tensor::OpCode;
use std::ptr;

/// # Safety
/// The context and source descriptor remain live and exclusively available.
/// An in-place result borrows the source's canonical payload owner.
unsafe fn softmax_backward(
    context: *mut GgmlContext,
    a: *mut GgmlTensor,
    b: *mut GgmlTensor,
    scale: f32,
    max_bias: f32,
    inplace: bool,
) -> Result<*mut GgmlTensor> {
    let context = unsafe { reference_mut(context)? };
    let result = if inplace {
        unsafe { context.tensor_metadata_view(a)? }
    } else {
        unsafe { context.tensor_metadata_duplicate(a)? }
    };
    let output = unsafe { reference_mut(result)? };
    output.op = OpCode::SOFT_MAX_BACK.id() as i32;
    output.src[0] = a;
    output.src[1] = b;
    output.op_params[0] = scale.to_bits() as i32;
    output.op_params[1] = max_bias.to_bits() as i32;
    Ok(result)
}

ffi!(
    ggml_soft_max_ext_back(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
        scale: f32,
        max_bias: f32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { softmax_backward(context, a, b, scale, max_bias, false) } }
);

ffi!(
    ggml_soft_max_ext_back_inplace(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
        scale: f32,
        max_bias: f32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { softmax_backward(context, a, b, scale, max_bias, true) } }
);

ffi!(
    ggml_get_rows_back(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
        c: *mut GgmlTensor,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let gradient = unsafe { reference(a)? };
        if gradient.ne[2..] != [1, 1] {
            return Err("GET_ROWS_BACK construction requires a matrix gradient".into());
        }
        let indices = unsafe { reference(b)? };
        if indices.ne[1..] != [1, 1, 1] || indices.type_ != 26 {
            return Err("GET_ROWS_BACK construction requires an I32 index vector".into());
        }
        let shape = unsafe { reference(c)? }.ne;
        if shape[2..] != [1, 1] || shape[0] != gradient.ne[0] {
            return Err(
                "GET_ROWS_BACK construction requires a matrix shape with matching columns".into(),
            );
        }
        // c supplies only the output shape. It is not an execution dependency,
        // and its dtype, strides, name and payload are irrelevant to the source.
        let mut descriptor = GgmlTensor {
            type_: 0,
            ne: [shape[0], shape[1], 1, 1],
            ..GgmlTensor::default()
        };
        let result = unsafe { reference_mut(context)?.tensor_metadata_duplicate(&mut descriptor)? };
        let output = unsafe { reference_mut(result)? };
        output.op = OpCode::GET_ROWS_BACK.id() as i32;
        output.src[0] = a;
        output.src[1] = b;
        Ok(result)
    }
);

fn padding_word(value: f32) -> Result<i32> {
    // The frozen constructor truncates the floating padding to an int32_t.
    // Nonfinite or out-of-range conversions are undefined in C, so reject them
    // before reserving context storage instead of Rust's saturating conversion.
    let truncated = f64::from(value).trunc();
    if !value.is_finite() || truncated < f64::from(i32::MIN) || truncated > f64::from(i32::MAX) {
        return Err("POOL_2D_BACK padding has no defined I32 conversion".into());
    }
    Ok(value as i32)
}

ffi!(
    ggml_pool_2d_back(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        forward: *mut GgmlTensor,
        mode: i32,
        k0: i32,
        k1: i32,
        s0: i32,
        s1: i32,
        p0: f32,
        p1: f32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let shape = unsafe { reference(forward)? }.ne;
        let parameters = [mode, k0, k1, s0, s1, padding_word(p0)?, padding_word(p1)?];
        let mut descriptor = GgmlTensor {
            type_: 0,
            ne: shape,
            ..GgmlTensor::default()
        };
        let result = unsafe { reference_mut(context)?.tensor_metadata_duplicate(&mut descriptor)? };
        let output = unsafe { reference_mut(result)? };
        output.op = OpCode::POOL_2D_BACK.id() as i32;
        output.op_params[..parameters.len()].copy_from_slice(&parameters);
        output.src[0] = a;
        output.src[1] = forward;
        Ok(result)
    }
);

#[cfg(test)]
#[path = "ggml_backward_constructors_tests.rs"]
mod tests;
