//! Frozen in-place ACC, SET and unmasked SOFT_MAX constructors.
//!
//! Source: ggml/src/ggml.c from the frozen MIT-licensed snapshot.
//! Copyright (c) 2023-2026 ggml authors.
//! Construction preserves raw descriptor and parameter words without reading
//! payloads. The checked graph path separately admits executable storage,
//! types and dimensions; aliased ACC/SET reads use its owned evolving shadow.

use crate::ggml_context::GgmlContext;
use crate::{GgmlTensor, Result, ffi, reference, reference_mut};
use llama_tensor::OpCode;
use std::ptr;

/// # Safety
/// The context and both descriptors remain live and exclusively available for
/// construction. Their payload owners remain live through graph execution.
unsafe fn update(
    context: *mut GgmlContext,
    a: *mut GgmlTensor,
    b: *mut GgmlTensor,
    strides: [usize; 3],
    offset: usize,
    accumulate: bool,
) -> Result<*mut GgmlTensor> {
    let base = unsafe { reference(a)? };
    let contribution = unsafe { reference(b)? };
    if crate::ggml_geometry::elements(&base.ne)? < crate::ggml_geometry::elements(&contribution.ne)?
    {
        return Err("ACC/SET construction requires base element count >= contribution".into());
    }
    if accumulate {
        if !crate::ggml_layout::contiguous(base, 0, 4)? {
            return Err("ACC construction requires a contiguous base descriptor".into());
        }
        if base.type_ != 0 || contribution.type_ != 0 {
            return Err("ACC construction requires F32 base and contribution".into());
        }
    }
    if offset >= 1 << 30 {
        return Err("ACC/SET construction requires offset < 2^30".into());
    }
    let result = unsafe { reference_mut(context)?.tensor_metadata_view(a)? };
    let output = unsafe { reference_mut(result)? };
    output.op = if accumulate {
        OpCode::ACC.id() as i32
    } else {
        OpCode::SET.id() as i32
    };
    // The frozen constructor narrows size_t strides to raw signed I32 words.
    // Preserve those words here; executable byte-parameter checks belong to
    // lowering and the indexed kernel, rather than metadata construction.
    output.op_params[..5].copy_from_slice(&[
        strides[0] as i32,
        strides[1] as i32,
        strides[2] as i32,
        offset as i32,
        1,
    ]);
    output.src[0] = a;
    output.src[1] = b;
    Ok(result)
}

ffi!(
    ggml_acc_inplace(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
        nb1: usize,
        nb2: usize,
        nb3: usize,
        offset: usize,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { update(context, a, b, [nb1, nb2, nb3], offset, true) } }
);

ffi!(
    ggml_set_inplace(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
        nb1: usize,
        nb2: usize,
        nb3: usize,
        offset: usize,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { update(context, a, b, [nb1, nb2, nb3], offset, false) } }
);

ffi!(
    ggml_soft_max_inplace(context: *mut GgmlContext, a: *mut GgmlTensor) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        if !crate::ggml_layout::contiguous(unsafe { reference(a)? }, 0, 4)? {
            return Err("SOFT_MAX construction requires a contiguous source descriptor".into());
        }
        let result = unsafe { reference_mut(context)?.tensor_metadata_view(a)? };
        let output = unsafe { reference_mut(result)? };
        output.op = OpCode::SOFT_MAX.id() as i32;
        output.op_params[0] = 1.0_f32.to_bits() as i32;
        output.op_params[1] = 0.0_f32.to_bits() as i32;
        output.src[0] = a;
        Ok(result)
    }
);

#[cfg(test)]
#[path = "ggml_inplace_constructors_tests.rs"]
mod tests;
