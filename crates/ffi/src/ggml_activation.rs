//! Frozen GLU and normalization descriptor constructors.
//!
//! Construction preserves raw parameter words, including values whose later
//! execution has checked unsupported boundaries. GLU allocation follows the
//! source's signed division of packed widths and relaxed first-row stride.
//! Metadata geometry may wrap; payload execution keeps its checked admission.

use crate::ggml_context::GgmlContext;
use crate::{GgmlTensor, Result, ffi, reference, reference_mut};
use llama_tensor::{GluOp, Op, OpCode};
use std::ptr;

/// # Safety
/// The context and supplied non-null descriptors are live for construction.
/// All storage and descriptor aliases remain owned by their original context.
pub(crate) unsafe fn glu(
    context: *mut GgmlContext,
    a: *mut GgmlTensor,
    b: *mut GgmlTensor,
    operation: i32,
    swapped: bool,
) -> Result<*mut GgmlTensor> {
    let a_ref = unsafe { reference(a)? };
    if !crate::ggml_layout::contiguous(a_ref, 1, 4)? {
        return Err("GLU first operand must satisfy contiguous_1".into());
    }
    let mut output_ne = a_ref.ne;
    if b.is_null() {
        // C signed division truncates toward zero, including odd negatives.
        output_ne[0] /= 2;
    } else {
        let b_ref = unsafe { reference(b)? };
        if !crate::ggml_layout::contiguous(b_ref, 1, 4)?
            || a_ref.ne != b_ref.ne
            || a_ref.type_ != b_ref.type_
        {
            return Err(
                "split GLU requires equal shapes, equal types and contiguous_1 operands".into(),
            );
        }
    }
    // The frozen constructor allocates from output type/dimensions only.
    // Input names, view relations and payloads do not participate. This local
    // descriptor is copied by the metadata allocator and is never retained.
    let mut output = GgmlTensor {
        type_: a_ref.type_,
        ne: output_ne,
        ..GgmlTensor::default()
    };
    let result = unsafe { reference_mut(context)?.tensor_metadata_duplicate(&mut output)? };
    let tensor = unsafe { reference_mut(result)? };
    tensor.op = OpCode::GLU.id() as i32;
    // Store both words literally. Lowering validates an unknown operation and
    // consults the swapped word only for packed execution, as before.
    tensor.op_params[0] = operation;
    tensor.op_params[1] = i32::from(swapped);
    tensor.src[0] = a;
    tensor.src[1] = b;
    Ok(result)
}

ffi!(
    ggml_glu(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        operation: i32,
        swapped: bool,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { glu(context, a, ptr::null_mut(), operation, swapped) } }
);
ffi!(
    ggml_glu_split(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
        operation: i32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { glu(context, a, b, operation, false) } }
);

macro_rules! packed {
    ($name:ident, $kind:ident, $swapped:expr) => {
        ffi!(
            $name(context: *mut GgmlContext, a: *mut GgmlTensor) -> *mut GgmlTensor,
            ptr::null_mut(),
            {
                unsafe {
                    glu(
                        context,
                        a,
                        ptr::null_mut(),
                        GluOp::$kind.id() as i32,
                        $swapped,
                    )
                }
            }
        );
    };
}
macro_rules! split {
    ($name:ident, $kind:ident) => {
        ffi!(
            $name(
                context: *mut GgmlContext,
                a: *mut GgmlTensor,
                b: *mut GgmlTensor,
            ) -> *mut GgmlTensor,
            ptr::null_mut(),
            { unsafe { glu(context, a, b, GluOp::$kind.id() as i32, false) } }
        );
    };
}

packed!(ggml_reglu, REGLU, false);
packed!(ggml_reglu_swapped, REGLU, true);
split!(ggml_reglu_split, REGLU);
packed!(ggml_geglu, GEGLU, false);
packed!(ggml_geglu_swapped, GEGLU, true);
packed!(ggml_swiglu_swapped, SWIGLU, true);
packed!(ggml_geglu_erf, GEGLU_ERF, false);
packed!(ggml_geglu_erf_swapped, GEGLU_ERF, true);
split!(ggml_geglu_erf_split, GEGLU_ERF);
packed!(ggml_geglu_quick, GEGLU_QUICK, false);
packed!(ggml_geglu_quick_swapped, GEGLU_QUICK, true);
split!(ggml_geglu_quick_split, GEGLU_QUICK);

ffi!(
    ggml_swiglu_oai(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
        alpha: f32,
        limit: f32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let result = unsafe { glu(context, a, b, GluOp::SWIGLU_OAI.id() as i32, false)? };
        let tensor = unsafe { reference_mut(result)? };
        tensor.op_params[2] = alpha.to_bits() as i32;
        tensor.op_params[3] = limit.to_bits() as i32;
        Ok(result)
    }
);
ffi!(
    ggml_swiglu_clamp(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
        limit: f32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let result = unsafe { glu(context, a, b, GluOp::SWIGLU_CLAMP.id() as i32, false)? };
        unsafe { reference_mut(result)? }.op_params[3] = limit.to_bits() as i32;
        Ok(result)
    }
);

/// Construct normalization metadata without inspecting a source payload layout.
/// The output allocator and the dedicated view constructor retain their checked
/// size boundaries; graph lowering still validates all executable descriptors.
/// # Safety
/// The context, source and any declared view base are live and exclusive.
pub(crate) unsafe fn normalization(
    context: *mut GgmlContext,
    a: *mut GgmlTensor,
    op: Op,
    inplace: bool,
) -> Result<*mut GgmlTensor> {
    let mut parameters = [0; 16];
    match &op {
        Op::Norm { epsilon } | Op::RmsNorm { epsilon } | Op::L2Norm { epsilon } => {
            parameters[0] = epsilon.to_bits() as i32;
        }
        Op::GroupNorm { groups, epsilon } => {
            parameters[0] = i32::try_from(*groups)
                .map_err(|_| "normalization group count exceeds INT32_MAX")?;
            parameters[1] = epsilon.to_bits() as i32;
        }
        _ => return Err("normalization constructor received a different operation".into()),
    }
    let context = unsafe { reference_mut(context)? };
    let result = if inplace {
        unsafe { context.tensor_metadata_view(a)? }
    } else {
        // ggml_dup_tensor uses source type and dimensions, not source strides.
        unsafe { context.tensor_metadata_duplicate(a)? }
    };
    let tensor = unsafe { reference_mut(result)? };
    tensor.op = op.code().id() as i32;
    tensor.op_params = parameters;
    tensor.src[0] = a;
    Ok(result)
}

macro_rules! normalization {
    ($name:ident, $kind:ident, $inplace:expr) => {
        ffi!(
            $name(context: *mut GgmlContext, a: *mut GgmlTensor, epsilon: f32) -> *mut GgmlTensor,
            ptr::null_mut(),
            { unsafe { normalization(context, a, Op::$kind { epsilon }, $inplace,) } }
        );
    };
}

normalization!(ggml_norm_inplace, Norm, true);
normalization!(ggml_rms_norm_inplace, RmsNorm, true);
normalization!(ggml_l2_norm, L2Norm, false);
normalization!(ggml_l2_norm_inplace, L2Norm, true);

unsafe fn group_norm(
    context: *mut GgmlContext,
    a: *mut GgmlTensor,
    groups: i32,
    epsilon: f32,
    inplace: bool,
) -> Result<*mut GgmlTensor> {
    let result =
        unsafe { normalization(context, a, Op::GroupNorm { groups: 1, epsilon }, inplace)? };
    // The public constructor copies any signed n_groups value. Executing a
    // graph subsequently applies the checked core's positive-group boundary.
    unsafe { reference_mut(result)? }.op_params[0] = groups;
    Ok(result)
}

ffi!(
    ggml_group_norm(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        groups: i32,
        epsilon: f32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { group_norm(context, a, groups, epsilon, false) } }
);
ffi!(
    ggml_group_norm_inplace(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        groups: i32,
        epsilon: f32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { group_norm(context, a, groups, epsilon, true) } }
);

#[cfg(test)]
#[path = "ggml_activation_tests.rs"]
mod tests;
