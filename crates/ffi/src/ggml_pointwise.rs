//! Remaining scalar pointwise GGML graph constructors.
//!
//! In-place constructors create a new descriptor that aliases the first input;
//! they never compute or mutate the input payload while constructing the graph.
//! The shared operation builder preserves view flattening, strides, source
//! roles and the frozen operation parameters. Execution stays in the Rust CPU
//! graph runtime and retains its checked dtype/layout admission.

use crate::ggml_ops::simple;
use crate::{GgmlContext, GgmlTensor, ffi, reference_mut};
use llama_tensor::{Op, UnaryOp};
use std::ptr;

macro_rules! pointwise {
    ($name:ident, $op:expr, $inplace:expr) => {
        ffi!(
            $name(context: *mut GgmlContext, a: *mut GgmlTensor) -> *mut GgmlTensor,
            ptr::null_mut(),
            { unsafe { simple(reference_mut(context)?, $op, &[a], $inplace) } }
        );
    };
}

macro_rules! binary_inplace {
    ($name:ident, $op:expr) => {
        ffi!(
            $name(
                context: *mut GgmlContext,
                a: *mut GgmlTensor,
                b: *mut GgmlTensor,
            ) -> *mut GgmlTensor,
            ptr::null_mut(),
            { unsafe { simple(reference_mut(context)?, $op, &[a, b], true) } }
        );
    };
}

pointwise!(ggml_dup_inplace, Op::Dup, true);
pointwise!(ggml_sqr_inplace, Op::Square, true);
pointwise!(ggml_sqrt_inplace, Op::Sqrt, true);
pointwise!(ggml_log_inplace, Op::Log, true);
pointwise!(ggml_sin_inplace, Op::Sin, true);
pointwise!(ggml_cos_inplace, Op::Cos, true);

binary_inplace!(ggml_add_inplace, Op::Add);
binary_inplace!(ggml_add1_inplace, Op::AddScalar);
binary_inplace!(ggml_sub_inplace, Op::Sub);
binary_inplace!(ggml_mul_inplace, Op::Mul);
binary_inplace!(ggml_div_inplace, Op::Div);

pointwise!(ggml_abs_inplace, Op::Unary(UnaryOp::ABS), true);
pointwise!(ggml_sgn_inplace, Op::Unary(UnaryOp::SGN), true);
pointwise!(ggml_neg_inplace, Op::Unary(UnaryOp::NEG), true);
pointwise!(ggml_step_inplace, Op::Unary(UnaryOp::STEP), true);
pointwise!(ggml_tanh_inplace, Op::Unary(UnaryOp::TANH), true);
pointwise!(ggml_elu, Op::Unary(UnaryOp::ELU), false);
pointwise!(ggml_elu_inplace, Op::Unary(UnaryOp::ELU), true);
pointwise!(ggml_relu_inplace, Op::Unary(UnaryOp::RELU), true);
pointwise!(ggml_sigmoid, Op::Unary(UnaryOp::SIGMOID), false);
pointwise!(ggml_sigmoid_inplace, Op::Unary(UnaryOp::SIGMOID), true);
pointwise!(ggml_gelu_inplace, Op::Unary(UnaryOp::GELU), true);
pointwise!(ggml_gelu_erf, Op::Unary(UnaryOp::GELU_ERF), false);
pointwise!(ggml_gelu_erf_inplace, Op::Unary(UnaryOp::GELU_ERF), true);
pointwise!(ggml_gelu_quick, Op::Unary(UnaryOp::GELU_QUICK), false);
pointwise!(
    ggml_gelu_quick_inplace,
    Op::Unary(UnaryOp::GELU_QUICK),
    true
);
pointwise!(ggml_silu_inplace, Op::Unary(UnaryOp::SILU), true);
pointwise!(ggml_hardswish, Op::Unary(UnaryOp::HARDSWISH), false);
pointwise!(ggml_hardsigmoid, Op::Unary(UnaryOp::HARDSIGMOID), false);
pointwise!(ggml_exp_inplace, Op::Unary(UnaryOp::EXP), true);
pointwise!(ggml_expm1_inplace, Op::Unary(UnaryOp::EXPM1), true);
pointwise!(ggml_softplus_inplace, Op::Unary(UnaryOp::SOFTPLUS), true);
pointwise!(ggml_floor, Op::Unary(UnaryOp::FLOOR), false);
pointwise!(ggml_floor_inplace, Op::Unary(UnaryOp::FLOOR), true);
pointwise!(ggml_ceil, Op::Unary(UnaryOp::CEIL), false);
pointwise!(ggml_ceil_inplace, Op::Unary(UnaryOp::CEIL), true);
pointwise!(ggml_round, Op::Unary(UnaryOp::ROUND), false);
pointwise!(ggml_round_inplace, Op::Unary(UnaryOp::ROUND), true);
pointwise!(ggml_trunc, Op::Unary(UnaryOp::TRUNC), false);
pointwise!(ggml_trunc_inplace, Op::Unary(UnaryOp::TRUNC), true);

macro_rules! generic_unary {
    ($name:ident, $inplace:expr) => {
        ffi!(
            $name(context: *mut GgmlContext, a: *mut GgmlTensor, operation: i32) -> *mut GgmlTensor,
            ptr::null_mut(),
            {
                // The C constructor stores the raw enum word. Interpretation
                // belongs to graph lowering, where unknown operations remain
                // checked execution errors before any result is committed.
                let result = unsafe {
                    simple(
                        reference_mut(context)?,
                        Op::Unary(UnaryOp::ABS),
                        &[a],
                        $inplace,
                    )?
                };
                // SAFETY: successful construction returns a fresh exclusive
                // descriptor with a complete operation-parameter array.
                unsafe { (*result).op_params[0] = operation };
                Ok(result)
            }
        );
    };
}

generic_unary!(ggml_unary, false);
generic_unary!(ggml_unary_inplace, true);

ffi!(
    ggml_scale_bias_inplace(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        scale: f32,
        bias: f32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        unsafe {
            simple(
                reference_mut(context)?,
                Op::Scale { scale, bias },
                &[a],
                true,
            )
        }
    }
);
