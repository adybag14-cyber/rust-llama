//! Frozen backward and optimizer graph-node constructors.
//!
//! Construction reads only the descriptor fields used by the source. Payload
//! execution, dtype/stride checks and optimizer mutation remain in the existing
//! checked graph path. In-place optimizer results borrow their parameter owner.

use crate::ggml_context::GgmlContext;
use crate::ggml_types::FLAG_PARAM;
use crate::{GgmlTensor, ffi, reference, reference_mut};
use llama_tensor::OpCode;
use std::ptr;

ffi!(
    ggml_silu_back(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let result = unsafe { reference_mut(context)?.tensor_metadata_duplicate(a)? };
        let output = unsafe { reference_mut(result)? };
        output.op = OpCode::SILU_BACK.id() as i32;
        output.src[0] = a;
        output.src[1] = b;
        Ok(result)
    }
);

ffi!(
    ggml_rms_norm_back(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
        epsilon: f32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let result = unsafe { reference_mut(context)?.tensor_metadata_duplicate(a)? };
        let output = unsafe { reference_mut(result)? };
        output.op = OpCode::RMS_NORM_BACK.id() as i32;
        output.op_params[0] = epsilon.to_bits() as i32;
        output.src[0] = a;
        output.src[1] = b;
        Ok(result)
    }
);

ffi!(
    ggml_cross_entropy_loss_back(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
        c: *mut GgmlTensor,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        if unsafe { reference(a)? }.ne != [1; 4] {
            return Err("CROSS_ENTROPY_LOSS_BACK construction requires a scalar gradient".into());
        }
        if unsafe { reference(b)? }.ne != unsafe { reference(c)? }.ne {
            return Err(
                "CROSS_ENTROPY_LOSS_BACK construction requires equal logit and label shapes".into(),
            );
        }
        let result = unsafe { reference_mut(context)?.tensor_metadata_duplicate(b)? };
        let output = unsafe { reference_mut(result)? };
        output.op = OpCode::CROSS_ENTROPY_LOSS_BACK.id() as i32;
        output.src[0] = a;
        output.src[1] = b;
        output.src[2] = c;
        Ok(result)
    }
);

ffi!(
    ggml_opt_step_adamw(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        gradient: *mut GgmlTensor,
        first_moment: *mut GgmlTensor,
        second_moment: *mut GgmlTensor,
        parameters: *mut GgmlTensor,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let weights = unsafe { reference(a)? };
        if weights.flags & FLAG_PARAM == 0 {
            return Err("OPT_STEP_ADAMW construction requires a parameter tensor".into());
        }
        for source in [gradient, first_moment, second_moment] {
            if unsafe { reference(source)? }.ne != weights.ne {
                return Err(
                    "OPT_STEP_ADAMW construction requires matching gradient and moment shapes"
                        .into(),
                );
            }
        }
        let params = unsafe { reference(parameters)? };
        if params.type_ != 0 || crate::ggml_geometry::elements(&params.ne)? != 7 {
            return Err("OPT_STEP_ADAMW construction requires seven F32 parameters".into());
        }
        let result = unsafe { reference_mut(context)?.tensor_metadata_view(a)? };
        let output = unsafe { reference_mut(result)? };
        output.op = OpCode::OPT_STEP_ADAMW.id() as i32;
        output.src[..5].copy_from_slice(&[a, gradient, first_moment, second_moment, parameters]);
        Ok(result)
    }
);

ffi!(
    ggml_opt_step_sgd(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        gradient: *mut GgmlTensor,
        parameters: *mut GgmlTensor,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let weights = unsafe { reference(a)? };
        if weights.flags & FLAG_PARAM == 0 {
            return Err("OPT_STEP_SGD construction requires a parameter tensor".into());
        }
        if unsafe { reference(gradient)? }.ne != weights.ne {
            return Err(
                "OPT_STEP_SGD construction requires matching weight and gradient shapes".into(),
            );
        }
        let params = unsafe { reference(parameters)? };
        if params.type_ != 0 || crate::ggml_geometry::elements(&params.ne)? != 2 {
            return Err("OPT_STEP_SGD construction requires two F32 parameters".into());
        }
        let result = unsafe { reference_mut(context)?.tensor_metadata_view(a)? };
        let output = unsafe { reference_mut(result)? };
        output.op = OpCode::OPT_STEP_SGD.id() as i32;
        output.src[..3].copy_from_slice(&[a, gradient, parameters]);
        Ok(result)
    }
);

#[cfg(test)]
#[path = "ggml_training_constructors_tests.rs"]
mod tests;
