//! Frozen DeepSeek V4 hyper-connection constructors and descriptor lowering.
//!
//! Construction reads only the source's asserted metadata. Execution reuses
//! the maintained scalar kernels, including strided input reads and ordered
//! F32 arithmetic. Destination/input aliases require a separate live kernel;
//! destination self-overlap follows the same axis-zero-first scatter order.

use crate::ggml_context::GgmlContext;
use crate::ggml_memory::{GraphMemory, descriptor};
use crate::ggml_ops::LoweredOp;
use crate::{GgmlTensor, Result, ffi, reference, reference_mut};
use llama_tensor::{Op, OpCode};
use std::ptr;

fn f32_sources(sources: &[&GgmlTensor]) -> Result<()> {
    if sources.iter().any(|tensor| tensor.type_ != 0) {
        return Err("DSV4 hyper-connection construction requires F32 sources".into());
    }
    Ok(())
}

fn combine_shape(
    mixes: &GgmlTensor,
    scale: &GgmlTensor,
    base: &GgmlTensor,
    iterations: i32,
) -> Result<[i64; 4]> {
    f32_sources(&[mixes, scale, base])?;
    // The frozen constructor solves hc*(hc+2) == mix_dim, then asserts hc==4.
    // This exact result avoids evaluating the original unchecked signed square.
    if iterations <= 0
        || mixes.ne[0] != 24
        || mixes.ne[2..] != [1, 1]
        || scale.ne[0] < 3
        || scale.ne[1..] != [1, 1, 1]
        || base.ne != [24, 1, 1, 1]
    {
        return Err("DSV4_HC_COMB requires 24 mixes/base values, at least three scales and positive iterations".into());
    }
    Ok([4, 4, mixes.ne[1], 1])
}

fn pre_shape(x: &GgmlTensor, weights: &GgmlTensor, gated: bool) -> Result<[i64; 4]> {
    f32_sources(&[x, weights])?;
    let [embedding, streams, tokens, outer] = x.ne;
    let expected = if gated {
        [embedding, streams, tokens, 1]
    } else {
        [streams, tokens, 1, 1]
    };
    if streams <= 0 || outer != 1 || weights.ne != expected {
        return Err(
            "DSV4_HC_PRE requires positive streams and matching weights or per-element gates"
                .into(),
        );
    }
    Ok([embedding, tokens, 1, 1])
}

fn post_shape(
    x: &GgmlTensor,
    residual: &GgmlTensor,
    weights: &GgmlTensor,
    combination: Option<&GgmlTensor>,
) -> Result<[i64; 4]> {
    f32_sources(&[x, residual, weights])?;
    let [embedding, tokens, outer, batch] = x.ne;
    let streams = residual.ne[1];
    if streams <= 0
        || outer != 1
        || batch != 1
        || residual.ne != [embedding, streams, tokens, 1]
        || weights.ne != [streams, tokens, 1, 1]
    {
        return Err("DSV4_HC_POST requires matching embedding, stream and token axes".into());
    }
    if let Some(combination) = combination {
        f32_sources(&[combination])?;
        if combination.ne != [streams, streams, tokens, 1] {
            return Err(
                "DSV4_HC_POST combination must contain one square stream matrix per token".into(),
            );
        }
    }
    Ok([embedding, streams, tokens, 1])
}

/// # Safety
/// The context and all source descriptors remain live and exclusively usable.
unsafe fn allocate(
    context: *mut GgmlContext,
    code: OpCode,
    shape: [i64; 4],
    sources: &[*mut GgmlTensor],
    parameters: &[i32],
) -> Result<*mut GgmlTensor> {
    let mut metadata = GgmlTensor {
        type_: 0,
        ne: shape,
        ..GgmlTensor::default()
    };
    // Only type/ne enter the frozen dense allocation arithmetic. No input
    // payload, stride, name, flags or view owner is copied into this result.
    let result = unsafe { reference_mut(context)?.tensor_metadata_duplicate(&mut metadata)? };
    let tensor = unsafe { reference_mut(result)? };
    tensor.op = code.id() as i32;
    tensor.src[..sources.len()].copy_from_slice(sources);
    tensor.op_params[..parameters.len()].copy_from_slice(parameters);
    Ok(result)
}

ffi!(
    ggml_dsv4_hc_comb(
        context: *mut GgmlContext,
        mixes: *mut GgmlTensor,
        scale: *mut GgmlTensor,
        base: *mut GgmlTensor,
        epsilon: f32,
        iterations: i32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let shape = combine_shape(
            unsafe { reference(mixes)? },
            unsafe { reference(scale)? },
            unsafe { reference(base)? },
            iterations,
        )?;
        unsafe {
            allocate(
                context,
                OpCode::DSV4_HC_COMB,
                shape,
                &[mixes, scale, base],
                &[epsilon.to_bits() as i32, iterations],
            )
        }
    }
);

ffi!(
    ggml_dsv4_hc_pre(
        context: *mut GgmlContext,
        x: *mut GgmlTensor,
        weights: *mut GgmlTensor,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let shape = pre_shape(
            unsafe { reference(x)? },
            unsafe { reference(weights)? },
            false,
        )?;
        unsafe {
            allocate(
                context,
                OpCode::DSV4_HC_PRE,
                shape,
                &[x, weights],
                &[1.0_f32.to_bits() as i32, 0],
            )
        }
    }
);

ffi!(
    ggml_dsv4_hc_pre_gated(
        context: *mut GgmlContext,
        x: *mut GgmlTensor,
        gate: *mut GgmlTensor,
        scale: f32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let shape = pre_shape(unsafe { reference(x)? }, unsafe { reference(gate)? }, true)?;
        unsafe {
            allocate(
                context,
                OpCode::DSV4_HC_PRE,
                shape,
                &[x, gate],
                &[scale.to_bits() as i32, 1],
            )
        }
    }
);

ffi!(
    ggml_dsv4_hc_post(
        context: *mut GgmlContext,
        x: *mut GgmlTensor,
        residual: *mut GgmlTensor,
        weights: *mut GgmlTensor,
        combination: *mut GgmlTensor,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let combination_metadata = if combination.is_null() {
            None
        } else {
            Some(unsafe { reference(combination)? })
        };
        let shape = post_shape(
            unsafe { reference(x)? },
            unsafe { reference(residual)? },
            unsafe { reference(weights)? },
            combination_metadata,
        )?;
        unsafe {
            allocate(
                context,
                OpCode::DSV4_HC_POST,
                shape,
                &[x, residual, weights, combination],
                &[],
            )
        }
    }
);

/// # Safety
/// Every non-null source pointer references a live descriptor.
pub(crate) unsafe fn lower(tensor: &GgmlTensor) -> Result<LoweredOp> {
    let code = OpCode::from_id(tensor.op as u32).ok_or("unknown hyper-connection operation")?;
    let a = unsafe { reference(tensor.src[0])? };
    let b = unsafe { reference(tensor.src[1])? };
    let (op, expected, count) = match code {
        OpCode::DSV4_HC_COMB => {
            let c = unsafe { reference(tensor.src[2])? };
            let iterations = tensor.op_params[1];
            let expected = combine_shape(a, b, c, iterations)?;
            (
                Op::Dsv4HcComb {
                    epsilon: f32::from_bits(tensor.op_params[0] as u32),
                    iterations: iterations as usize,
                },
                expected,
                3,
            )
        }
        OpCode::DSV4_HC_PRE => {
            let gated = tensor.op_params[1] != 0;
            let scale = f32::from_bits(tensor.op_params[0] as u32);
            let expected = pre_shape(a, b, gated)?;
            let op = if gated {
                Op::Dsv4HcPreGated { scale }
            } else {
                // The public ungated constructor uses exactly 1.0. The core
                // Op has no separate ungated scale parameter, so never ignore
                // a caller's raw mutation to the scale word.
                if scale.to_bits() != 1.0_f32.to_bits() {
                    return Err("raw ungated DSV4_HC_PRE scale other than one is outside the maintained kernel contract".into());
                }
                Op::Dsv4HcPre
            };
            (op, expected, 2)
        }
        OpCode::DSV4_HC_POST => {
            let c = unsafe { reference(tensor.src[2])? };
            let with_comb = !tensor.src[3].is_null();
            let combination = if with_comb {
                Some(unsafe { reference(tensor.src[3])? })
            } else {
                None
            };
            (
                Op::Dsv4HcPost { with_comb },
                post_shape(a, b, c, combination)?,
                3 + usize::from(with_comb),
            )
        }
        _ => return Err("hyper-connection lowerer received a different operation".into()),
    };
    if tensor.type_ != 0 || tensor.ne != expected {
        return Err(
            "DSV4 hyper-connection destination must have the source-defined F32 shape".into(),
        );
    }
    let destination = descriptor(tensor)?;
    if destination
        .ne
        .into_iter()
        .zip(destination.nb)
        .any(|(extent, stride)| extent > 1 && !stride.is_multiple_of(4))
    {
        return Err(
            "DSV4 hyper-connection destination scalar addresses must be F32-aligned".into(),
        );
    }
    Ok(LoweredOp {
        op,
        sources: tensor.src[..count].to_vec(),
    })
}

/// The native kernels compute each value from inputs and local temporaries,
/// then write it in logical axis-zero-first order. The same-order scatter in
/// GraphMemory therefore retains destination self-overlap and padding. Inputs
/// must remain disjoint from those writes; input/input overlap is read-only.
pub(crate) fn require_disjoint_output(
    memory: &GraphMemory,
    output: *mut GgmlTensor,
    sources: &[*mut GgmlTensor],
) -> Result<()> {
    for &source in sources {
        if memory.overlap_offset(output, source)?.is_some() {
            return Err(
                "DSV4 hyper-connection output/input overlap requires native live-write execution"
                    .into(),
            );
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "ggml_hyperconnection_tests.rs"]
mod tests;
