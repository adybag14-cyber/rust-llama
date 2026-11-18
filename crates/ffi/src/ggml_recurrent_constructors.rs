//! Frozen public recurrent constructors and checked scalar CPU graph adapters.
//!
//! Construction reads exactly the source-defined metadata; dtype, selected
//! state IDs, complete snapshot slots and numerical limits remain execution
//! checks. Evaluation uses the maintained shared tensor kernels without a
//! second recurrence implementation.

use crate::ggml_context::GgmlContext;
use crate::ggml_layout::contiguous;
use crate::ggml_memory::GraphMemory;
use crate::ggml_metadata::type_layout;
use crate::ggml_ops::LoweredOp;
use crate::{GgmlTensor, Result, ffi, reference, reference_mut};
use llama_tensor::{Op, OpCode};
use std::ptr;

fn product(values: &[i64]) -> Result<i64> {
    values.iter().try_fold(1_i64, |out, &value| {
        out.checked_mul(value)
            .ok_or_else(|| "recurrent constructor dimension product overflows I64".into())
    })
}

fn add(left: i64, right: i64) -> Result<i64> {
    left.checked_add(right)
        .ok_or_else(|| "recurrent constructor dimension sum overflows I64".into())
}

fn packed_plane(tensor: &GgmlTensor) -> Result<bool> {
    let (size, _) = type_layout(tensor.type_)?;
    let row = if usize::BITS >= 64 {
        // The frozen x64 expression converts the signed extent to size_t.
        (tensor.ne[0] as usize).wrapping_mul(tensor.nb[0])
    } else {
        tensor.ne[0]
            .checked_mul(tensor.nb[0] as i64)
            .ok_or("recurrent row stride has undefined signed overflow")? as usize
    };
    Ok(tensor.nb[0] == size && tensor.nb[1] == row)
}

/// # Safety
/// The context is live and exclusive; sources are live descriptor pointers.
/// The temporary supplies output metadata only and never becomes a dependency.
unsafe fn create(
    context: *mut GgmlContext,
    shape: [i64; 4],
    code: OpCode,
    sources: &[*mut GgmlTensor],
    parameter: Option<i32>,
) -> Result<*mut GgmlTensor> {
    let mut metadata = GgmlTensor {
        type_: 0,
        ne: shape,
        ..GgmlTensor::default()
    };
    let result = unsafe { reference_mut(context)?.tensor_metadata_duplicate(&mut metadata)? };
    let output = unsafe { reference_mut(result)? };
    output.op = code.id() as i32;
    output.src[..sources.len()].copy_from_slice(sources);
    if let Some(value) = parameter {
        output.op_params[0] = value;
    }
    Ok(result)
}

ffi!(
    ggml_ssm_conv(
        context: *mut GgmlContext,
        sx: *mut GgmlTensor,
        c: *mut GgmlTensor,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let input = unsafe { reference(sx)? };
        let weights = unsafe { reference(c)? };
        if input.ne[3] != 1 || weights.ne[2..] != [1, 1] {
            return Err("SSM_CONV construction requires a 3D input and matrix weights".into());
        }
        let tokens = input.ne[0]
            .checked_sub(weights.ne[0])
            .and_then(|n| n.checked_add(1))
            .ok_or("SSM_CONV token count overflows I64")?;
        let window = weights.ne[0]
            .checked_sub(1)
            .and_then(|n| n.checked_add(tokens))
            .ok_or("SSM_CONV window expression overflows I64")?;
        if input.ne[0] != window || input.ne[1] != weights.ne[1] || tokens < 0 {
            return Err(
                "SSM_CONV construction requires matching channels and a nonnegative token count"
                    .into(),
            );
        }
        unsafe {
            create(
                context,
                [weights.ne[1], tokens, input.ne[2], 1],
                OpCode::SSM_CONV,
                &[sx, c],
                None,
            )
        }
    }
);

ffi!(
    ggml_ssm_scan(
        context: *mut GgmlContext,
        s: *mut GgmlTensor,
        x: *mut GgmlTensor,
        dt: *mut GgmlTensor,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
        c: *mut GgmlTensor,
        ids: *mut GgmlTensor,
        snapshots: i64,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        if !(1..=i64::from(i32::MAX)).contains(&snapshots) {
            return Err("SSM_SCAN construction requires a positive I32 snapshot count".into());
        }
        let [state, input, delta, decay, weights_b, weights_c, indices] = unsafe {
            [
                reference(s)?,
                reference(x)?,
                reference(dt)?,
                reference(a)?,
                reference(b)?,
                reference(c)?,
                reference(ids)?,
            ]
        };
        for value in [state, delta, decay] {
            if !contiguous(value, 0, 4)? {
                return Err("SSM_SCAN state, delta and decay must be contiguous".into());
            }
        }
        for value in [input, weights_b, weights_c] {
            if !packed_plane(value)? {
                return Err(
                    "SSM_SCAN input and grouped weights require packed first-two-axis planes"
                        .into(),
                );
            }
        }
        let [dim, heads, tokens, sequences] = input.ne;
        let state_width = state.ne[0];
        if weights_b.ne != weights_c.ne
            || indices.type_ != 26
            || delta.ne != [heads, tokens, sequences, 1]
            || state.ne[1] != dim
            || state.ne[2] != heads
            || weights_b.ne[0] != state_width
            || weights_b.ne[2] != tokens
            || weights_b.ne[3] != sequences
            || indices.ne != [sequences, 1, 1, 1]
            || decay.ne[1] != heads
            || decay.ne[2..] != [1, 1]
            || (decay.ne[0] != 1 && (decay.ne[0] != state_width || snapshots != 1))
        {
            return Err("SSM_SCAN construction requires compatible state, input, decay, group and I32 index shapes".into());
        }
        let states = product(&[
            snapshots,
            state.ne[0],
            state.ne[1],
            state.ne[2],
            indices.ne[0],
        ])?;
        let total = add(product(&input.ne)?, states)?;
        unsafe {
            create(
                context,
                [total, 1, 1, 1],
                OpCode::SSM_SCAN,
                &[s, x, dt, a, b, c, ids],
                Some(snapshots as i32),
            )
        }
    }
);

/// # Safety
/// The context and all source descriptors are live and exclusively available.
unsafe fn recurrence(
    context: *mut GgmlContext,
    code: OpCode,
    sources: &[*mut GgmlTensor],
    parameter: Option<i32>,
) -> Result<*mut GgmlTensor> {
    let metadata = sources
        .iter()
        .map(|&source| unsafe { reference(source) })
        .collect::<Result<Vec<_>>>()?;
    for value in &metadata {
        if !contiguous(value, 0, 4)? {
            return Err("RWKV/GLA construction requires contiguous source descriptors".into());
        }
    }
    let anchor = if code == OpCode::RWKV_WKV7 { 2 } else { 0 };
    let [width, heads, tokens, _] = metadata[anchor].ne;
    let state = metadata[sources.len() - 1];
    let sequences = state.ne[1];
    // Frozen WKV7 checks k redundantly and does not check r's shape. WKV6
    // likewise does not inspect the time-first shape. Preserve that deferral.
    let checked_roles: &[usize] = match code {
        OpCode::RWKV_WKV6 => &[1, 2, 4],
        OpCode::GATED_LINEAR_ATTN => &[1, 2, 3],
        OpCode::RWKV_WKV7 => &[1, 2, 3, 4, 5],
        _ => return Err("unknown recurrent constructor".into()),
    };
    if checked_roles
        .iter()
        .any(|&index| metadata[index].ne[..3] != [width, heads, tokens])
        || product(&state.ne)? != product(&[width, width, heads, sequences])?
    {
        return Err(
            "RWKV/GLA construction requires matching token slabs and complete state matrices"
                .into(),
        );
    }
    let shape = [
        product(&[width, heads])?,
        add(tokens, product(&[width, sequences])?)?,
        1,
        1,
    ];
    unsafe { create(context, shape, code, sources, parameter) }
}

ffi!(
    ggml_rwkv_wkv6(
        context: *mut GgmlContext,
        k: *mut GgmlTensor,
        v: *mut GgmlTensor,
        r: *mut GgmlTensor,
        tf: *mut GgmlTensor,
        td: *mut GgmlTensor,
        state: *mut GgmlTensor,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { recurrence(context, OpCode::RWKV_WKV6, &[k, v, r, tf, td, state], None) } }
);

ffi!(
    ggml_gated_linear_attn(
        context: *mut GgmlContext,
        k: *mut GgmlTensor,
        v: *mut GgmlTensor,
        q: *mut GgmlTensor,
        g: *mut GgmlTensor,
        state: *mut GgmlTensor,
        scale: f32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        unsafe {
            recurrence(
                context,
                OpCode::GATED_LINEAR_ATTN,
                &[k, v, q, g, state],
                Some(scale.to_bits() as i32),
            )
        }
    }
);

ffi!(
    ggml_rwkv_wkv7(
        context: *mut GgmlContext,
        r: *mut GgmlTensor,
        w: *mut GgmlTensor,
        k: *mut GgmlTensor,
        v: *mut GgmlTensor,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
        state: *mut GgmlTensor,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { recurrence(context, OpCode::RWKV_WKV7, &[r, w, k, v, a, b, state], None) } }
);

ffi!(
    ggml_gated_delta_net(
        context: *mut GgmlContext,
        q: *mut GgmlTensor,
        k: *mut GgmlTensor,
        v: *mut GgmlTensor,
        g: *mut GgmlTensor,
        beta: *mut GgmlTensor,
        state: *mut GgmlTensor,
        snapshots: i64,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let [query, key, value, gate, mixing, initial] = unsafe {
            [
                reference(q)?,
                reference(k)?,
                reference(v)?,
                reference(g)?,
                reference(beta)?,
                reference(state)?,
            ]
        };
        for source in [query, key, value] {
            let (size, block) = type_layout(source.type_)?;
            if source.ne[0] != block && source.nb[0] != size {
                return Err("GATED_DELTA_NET Q/K/V require contiguous rows".into());
            }
        }
        for source in [gate, mixing, initial] {
            if !contiguous(source, 0, 4)? {
                return Err("GATED_DELTA_NET gate, beta and state must be contiguous".into());
            }
        }
        if [query, key, value, gate, mixing, initial]
            .iter()
            .any(|source| source.type_ != 0)
        {
            return Err("GATED_DELTA_NET construction requires six F32 sources".into());
        }
        let [width, heads, tokens, sequences] = value.ne;
        if (gate.ne[0] != 1 && gate.ne[0] != width)
            || mixing.ne[0] != 1
            || initial.ne != [width, width, heads, sequences]
            || snapshots < 1
        {
            return Err("GATED_DELTA_NET construction requires scalar/vector gates, scalar beta, matching state and positive snapshots".into());
        }
        let state_rows = product(&[snapshots, width, sequences])?;
        let shape = [
            product(&[width, heads])?,
            add(product(&[tokens, sequences])?, state_rows)?,
            1,
            1,
        ];
        // Unlike SSM_SCAN, the frozen constructor has no INT32_MAX check.
        // Preserve its measured low-word narrowing; nonempty CPU evaluation
        // still requires a positive I32 count with every state slot written.
        unsafe {
            create(
                context,
                shape,
                OpCode::GATED_DELTA_NET,
                &[q, k, v, g, beta, state],
                Some(snapshots as i32),
            )
        }
    }
);

/// # Safety
/// Every non-null source points to a live descriptor. No payload is read.
pub(crate) unsafe fn lower(tensor: &GgmlTensor) -> Result<LoweredOp> {
    let snapshots = || {
        usize::try_from(tensor.op_params[0])
            .map_err(|_| "negative recurrent snapshot count".to_string())
    };
    let (op, arity) = match OpCode::from_id(tensor.op as u32) {
        Some(OpCode::SSM_CONV) => (Op::SsmConv, 2),
        Some(OpCode::SSM_SCAN) => (
            Op::SsmScan {
                snapshots: snapshots()?,
            },
            7,
        ),
        Some(OpCode::RWKV_WKV6) => (Op::RwkvWkv6, 6),
        Some(OpCode::GATED_LINEAR_ATTN) => (
            Op::GatedLinearAttn {
                scale: f32::from_bits(tensor.op_params[0] as u32),
            },
            5,
        ),
        Some(OpCode::RWKV_WKV7) => (Op::RwkvWkv7, 7),
        Some(OpCode::GATED_DELTA_NET) => (
            Op::GatedDeltaNet {
                snapshots: snapshots()?,
            },
            6,
        ),
        _ => return Err("unknown recurrent operation".into()),
    };
    let sources = tensor.src[..arity].to_vec();
    for &source in &sources {
        let _ = unsafe { reference(source)? };
    }
    Ok(LoweredOp { op, sources })
}

/// Descriptors are live and already admitted by the graph memory table.
pub(crate) fn require_output(
    memory: &GraphMemory,
    pointer: *mut GgmlTensor,
    tensor: &GgmlTensor,
    sources: &[*mut GgmlTensor],
) -> Result<()> {
    if tensor.type_ != 0 {
        return Err("recurrent CPU output must be F32".into());
    }
    if tensor.op == OpCode::SSM_CONV.id() as i32 {
        // One-worker SSM_CONV writes channels flat, but honors token/sequence
        // byte strides. Core publication has the same sequence/token/channel
        // order, including repeated destination rows when inputs are disjoint.
        if (tensor.ne[0] > 1 && tensor.nb[0] != 4)
            || (1..3).any(|axis| tensor.ne[axis] > 1 && !tensor.nb[axis].is_multiple_of(4))
        {
            return Err(
                "SSM_CONV output requires flat scalar channels and aligned token/sequence strides"
                    .into(),
            );
        }
    } else if !contiguous(tensor, 0, 4)? {
        // Scan, RWKV, GLA and GDN publish a flat score/state concatenation.
        return Err("recurrent score/state output requires contiguous active axes".into());
    }
    for &source in sources {
        if memory.overlap_offset(pointer, source)?.is_some() {
            return Err(
                "recurrent output/input overlap requires native live-write execution".into(),
            );
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "ggml_recurrent_constructors_tests.rs"]
mod tests;
