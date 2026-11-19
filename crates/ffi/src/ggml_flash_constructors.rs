//! Frozen forward flash-attention C descriptors and checked CPU lowering.
//!
//! Construction preserves metadata without reading payloads. Execution uses the
//! existing tensor adapter and its single maintained quant-crate kernel. The
//! frozen FLASH_ATTN_BACK constructor aborts and is deliberately not exported.

use crate::ggml_context::GgmlContext;
use crate::ggml_ops::LoweredOp;
use crate::{GgmlTensor, Result, ffi, reference, reference_mut};
use llama_tensor::{FlashAttentionOptions, Op, OpCode};
use std::ptr;

const FLASH: i32 = OpCode::FLASH_ATTN_EXT.id() as i32;

fn divides(value: i64, divisor: i64) -> Result<bool> {
    value
        .checked_rem(divisor)
        .map(|remainder| remainder == 0)
        .ok_or_else(|| "FLASH_ATTN_EXT constructor has undefined signed division".into())
}

/// Source assertions, including their metadata-only scope. Q/K/V dtype,
/// strides, payload and V row/head geometry are not constructor restrictions.
/// # Safety
/// Q/K/V and every non-null optional pointer identify live descriptors.
unsafe fn shape(sources: [*mut GgmlTensor; 5], max_bias: f32) -> Result<[i64; 4]> {
    let [q, k, v, mask, rows] = sources;
    let q = unsafe { reference(q)? };
    let k = unsafe { reference(k)? };
    let v = unsafe { reference(v)? };
    // Keep short-circuit order: source does not divide after unequal DK.
    if k.ne[0] != q.ne[0] || !divides(q.ne[2], k.ne[2])? || !divides(q.ne[3], k.ne[3])? {
        return Err("FLASH_ATTN_EXT Q/K matrix dimensions do not match".into());
    }
    if !rows.is_null() {
        let mask = unsafe { reference(mask)? };
        let rows = unsafe { reference(rows)? };
        if mask.ne[0] != rows.ne[0]
            || rows.type_ != 26
            || !crate::ggml_layout::contiguous(rows, 0, 4)?
            || rows.ne[1] != q.ne[3]
            || rows.ne[2] != 1
            || rows.ne[3] != 1
            || k.ne[3] != 1
            || v.ne[3] != 1
        {
            return Err("FLASH_ATTN_EXT row-map constructor metadata is invalid".into());
        }
    } else if q.ne[3] != k.ne[3] || q.ne[3] != v.ne[3] {
        return Err("FLASH_ATTN_EXT dense Q/K/V batches must match".into());
    }
    if !mask.is_null() {
        let mask = unsafe { reference(mask)? };
        if mask.type_ != 1
            || !crate::ggml_layout::contiguous(mask, 0, 4)?
            || !divides(q.ne[2], mask.ne[2])?
            || !divides(q.ne[3], mask.ne[3])?
        {
            return Err("FLASH_ATTN_EXT mask constructor metadata is invalid".into());
        }
    } else if max_bias > 0.0 {
        return Err("positive FLASH_ATTN_EXT max_bias requires a mask".into());
    }
    Ok([v.ne[0], q.ne[2], q.ne[1], q.ne[3]])
}

/// # Safety
/// The context and input descriptors are live and exclusively accessible. Input
/// payloads are not accessed, including in a no-allocation context.
unsafe fn construct(
    context: *mut GgmlContext,
    sources: [*mut GgmlTensor; 5],
    parameters: [f32; 3],
) -> Result<*mut GgmlTensor> {
    let ne = unsafe { shape(sources, parameters[1])? };
    let mut descriptor = GgmlTensor {
        type_: 0,
        ne,
        ..GgmlTensor::default()
    };
    // The source creates a fresh contiguous F32 tensor. This shared helper
    // retains defined signed/size_t metadata arithmetic while bounding the
    // actual context reservation; checked payload admission remains separate.
    let result = unsafe { reference_mut(context)?.tensor_metadata_duplicate(&mut descriptor)? };
    let tensor = unsafe { reference_mut(result)? };
    tensor.op = FLASH;
    for (target, value) in tensor.op_params[..3].iter_mut().zip(parameters) {
        *target = value.to_bits() as i32;
    }
    tensor.src[..4].copy_from_slice(&sources[..4]);
    tensor.src[5] = sources[4];
    Ok(result)
}

ffi!(
    ggml_flash_attn_ext(
        context: *mut GgmlContext,
        q: *mut GgmlTensor,
        k: *mut GgmlTensor,
        v: *mut GgmlTensor,
        mask: *mut GgmlTensor,
        scale: f32,
        max_bias: f32,
        logit_softcap: f32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        unsafe {
            construct(
                context,
                [q, k, v, mask, ptr::null_mut()],
                [scale, max_bias, logit_softcap],
            )
        }
    }
);

ffi!(
    ggml_flash_attn_ext_rows(
        context: *mut GgmlContext,
        q: *mut GgmlTensor,
        k: *mut GgmlTensor,
        v: *mut GgmlTensor,
        mask: *mut GgmlTensor,
        kv_rows: *mut GgmlTensor,
        scale: f32,
        max_bias: f32,
        logit_softcap: f32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        // A null kv_rows retains the dense constructor's behavior.
        unsafe {
            construct(
                context,
                [q, k, v, mask, kv_rows],
                [scale, max_bias, logit_softcap],
            )
        }
    }
);

ffi!(
    ggml_flash_attn_ext_set_prec(tensor: *mut GgmlTensor, precision: i32) -> (),
    (),
    {
        let tensor = unsafe { reference_mut(tensor)? };
        if tensor.op != FLASH {
            return Err("flash precision setter requires FLASH_ATTN_EXT".into());
        }
        // This deprecated setter stores any signed enum word, like prec_set_acc.
        // The nonempty CPU execution boundary admits 0, 10 and 15 independently.
        tensor.op_params[3] = precision;
        Ok(())
    }
);

ffi!(
    ggml_flash_attn_ext_get_prec(tensor: *const GgmlTensor) -> i32,
    0,
    {
        let tensor = unsafe { reference(tensor)? };
        if tensor.op != FLASH {
            return Err("flash precision query requires FLASH_ATTN_EXT".into());
        }
        Ok(tensor.op_params[3])
    }
);

ffi!(
    ggml_flash_attn_ext_set_n_kv_max(tensor: *mut GgmlTensor, n_kv_max: i32) -> (),
    (),
    {
        let tensor = unsafe { reference_mut(tensor)? };
        if tensor.op != FLASH || n_kv_max < 0 {
            return Err("flash sparse hint requires FLASH_ATTN_EXT and a nonnegative value".into());
        }
        // Retain this hint; the frozen CPU kernel does not consult it.
        tensor.op_params[4] = n_kv_max;
        Ok(())
    }
);

ffi!(
    ggml_flash_attn_ext_add_sinks(tensor: *mut GgmlTensor, sinks: *mut GgmlTensor) -> (),
    (),
    {
        // Source checks this clear operation before checking the operation tag.
        if sinks.is_null() {
            unsafe { reference_mut(tensor)? }.src[4] = ptr::null_mut();
            return Ok(());
        }
        let value = unsafe { *reference(tensor)? };
        if value.op != FLASH || !value.src[4].is_null() {
            return Err("flash sinks require FLASH_ATTN_EXT with an empty sink slot".into());
        }
        let q_heads = unsafe { reference(value.src[0])? }.ne[2];
        let sink = unsafe { reference(sinks)? };
        if sink.ne[0] != q_heads || sink.type_ != 0 {
            return Err("flash sinks require F32 and one first-axis value per Q head".into());
        }
        // Do not impose contiguity, vector rank, nonempty trailing dimensions,
        // or payload availability: none is checked by the frozen constructor.
        unsafe { reference_mut(tensor)? }.src[4] = sinks;
        Ok(())
    }
);

/// # Safety
/// Tensor and every non-null source point to live descriptors. No payload is
/// read here. Raw descriptor execution remains subject to GraphMemory and the
/// tensor flash adapter's checked storage, type, shape and resource admission.
pub(crate) unsafe fn lower(tensor: &GgmlTensor) -> Result<LoweredOp> {
    if tensor.op != FLASH {
        return Err("flash lowering requires FLASH_ATTN_EXT".into());
    }
    let p = tensor.op_params;
    let mut options = FlashAttentionOptions::default();
    options.params.scale = f32::from_bits(p[0] as u32);
    options.params.max_bias = f32::from_bits(p[1] as u32);
    options.params.logit_softcap = f32::from_bits(p[2] as u32);
    options.precision = p[3];
    options.n_kv_max = p[4];
    let with_mask = !tensor.src[3].is_null();
    let with_sinks = !tensor.src[4].is_null();
    let with_rows = !tensor.src[5].is_null();
    let expected = unsafe {
        shape(
            [
                tensor.src[0],
                tensor.src[1],
                tensor.src[2],
                tensor.src[3],
                tensor.src[5],
            ],
            options.params.max_bias,
        )?
    };
    if tensor.type_ != 0 || tensor.ne != expected {
        return Err(
            "FLASH_ATTN_EXT output must be F32 in [DV, heads, queries, batches] order".into(),
        );
    }
    // The original CPU permits padded output rows, but always requires these
    // scalar-stride/order assertions, even for singleton axes. Empty outputs
    // are skipped before these assertions by the source dispatcher.
    if !tensor.ne.contains(&0)
        && (tensor.nb[0] != 4 || tensor.nb.windows(2).any(|pair| pair[0] > pair[1]))
    {
        return Err("FLASH_ATTN_EXT CPU output requires F32 rows and ordered strides".into());
    }
    if !tensor.ne.contains(&0) {
        // The checked immutable executor commits nonoverlapping logical
        // elements. A caller-modified output with self-overlapping strides
        // would require the native row write order, so reject that domain.
        let mut span = 4usize;
        for (&extent, &stride) in tensor.ne.iter().zip(&tensor.nb) {
            let extent = usize::try_from(extent).map_err(|_| "negative flash output extent")?;
            if extent > 1 && stride < span {
                return Err(
                    "self-overlapping FLASH_ATTN_EXT output strides are unsupported".into(),
                );
            }
            span = (extent - 1)
                .checked_mul(stride)
                .and_then(|tail| span.checked_add(tail))
                .ok_or("flash output byte span overflow")?;
        }
    }
    let mut sources = Vec::with_capacity(6);
    for slot in 0..6 {
        if slot < 3 || !tensor.src[slot].is_null() {
            unsafe { reference(tensor.src[slot])? };
            sources.push(tensor.src[slot]);
        }
    }
    Ok(LoweredOp {
        op: Op::FlashAttnExt {
            options,
            with_mask,
            with_sinks,
            with_rows,
        },
        sources,
    })
}

/// Serialize the representable native single-worker core policy into C fields.
/// Optional inputs use compact core order but fixed public slots 3, 4 and 5.
pub(crate) fn encode(tensor: &mut GgmlTensor, op: &Op, sources: &[*mut GgmlTensor]) -> Result<()> {
    let Op::FlashAttnExt {
        options,
        with_mask,
        with_sinks,
        with_rows,
    } = op
    else {
        return Err("flash metadata encoding requires FLASH_ATTN_EXT".into());
    };
    let defaults = FlashAttentionOptions::default();
    if options.params.workers != defaults.params.workers
        || options.params.force_reference
        || options.params.math_policy != defaults.params.math_policy
        || options.params.compiler_policy != defaults.params.compiler_policy
        || options.limits.max_bytes != defaults.limits.max_bytes
        || options.limits.max_scalar_work != defaults.limits.max_scalar_work
    {
        return Err(
            "C flash descriptors cannot encode a custom worker, arithmetic or limit policy".into(),
        );
    }
    let expected = 3 + usize::from(*with_mask) + usize::from(*with_sinks) + usize::from(*with_rows);
    if sources.len() != expected {
        return Err("flash metadata source count differs from its optional roles".into());
    }
    tensor.op_params[..5].copy_from_slice(&[
        options.params.scale.to_bits() as i32,
        options.params.max_bias.to_bits() as i32,
        options.params.logit_softcap.to_bits() as i32,
        options.precision,
        options.n_kv_max,
    ]);
    tensor.src = [ptr::null_mut(); 10];
    tensor.src[..3].copy_from_slice(&sources[..3]);
    let mut next = 3;
    for (slot, present) in [(3, *with_mask), (4, *with_sinks), (5, *with_rows)] {
        if present {
            tensor.src[slot] = sources[next];
            next += 1;
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "ggml_flash_constructors_tests.rs"]
mod tests;
