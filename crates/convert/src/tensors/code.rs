//! Projection and ALiBi transforms for the code-model checkpoint formats.
//! Plan byte stripes against retained source handles. No expanded tensor
//! survives between writes and no checkpoint-supplied code is evaluated.
use super::{
    Checkpoint, Component, Config, Contribution, Error, Limits, Mapped, OutputType, Result,
    SourceType, Tensor, TypedLayout, experts::Stripe, make_tensor, reserve,
};
use crate::{code, util::u32_value};
use std::io::Read;

/// Store Falcon's [group, Q..., K, V, head_width, width] in three
/// contiguous regions, not the NeoX equal-head transpose.
pub(super) fn falcon(part: Component, c: &Config) -> Result<Vec<Component>> {
    let (width, heads, groups) = code::falcon_shape(c)?;
    let width = u64::from(width);
    let dim = width / u64::from(heads);
    let total = width + 2 * dim * u64::from(groups);
    if part.shape != [total, width]
        || part.input_bytes == 0
        || !part.input_bytes.is_multiple_of(groups as usize)
    {
        return Err(Error::Invalid("invalid Falcon grouped QKV shape"));
    }
    let q_per_kv = u64::from(heads / groups);
    let stride = part.input_bytes / groups as usize;
    let slots = usize::try_from(q_per_kv + 2).map_err(|_| Error::Limit("Falcon group width"))?;
    if !stride.is_multiple_of(slots) {
        return Err(Error::Invalid("invalid Falcon stripe geometry"));
    }
    let bytes_per_head = stride / slots;
    let mut output = Vec::new();
    reserve(&mut output, 3, "Falcon stripes")?;
    for (first, count) in [(0, slots - 2), (slots - 2, 1), (slots - 1, 1)] {
        let mut segment = part.clone();
        segment.shape[0] = dim * u64::from(groups) * count as u64;
        let bytes = count * bytes_per_head;
        segment.input_bytes = bytes * groups as usize;
        segment.stripe = Some(Stripe {
            start: first * bytes_per_head,
            stride,
            bytes,
        });
        output.push(segment);
    }
    Ok(output)
}

/// Refact supplies a single K/V head pair and a concatenated gate/up
/// matrix. The two halves are read independently from the same owner.
pub(super) fn refact(
    name: &str,
    part: &Component,
    c: &Config,
    output: OutputType,
    limits: &Limits,
    tensors: &mut Vec<Tensor>,
) -> Result<bool> {
    let Some((index, tail)) = name
        .strip_prefix("transformer.h.")
        .and_then(|s| s.split_once('.'))
    else {
        return Ok(false);
    };
    let layer = index
        .parse::<usize>()
        .map_err(|_| Error::Invalid("invalid Refact layer"))?;
    if layer >= c.layers || layer.to_string() != index {
        return Err(Error::Invalid("invalid Refact layer"));
    }
    let width = u32_value(c.required(&["n_embd"])?)?;
    let heads = u32_value(c.required(&["n_head"])?)?;
    if width == 0 || heads == 0 || !width.is_multiple_of(heads) {
        return Err(Error::Invalid("invalid Refact dimensions"));
    }
    let (rows, roles) = match tail {
        "attn.kv.weight" => (width / heads, [("attn_k", "ATTN_K"), ("attn_v", "ATTN_V")]),
        "mlp.gate_up_proj.weight" => (
            code::refact_hidden(width)?,
            [("ffn_gate", "FFN_GATE"), ("ffn_up", "FFN_UP")],
        ),
        _ => return Ok(false),
    };
    if part.shape != [2 * u64::from(rows), u64::from(width)]
        || part.input_bytes == 0
        || !part.input_bytes.is_multiple_of(2)
    {
        return Err(Error::Invalid("invalid Refact packed matrix"));
    }
    if tensors
        .len()
        .checked_add(2)
        .is_none_or(|n| n > limits.checkpoint.max_tensors)
    {
        return Err(Error::Limit("Refact split tensor count"));
    }
    reserve(tensors, 2, "Refact split descriptors")?;
    let bytes = part.input_bytes / 2;
    for (i, (key, kind)) in roles.into_iter().enumerate() {
        let mut half = part.clone();
        half.shape[0] = u64::from(rows);
        half.input_bytes = bytes;
        half.stripe = Some(Stripe {
            start: i * bytes,
            stride: part.input_bytes,
            bytes,
        });
        tensors.push(make_tensor(
            format!("blk.{layer}.{key}.weight"),
            kind,
            vec![half],
            output,
            limits,
        )?);
    }
    Ok(true)
}

/// Slopes are metadata inputs, not tensors to emit. The original writer
/// recovers its maximum bias from only the first slope and floor_pow2(H).
pub(super) fn jais_alibi(
    checkpoint: &Checkpoint,
    item: &Contribution,
    layout: &TypedLayout,
    c: &Config,
) -> Result<f32> {
    let heads = u32_value(c.required(&["n_head"])?)?;
    if heads == 0 || layout.shape != [u64::from(heads)] {
        return Err(Error::Invalid("invalid Jais slopes"));
    }
    let (_, file) = checkpoint
        .file(item.file)
        .ok_or(Error::Invalid("Jais slope source"))?;
    let mut reader = file.reader(item.tensor)?;
    let mut raw = [0u8; 4];
    let value = match layout.dtype {
        SourceType::F32 => {
            reader.read_exact(&mut raw)?;
            f32::from_le_bytes(raw)
        }
        SourceType::Bf16 | SourceType::F16 => {
            reader.read_exact(&mut raw[..2])?;
            let bits = u16::from_le_bytes([raw[0], raw[1]]);
            if layout.dtype == SourceType::F16 {
                llama_quant::f16_to_f32(bits)
            } else {
                f32::from_bits(u32::from(bits) << 16)
            }
        }
        _ => return Err(Error::Unsupported("Jais slope dtype")),
    };
    if !value.is_finite() || value <= 0. || value > 1. {
        return Err(Error::Invalid("invalid Jais ALiBi slope"));
    }
    let floor = 1_u32 << heads.ilog2();
    let bias = -(f64::from(value).log2() * f64::from(floor)).round_ties_even();
    Ok(if bias == 0. { 0. } else { bias as f32 })
}

pub(super) fn jais_scale(c: &Config, mapped: &Mapped) -> Result<Option<f32>> {
    let (input, output) = code::jais_scales(c)?;
    Ok(match mapped.name.as_str() {
        "token_embd.weight" => Some(input),
        "output.weight" => Some(output),
        _ => None,
    })
}
