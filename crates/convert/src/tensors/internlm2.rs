//! Bounded decomposition of InternLM2's packed grouped-query projections.
use super::{
    Component, Config, Error, Limits, OutputType, Result, Tensor, experts::Stripe, make_tensor,
    reserve,
};
use crate::util::u32_value;

/// Input groups contain P adjacent query heads followed by one K and
/// one V head. Read only the requested span of each group; the ordinary
/// rotary permutation then runs separately over the collected Q or K.
pub(super) fn split(
    layer: &str,
    part: Component,
    config: &Config,
    output: OutputType,
    limits: &Limits,
    tensors: &mut Vec<Tensor>,
) -> Result<()> {
    let id = layer
        .parse::<usize>()
        .map_err(|_| Error::Invalid("InternLM2 block index"))?;
    if id >= config.layers || id.to_string() != layer {
        return Err(Error::Invalid("InternLM2 block index"));
    }
    let width = u32_value(config.required(&["hidden_size"])?)? as usize;
    let heads = config.head_count()?;
    let groups = config
        .kv_head_count()?
        .ok_or(Error::Invalid("InternLM2 requires KV heads"))?;
    if width == 0
        || heads == 0
        || groups == 0
        || !heads.is_multiple_of(groups)
        || !width.is_multiple_of(heads)
        || !(width / heads).is_multiple_of(2)
    {
        return Err(Error::Invalid("InternLM2 head geometry"));
    }
    let q_per_kv = heads / groups;
    let head_width = width / heads;
    let kv_rows = groups * head_width;
    let rows = kv_rows
        .checked_mul(2)
        .and_then(|n| n.checked_add(width))
        .ok_or(Error::Limit("InternLM2 grouped rows"))?;
    if part.shape != [rows as u64, width as u64]
        || part.input_bytes == 0
        || !part.input_bytes.is_multiple_of(rows)
    {
        return Err(Error::Invalid("InternLM2 packed QKV shape"));
    }
    let bytes_per_head = part.input_bytes / rows * head_width;
    let stride = (q_per_kv + 2) * bytes_per_head;
    reserve(tensors, 3, "InternLM2 split descriptors")?;
    for (kind, tag, first, count, permute) in [
        ("ATTN_Q", "q", 0, q_per_kv, Some(heads)),
        ("ATTN_K", "k", q_per_kv, 1, Some(groups)),
        ("ATTN_V", "v", q_per_kv + 1, 1, None),
    ] {
        let mut segment = part.clone();
        let bytes = count * bytes_per_head;
        segment.shape[0] = (groups * count * head_width) as u64;
        segment.input_bytes = groups * bytes;
        segment.stripe = Some(Stripe {
            start: first * bytes_per_head,
            stride,
            bytes,
        });
        segment.heads = permute;
        tensors.push(make_tensor(
            format!("blk.{id}.attn_{tag}.weight"),
            kind,
            vec![segment],
            output,
            limits,
        )?);
    }
    Ok(())
}
