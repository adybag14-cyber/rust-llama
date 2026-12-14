//! Exact HF names and shapes for the causal dense LFM2 variant.
use super::{Component, Tensor, make_tensor};
use crate::lfm2::Geometry;
use crate::{Error, Limits, OutputType, Result, string};

fn check(part: &Component, shape: &[u64]) -> Result<()> {
    if part.shape != shape {
        return Err(Error::Invalid("LFM2 tensor shape"));
    }
    Ok(())
}

pub(super) fn tensor(
    g: &Geometry,
    raw: &str,
    mut part: Component,
    output: OutputType,
    limits: &Limits,
) -> Result<Tensor> {
    let name = raw.strip_prefix("model.").unwrap_or(raw);
    let w = u64::from(g.width);
    let f = u64::from(g.ffn);
    let dim = w / u64::from(g.heads);
    let kv = dim * u64::from(g.groups);
    if !name.starts_with("layers.") {
        let (dest, kind) = match name {
            "embed_tokens.weight" => {
                check(&part, &[u64::from(g.vocab), w])?;
                ("token_embd.weight", "TOKEN_EMBD")
            }
            "embedding_norm.weight" => {
                check(&part, &[w])?;
                ("token_embd_norm.weight", "OUTPUT_NORM_LFM2")
            }
            "lm_head.weight" if !g.tied => {
                check(&part, &[u64::from(g.vocab), w])?;
                ("output.weight", "OUTPUT")
            }
            _ => return Err(Error::Unsupported("unknown LFM2 non-block tensor")),
        };
        return make_tensor(string(dest)?, kind, vec![part], output, limits);
    }
    let (index, key) = name["layers.".len()..]
        .split_once('.')
        .ok_or(Error::Invalid("LFM2 block syntax"))?;
    let i = index
        .parse::<usize>()
        .ok()
        .filter(|&i| i < g.full.len() && i.to_string() == index)
        .ok_or(Error::Invalid("LFM2 block index"))?;
    let full = g.full[i];
    let (dest, kind) = match key {
        "operator_norm.weight" => {
            check(&part, &[w])?;
            ("attn_norm", "ATTN_NORM")
        }
        "ffn_norm.weight" => {
            check(&part, &[w])?;
            ("ffn_norm", "FFN_NORM")
        }
        "feed_forward.w1.weight" => {
            check(&part, &[f, w])?;
            ("ffn_gate", "FFN_GATE")
        }
        "feed_forward.w2.weight" => {
            check(&part, &[w, f])?;
            ("ffn_down", "FFN_DOWN")
        }
        "feed_forward.w3.weight" => {
            check(&part, &[f, w])?;
            ("ffn_up", "FFN_UP")
        }
        "conv.conv.weight" if !full => {
            let k = u64::from(g.kernel);
            // HF stores a singleton depthwise input channel. Removing it
            // is a shape-only change and must not reorder or pack taps.
            if part.shape == [w, 1, k] {
                part.shape.remove(1);
            }
            check(&part, &[w, k])?;
            ("shortconv.conv", "SHORTCONV_CONV")
        }
        "conv.in_proj.weight" if !full => {
            check(&part, &[3 * w, w])?;
            ("shortconv.in_proj", "SHORTCONV_INPROJ")
        }
        "conv.out_proj.weight" if !full => {
            check(&part, &[w, w])?;
            ("shortconv.out_proj", "SHORTCONV_OUTPROJ")
        }
        "self_attn.q_layernorm.weight" if full => {
            check(&part, &[dim])?;
            ("attn_q_norm", "ATTN_Q_NORM")
        }
        "self_attn.k_layernorm.weight" if full => {
            check(&part, &[dim])?;
            ("attn_k_norm", "ATTN_K_NORM")
        }
        "self_attn.q_proj.weight" if full => {
            check(&part, &[w, w])?;
            ("attn_q", "ATTN_Q")
        }
        "self_attn.k_proj.weight" if full => {
            check(&part, &[kv, w])?;
            ("attn_k", "ATTN_K")
        }
        "self_attn.v_proj.weight" if full => {
            check(&part, &[kv, w])?;
            ("attn_v", "ATTN_V")
        }
        "self_attn.out_proj.weight" if full => {
            check(&part, &[w, w])?;
            ("attn_output", "ATTN_OUT")
        }
        _ => return Err(Error::Unsupported("unknown or misplaced LFM2 block tensor")),
    };
    make_tensor(
        format!("blk.{i}.{dest}.weight"),
        kind,
        vec![part],
        output,
        limits,
    )
}

pub(super) fn finish(g: &Geometry, count: usize) -> Result<()> {
    // Every legal input has been shape-checked and canonical names are
    // unique at this point. Check cardinality so omissions fail closed.
    let expected = g
        .full
        .iter()
        .try_fold(2usize + usize::from(!g.tied), |n, &full| {
            n.checked_add(if full { 11 } else { 8 })
        })
        .ok_or(Error::Limit("LFM2 tensor count"))?;
    if count != expected {
        return Err(Error::Invalid("incomplete LFM2 tensor set"));
    }
    Ok(())
}
