//! Metadata for fixed-layout decoder converters. Preserve each writer's
//! field order: this is part of the byte-for-byte conversion contract.
use crate::{
    Error, OutputType, Result,
    codec::WorkingType,
    config::{Architecture::*, Config},
    util::{Metadata, f32_value, object, present, real, text, u32_value},
};

/// Return validated width, head count and KV groups, including old Falcon keys.
pub(crate) fn falcon_shape(c: &Config) -> Result<(u32, u32, u32)> {
    let width = u32_value(c.required(&["hidden_size"])?)?;
    let heads = match present(c.get("num_attention_heads")?) {
        Some(v) => u32_value(v)?,
        None => u32_value(c.required(&["n_head"])?)?,
    };
    let groups = present(c.get("num_kv_heads")?)
        .or(present(c.get("n_head_kv")?))
        .map(u32_value)
        .transpose()?
        .unwrap_or(1);
    check_heads(width, heads, groups)?;
    Ok((width, heads, groups))
}

fn check_heads(width: u32, heads: u32, groups: u32) -> Result<()> {
    if width == 0
        || heads == 0
        || groups == 0
        || !width.is_multiple_of(heads)
        || !heads.is_multiple_of(groups)
    {
        return Err(Error::Invalid("invalid decoder attention groups"));
    }
    Ok(())
}

pub(crate) fn refact_hidden(width: u32) -> Result<u32> {
    // Refact rounds floor(8d/3) up to the next 256-wide inner layer.
    u32::try_from((u64::from(width) * 8 / 3).div_ceil(256) * 256)
        .map_err(|_| Error::Limit("Refact feed-forward dimension"))
}

pub(crate) fn metadata(c: &Config, out: &mut Metadata, output: OutputType) -> Result<()> {
    let name = c.family.name();
    let key = |k: &str| format!("{name}.{k}");
    let integer = |k: &str| u32_value(c.required(&[k])?);
    let layers = u32::try_from(c.layers).map_err(|_| Error::Limit("block count"))?;
    let file = output
        .file_type()
        .ok_or(Error::Invalid("unresolved output type"))?;
    if c.family == Mpt {
        let width = integer("d_model")?;
        let heads = integer("n_heads")?;
        let attn = object(c.required(&["attn_config"])?)?;
        let groups = present(attn.get("kv_n_heads")).map(u32_value).transpose()?;
        // Transformers' MptConfig drops kv_n_heads. Don't silently write
        // multi-head metadata for a checkpoint with grouped projections.
        if groups.is_some() && present(c.get("model_type")?).map(text).transpose()? == Some("mpt") {
            return Err(Error::Unsupported("MptConfig discards explicit kv_n_heads"));
        }
        check_heads(width, heads, groups.unwrap_or(heads))?;
        out.uint("mpt.context_length", integer("max_seq_len")?)?;
        out.uint("mpt.embedding_length", width)?;
        out.uint("mpt.block_count", layers)?;
        out.uint(
            "mpt.feed_forward_length",
            width
                .checked_mul(4)
                .ok_or(Error::Limit("MPT feed-forward dimension"))?,
        )?;
        out.uint("mpt.attention.head_count", heads)?;
        if let Some(groups) = groups {
            out.uint("mpt.attention.head_count_kv", groups)?;
        }
        out.float("mpt.attention.layer_norm_epsilon", 1e-5)?;
        if let Some(v) = present(attn.get("clip_qkv")) {
            let cap = f32_value(v)?;
            if !cap.is_finite() || cap <= 0. {
                return Err(Error::Invalid("invalid MPT clamp"));
            }
            out.float("mpt.attention.clamp_kqv", cap)?;
        }
        let bias = match attn.get("alibi") {
            Some(llama_checkpoint::Value::Bool(true)) => f32_value(
                attn.get("alibi_bias_max")
                    .ok_or(Error::Invalid("missing MPT ALiBi maximum"))?,
            )?,
            Some(llama_checkpoint::Value::Bool(false)) => 0.,
            _ => return Err(Error::Invalid("expected MPT ALiBi flag")),
        };
        if !bias.is_finite() || bias < 0. {
            return Err(Error::Invalid("invalid MPT ALiBi maximum"));
        }
        // The reference deliberately omits general.file_type for MPT.
        return out.float("mpt.attention.max_alibi_bias", bias);
    }
    let (width, heads, groups) = if c.family == Falcon {
        falcon_shape(c)?
    } else {
        let width = integer("n_embd")?;
        let heads = integer("n_head")?;
        let groups = match c.family {
            Jais => heads,
            CodeShell => integer("num_query_groups")?,
            Refact | StarCoder => 1,
            _ => return Err(Error::Invalid("not a fixed-layout decoder")),
        };
        check_heads(width, heads, groups)?;
        (width, heads, groups)
    };
    let (context, inner) = match c.family {
        Jais => {
            if text(c.required(&["activation_function"])?)? != "swiglu"
                || text(c.required(&["position_embedding_type"])?)? != "alibi"
            {
                return Err(Error::Unsupported("Jais requires SwiGLU and ALiBi"));
            }
            jais_scales(c)?;
            out.uint(&key("block_count"), layers)?;
            (integer("n_positions")?, integer("n_inner")?)
        }
        Refact => (integer("n_positions")?, refact_hidden(width)?),
        _ => (
            if c.family == Falcon {
                2048
            } else {
                integer("n_positions")?
            },
            width
                .checked_mul(4)
                .ok_or(Error::Limit("decoder feed-forward dimension"))?,
        ),
    };
    if context == 0 || inner == 0 {
        return Err(Error::Invalid("empty decoder dimension"));
    }
    out.uint(&key("context_length"), context)?;
    if c.family == Falcon {
        out.string("falcon.tensor_data_layout", "jploski")?
    }
    out.uint(&key("embedding_length"), width)?;
    out.uint(&key("feed_forward_length"), inner)?;
    if c.family != Jais {
        out.uint(&key("block_count"), layers)?
    }
    out.uint(&key("attention.head_count"), heads)?;
    if c.family != Jais {
        out.uint(&key("attention.head_count_kv"), groups)?
    }
    let eps = if c.family == Refact {
        "attention.layer_norm_rms_epsilon"
    } else {
        "attention.layer_norm_epsilon"
    };
    out.json_float(&key(eps), c.required(&["layer_norm_epsilon"])?)?;
    out.uint("general.file_type", file)?;
    if c.family == CodeShell {
        out.float("codeshell.rope.freq_base", 10000.)?;
        out.string("codeshell.rope.scaling.type", "linear")?;
        out.float("codeshell.rope.scaling.factor", 1.)?;
    }
    Ok(())
}

pub(crate) fn jais_scales(c: &Config) -> Result<(f32, f32)> {
    let input = f32_value(c.required(&["mup_embeddings_scale", "embeddings_scale"])?)?;
    let output = if let Some(alpha) = c.get("mup_output_alpha")? {
        (real(alpha)? * real(c.required(&["mup_width_scale"])?)?) as f32
    } else {
        f32_value(c.required(&["width_scale"])?)?
    };
    if !input.is_finite() || !output.is_finite() {
        return Err(Error::Invalid("non-finite Jais scaling"));
    }
    Ok((input, output))
}

pub(crate) fn scale(data: &mut [u8], kind: WorkingType, scale: f32) -> Result<()> {
    match kind {
        WorkingType::F16 => {
            for b in data.as_chunks_mut::<2>().0 {
                let x = llama_quant::f16_to_f32(u16::from_le_bytes(*b)) * scale;
                let y = llama_quant::f32_to_f16(x);
                if !llama_quant::f16_to_f32(y).is_finite() {
                    return Err(Error::Invalid("Jais half scaling overflow"));
                }
                *b = y.to_le_bytes();
            }
        }
        WorkingType::F32 => {
            for b in data.as_chunks_mut::<4>().0 {
                let x = f32::from_le_bytes(*b) * scale;
                if !x.is_finite() {
                    return Err(Error::Invalid("Jais scaling overflow"));
                }
                *b = x.to_le_bytes();
            }
        }
    }
    Ok(())
}
