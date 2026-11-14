//! Frozen Phi-2/Phi-3 metadata and generated LongRoPE tensors.
//! Original source and dependency identities are recorded in PHI_NOTICES.md.
use crate::config::{Architecture, Config};
use crate::util::{Metadata, integer, object, real, text, truth};
use crate::{Error, Limits, OutputType, Result, reserve};
use llama_checkpoint::{Object, Value as Json};

fn rotary_dimensions(config: &Config) -> Result<u32> {
    let rope = config.rope()?;
    let partial = match rope.root_value("partial_rotary_factor")? {
        Some(value) => real(value)?,
        None if config.family == Architecture::Phi3 => 1.0,
        None => return Err(Error::Invalid("Phi-2 partial rotary factor is absent")),
    };
    let hidden = u32::try_from(integer(config.required(&["hidden_size", "n_embd"])?)?)
        .map_err(|_| Error::Invalid("Phi embedding dimension count"))?;
    let heads = u32::try_from(integer(
        config.required(&["num_attention_heads", "n_head"])?,
    )?)
    .map_err(|_| Error::Invalid("Phi attention head count"))?;
    if heads == 0 {
        return Err(Error::Invalid("Phi zero attention head count"));
    }
    // The source truncates the floating product before integer division.
    // The two GGUF operands and final result are UINT32, but their valid
    // product can exceed i64::MAX. UINT64 covers every admissible quotient:
    // any product >= 2^64 divided by at most u32::MAX is already too large.
    let product = (partial * f64::from(hidden)).trunc();
    if !product.is_finite() || product < 0.0 || product >= 18446744073709551616.0 {
        return Err(Error::Invalid("Phi rotary dimension intermediate"));
    }
    u32::try_from((product as u64) / u64::from(heads))
        .map_err(|_| Error::Invalid("Phi rotary dimension count"))
}

pub(crate) fn metadata(config: &Config, out: &mut Metadata, output: OutputType) -> Result<()> {
    let family = config.family.name();
    let key = |suffix: &str| format!("{family}.{suffix}");
    out.json_uint(
        &key("context_length"),
        config.required(&["n_positions", "max_position_embeddings"])?,
    )?;
    if config.family == Architecture::Phi3 {
        out.json_uint(
            &key("rope.scaling.original_context_length"),
            config
                .rope()?
                .root_value("original_max_position_embeddings")?
                .ok_or(Error::Invalid("Phi-3 original context is absent"))?,
        )?;
    }
    let hidden = config.required(&["hidden_size", "n_embd"])?;
    out.json_uint(&key("embedding_length"), hidden)?;
    if config.family == Architecture::Phi2 {
        let ff = integer(hidden)?
            .checked_mul(4)
            .and_then(|n| u32::try_from(n).ok())
            .ok_or(Error::Invalid("Phi-2 feed-forward dimension"))?;
        out.uint(&key("feed_forward_length"), ff)?;
    } else {
        out.json_uint(
            &key("feed_forward_length"),
            config.required(&["intermediate_size"])?,
        )?;
    }
    out.uint(
        &key("block_count"),
        u32::try_from(config.layers).map_err(|_| Error::Limit("Phi layer count"))?,
    )?;
    let heads = config.required(&["num_attention_heads", "n_head"])?;
    out.json_uint(&key("attention.head_count"), heads)?;
    out.json_uint(
        &key("attention.head_count_kv"),
        if config.family == Architecture::Phi2 {
            heads
        } else {
            config.required(&["num_key_value_heads", "n_head_kv"])?
        },
    )?;
    if config.family == Architecture::Phi2 {
        out.json_float(
            &key("attention.layer_norm_epsilon"),
            config.required(&["layer_norm_epsilon", "layer_norm_eps"])?,
        )?;
    } else {
        out.json_float(
            &key("attention.layer_norm_rms_epsilon"),
            config.required(&["rms_norm_eps"])?,
        )?;
    }
    out.uint(&key("rope.dimension_count"), rotary_dimensions(config)?)?;
    if config.family == Architecture::Phi3 {
        out.json_float(
            &key("rope.freq_base"),
            config
                .rope()?
                .full("rope_theta")?
                .ok_or(Error::Invalid("Phi-3 rope theta is absent"))?,
        )?;
    }
    out.uint(
        "general.file_type",
        output
            .file_type()
            .ok_or(Error::Invalid("unresolved output type"))?,
    )?;
    if config.family == Architecture::Phi2 {
        out.boolean("tokenizer.ggml.add_bos_token", false)?;
    } else {
        match config.get("sliding_window")? {
            None | Some(Json::Null) => out.uint(&key("attention.sliding_window"), 0)?,
            Some(value) => out.json_uint(&key("attention.sliding_window"), value)?,
        }
    }
    Ok(())
}

/// Phi3Config 4.57.6 has a distinct validator. A rejected AutoConfig falls back
/// to the original raw config in the frozen converter, rather than rejecting
/// conversion at this stage.
pub(crate) fn valid_auto_config(root: &Object) -> bool {
    let Some(value) = root
        .get("rope_scaling")
        .filter(|v| !matches!(v, Json::Null))
    else {
        return true;
    };
    let Ok(rope) = object(value) else {
        return false;
    };
    if rope.entries().count() != 3
        || !matches!(
            rope.get("type").map(text),
            Some(Ok("longrope" | "su" | "yarn"))
        )
    {
        return false;
    }
    let hidden = root
        .get("hidden_size")
        .map(real)
        .transpose()
        .ok()
        .flatten()
        .unwrap_or(3072.0);
    let heads = root
        .get("num_attention_heads")
        .map(real)
        .transpose()
        .ok()
        .flatten()
        .unwrap_or(32.0);
    let partial = root
        .get("partial_rotary_factor")
        .map(real)
        .transpose()
        .ok()
        .flatten()
        .unwrap_or(1.0);
    if root.get("hidden_size").is_some_and(|v| real(v).is_err())
        || root
            .get("num_attention_heads")
            .is_some_and(|v| real(v).is_err())
        || root
            .get("partial_rotary_factor")
            .is_some_and(|v| real(v).is_err())
        || heads == 0.0
    {
        return false;
    }
    let dims = (hidden / heads).floor() * partial;
    if !dims.is_finite() || dims < 0.0 || dims >= usize::MAX as f64 {
        return false;
    }
    let count = (dims as usize) / 2;
    for key in ["short_factor", "long_factor"] {
        let Some(values) = rope.get(key).and_then(Json::as_array) else {
            return false;
        };
        if values.len() != count || values.iter().any(|v| real(v).is_err()) {
            return false;
        }
    }
    true
}

pub(crate) struct ExtraTensor {
    pub name: &'static [u8],
    pub dimensions: [u64; 1],
    pub bytes: Vec<u8>,
}
pub(crate) struct ExtraRope {
    pub tensors: [ExtraTensor; 2],
    pub attention_factor: f32,
}
pub(crate) fn extra_rope(config: &Config, limits: &Limits) -> Result<Option<ExtraRope>> {
    if config.family != Architecture::Phi3 {
        return Ok(None);
    }
    let rope = config.rope()?;
    let Some(long) = rope.root_value("long_factor")?.filter(|v| truth(v)) else {
        return Ok(None);
    };
    let short = rope
        .root_value("short_factor")?
        .ok_or(Error::Invalid("Phi-3 short RoPE factors are absent"))?;
    let kind = rope
        .root_value("rope_type")?
        .ok_or(Error::Invalid("Phi-3 scaling type is absent"))?;
    let kind = text(kind)?.to_lowercase();
    let kind = if rope.phi3_normalized_type() && matches!(kind.as_str(), "su" | "yarn") {
        "longrope"
    } else {
        kind.as_str()
    };
    let context = real(config.required(&["n_positions", "max_position_embeddings"])?)?;
    let original = real(
        rope.root_value("original_max_position_embeddings")?
            .ok_or(Error::Invalid("Phi-3 original context is absent"))?,
    )?;
    if original == 0.0 {
        return Err(Error::Invalid("Phi-3 zero original context"));
    }
    let scale = context / original;
    let attention_factor = match kind {
        "su" | "longrope" if scale > 1.0 => {
            if original <= 0.0 || original == 1.0 {
                return Err(Error::Invalid("Phi-3 LongRoPE logarithm domain"));
            }
            (1.0 + scale.ln() / original.ln()).sqrt()
        }
        "yarn" if scale > 1.0 => 0.1 * scale.ln() + 1.0,
        "su" | "longrope" | "yarn" => 1.0,
        _ => return Err(Error::Unsupported("Phi-3 RoPE scaling type")),
    };
    if !attention_factor.is_finite() || attention_factor > f32::MAX as f64 {
        return Err(Error::Invalid("Phi-3 attention factor"));
    }
    let long = long
        .as_array()
        .ok_or(Error::Invalid("Phi-3 long factors are not an array"))?;
    let short = short
        .as_array()
        .ok_or(Error::Invalid("Phi-3 short factors are not an array"))?;
    let dimensions = rotary_dimensions(config)?;
    if dimensions % 2 != 0 || long.len() != (dimensions / 2) as usize || short.len() != long.len() {
        return Err(Error::Invalid("Phi-3 RoPE factor count"));
    }
    let bytes = long
        .len()
        .checked_mul(4)
        .ok_or(Error::Limit("Phi-3 factors"))?;
    let total = bytes
        .checked_mul(2)
        .ok_or(Error::Limit("Phi-3 factor bytes"))?;
    if total > limits.max_working_bytes || total as u64 > limits.max_output_bytes {
        return Err(Error::Limit("Phi-3 generated factor working set"));
    }
    let encode = |values: &[Json], name| -> Result<ExtraTensor> {
        let mut data = Vec::new();
        reserve(&mut data, bytes, "Phi-3 generated factors")?;
        for value in values {
            // torch.tensor(..., dtype=float32) permits floating overflow to
            // infinity; it does not use GGUF scalar metadata's struct.pack.
            data.extend_from_slice(&(real(value)? as f32).to_le_bytes());
        }
        Ok(ExtraTensor {
            name,
            dimensions: [values.len() as u64],
            bytes: data,
        })
    };
    Ok(Some(ExtraRope {
        tensors: [
            encode(long, b"rope_factors_long.weight")?,
            encode(short, b"rope_factors_short.weight")?,
        ],
        attention_factor: attention_factor as f32,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::JsonBudget;

    #[test]
    fn generated_phi_factors_obey_combined_allocation_and_output_budgets() {
        let limits = Limits::default();
        let mut budget = JsonBudget::new(limits.json.clone());
        let value = budget
            .parse(
                br#"{
                "architectures":["Phi3ForCausalLM"],"model_type":"phi3",
                "hidden_size":32,"num_attention_heads":4,"num_hidden_layers":1,
                "max_position_embeddings":512,"original_max_position_embeddings":128,
                "rope_scaling":{"type":"longrope",
                    "long_factor":[1,2,3,4],"short_factor":[4,3,2,1]}
            }"#,
            )
            .unwrap();
        let config = Config::new(value, "phi3", &mut budget, &limits).unwrap();
        for limited in [
            Limits {
                max_working_bytes: 31,
                ..Limits::default()
            },
            Limits {
                max_output_bytes: 31,
                ..Limits::default()
            },
        ] {
            assert!(matches!(
                extra_rope(&config, &limited),
                Err(Error::Limit(_))
            ));
        }
        let exact = Limits {
            max_working_bytes: 32,
            max_output_bytes: 32,
            ..Limits::default()
        };
        let generated = extra_rope(&config, &exact).unwrap().unwrap();
        assert_eq!(
            generated
                .tensors
                .iter()
                .map(|t| t.bytes.len())
                .sum::<usize>(),
            32
        );
    }
}
