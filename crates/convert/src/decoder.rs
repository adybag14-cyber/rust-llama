//! Ordered metadata and generated rotary factors for dense decoder families.
//! Only resolved config values and local checkpoint files are consulted.
use crate::{
    Error, Limits, OutputType, Result,
    config::{Architecture::*, Config},
    reserve,
    util::{Metadata, f32_value, present, real, text, truth, u32_value},
};
use llama_gguf::RawValue as Value;

fn geometry(c: &Config) -> Result<(u32, u32, u32)> {
    let width = u32_value(c.required(&["hidden_size", "n_embd"])?)?;
    let heads = u32_value(c.required(&["num_attention_heads", "n_head"])?)?;
    if width == 0 || heads == 0 || !width.is_multiple_of(heads) {
        return Err(Error::Invalid("invalid attention head geometry"));
    }
    let factor = present(c.rope()?.full("partial_rotary_factor")?)
        .map(real)
        .transpose()?
        .unwrap_or(1.);
    if !factor.is_finite() || factor <= 0. || factor > 1. {
        return Err(Error::Invalid("invalid partial rotation factor"));
    }
    let rot = (factor * f64::from(width / heads)) as u32;
    if rot == 0 || !rot.is_multiple_of(2) {
        return Err(Error::Invalid("odd or empty rotary dimension"));
    }
    Ok((width, heads, rot))
}
fn original(c: &Config) -> Result<u32> {
    let n = u32_value(
        c.rope()?
            .full("original_max_position_embeddings")?
            .ok_or(Error::Invalid("missing original Phi context"))?,
    )?;
    if n == 0 {
        return Err(Error::Invalid("zero original Phi context"));
    }
    Ok(n)
}
pub(crate) fn special_metadata(c: &Config, out: &mut Metadata, output: OutputType) -> Result<()> {
    let (width, heads, rot) = geometry(c)?;
    let key = |suffix: &str| format!("{}.{suffix}", c.family.name());
    let blocks = u32::try_from(c.layers).map_err(|_| Error::Limit("layer count"))?;
    let file_type = output
        .file_type()
        .ok_or(Error::Invalid("unresolved output type"))?;
    out.json_uint(
        &key("context_length"),
        c.required(&["n_positions", "max_position_embeddings"])?,
    )?;
    if c.family == Phi3 {
        out.uint(&key("rope.scaling.original_context_length"), original(c)?)?;
    }
    out.uint(&key("embedding_length"), width)?;
    if c.family == StableLm {
        out.uint(&key("block_count"), blocks)?;
    }
    if c.family == Phi2 {
        out.uint(
            &key("feed_forward_length"),
            width.checked_mul(4).ok_or(Error::Limit("Phi FFN"))?,
        )?;
    } else {
        out.json_uint(
            &key("feed_forward_length"),
            c.required(&["intermediate_size"])?,
        )?;
    }
    if c.family == StableLm {
        out.uint(&key("rope.dimension_count"), rot)?;
    } else {
        out.uint(&key("block_count"), blocks)?;
    }
    out.uint(&key("attention.head_count"), heads)?;
    let kv = if c.family == Phi2 {
        heads
    } else {
        u32_value(c.required(&["num_key_value_heads", "n_head_kv"])?)?
    };
    if kv == 0 || !heads.is_multiple_of(kv) {
        return Err(Error::Invalid("invalid KV head count"));
    }
    out.uint(&key("attention.head_count_kv"), kv)?;
    match c.family {
        Phi2 => {
            out.json_float(
                &key("attention.layer_norm_epsilon"),
                c.required(&["layer_norm_epsilon", "layer_norm_eps"])?,
            )?;
            out.uint(&key("rope.dimension_count"), rot)?;
            out.uint("general.file_type", file_type)?;
            out.boolean("tokenizer.ggml.add_bos_token", false)?;
        }
        Phi3 => {
            out.json_float(
                &key("attention.layer_norm_rms_epsilon"),
                c.required(&["rms_norm_eps"])?,
            )?;
            out.uint(&key("rope.dimension_count"), rot)?;
            out.json_float(
                &key("rope.freq_base"),
                c.rope()?
                    .full("rope_theta")?
                    .ok_or(Error::Invalid("Phi-3 requires rope_theta"))?,
            )?;
            out.uint("general.file_type", file_type)?;
            out.uint(
                &key("attention.sliding_window"),
                present(c.get("sliding_window")?)
                    .map(u32_value)
                    .transpose()?
                    .unwrap_or(0),
            )?;
        }
        StableLm => {
            out.boolean(
                &key("use_parallel_residual"),
                c.get("use_parallel_residual")?.is_none_or(truth),
            )?;
            out.json_float(
                &key("attention.layer_norm_epsilon"),
                c.required(&["layer_norm_eps", "norm_eps"])?,
            )?;
            out.uint("general.file_type", file_type)?;
            if let Some(base) = present(c.rope()?.full("rope_theta")?) {
                out.json_float(&key("rope.freq_base"), base)?;
            }
        }
        _ => return Err(Error::Invalid("invalid decoder-specific metadata family")),
    }
    Ok(())
}

pub(crate) fn append_metadata(c: &Config, out: &mut Metadata) -> Result<()> {
    match c.family {
        Olmo => {
            out.float("olmo.attention.layer_norm_epsilon", 1e-5)?;
            if let Some(clip) = present(c.get("clip_qkv")?) {
                out.json_float("olmo.attention.clamp_kqv", clip)?;
            }
        }
        Olmo2 => {
            if let Some(size) = present(c.get("sliding_window")?) {
                out.json_uint("olmo2.attention.sliding_window", size)?;
                let mut values = Vec::new();
                reserve(&mut values, c.layers, "OLMo SWA pattern")?;
                if let Some(kinds) = present(c.get("layer_types")?) {
                    let arr = kinds
                        .as_array()
                        .filter(|a| a.len() == c.layers)
                        .ok_or(Error::Invalid("wrong OLMo layer_types length"))?;
                    for kind in arr {
                        values.push(Value::Bool(match text(kind)? {
                            "sliding_attention" => true,
                            "full_attention" => false,
                            _ => return Err(Error::Unsupported("unknown OLMo layer type")),
                        }));
                    }
                } else {
                    values.extend((0..c.layers).map(|i| Value::Bool(i % 4 != 3)));
                }
                out.put(
                    "olmo2.attention.sliding_window_pattern",
                    Value::Array {
                        element_type: 7,
                        values,
                    },
                )?;
            }
        }
        Exaone => {
            if text(c.required(&["activation_function"])?)? != "silu" {
                return Err(Error::Unsupported("EXAONE activation"));
            }
            out.uint("exaone.rope.dimension_count", geometry(c)?.2)?;
        }
        _ => {}
    }
    Ok(())
}

pub(crate) fn smol_pattern(c: &Config, out: &mut Metadata) -> Result<()> {
    if c.family != SmolLm3 {
        return Ok(());
    }
    let mut values = Vec::new();
    reserve(&mut values, c.layers, "SmolLM3 rope pattern")?;
    if let Some(layers) = present(c.get("no_rope_layers")?) {
        let layers = layers
            .as_array()
            .ok_or(Error::Invalid("SmolLM3 no_rope_layers must be an array"))?;
        if layers.is_empty() {
            return Ok(());
        }
        if layers.len() == c.layers {
            values.extend(layers.iter().map(|x| Value::Bool(truth(x))));
        } else {
            values.resize(c.layers, Value::Bool(true));
            for layer in layers {
                let i = u32_value(layer)? as usize;
                *values
                    .get_mut(i)
                    .ok_or(Error::Invalid("invalid no_rope layer index"))? = Value::Bool(false);
            }
        }
    } else {
        let step = present(c.get("no_rope_layer_interval")?)
            .map(u32_value)
            .transpose()?
            .unwrap_or(4);
        if step == 0 {
            return Err(Error::Invalid("zero no_rope layer interval"));
        }
        values.extend((1..=c.layers).map(|i| Value::Bool(!i.is_multiple_of(step as usize))));
    }
    out.put(
        "llama.attention.rope_pattern",
        Value::Array {
            element_type: 7,
            values,
        },
    )
}

pub(crate) struct LongRope {
    pub gain: f32,
    pub values: [Vec<u8>; 2],
}
pub(crate) fn phi_factors(c: &Config, limits: &Limits) -> Result<Option<LongRope>> {
    let fields = c.rope()?;
    let Some(long) = present(fields.full("long_factor")?) else {
        if present(fields.full("short_factor")?).is_some() {
            return Err(Error::Invalid("unpaired Phi short factors"));
        }
        return Ok(None);
    };
    let short =
        present(fields.full("short_factor")?).ok_or(Error::Invalid("unpaired Phi long factors"))?;
    let count = (geometry(c)?.2 / 2) as usize;
    let bytes = count
        .checked_mul(4)
        .ok_or(Error::Limit("Phi divisor bytes"))?;
    if bytes > limits.max_working_bytes / 2 || bytes as u64 > limits.max_output_bytes / 2 {
        return Err(Error::Limit("Phi divisor storage"));
    }
    let mut values = [Vec::new(), Vec::new()];
    for (out, input) in values.iter_mut().zip([long, short]) {
        let arr = input
            .as_array()
            .filter(|items| items.len() == count)
            .ok_or(Error::Invalid("Phi requires one divisor per rotary pair"))?;
        reserve(out, bytes, "Phi rotary factors")?;
        for x in arr {
            let f = f32_value(x)?;
            if !(f > 0.0 && f.is_finite() && f.recip().is_finite()) {
                return Err(Error::Invalid("invalid Phi rotary divisor"));
            }
            out.extend_from_slice(&f.to_le_bytes());
        }
    }
    let original = f64::from(original(c)?);
    let scale = f64::from(u32_value(
        c.required(&["n_positions", "max_position_embeddings"])?,
    )?) / original;
    let mode = text(
        fields
            .full("rope_type")?
            .ok_or(Error::Invalid("Phi divisors need rope_type"))?,
    )?;
    let gain = if mode.eq_ignore_ascii_case("su") || mode.eq_ignore_ascii_case("longrope") {
        if scale > 1. {
            (1. + scale.ln() / original.ln()).sqrt()
        } else {
            1.
        }
    } else if mode.eq_ignore_ascii_case("yarn") {
        if scale > 1. {
            0.1 * scale.ln() + 1.
        } else {
            1.
        }
    } else {
        return Err(Error::Unsupported("Phi rotary scaling type"));
    };
    if !gain.is_finite() || gain <= 0. {
        return Err(Error::Invalid("invalid Phi gain"));
    }
    Ok(Some(LongRope {
        gain: gain as f32,
        values,
    }))
}
