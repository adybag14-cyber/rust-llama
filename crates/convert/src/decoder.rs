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

/// Orion writes a custom key order and its HF rms_norm_eps denotes
/// LayerNorm (with a bias), not RMSNorm.
pub(crate) fn orion_metadata(c: &Config, out: &mut Metadata, output: OutputType) -> Result<()> {
    let (width, heads, _) = geometry(c)?;
    out.uint(
        "general.file_type",
        output
            .file_type()
            .ok_or(Error::Invalid("unresolved type"))?,
    )?;
    out.string("orion.tensor_data_layout", "Meta AI original pth")?;
    out.json_uint(
        "orion.context_length",
        c.required(&[
            "max_sequence_length",
            "max_position_embeddings",
            "model_max_length",
        ])?,
    )?;
    out.uint("orion.embedding_length", width)?;
    out.uint(
        "orion.block_count",
        u32::try_from(c.layers).map_err(|_| Error::Limit("layer count"))?,
    )?;
    out.json_uint(
        "orion.feed_forward_length",
        c.required(&["intermediate_size"])?,
    )?;
    out.uint("orion.attention.head_count", heads)?;
    let kv = present(c.get("num_key_value_heads")?)
        .map(u32_value)
        .transpose()?
        .unwrap_or(heads);
    out.uint("orion.attention.head_count_kv", kv)?;
    out.json_float(
        "orion.attention.layer_norm_epsilon",
        c.required(&["rms_norm_eps"])?,
    )
}

fn nonzero_divisor(value: f32) -> Result<f32> {
    if !value.is_finite() || !value.recip().is_finite() {
        return Err(Error::Invalid("invalid logit divisor"));
    }
    Ok(value)
}

fn granite_metadata(c: &Config, out: &mut Metadata) -> Result<()> {
    for field in ["deepstack_layer_map", "spatial_target_layers"] {
        if present(c.get(field)?).is_some_and(truth) {
            return Err(Error::Unsupported("Granite vision/deepstack mapping"));
        }
    }
    for (field, key) in [
        ("attention_multiplier", "granite.attention.scale"),
        ("embedding_multiplier", "granite.embedding_scale"),
        ("residual_multiplier", "granite.residual_scale"),
    ] {
        if let Some(value) = present(c.get(field)?).filter(|x| truth(x)) {
            out.json_float(key, value)?;
        }
    }
    let divisor = nonzero_divisor(f32_value(c.required(&["logits_scaling"])?)?)?;
    out.float("granite.logit_scale", divisor)
}

fn minicpm_metadata(c: &Config, out: &mut Metadata) -> Result<()> {
    // Match the Python converter's binary64 arithmetic *before* casting
    // either derived scalar to its single-precision GGUF representation.
    let depth = real(c.required(&["scale_depth"])?)?;
    let base = real(c.required(&["dim_model_base"])?)?;
    if base <= 0. || !base.is_finite() || c.layers == 0 {
        return Err(Error::Invalid("invalid MiniCPM dimensions"));
    }
    let residual = (depth / (c.layers as f64).sqrt()) as f32;
    let divisor = nonzero_divisor((real(c.required(&["hidden_size"])?)? / base) as f32)?;
    if !residual.is_finite() {
        return Err(Error::Invalid("invalid MiniCPM residual multiplier"));
    }
    out.json_float("minicpm.embedding_scale", c.required(&["scale_emb"])?)?;
    out.float("minicpm.residual_scale", residual)?;
    out.float("minicpm.logit_scale", divisor)
}

fn nemotron_metadata(c: &Config, out: &mut Metadata) -> Result<()> {
    let rope = c.rope()?;
    let head = match present(c.get("head_dim")?) {
        Some(value) => u32_value(value)?,
        None => {
            let width = u32_value(c.required(&["hidden_size", "n_embd"])?)?;
            let heads = u32_value(c.required(&["num_attention_heads", "n_head"])?)?;
            if heads == 0 || !width.is_multiple_of(heads) {
                return Err(Error::Invalid("invalid Nemotron heads"));
            }
            width / heads
        }
    };
    let partial = present(rope.full("partial_rotary_factor")?)
        .map(real)
        .transpose()?
        .unwrap_or(0.5);
    let dim = (partial * f64::from(head)) as u32;
    if dim == 0 || !dim.is_multiple_of(2) || !(0.0..=1.0).contains(&partial) {
        return Err(Error::Invalid("invalid Nemotron rotary width"));
    }
    out.json_uint("nemotron.vocab_size", c.required(&["vocab_size"])?)?;
    let epsilon = present(c.find(&[
        "layer_norm_eps",
        "layer_norm_epsilon",
        "norm_epsilon",
        "norm_eps",
    ])?)
    .map(f32_value)
    .transpose()?
    .unwrap_or(1e-5);
    out.float("nemotron.attention.layer_norm_epsilon", epsilon)?;
    out.uint("nemotron.rope.dimension_count", dim)?;
    if let Some(factor) = present(c.get("factor")?)
        .filter(|x| truth(x))
        .or(present(rope.full("factor")?))
    {
        out.string("nemotron.rope.scaling.type", "linear")?;
        out.json_float("nemotron.rope.scaling.factor", factor)
    } else {
        out.string("nemotron.rope.scaling.type", "none")
    }
}

fn ministral_metadata(c: &Config, out: &mut Metadata) -> Result<()> {
    let rope = c.rope()?;
    let get =
        |key| present(rope.full(key)?).ok_or(Error::Invalid("missing Ministral3 YaRN parameter"));
    if text(get("rope_type")?)? != "yarn"
        || real(get("factor")?)? <= 0.
        || u32_value(get("original_max_position_embeddings")?)? == 0
    {
        return Err(Error::Invalid("expected Ministral3 YaRN parameters"));
    }
    let log = f32_value(get("mscale_all_dim")?)?;
    if !log.is_finite() || log < 0. {
        return Err(Error::Invalid("invalid Ministral3 YaRN log multiplier"));
    }
    out.float("mistral3.rope.scaling.yarn_log_multiplier", log)?;
    out.json_float(
        "mistral3.attention.temperature_scale",
        get("llama_4_scaling_beta")?,
    )
}

pub(crate) fn append_metadata(c: &Config, out: &mut Metadata) -> Result<()> {
    match c.family {
        Deci | Jais2 => {
            let (width, heads, _) = geometry(c)?;
            if c.family == Deci {
                if c.get("block_configs")?.is_some()
                    || c.get("num_key_value_heads_per_layer")?.is_some()
                {
                    return Err(Error::Unsupported("heterogeneous Deci layer layout"));
                }
                let vocab = u32_value(c.required(&["vocab_size"])?)?;
                if vocab != 128256 {
                    return Err(Error::Unsupported(
                        "Deci requires a 128256-token BPE vocabulary",
                    ));
                }
                out.uint("deci.vocab_size", vocab)?;
            }
            let dim = present(c.get("head_dim")?)
                .map(u32_value)
                .transpose()?
                .unwrap_or(width / heads);
            if dim == 0 || !dim.is_multiple_of(2) {
                return Err(Error::Invalid("invalid rotary head width"));
            }
            out.uint(&format!("{}.rope.dimension_count", c.family.name()), dim)?;
        }
        Granite => granite_metadata(c, out)?,
        MiniCpm => minicpm_metadata(c, out)?,
        Mistral3 => ministral_metadata(c, out)?,
        Nemotron => nemotron_metadata(c, out)?,
        MainCoder => {
            if let Some(dim) = present(c.get("head_dim")?) {
                out.json_uint("maincoder.rope.dimension_count", dim)?;
            }
        }
        Xverse => {
            out.string("xverse.tensor_data_layout", "Meta AI original pth")?;
            let (width, heads, _) = geometry(c)?;
            out.uint("xverse.rope.dimension_count", width / heads)?;
        }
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
    pub gain: Option<f32>,
    pub values: [Vec<u8>; 2],
}
pub(crate) fn paired_factors(c: &Config, limits: &Limits) -> Result<Option<LongRope>> {
    let fields = c.rope()?;
    let Some(long) = present(fields.full("long_factor")?) else {
        if present(fields.full("short_factor")?).is_some() {
            return Err(Error::Invalid("unpaired LongRoPE short factors"));
        }
        return Ok(None);
    };
    let short = present(fields.full("short_factor")?)
        .ok_or(Error::Invalid("unpaired LongRoPE long factors"))?;
    let count = (geometry(c)?.2 / 2) as usize;
    let bytes = count
        .checked_mul(4)
        .ok_or(Error::Limit("LongRoPE divisor bytes"))?;
    if bytes > limits.max_working_bytes / 2 || bytes as u64 > limits.max_output_bytes / 2 {
        return Err(Error::Limit("LongRoPE divisor storage"));
    }
    let mut values = [Vec::new(), Vec::new()];
    for (out, input) in values.iter_mut().zip([long, short]) {
        let arr = input
            .as_array()
            .filter(|items| items.len() == count)
            .ok_or(Error::Invalid(
                "LongRoPE requires one divisor per rotary pair",
            ))?;
        reserve(out, bytes, "LongRoPE rotary factors")?;
        for x in arr {
            let f = f32_value(x)?;
            if !(f > 0.0 && f.is_finite() && f.recip().is_finite()) {
                return Err(Error::Invalid("invalid LongRoPE rotary divisor"));
            }
            out.extend_from_slice(&f.to_le_bytes());
        }
    }
    // MiniCPM writes the tensors without Phi's additional attention
    // gain or its required original_max_position_embeddings field.
    if c.family == MiniCpm {
        let mode = present(fields.full("rope_type")?).map(text).transpose()?;
        if !matches!(mode, Some("su" | "longrope")) {
            return Err(Error::Invalid("MiniCPM divisors require LongRoPE"));
        }
        return Ok(Some(LongRope { gain: None, values }));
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
    let gain = if mode.eq_ignore_ascii_case("su")
        || mode.eq_ignore_ascii_case("longrope")
        || (mode.eq_ignore_ascii_case("yarn") && fields.phi3_longrope_alias()?)
    {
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
        gain: Some(gain as f32),
        values,
    }))
}
