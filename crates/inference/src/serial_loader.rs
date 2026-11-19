//! Closed nine-family serial decoder loading, derived from the frozen original.
//! This module is an isolated, uncompiled candidate pending original capture.
use crate::loader::{
    bias, details, float, matrix as shared_matrix, require_causal, uint, unsupported, vector,
};
use crate::{Error, Executor, LoadOptions, Model, Result};
use llama_gguf::{GgufSet, Value};
use llama_model_runtime::{
    Matrix, PhiQkv, SerialConfig, SerialFamily, SerialFfn, SerialLayer, SerialModel, SerialNorm,
    SerialRope, SerialScales, SerialVocabulary, SerialWeights,
};
use llama_tokenizer::Tokenizer;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
    sync::Arc,
};

pub(super) fn family_for_name(name: &str) -> Option<SerialFamily> {
    Some(match name {
        "xverse" => SerialFamily::Xverse,
        "internlm2" => SerialFamily::InternLM2,
        "exaone" => SerialFamily::Exaone,
        "smollm3" => SerialFamily::SmolLM3,
        "granite" => SerialFamily::Granite,
        "minicpm" => SerialFamily::MiniCPM,
        "arcee" => SerialFamily::Arcee,
        "orion" => SerialFamily::Orion,
        "codeshell" => SerialFamily::CodeShell,
        _ => return None,
    })
}

fn affine(family: SerialFamily) -> bool {
    matches!(family, SerialFamily::Orion | SerialFamily::CodeShell)
}
fn scaled(family: SerialFamily) -> bool {
    matches!(family, SerialFamily::Granite | SerialFamily::MiniCPM)
}
fn factors_allowed(family: SerialFamily) -> bool {
    matches!(
        family,
        SerialFamily::Exaone | SerialFamily::Granite | SerialFamily::MiniCPM | SerialFamily::Arcee
    )
}

fn boolean(metadata: &BTreeMap<String, Value>, key: &str, default: bool) -> Result<bool> {
    match metadata.get(key) {
        None => Ok(default),
        Some(Value::Bool(value)) => Ok(*value),
        Some(_) => Err(Error::Invalid(format!("{key} must have GGUF BOOL type"))),
    }
}

// Uniform UINT32 arrays are the deliberately bounded first slice. The original
// also accepts some signed/BOOL arrays; this loader does not coerce those.
fn uniform_u32(
    metadata: &BTreeMap<String, Value>,
    key: &str,
    layers: usize,
    default: Option<usize>,
) -> Result<usize> {
    match metadata.get(key) {
        Some(Value::Array {
            element_type,
            values,
        }) => {
            if *element_type != 4 {
                return Err(unsupported(format!("{key} non-UINT32 per-layer array")));
            }
            if values.len() != layers || values.is_empty() {
                return Err(Error::Invalid(format!(
                    "{key} must have {layers} UINT32 elements"
                )));
            }
            let Some(Value::U32(first)) = values.first() else {
                return Err(Error::Invalid(format!("{key} array element type mismatch")));
            };
            for value in values {
                match value {
                    Value::U32(value) if value == first => {}
                    Value::U32(_) => {
                        return Err(unsupported(format!("{key} varying per-layer geometry")));
                    }
                    _ => return Err(Error::Invalid(format!("{key} array element type mismatch"))),
                }
            }
            Ok(*first as usize)
        }
        _ => uint(metadata, key, default),
    }
}

fn dense_metadata(
    metadata: &BTreeMap<String, Value>,
    family: SerialFamily,
    layers: usize,
) -> Result<()> {
    let key = |suffix: &str| format!("{}.{}", family.name(), suffix);
    for suffix in ["expert_count", "expert_group_count"] {
        if uint(metadata, &key(suffix), Some(0))? != 0 {
            return Err(unsupported(format!(
                "{} requires a separate expert graph",
                key(suffix)
            )));
        }
    }
    if uniform_u32(metadata, &key("expert_used_count"), layers, Some(0))? != 0 {
        return Err(unsupported(format!("{} expert selection", family.name())));
    }
    if matches!(family, SerialFamily::Granite) {
        if uint(metadata, &key("expert_shared_feed_forward_length"), Some(0))? != 0 {
            return Err(unsupported("Granite shared-expert branch"));
        }
        // The optional source get_arr ignores non-array values. INT32 and
        // UINT32 share the same word representation; negative entries disable
        // injection, including ignored tail entries. Any nonnegative entry
        // requests deepstack storage even when outside the executed layers.
        if let Some(Value::Array {
            element_type,
            values,
        }) = metadata.get(&key("deepstack_mapping"))
        {
            if values.len() > 512 || !matches!(*element_type, 4 | 5 | 7) {
                return Err(Error::Invalid(
                    "granite.deepstack_mapping array type/length".into(),
                ));
            }
            for value in values {
                let value = match (*element_type, value) {
                    (4, Value::U32(value)) => *value as i32,
                    (5, Value::I32(value)) => *value,
                    (7, Value::Bool(value)) => i32::from(*value),
                    _ => {
                        return Err(Error::Invalid(
                            "granite.deepstack_mapping element type mismatch".into(),
                        ));
                    }
                };
                if value >= 0 {
                    return Err(unsupported("Granite deepstack injection"));
                }
            }
        }
    }
    let pooling = uint(metadata, &key("pooling_type"), Some(0))?;
    if pooling != 0 && pooling != u32::MAX as usize {
        return Err(unsupported(format!(
            "{} pooled/classifier output",
            family.name()
        )));
    }
    require_causal(metadata, family.name(), true)
}

fn resolve_config(
    metadata: &BTreeMap<String, Value>,
    family: SerialFamily,
    vocabulary: usize,
    options: &LoadOptions,
) -> Result<(SerialConfig, usize, usize)> {
    let key = |suffix: &str| format!("{}.{}", family.name(), suffix);
    let layers = uint(metadata, &key("block_count"), None)?;
    if layers == 0 || layers > 512 {
        return Err(Error::Invalid("serial layer count must be 1..=512".into()));
    }
    let train_context = uint(metadata, &key("context_length"), None)?;
    let width = uint(metadata, &key("embedding_length"), None)?;
    let heads = uniform_u32(metadata, &key("attention.head_count"), layers, None)?;
    let head_dim = width.checked_div(heads).unwrap_or(0);
    let epsilon_key = key(if affine(family) {
        "attention.layer_norm_epsilon"
    } else {
        "attention.layer_norm_rms_epsilon"
    });
    if !metadata.contains_key(&epsilon_key) {
        return Err(Error::Invalid(format!("missing {epsilon_key}")));
    }
    let scaling_key = key("rope.scaling.type");
    let scaling = match metadata.get(&scaling_key) {
        None => "linear",
        Some(Value::String(value)) => value.as_str(),
        Some(_) => return Err(Error::Invalid(format!("{scaling_key} must be a string"))),
    };
    if !matches!(scaling, "none" | "linear" | "yarn" | "longrope") {
        return Err(unsupported(format!(
            "{} rotary scaling mode {scaling}",
            family.name()
        )));
    }
    let factor_key = key("rope.scaling.factor");
    let factor = if metadata.contains_key(&factor_key) {
        float(metadata, &factor_key, 0.0)?
    } else {
        float(metadata, &key("rope.scale_linear"), 0.0)?
    };
    let original_context = uint(
        metadata,
        &key("rope.scaling.original_context_length"),
        Some(train_context),
    )?;
    // Common source reads these fields even when this rotary family does not
    // use them. MiniCPM then forces finetuned=true; Granite rereads default=true.
    let finetuned = boolean(
        metadata,
        &key("rope.scaling.finetuned"),
        matches!(family, SerialFamily::Granite),
    )?;
    float(metadata, &key("rope.scaling.alpha"), 0.0)?;
    let order_key = key("rope.section_order");
    match metadata.get(&order_key) {
        None => {}
        Some(Value::String(value)) if value == "tyxz" => {}
        Some(Value::String(_)) => {
            return Err(unsupported(format!("{order_key} requires an M-RoPE graph")));
        }
        Some(_) => return Err(Error::Invalid(format!("{order_key} must be a string"))),
    }
    let scales = match family {
        SerialFamily::Granite => {
            if !metadata.contains_key(&key("logit_scale")) {
                return Err(Error::Invalid(format!("missing {}", key("logit_scale"))));
            }
            Some(SerialScales {
                embedding: float(metadata, &key("embedding_scale"), 0.0)?,
                residual: float(metadata, &key("residual_scale"), 0.0)?,
                logit: float(metadata, &key("logit_scale"), 0.0)?,
            })
        }
        SerialFamily::MiniCPM => Some(SerialScales {
            embedding: float(metadata, &key("embedding_scale"), 12.0)?,
            residual: float(
                metadata,
                &key("residual_scale"),
                1.4_f32 / (layers as f32).sqrt(),
            )?,
            logit: float(
                metadata,
                &key("logit_scale"),
                if width == 0 {
                    1.0
                } else {
                    256.0_f32 / width as f32
                },
            )?,
        }),
        _ => None,
    };
    // SmolLM3/Arcee/MiniCPM graphs reference f_attention_scale, but only the
    // Granite architecture loader reads it. Elsewhere the field remains zero.
    let attention_scale = if matches!(family, SerialFamily::Granite) {
        match float(metadata, &key("attention.scale"), 0.0)? {
            0.0 => None,
            value => Some(value),
        }
    } else {
        None
    };
    let config = SerialConfig {
        family,
        vocabulary,
        width,
        feed_forward: uniform_u32(metadata, &key("feed_forward_length"), layers, None)?,
        heads,
        kv_heads: uniform_u32(
            metadata,
            &key("attention.head_count_kv"),
            layers,
            Some(heads),
        )?,
        max_context: train_context.min(options.context_length),
        norm_epsilon: float(metadata, &epsilon_key, 1e-5)?,
        rope: SerialRope {
            dimensions: uint(metadata, &key("rope.dimension_count"), Some(head_dim))?,
            base: float(metadata, &key("rope.freq_base"), 10000.0)?,
            frequency_scale: if scaling == "none" || factor == 0.0 {
                1.0
            } else {
                1.0 / factor
            },
            attention_factor: float(metadata, &key("rope.scaling.attn_factor"), 1.0)?,
            original_context: if original_context == 0 {
                train_context
            } else {
                original_context
            },
            yarn: scaling == "yarn",
        },
        rope_enabled: !matches!(family, SerialFamily::Granite) || finetuned,
        attention_scale,
        scales,
    };
    config.validate()?;
    for suffix in [
        "attention.key_length",
        "attention.value_length",
        "rope.dimension_count",
    ] {
        if uint(metadata, &key(suffix), Some(head_dim))? != head_dim {
            return Err(unsupported(format!(
                "{} requires equal K/V full-head geometry",
                key(suffix)
            )));
        }
    }
    dense_metadata(metadata, family, layers)?;
    Ok((config, layers, train_context))
}

fn require_f32(g: &GgufSet, name: &str) -> Result<()> {
    if let Some(tensor) = g.tensor(name)
        && tensor.dtype.id() != 0
    {
        return Err(unsupported(format!(
            "serial active vector {name} requires F32 storage"
        )));
    }
    Ok(())
}
fn matrix(
    g: &mut GgufSet,
    used: &mut BTreeSet<String>,
    name: &str,
    rows: usize,
    columns: usize,
) -> Result<Matrix> {
    if let Some(tensor) = g.tensor(name)
        && !matches!(tensor.dtype.id(), 0 | 1 | 2 | 8 | 30)
    {
        return Err(unsupported(format!(
            "serial matrix {name} dtype {} outside the bounded cohort",
            tensor.dtype.id()
        )));
    }
    shared_matrix(g, used, name, rows, columns)
}
fn validate_storage(g: &GgufSet, config: &SerialConfig, layers: usize) -> Result<()> {
    for tensor in g.tensors() {
        if tensor.name.ends_with(".scale") || tensor.name.ends_with(".input_scale") {
            return Err(unsupported(format!(
                "serial per-matrix scale tensor {}",
                tensor.name
            )));
        }
        if matches!(
            tensor.name.as_str(),
            "rope_factors_long.weight" | "rope_factors_short.weight"
        ) {
            return Err(unsupported(
                "serial LongRoPE factor banks require separately captured ownership/selection",
            ));
        }
    }
    for name in ["output_norm.weight", "output_norm.bias"] {
        require_f32(g, name)?;
    }
    if g.tensor("rope_freqs.weight").is_some() {
        if !factors_allowed(config.family) {
            return Err(unsupported(format!(
                "{} does not load rope_freqs.weight",
                config.family.name()
            )));
        }
        // Granite/MiniCPM switch the loaded tensor names for LONGROPE.
        let scaling_key = format!("{}.rope.scaling.type", config.family.name());
        if scaled(config.family)
            && matches!(g.metadata().get(&scaling_key), Some(Value::String(value)) if value == "longrope")
        {
            return Err(unsupported(
                "Granite/MiniCPM LONGROPE does not load rope_freqs.weight",
            ));
        }
        require_f32(g, "rope_freqs.weight")?;
    }
    for index in 0..layers {
        let name = |suffix: &str| format!("blk.{index}.{suffix}");
        for suffix in [
            "attn_norm.weight",
            "attn_norm.bias",
            "ffn_norm.weight",
            "ffn_norm.bias",
            "attn_output.bias",
            "ffn_up.bias",
            "ffn_gate.bias",
            "ffn_down.bias",
        ] {
            require_f32(g, &name(suffix))?;
        }
        let separate = [
            name("attn_q.bias"),
            name("attn_k.bias"),
            name("attn_v.bias"),
        ];
        if g.tensor(&name("attn_qkv.weight")).is_none() {
            for name in &separate {
                require_f32(g, name)?;
            }
        } else if g.tensor(&name("attn_qkv.bias")).is_some() {
            require_f32(g, &name("attn_qkv.bias"))?;
        } else if separate.iter().all(|name| g.tensor(name).is_some()) {
            for name in &separate {
                require_f32(g, name)?;
            }
        } else {
            // Partial fused groups are retained, validated and fingerprinted,
            // but the original graph does not execute their ADD/CONCAT.
            for name in &separate {
                if let Some(tensor) = g.tensor(name)
                    && !matches!(tensor.dtype.id(), 0 | 1 | 30)
                {
                    return Err(unsupported(format!(
                        "serial ignored QKV bias {name} storage"
                    )));
                }
            }
        }
    }
    Ok(())
}

fn load_norm(
    g: &mut GgufSet,
    used: &mut BTreeSet<String>,
    stem: &str,
    width: usize,
    family: SerialFamily,
) -> Result<SerialNorm> {
    let weight = vector(g, used, &format!("{stem}.weight"), width)?;
    Ok(if affine(family) {
        SerialNorm::Affine {
            weight,
            bias: vector(g, used, &format!("{stem}.bias"), width)?,
        }
    } else {
        SerialNorm::Rms { weight }
    })
}

fn load_qkv(
    g: &mut GgufSet,
    used: &mut BTreeSet<String>,
    config: &SerialConfig,
    index: usize,
) -> Result<PhiQkv> {
    let name = |suffix: &str| format!("blk.{index}.{suffix}");
    let kv = config.kv_width()?;
    if g.tensor(&name("attn_qkv.weight")).is_some() {
        let projection = matrix(
            g,
            used,
            &name("attn_qkv.weight"),
            config.qkv_width()?,
            config.width,
        )?;
        let fused_bias = bias(g, used, &name("attn_qkv.bias"), config.qkv_width()?)?;
        let (query_bias, key_bias, value_bias) = if fused_bias.is_none() {
            (
                bias(g, used, &name("attn_q.bias"), config.width)?,
                bias(g, used, &name("attn_k.bias"), kv)?,
                bias(g, used, &name("attn_v.bias"), kv)?,
            )
        } else {
            (None, None, None)
        };
        Ok(PhiQkv::Fused {
            projection,
            bias: fused_bias,
            query_bias,
            key_bias,
            value_bias,
        })
    } else {
        Ok(PhiQkv::Separate {
            query: matrix(g, used, &name("attn_q.weight"), config.width, config.width)?,
            key: matrix(g, used, &name("attn_k.weight"), kv, config.width)?,
            value: matrix(g, used, &name("attn_v.weight"), kv, config.width)?,
            query_bias: bias(g, used, &name("attn_q.bias"), config.width)?,
            key_bias: bias(g, used, &name("attn_k.bias"), kv)?,
            value_bias: bias(g, used, &name("attn_v.bias"), kv)?,
        })
    }
}

pub(super) fn load(mut g: GgufSet, path: &Path, options: &LoadOptions) -> Result<Model> {
    let architecture = g
        .metadata()
        .get("general.architecture")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::Invalid("missing general.architecture".into()))?;
    let family = family_for_name(architecture)
        .ok_or_else(|| unsupported(format!("serial loader architecture {architecture}")))?;
    let tokenizer = Tokenizer::from_metadata(g.metadata())?;
    let (config, layers, train_context) =
        resolve_config(g.metadata(), family, tokenizer.vocabulary_size(), options)?;
    validate_storage(&g, &config, layers)?;
    let (id, template, decoded_weight_bytes) = details(&g, path, options)?;
    let mut used = BTreeSet::new();
    let vocabulary = match family {
        SerialFamily::CodeShell if g.tensor("token_embd.weight").is_none() => {
            SerialVocabulary::EmbeddingFromOutput {
                output: matrix(
                    &mut g,
                    &mut used,
                    "output.weight",
                    config.vocabulary,
                    config.width,
                )?,
            }
        }
        SerialFamily::Exaone
        | SerialFamily::SmolLM3
        | SerialFamily::Granite
        | SerialFamily::MiniCPM
        | SerialFamily::Arcee
            if g.tensor("output.weight").is_none() =>
        {
            SerialVocabulary::OutputFromEmbedding {
                token_embedding: matrix(
                    &mut g,
                    &mut used,
                    "token_embd.weight",
                    config.vocabulary,
                    config.width,
                )?,
            }
        }
        _ => SerialVocabulary::Independent {
            token_embedding: matrix(
                &mut g,
                &mut used,
                "token_embd.weight",
                config.vocabulary,
                config.width,
            )?,
            output: matrix(
                &mut g,
                &mut used,
                "output.weight",
                config.vocabulary,
                config.width,
            )?,
        },
    };
    let output_norm = load_norm(&mut g, &mut used, "output_norm", config.width, family)?;
    let rope_factors = bias(
        &mut g,
        &mut used,
        "rope_freqs.weight",
        config.rope.dimensions / 2,
    )?;
    let mut weights = Vec::with_capacity(layers);
    for index in 0..layers {
        let name = |suffix: &str| format!("blk.{index}.{suffix}");
        let attention_norm =
            load_norm(&mut g, &mut used, &name("attn_norm"), config.width, family)?;
        let qkv = load_qkv(&mut g, &mut used, &config, index)?;
        let attention_output = matrix(
            &mut g,
            &mut used,
            &name("attn_output.weight"),
            config.width,
            config.width,
        )?;
        let attention_output_bias = match family {
            SerialFamily::CodeShell => Some(vector(
                &mut g,
                &mut used,
                &name("attn_output.bias"),
                config.width,
            )?),
            SerialFamily::Granite | SerialFamily::MiniCPM => {
                bias(&mut g, &mut used, &name("attn_output.bias"), config.width)?
            }
            _ => None,
        };
        let feed_forward_norm =
            load_norm(&mut g, &mut used, &name("ffn_norm"), config.width, family)?;
        let up = matrix(
            &mut g,
            &mut used,
            &name("ffn_up.weight"),
            config.feed_forward,
            config.width,
        )?;
        let down = matrix(
            &mut g,
            &mut used,
            &name("ffn_down.weight"),
            config.width,
            config.feed_forward,
        )?;
        let feed_forward = match family {
            SerialFamily::Arcee => SerialFfn::ReluSquared { up, down },
            SerialFamily::CodeShell => SerialFfn::Gelu {
                up,
                down,
                up_bias: vector(&mut g, &mut used, &name("ffn_up.bias"), config.feed_forward)?,
                down_bias: vector(&mut g, &mut used, &name("ffn_down.bias"), config.width)?,
            },
            _ => {
                let gate = matrix(
                    &mut g,
                    &mut used,
                    &name("ffn_gate.weight"),
                    config.feed_forward,
                    config.width,
                )?;
                let (gate_bias, up_bias, down_bias) = if scaled(family) {
                    (
                        bias(
                            &mut g,
                            &mut used,
                            &name("ffn_gate.bias"),
                            config.feed_forward,
                        )?,
                        bias(&mut g, &mut used, &name("ffn_up.bias"), config.feed_forward)?,
                        bias(&mut g, &mut used, &name("ffn_down.bias"), config.width)?,
                    )
                } else {
                    (None, None, None)
                };
                SerialFfn::SwiGlu {
                    gate,
                    up,
                    down,
                    gate_bias,
                    up_bias,
                    down_bias,
                }
            }
        };
        weights.push(SerialLayer {
            attention_norm,
            qkv,
            attention_output,
            attention_output_bias,
            feed_forward_norm,
            feed_forward,
        });
    }
    let unconsumed: Vec<_> = g
        .tensors()
        .iter()
        .filter(|tensor| !used.contains(&tensor.name))
        .map(|tensor| tensor.name.as_str())
        .collect();
    if !unconsumed.is_empty() {
        return Err(unsupported(format!(
            "{} unimplemented tensors: {}",
            family.name(),
            unconsumed.join(", ")
        )));
    }
    let model = SerialModel::new(
        config,
        SerialWeights {
            vocabulary,
            layers: weights,
            output_norm,
            rope_factors,
        },
    )?;
    Ok(Model {
        runtime: Executor::Decoder(Arc::new(llama_model_runtime::Model::Serial(model))),
        tokenizer,
        id,
        template,
        decoded_weight_bytes,
        context_limit: train_context.min(options.context_length),
        embedding_pooling: None,
    })
}

#[cfg(test)]
#[path = "serial_loader_tests.rs"]
mod tests;
