//! Source-resolved Phi-2/Phi-3 GGUF loading.
use crate::loader::{bias, details, float, matrix, require_causal, uint, unsupported, vector};
use crate::{Error, Executor, LoadOptions, Model, Result};
use llama_gguf::{GgufSet, Value};
use llama_model_runtime::{
    Phi2Layer, Phi2Model, Phi2Weights, Phi3Layer, Phi3Model, Phi3Weights, PhiConfig, PhiQkv,
    PhiRope,
};
use llama_tokenizer::Tokenizer;
use std::{collections::BTreeSet, path::Path, sync::Arc};

pub(super) fn load(mut g: GgufSet, path: &Path, options: &LoadOptions) -> Result<Model> {
    let metadata = g.metadata();
    let architecture = metadata
        .get("general.architecture")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::Invalid("missing general.architecture".into()))?
        .to_owned();
    let phi2 = architecture == "phi2";
    if !phi2 && architecture != "phi3" {
        return Err(unsupported(format!(
            "Phi loader architecture {architecture}"
        )));
    }
    let key = |name: &str| format!("{architecture}.{name}");
    let tokenizer = Tokenizer::from_metadata(metadata)?;
    let layers = uint(metadata, &key("block_count"), None)?;
    if layers == 0 || layers > 512 {
        return Err(Error::Invalid("layer count must be 1..=512".into()));
    }
    let train_context = uint(metadata, &key("context_length"), None)?;
    let epsilon = key(if phi2 {
        "attention.layer_norm_epsilon"
    } else {
        "attention.layer_norm_rms_epsilon"
    });
    if !metadata.contains_key(&epsilon) {
        return Err(Error::Invalid(format!("missing {epsilon}")));
    }
    for name in [
        "attention.head_count",
        "attention.head_count_kv",
        "feed_forward_length",
    ] {
        if matches!(metadata.get(&key(name)), Some(Value::Array { .. })) {
            return Err(unsupported(format!("per-layer array {}", key(name))));
        }
    }
    let heads = uint(metadata, &key("attention.head_count"), None)?;
    let width = uint(metadata, &key("embedding_length"), None)?;
    let head_dim = width.checked_div(heads).unwrap_or(0);
    let scaling_key = key("rope.scaling.type");
    let scaling = match metadata.get(&scaling_key) {
        None => "linear",
        Some(Value::String(kind)) => kind.as_str(),
        Some(_) => return Err(Error::Invalid(format!("{scaling_key} must be a string"))),
    };
    if !matches!(scaling, "none" | "linear" | "yarn" | "longrope") {
        return Err(unsupported(format!(
            "{architecture} RoPE scaling mode {scaling}"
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
    let mut config = PhiConfig {
        vocabulary: tokenizer.vocabulary_size(),
        width,
        feed_forward: uint(metadata, &key("feed_forward_length"), None)?,
        heads,
        kv_heads: uint(metadata, &key("attention.head_count_kv"), Some(heads))?,
        max_context: train_context.min(options.context_length),
        norm_epsilon: float(metadata, &epsilon, 1e-5)?,
        rope: PhiRope {
            dimensions: uint(metadata, &key("rope.dimension_count"), Some(head_dim))?,
            base: float(metadata, &key("rope.freq_base"), 10000.)?,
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
            factors: None,
        },
    };
    config.validate()?;
    for name in ["attention.key_length", "attention.value_length"] {
        if uint(metadata, &key(name), Some(head_dim))? != head_dim {
            return Err(unsupported(format!("nonstandard {}", key(name))));
        }
    }
    for name in ["expert_count", "expert_used_count", "pooling_type"] {
        if uint(metadata, &key(name), Some(0))? != 0 {
            return Err(unsupported(format!("nonzero {}", key(name))));
        }
    }
    // Phi-3's frozen architecture loader explicitly resets nonzero SWA to zero.
    // Phi-2 does not consume this key; neither graph applies a sliding mask.
    if !phi2 {
        uint(metadata, &key("attention.sliding_window"), Some(0))?;
    }
    require_causal(metadata, &architecture, true)?;
    for tensor in g.tensors() {
        let inactive_qkv_bias = tensor
            .name
            .strip_prefix("blk.")
            .and_then(|suffix| suffix.split_once('.'))
            .is_some_and(|(index, field)| {
                if !matches!(field, "attn_q.bias" | "attn_k.bias" | "attn_v.bias") {
                    return false;
                }
                let name = |suffix: &str| format!("blk.{index}.{suffix}");
                g.tensor(&name("attn_qkv.weight")).is_some()
                    && g.tensor(&name("attn_qkv.bias")).is_none()
                    && ["attn_q.bias", "attn_k.bias", "attn_v.bias"]
                        .iter()
                        .any(|n| g.tensor(&name(n)).is_none())
            });
        if !inactive_qkv_bias
            && (tensor.name.ends_with(".bias") || tensor.name.ends_with("_norm.weight"))
            && tensor.dtype.id() != 0
        {
            return Err(unsupported(format!(
                "{architecture} active norm/bias tensor {} requires F32 storage",
                tensor.name
            )));
        }
    }
    let (id, template, decoded_weight_bytes) = details(&g, path, options)?;
    let mut used = BTreeSet::new();
    if !phi2 {
        let native_context = config
            .max_context
            .checked_add(255)
            .map(|n| n / 256 * 256)
            .ok_or_else(|| Error::Invalid("Phi native context padding overflow".into()))?;
        let selected = if native_context > original_context {
            "rope_factors_long.weight"
        } else {
            "rope_factors_short.weight"
        };
        for name in ["rope_factors_long.weight", "rope_factors_short.weight"] {
            if let Some(tensor) = g.tensor(name) {
                if name == selected && tensor.dtype.id() != 0 {
                    return Err(unsupported(format!(
                        "Phi active rotary factor {name} requires F32 storage"
                    )));
                }
                let values = vector(&mut g, &mut used, name, config.rope.dimensions / 2)?;
                if name == selected {
                    config.rope.factors = Some(values);
                }
            }
        }
        config.validate()?;
    }
    let token_embedding = matrix(
        &mut g,
        &mut used,
        "token_embd.weight",
        config.vocabulary,
        width,
    )?;
    let output_norm = vector(&mut g, &mut used, "output_norm.weight", width)?;
    let runtime = if phi2 {
        let output_norm_bias = vector(&mut g, &mut used, "output_norm.bias", width)?;
        let output = matrix(&mut g, &mut used, "output.weight", config.vocabulary, width)?;
        let output_bias = vector(&mut g, &mut used, "output.bias", config.vocabulary)?;
        let mut weights = Vec::with_capacity(layers);
        for index in 0..layers {
            let key = |name: &str| format!("blk.{index}.{name}");
            weights.push(Phi2Layer {
                attention_norm: vector(&mut g, &mut used, &key("attn_norm.weight"), width)?,
                attention_norm_bias: vector(&mut g, &mut used, &key("attn_norm.bias"), width)?,
                qkv: load_qkv(&mut g, &mut used, &config, index)?,
                attention_output: matrix(
                    &mut g,
                    &mut used,
                    &key("attn_output.weight"),
                    width,
                    width,
                )?,
                attention_output_bias: vector(&mut g, &mut used, &key("attn_output.bias"), width)?,
                up: matrix(
                    &mut g,
                    &mut used,
                    &key("ffn_up.weight"),
                    config.feed_forward,
                    width,
                )?,
                up_bias: vector(&mut g, &mut used, &key("ffn_up.bias"), config.feed_forward)?,
                down: matrix(
                    &mut g,
                    &mut used,
                    &key("ffn_down.weight"),
                    width,
                    config.feed_forward,
                )?,
                down_bias: vector(&mut g, &mut used, &key("ffn_down.bias"), width)?,
            });
        }
        llama_model_runtime::Model::Phi2(Phi2Model::new(
            config,
            Phi2Weights {
                token_embedding,
                layers: weights,
                output_norm,
                output_norm_bias,
                output,
                output_bias,
            },
        )?)
    } else {
        let output = if g.tensor("output.weight").is_some() {
            Some(matrix(
                &mut g,
                &mut used,
                "output.weight",
                config.vocabulary,
                width,
            )?)
        } else {
            None
        };
        let mut weights = Vec::with_capacity(layers);
        for index in 0..layers {
            let key = |name: &str| format!("blk.{index}.{name}");
            weights.push(Phi3Layer {
                attention_norm: vector(&mut g, &mut used, &key("attn_norm.weight"), width)?,
                qkv: load_qkv(&mut g, &mut used, &config, index)?,
                attention_output: matrix(
                    &mut g,
                    &mut used,
                    &key("attn_output.weight"),
                    width,
                    width,
                )?,
                feed_forward_norm: vector(&mut g, &mut used, &key("ffn_norm.weight"), width)?,
                up: matrix(
                    &mut g,
                    &mut used,
                    &key("ffn_up.weight"),
                    config.feed_forward * 2,
                    width,
                )?,
                down: matrix(
                    &mut g,
                    &mut used,
                    &key("ffn_down.weight"),
                    width,
                    config.feed_forward,
                )?,
            });
        }
        llama_model_runtime::Model::Phi3(Phi3Model::new(
            config,
            Phi3Weights {
                token_embedding,
                layers: weights,
                output_norm,
                output,
            },
        )?)
    };
    let unconsumed: Vec<_> = g
        .tensors()
        .iter()
        .filter(|t| !used.contains(&t.name))
        .map(|t| t.name.as_str())
        .collect();
    if !unconsumed.is_empty() {
        return Err(unsupported(format!(
            "model contains unimplemented tensors: {}",
            unconsumed.join(", ")
        )));
    }
    Ok(Model {
        runtime: Executor::Decoder(Arc::new(runtime)),
        tokenizer,
        id,
        template,
        decoded_weight_bytes,
        context_limit: train_context.min(options.context_length),
        embedding_pooling: None,
    })
}

fn load_qkv(
    g: &mut GgufSet,
    used: &mut BTreeSet<String>,
    c: &PhiConfig,
    index: usize,
) -> Result<PhiQkv> {
    let key = |name: &str| format!("blk.{index}.{name}");
    let kv = c.kv_width()?;
    Ok(if g.tensor(&key("attn_qkv.weight")).is_some() {
        let projection = matrix(g, used, &key("attn_qkv.weight"), c.qkv_width()?, c.width)?;
        let fused_bias = bias(g, used, &key("attn_qkv.bias"), c.qkv_width()?)?;
        let (query_bias, key_bias, value_bias) = if fused_bias.is_none() {
            (
                bias(g, used, &key("attn_q.bias"), c.width)?,
                bias(g, used, &key("attn_k.bias"), kv)?,
                bias(g, used, &key("attn_v.bias"), kv)?,
            )
        } else {
            (None, None, None)
        };
        PhiQkv::Fused {
            projection,
            bias: fused_bias,
            query_bias,
            key_bias,
            value_bias,
        }
    } else {
        PhiQkv::Separate {
            query: matrix(g, used, &key("attn_q.weight"), c.width, c.width)?,
            key: matrix(g, used, &key("attn_k.weight"), kv, c.width)?,
            value: matrix(g, used, &key("attn_v.weight"), kv, c.width)?,
            query_bias: bias(g, used, &key("attn_q.bias"), c.width)?,
            key_bias: bias(g, used, &key("attn_k.bias"), kv)?,
            value_bias: bias(g, used, &key("attn_v.bias"), kv)?,
        }
    })
}
