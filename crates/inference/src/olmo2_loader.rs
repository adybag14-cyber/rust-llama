//! Frozen OLMo2 GGUF loading: flat Q/K RMS, post-branch RMS and patterned SWA.
use crate::loader::{bias, details, float, matrix, require_causal, uint, unsupported, vector};
use crate::{Error, Executor, LoadOptions, Model, Result};
use llama_gguf::{GgufSet, Value};
use llama_model_runtime::{Olmo2Config, Olmo2Layer, Olmo2Model, Olmo2Qkv, Olmo2Weights, PhiRope};
use llama_tokenizer::Tokenizer;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
    sync::Arc,
};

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
            if *element_type != 4 || values.len() != layers {
                return Err(Error::Invalid(format!(
                    "{key} must have {layers} UINT32 elements"
                )));
            }
            let Some(Value::U32(first)) = values.first() else {
                return Err(Error::Invalid(format!("{key} requires UINT32 elements")));
            };
            for value in values {
                match value {
                    Value::U32(value) if value == first => {}
                    Value::U32(_) => {
                        return Err(unsupported(format!("OLMo2 varying per-layer array {key}")));
                    }
                    _ => return Err(Error::Invalid(format!("{key} requires UINT32 elements"))),
                }
            }
            Ok(*first as usize)
        }
        _ => uint(metadata, key, default),
    }
}

// Frozen GGML binary operations keep the F32 activation as src0. Their CPU
// mixed-type branches cannot consume a low-precision active bias as src1.
// Validate these descriptors before decoding any weights. Partial fused bias
// groups are deliberately ignored by the original graph, so their stored types
// remain admissible and are decoded only for checked model ownership/identity.
fn require_f32_if_present(g: &GgufSet, name: &str) -> Result<()> {
    if let Some(tensor) = g.tensor(name)
        && tensor.dtype.id() != 0
    {
        return Err(unsupported(format!(
            "OLMo2 active norm/bias tensor {name} requires F32 storage"
        )));
    }
    Ok(())
}

fn validate_active_vector_storage(g: &GgufSet, layers: usize) -> Result<()> {
    require_f32_if_present(g, "output_norm.weight")?;
    for index in 0..layers {
        let key = |name: &str| format!("blk.{index}.{name}");
        for field in [
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "post_attention_norm.weight",
            "post_ffw_norm.weight",
        ] {
            require_f32_if_present(g, &key(field))?;
        }
        let biases = [key("attn_q.bias"), key("attn_k.bias"), key("attn_v.bias")];
        if g.tensor(&key("attn_qkv.weight")).is_none() {
            for name in &biases {
                require_f32_if_present(g, name)?;
            }
        } else if g.tensor(&key("attn_qkv.bias")).is_some() {
            require_f32_if_present(g, &key("attn_qkv.bias"))?;
        } else if biases.iter().all(|name| g.tensor(name).is_some()) {
            for name in &biases {
                require_f32_if_present(g, name)?;
            }
        }
    }
    Ok(())
}

fn sliding_layers(
    metadata: &BTreeMap<String, Value>,
    layers: usize,
    window: usize,
) -> Result<Vec<bool>> {
    let mut result = vec![false; layers];
    if window == 0 {
        return Ok(result);
    }
    // The source reads this FLOAT32 only for positive windows, then OLMo2's
    // get_rope_params overrides its value with the global base for every layer.
    float(metadata, "olmo2.rope.freq_base_swa", 10000.0)?;
    let key = "olmo2.attention.sliding_window_pattern";
    if let Some(Value::Array {
        element_type,
        values,
    }) = metadata.get(key)
    {
        if values.len() > 512 || !matches!(*element_type, 4 | 5 | 7) {
            return Err(Error::Invalid(format!(
                "{key} requires at most 512 BOOL/UINT32/INT32 elements"
            )));
        }
        for (index, value) in values.iter().enumerate() {
            let active = match (*element_type, value) {
                (4, Value::U32(value)) => *value != 0,
                (5, Value::I32(value)) => *value != 0,
                (7, Value::Bool(value)) => *value,
                _ => return Err(Error::Invalid(format!("{key} element type mismatch"))),
            };
            if let Some(layer) = result.get_mut(index) {
                *layer = active;
            }
        }
    } else {
        let pattern = uint(metadata, key, Some(4))?;
        for (index, active) in result.iter_mut().enumerate() {
            *active = pattern == 0 || index % pattern < pattern - 1;
        }
    }
    // A positive window with no active layer aborts original context creation.
    // The checked loader rejects that combination before model allocation.
    if !result.iter().any(|&active| active) {
        return Err(unsupported("OLMo2 positive window without a sliding layer"));
    }
    Ok(result)
}

pub(super) fn load(mut g: GgufSet, path: &Path, options: &LoadOptions) -> Result<Model> {
    let metadata = g.metadata();
    let tokenizer = Tokenizer::from_metadata(metadata)?;
    let layers = uint(metadata, "olmo2.block_count", None)?;
    if layers == 0 || layers > 512 {
        return Err(Error::Invalid("layer count must be 1..=512".into()));
    }
    let train_context = uint(metadata, "olmo2.context_length", None)?;
    if !metadata.contains_key("olmo2.attention.layer_norm_rms_epsilon") {
        return Err(Error::Invalid(
            "missing olmo2.attention.layer_norm_rms_epsilon".into(),
        ));
    }
    let heads = uniform_u32(metadata, "olmo2.attention.head_count", layers, None)?;
    let width = uint(metadata, "olmo2.embedding_length", None)?;
    let head_dim = width.checked_div(heads).unwrap_or(0);
    let scaling = match metadata.get("olmo2.rope.scaling.type") {
        None => "linear",
        Some(Value::String(kind)) => kind.as_str(),
        Some(_) => {
            return Err(Error::Invalid(
                "olmo2.rope.scaling.type must be a string".into(),
            ));
        }
    };
    if !matches!(scaling, "none" | "linear" | "yarn" | "longrope") {
        return Err(unsupported(format!("OLMo2 rotary scaling mode {scaling}")));
    }
    let factor = if metadata.contains_key("olmo2.rope.scaling.factor") {
        float(metadata, "olmo2.rope.scaling.factor", 0.0)?
    } else {
        float(metadata, "olmo2.rope.scale_linear", 0.0)?
    };
    let original_context = uint(
        metadata,
        "olmo2.rope.scaling.original_context_length",
        Some(train_context),
    )?;
    let window = uint(metadata, "olmo2.attention.sliding_window", Some(0))?;
    let config = Olmo2Config {
        vocabulary: tokenizer.vocabulary_size(),
        width,
        feed_forward: uniform_u32(metadata, "olmo2.feed_forward_length", layers, None)?,
        heads,
        kv_heads: uniform_u32(
            metadata,
            "olmo2.attention.head_count_kv",
            layers,
            Some(heads),
        )?,
        max_context: train_context.min(options.context_length),
        norm_epsilon: float(metadata, "olmo2.attention.layer_norm_rms_epsilon", 1e-5)?,
        rope: PhiRope {
            dimensions: uint(metadata, "olmo2.rope.dimension_count", Some(head_dim))?,
            base: float(metadata, "olmo2.rope.freq_base", 10000.0)?,
            frequency_scale: if scaling == "none" || factor == 0.0 {
                1.0
            } else {
                1.0 / factor
            },
            attention_factor: float(metadata, "olmo2.rope.scaling.attn_factor", 1.0)?,
            original_context: if original_context == 0 {
                train_context
            } else {
                original_context
            },
            yarn: scaling == "yarn",
            factors: None,
        },
        sliding_window: window,
        sliding_layers: sliding_layers(metadata, layers, window)?,
    };
    config.validate()?;
    let head_dim = config.head_dim()?;
    let kv_width = config.kv_width()?;
    for key in [
        "olmo2.rope.dimension_count",
        "olmo2.attention.key_length",
        "olmo2.attention.value_length",
    ] {
        if uint(metadata, key, Some(head_dim))? != head_dim {
            return Err(unsupported(format!("nonstandard {key}")));
        }
    }
    for key in ["olmo2.expert_count", "olmo2.expert_group_count"] {
        if uint(metadata, key, Some(0))? != 0 {
            return Err(unsupported(format!("nonzero {key}")));
        }
    }
    if uniform_u32(metadata, "olmo2.expert_used_count", layers, Some(0))? != 0 {
        return Err(unsupported("OLMo2 expert selection metadata"));
    }
    // Frozen enum loading resolves absent pooling to UNSPECIFIED. Its saver
    // writes that sentinel as UINT32_MAX; both sentinel and NONE select the
    // existing causal LM path, while actual pooling modes remain unsupported.
    let pooling = uint(metadata, "olmo2.pooling_type", Some(0))?;
    if pooling != 0 && pooling != u32::MAX as usize {
        return Err(unsupported("Olmo2 pooled embedding or reranker execution"));
    }
    require_causal(metadata, "olmo2", true)?;
    validate_active_vector_storage(&g, layers)?;
    let (id, template, decoded_weight_bytes) = details(&g, path, options)?;
    let mut used = BTreeSet::new();
    let token_embedding = matrix(
        &mut g,
        &mut used,
        "token_embd.weight",
        config.vocabulary,
        config.width,
    )?;
    let output = matrix(
        &mut g,
        &mut used,
        "output.weight",
        config.vocabulary,
        config.width,
    )?;
    let output_norm = vector(&mut g, &mut used, "output_norm.weight", config.width)?;
    let mut weights = Vec::with_capacity(layers);
    for index in 0..layers {
        let key = |name: &str| format!("blk.{index}.{name}");
        let qkv = if g.tensor(&key("attn_qkv.weight")).is_some() {
            let projection = matrix(
                &mut g,
                &mut used,
                &key("attn_qkv.weight"),
                config.qkv_width()?,
                config.width,
            )?;
            let fused_bias = bias(
                &mut g,
                &mut used,
                &key("attn_qkv.bias"),
                config.qkv_width()?,
            )?;
            let (query_bias, key_bias, value_bias) = if fused_bias.is_none() {
                (
                    bias(&mut g, &mut used, &key("attn_q.bias"), config.width)?,
                    bias(&mut g, &mut used, &key("attn_k.bias"), kv_width)?,
                    bias(&mut g, &mut used, &key("attn_v.bias"), kv_width)?,
                )
            } else {
                (None, None, None)
            };
            Olmo2Qkv::Fused {
                projection,
                bias: fused_bias,
                query_bias,
                key_bias,
                value_bias,
            }
        } else {
            Olmo2Qkv::Separate {
                query: matrix(
                    &mut g,
                    &mut used,
                    &key("attn_q.weight"),
                    config.width,
                    config.width,
                )?,
                key: matrix(
                    &mut g,
                    &mut used,
                    &key("attn_k.weight"),
                    kv_width,
                    config.width,
                )?,
                value: matrix(
                    &mut g,
                    &mut used,
                    &key("attn_v.weight"),
                    kv_width,
                    config.width,
                )?,
                query_bias: bias(&mut g, &mut used, &key("attn_q.bias"), config.width)?,
                key_bias: bias(&mut g, &mut used, &key("attn_k.bias"), kv_width)?,
                value_bias: bias(&mut g, &mut used, &key("attn_v.bias"), kv_width)?,
            }
        };
        weights.push(Olmo2Layer {
            qkv,
            query_norm: vector(&mut g, &mut used, &key("attn_q_norm.weight"), config.width)?,
            key_norm: vector(&mut g, &mut used, &key("attn_k_norm.weight"), kv_width)?,
            post_attention_norm: vector(
                &mut g,
                &mut used,
                &key("post_attention_norm.weight"),
                config.width,
            )?,
            post_feed_forward_norm: vector(
                &mut g,
                &mut used,
                &key("post_ffw_norm.weight"),
                config.width,
            )?,
            attention_output: matrix(
                &mut g,
                &mut used,
                &key("attn_output.weight"),
                config.width,
                config.width,
            )?,
            gate: matrix(
                &mut g,
                &mut used,
                &key("ffn_gate.weight"),
                config.feed_forward,
                config.width,
            )?,
            up: matrix(
                &mut g,
                &mut used,
                &key("ffn_up.weight"),
                config.feed_forward,
                config.width,
            )?,
            down: matrix(
                &mut g,
                &mut used,
                &key("ffn_down.weight"),
                config.width,
                config.feed_forward,
            )?,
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
            "model contains unimplemented tensors: {}",
            unconsumed.join(", ")
        )));
    }
    let model = Olmo2Model::new(
        config,
        Olmo2Weights {
            token_embedding,
            layers: weights,
            output_norm,
            output,
        },
    )?;
    Ok(Model {
        runtime: Executor::Decoder(Arc::new(llama_model_runtime::Model::Olmo2(model))),
        tokenizer,
        id,
        template,
        decoded_weight_bytes,
        context_limit: train_context.min(options.context_length),
        embedding_pooling: None,
    })
}
