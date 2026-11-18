//! Frozen OLMo GGUF loading: unweighted LayerNorm and optional QKV clipping.
use crate::loader::{
    bias, details, float, matrix, require_causal, require_unscaled_rope, uint, unsupported,
};
use crate::{Error, Executor, LoadOptions, Model, Result};
use llama_gguf::{GgufSet, Value};
use llama_model_runtime::{OlmoConfig, OlmoLayer, OlmoModel, OlmoQkv, OlmoWeights};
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
                        return Err(unsupported(format!("OLMo varying per-layer array {key}")));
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
            "OLMo active bias tensor {name} requires F32 storage"
        )));
    }
    Ok(())
}

fn validate_active_vector_storage(g: &GgufSet, layers: usize) -> Result<()> {
    for index in 0..layers {
        let key = |name: &str| format!("blk.{index}.{name}");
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

pub(super) fn load(mut g: GgufSet, path: &Path, options: &LoadOptions) -> Result<Model> {
    let metadata = g.metadata();
    let tokenizer = Tokenizer::from_metadata(metadata)?;
    let layers = uint(metadata, "olmo.block_count", None)?;
    if layers == 0 || layers > 512 {
        return Err(Error::Invalid("layer count must be 1..=512".into()));
    }
    let train_context = uint(metadata, "olmo.context_length", None)?;
    if !metadata.contains_key("olmo.attention.layer_norm_epsilon") {
        return Err(Error::Invalid(
            "missing olmo.attention.layer_norm_epsilon".into(),
        ));
    }
    let heads = uniform_u32(metadata, "olmo.attention.head_count", layers, None)?;
    let config = OlmoConfig {
        vocabulary: tokenizer.vocabulary_size(),
        width: uint(metadata, "olmo.embedding_length", None)?,
        feed_forward: uniform_u32(metadata, "olmo.feed_forward_length", layers, None)?,
        heads,
        kv_heads: uniform_u32(
            metadata,
            "olmo.attention.head_count_kv",
            layers,
            Some(heads),
        )?,
        max_context: train_context.min(options.context_length),
        norm_epsilon: float(metadata, "olmo.attention.layer_norm_epsilon", 1e-5)?,
        rope_base: float(metadata, "olmo.rope.freq_base", 10000.)?,
        clamp_kqv: float(metadata, "olmo.attention.clamp_kqv", 0.0)?,
    };
    config.validate()?;
    let head_dim = config.head_dim()?;
    let kv_width = config.kv_width()?;
    for key in [
        "olmo.rope.dimension_count",
        "olmo.attention.key_length",
        "olmo.attention.value_length",
    ] {
        if uint(metadata, key, Some(head_dim))? != head_dim {
            return Err(unsupported(format!("nonstandard {key}")));
        }
    }
    for key in ["olmo.expert_count", "olmo.expert_group_count"] {
        if uint(metadata, key, Some(0))? != 0 {
            return Err(unsupported(format!("nonzero {key}")));
        }
    }
    if uniform_u32(metadata, "olmo.expert_used_count", layers, Some(0))? != 0 {
        return Err(unsupported("OLMo expert selection metadata"));
    }
    // Frozen enum loading resolves absent pooling to UNSPECIFIED. Its saver
    // writes that sentinel as UINT32_MAX; both sentinel and NONE select the
    // existing causal LM path, while actual pooling modes remain unsupported.
    let pooling = uint(metadata, "olmo.pooling_type", Some(0))?;
    if pooling != 0 && pooling != u32::MAX as usize {
        return Err(unsupported("Olmo pooled embedding or reranker execution"));
    }
    require_causal(metadata, "olmo", true)?;
    require_unscaled_rope(metadata, "olmo")?;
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
    let output = if g.tensor("output.weight").is_some() {
        Some(matrix(
            &mut g,
            &mut used,
            "output.weight",
            config.vocabulary,
            config.width,
        )?)
    } else {
        None
    };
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
            OlmoQkv::Fused {
                projection,
                bias: fused_bias,
                query_bias,
                key_bias,
                value_bias,
            }
        } else {
            OlmoQkv::Separate {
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
        weights.push(OlmoLayer {
            qkv,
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
    let model = OlmoModel::new(
        config,
        OlmoWeights {
            token_embedding,
            layers: weights,
            output,
        },
    )?;
    Ok(Model {
        runtime: Executor::Decoder(Arc::new(llama_model_runtime::Model::Olmo(model))),
        tokenizer,
        id,
        template,
        decoded_weight_bytes,
        context_limit: train_context.min(options.context_length),
        embedding_pooling: None,
    })
}
