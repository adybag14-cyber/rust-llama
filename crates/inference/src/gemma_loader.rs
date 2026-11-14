//! Native dense Gemma GGUF graph loading.
use crate::loader::{
    bias, details, float, matrix_with_storage, require_causal, require_unscaled_rope, uint,
    unsupported, vector,
};
use crate::{Error, Executor, LoadOptions, Model, Result};
use llama_gguf::{GgufSet, Value};
use llama_model_runtime::{
    Gemma2Config, GemmaConfig, GemmaLayer, GemmaModel, GemmaQkv, GemmaWeights,
};
use llama_tokenizer::Tokenizer;
use std::{collections::BTreeSet, path::Path, sync::Arc};

// Frozen GGML binary operations keep the F32 activation as src0. Their CPU
// mixed-type branches cannot consume a low-precision active norm/bias as src1.
// Validate these descriptors before decoding any weights. Partial fused bias
// groups are deliberately ignored by the original graph, so their stored types
// remain admissible and are decoded only for checked model ownership/identity.
fn sliding_layers(
    metadata: &std::collections::BTreeMap<String, Value>,
    layers: usize,
) -> Result<Vec<bool>> {
    let key = "gemma2.attention.sliding_window_pattern";
    match metadata.get(key) {
        Some(Value::Array { values, .. }) => {
            if values.len() > 512 {
                return Err(Error::Invalid(
                    "Gemma2 sliding pattern exceeds 512 entries".into(),
                ));
            }
            let mut output = vec![false; layers];
            for (index, value) in values.iter().enumerate() {
                let sliding = match value {
                    Value::Bool(value) => *value,
                    Value::U32(value) => *value != 0,
                    Value::I32(value) => *value != 0,
                    _ => {
                        return Err(Error::Invalid(
                            "Gemma2 sliding pattern requires BOOL/UINT32/INT32 elements".into(),
                        ));
                    }
                };
                if let Some(slot) = output.get_mut(index) {
                    *slot = sliding;
                }
            }
            Ok(output)
        }
        _ => {
            let pattern = uint(metadata, key, Some(2))?;
            Ok((0..layers)
                .map(|layer| pattern == 0 || layer % pattern < pattern - 1)
                .collect())
        }
    }
}

fn require_f32_if_present(g: &GgufSet, name: &str) -> Result<()> {
    if let Some(tensor) = g.tensor(name)
        && tensor.dtype.id() != 0
    {
        return Err(unsupported(format!(
            "Gemma active norm/bias tensor {name} requires F32 storage"
        )));
    }
    Ok(())
}

fn validate_active_vector_storage(g: &GgufSet, layers: usize, second: bool) -> Result<()> {
    require_f32_if_present(g, "output_norm.weight")?;
    for index in 0..layers {
        let key = |name: &str| format!("blk.{index}.{name}");
        for name in ["attn_norm.weight", "ffn_norm.weight"] {
            require_f32_if_present(g, &key(name))?;
        }
        if second {
            require_f32_if_present(g, &key("post_attention_norm.weight"))?;
            require_f32_if_present(g, &key("post_ffw_norm.weight"))?;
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

pub(super) fn load(g: GgufSet, path: &Path, options: &LoadOptions) -> Result<Model> {
    load_storage(g, path, options, None)
}
pub(super) fn load_storage(
    mut g: GgufSet,
    path: &Path,
    options: &LoadOptions,
    max_initial_weight_bytes: Option<usize>,
) -> Result<Model> {
    if let Some(budget) = max_initial_weight_bytes {
        let mut required = 0usize;
        for tensor in g.tensors() {
            // Actual matrices retain their file payload. A one-row matrix is
            // conservatively charged its full F32 size, as are all vectors.
            let bytes = if tensor.dimensions.get(1).is_some_and(|rows| *rows > 1) {
                usize::try_from(tensor.byte_len)
                    .map_err(|_| Error::Invalid("packed tensor byte count overflow".into()))?
            } else {
                tensor
                    .elements()?
                    .checked_mul(4)
                    .ok_or_else(|| Error::Invalid("decoded vector byte count overflow".into()))?
            };
            required = required
                .checked_add(bytes)
                .ok_or_else(|| Error::Invalid("compact model byte count overflow".into()))?;
        }
        if required > budget {
            return Err(Error::Invalid(format!(
                "compact model requires {required} initial weight bytes, exceeding budget {budget}"
            )));
        }
    }
    let matrix =
        |g: &mut GgufSet, used: &mut BTreeSet<String>, name: &str, rows: usize, cols: usize| {
            matrix_with_storage(
                g,
                used,
                name,
                rows,
                cols,
                max_initial_weight_bytes.is_some(),
            )
        };

    let metadata = g.metadata();
    let arch = metadata
        .get("general.architecture")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::Invalid("missing architecture".into()))?;
    let second = arch == "gemma2";
    match metadata.get("general.type") {
        None => {}
        Some(Value::String(kind)) if kind == "model" => {}
        Some(Value::String(kind)) => return Err(unsupported(format!("GGUF general.type={kind}"))),
        Some(_) => return Err(Error::Invalid("general.type must be a string".into())),
    }
    let tokenizer = Tokenizer::from_metadata(metadata)?;
    let layers = uint(metadata, &format!("{arch}.block_count"), None)?;
    if layers == 0 || layers > 512 {
        return Err(Error::Invalid("layer count must be 1..=512".into()));
    }
    let train_context = uint(metadata, &format!("{arch}.context_length"), None)?;
    if !metadata.contains_key(&format!("{arch}.attention.layer_norm_rms_epsilon")) {
        return Err(Error::Invalid(format!(
            "missing {arch}.attention.layer_norm_rms_epsilon"
        )));
    }
    for key in [
        &format!("{arch}.attention.head_count"),
        &format!("{arch}.attention.head_count_kv"),
        &format!("{arch}.feed_forward_length"),
    ] {
        if matches!(metadata.get(key), Some(Value::Array { .. })) {
            return Err(unsupported(format!("per-layer array {key}")));
        }
    }
    let heads = uint(metadata, &format!("{arch}.attention.head_count"), None)?;
    let width = uint(metadata, &format!("{arch}.embedding_length"), None)?;
    let default_head = width
        .checked_div(heads)
        .ok_or_else(|| Error::Invalid("gemma attention head count must be positive".into()))?;
    let key_length = uint(
        metadata,
        &format!("{arch}.attention.key_length"),
        Some(default_head),
    )?;
    let value_length = uint(
        metadata,
        &format!("{arch}.attention.value_length"),
        Some(default_head),
    )?;
    let config = GemmaConfig {
        vocabulary: tokenizer.vocabulary_size(),
        width,
        feed_forward: uint(metadata, &format!("{arch}.feed_forward_length"), None)?,
        heads,
        head_dim: key_length,
        kv_heads: uint(
            metadata,
            &format!("{arch}.attention.head_count_kv"),
            Some(heads),
        )?,
        max_context: train_context.min(options.context_length),
        rms_epsilon: float(
            metadata,
            &format!("{arch}.attention.layer_norm_rms_epsilon"),
            1e-5,
        )?,
        rope_base: float(metadata, &format!("{arch}.rope.freq_base"), 10000.)?,
        second_generation: if second {
            Some(Gemma2Config {
                sliding_window: uint(
                    metadata,
                    &format!("{arch}.attention.sliding_window"),
                    Some(4096),
                )?,
                sliding_layers: sliding_layers(metadata, layers)?,
                sliding_rope_base: float(
                    metadata,
                    &format!("{arch}.rope.freq_base_swa"),
                    float(metadata, &format!("{arch}.rope.freq_base"), 10000.)?,
                )?,
                attention_soft_cap: float(
                    metadata,
                    &format!("{arch}.attn_logit_softcapping"),
                    50.0,
                )?,
                final_soft_cap: float(metadata, &format!("{arch}.final_logit_softcapping"), 30.0)?,
            })
        } else {
            None
        },
    };
    config.validate()?;
    let head_dim = config.head_dim()?;
    let kv_width = config.kv_width()?;
    let query_width = config.query_width()?;
    if value_length != head_dim {
        return Err(unsupported(
            "Gemma requires equal key and value head lengths",
        ));
    }
    if uint(
        metadata,
        &format!("{arch}.rope.dimension_count"),
        Some(head_dim),
    )? != head_dim
    {
        return Err(unsupported("Gemma requires full-head NeoX RoPE"));
    }
    for key in [
        &format!("{arch}.expert_count"),
        &format!("{arch}.expert_used_count"),
    ] {
        if uint(metadata, key, Some(0))? != 0 {
            return Err(unsupported(format!("nonzero {key}")));
        }
    }
    require_causal(metadata, arch, true)?;
    require_unscaled_rope(metadata, arch)?;
    if uint(metadata, &format!("{arch}.pooling_type"), Some(0))? != 0 {
        return Err(unsupported("Gemma pooled embedding or reranker execution"));
    }
    for tensor in g.tensors() {
        if tensor.name.starts_with("cls.")
            || tensor.name.starts_with("dense_2.")
            || tensor.name == "output.bias"
        {
            return Err(unsupported(format!(
                "Gemma LM slice does not execute {}",
                tensor.name
            )));
        }
    }
    validate_active_vector_storage(&g, layers, second)?;
    let (id, template, decoded_weight_bytes) = details(&g, path, options)?;
    let mut used = BTreeSet::new();
    let token_embedding = matrix(
        &mut g,
        &mut used,
        "token_embd.weight",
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
                    bias(&mut g, &mut used, &key("attn_q.bias"), query_width)?,
                    bias(&mut g, &mut used, &key("attn_k.bias"), kv_width)?,
                    bias(&mut g, &mut used, &key("attn_v.bias"), kv_width)?,
                )
            } else {
                (None, None, None)
            };
            GemmaQkv::Fused {
                projection,
                bias: fused_bias,
                query_bias,
                key_bias,
                value_bias,
            }
        } else {
            GemmaQkv::Separate {
                query: matrix(
                    &mut g,
                    &mut used,
                    &key("attn_q.weight"),
                    query_width,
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
                query_bias: bias(&mut g, &mut used, &key("attn_q.bias"), query_width)?,
                key_bias: bias(&mut g, &mut used, &key("attn_k.bias"), kv_width)?,
                value_bias: bias(&mut g, &mut used, &key("attn_v.bias"), kv_width)?,
            }
        };
        weights.push(GemmaLayer {
            attention_norm: vector(&mut g, &mut used, &key("attn_norm.weight"), config.width)?,
            qkv,
            attention_output: matrix(
                &mut g,
                &mut used,
                &key("attn_output.weight"),
                config.width,
                query_width,
            )?,
            attention_post_norm: if second {
                Some(vector(
                    &mut g,
                    &mut used,
                    &key("post_attention_norm.weight"),
                    config.width,
                )?)
            } else {
                None
            },
            feed_forward_post_norm: if second {
                Some(vector(
                    &mut g,
                    &mut used,
                    &key("post_ffw_norm.weight"),
                    config.width,
                )?)
            } else {
                None
            },
            feed_forward_norm: vector(&mut g, &mut used, &key("ffn_norm.weight"), config.width)?,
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
    let model = GemmaModel::new(
        config,
        GemmaWeights {
            token_embedding,
            layers: weights,
            output_norm,
        },
    )?;
    Ok(Model {
        runtime: Executor::Decoder(Arc::new(llama_model_runtime::Model::Gemma(model))),
        tokenizer,
        id,
        template,
        decoded_weight_bytes,
        context_limit: train_context.min(options.context_length),
        embedding_pooling: None,
    })
}
