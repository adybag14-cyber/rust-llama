//! GGUF decoder-only Gemma, Gemma 2, and Gemma 3 loading. This does not
//! accept an image/audio projector, a pooled encoder, or a Gemma 3n graph.
use crate::{
    Error, Executor, LoadOptions, Model, Result,
    dense_loader::{qkv, validate_active_vector_storage},
    loader::{details, float, matrix, require_causal, rope_scaling, uint, unsupported, vector},
};
use llama_gguf::{GgufSet, Value};
use llama_model_runtime::{
    DenseConfig, GemmaLayer, GemmaModel, GemmaVariant, GemmaWeights, SlidingWindow,
};
use llama_tokenizer::Tokenizer;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
    sync::Arc,
};

pub(super) fn pattern(value: Option<&Value>, layers: usize, default: usize) -> Result<Vec<bool>> {
    let period = match value {
        Some(Value::Array {
            element_type: 7,
            values,
        }) if values.len() == layers => {
            return values
                .iter()
                .map(|v| match v {
                    Value::Bool(local) => Ok(*local),
                    _ => Err(Error::Invalid("nonboolean sliding-window flag".into())),
                })
                .collect();
        }
        Some(Value::U32(period)) => *period as usize,
        None => default,
        _ => {
            return Err(Error::Invalid(
                "sliding_window_pattern must be UINT32 or one BOOL per layer".into(),
            ));
        }
    };
    // n=0 means all local; n=1 means all global; otherwise each nth layer is global.
    Ok((0..layers)
        .map(|i| period == 0 || i % period < period - 1)
        .collect())
}

fn variant(
    m: &BTreeMap<String, Value>,
    arch: &str,
    layers: usize,
    base: f32,
) -> Result<GemmaVariant> {
    let size = uint(
        m,
        &format!("{arch}.attention.sliding_window"),
        Some(if arch == "gemma2" { 4096 } else { 0 }),
    )?;
    if size > i32::MAX as usize {
        return Err(Error::Invalid(
            "sliding window exceeds signed position range".into(),
        ));
    }
    let window = |period, default_base| -> Result<SlidingWindow> {
        Ok(SlidingWindow {
            size,
            local: pattern(
                m.get(&format!("{arch}.attention.sliding_window_pattern")),
                layers,
                period,
            )?,
            rope_base: float(m, &format!("{arch}.rope.freq_base_swa"), default_base)?,
        })
    };
    let attention_key = format!("{arch}.attn_logit_softcapping");
    let final_key = format!("{arch}.final_logit_softcapping");
    match arch {
        "gemma" => {
            if size != 0 || m.contains_key(&attention_key) || m.contains_key(&final_key) {
                return Err(unsupported("Gemma 1 with sliding window or soft caps"));
            }
            Ok(GemmaVariant::Gemma)
        }
        "gemma2" => Ok(GemmaVariant::Gemma2 {
            window: window(2, base)?,
            attention_cap: float(m, &attention_key, 50.0)?,
            final_cap: float(m, &final_key, 30.0)?,
        }),
        "gemma3" => {
            if m.contains_key(&attention_key) {
                return Err(unsupported("Gemma 3 with attention logit soft-capping"));
            }
            let cap = float(m, &final_key, 0.0)?;
            Ok(GemmaVariant::Gemma3 {
                window: if size == 0 {
                    None
                } else {
                    Some(window(6, 10000.0)?)
                },
                final_cap: (cap != 0.0).then_some(cap),
            })
        }
        _ => Err(unsupported("non-Gemma architecture")),
    }
}

pub(super) fn load(mut g: GgufSet, path: &Path, options: &LoadOptions) -> Result<Model> {
    let metadata = g.metadata();
    let arch = metadata
        .get("general.architecture")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::Invalid("missing general.architecture".into()))?;
    let key = |name: &str| format!("{arch}.{name}");
    let read = |name: &str, default| uint(metadata, &key(name), default);
    let layers = read("block_count", None)?;
    if !(1..=512).contains(&layers) {
        return Err(Error::Invalid("layer count must be 1..=512".into()));
    }
    for name in ["expert_count", "expert_used_count", "pooling_type"] {
        if read(name, Some(0))? != 0 {
            return Err(unsupported(format!("nonzero {}", key(name))));
        }
    }
    require_causal(metadata, arch, true)?;
    let scaling = rope_scaling(metadata, arch)?;
    let epsilon = key("attention.layer_norm_rms_epsilon");
    if !metadata.contains_key(&epsilon) {
        return Err(Error::Invalid(format!("missing {epsilon}")));
    }
    let heads = read("attention.head_count", None)?;
    let width = read("embedding_length", None)?;
    let default = width
        .checked_div(heads)
        .ok_or_else(|| Error::Invalid("zero attention heads".into()))?;
    let head_dim = read("attention.key_length", Some(default))?;
    for (name, default_value) in [
        ("attention.value_length", default),
        ("attention.key_length_swa", head_dim),
        ("attention.value_length_swa", head_dim),
        ("rope.dimension_count", head_dim),
        ("rope.dimension_count_swa", head_dim),
    ] {
        if read(name, Some(default_value))? != head_dim {
            return Err(unsupported(format!(
                "nonstandard {}: Gemma needs equal K/V dimensions and full-head RoPE",
                key(name)
            )));
        }
    }
    let tokenizer = Tokenizer::from_metadata(metadata)?;
    let context_limit = read("context_length", None)?.min(options.context_length);
    let config = DenseConfig {
        vocabulary: tokenizer.vocabulary_size(),
        width,
        feed_forward: read("feed_forward_length", None)?,
        heads,
        head_dim,
        kv_heads: read("attention.head_count_kv", Some(heads))?,
        max_context: context_limit,
        rms_epsilon: float(metadata, &epsilon, 1e-6)?,
        rope_base: float(metadata, &key("rope.freq_base"), 10000.0)?,
    };
    config.validate()?;
    let mode = variant(metadata, arch, layers, config.rope_base)?;
    let has_post = arch != "gemma";
    let has_head_norm = arch == "gemma3";
    validate_active_vector_storage(&g, layers)?;
    let (id, template, decoded_weight_bytes) = details(&g, path, options)?;
    let mut used = BTreeSet::new();
    let token_embedding = matrix(
        &mut g,
        &mut used,
        "token_embd.weight",
        config.vocabulary,
        width,
    )?;
    let output_norm = vector(&mut g, &mut used, "output_norm.weight", width)?;
    let output = if has_head_norm && g.tensor("output.weight").is_some() {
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
    let mut blocks = Vec::with_capacity(layers);
    for i in 0..layers {
        let block = |name: &str| format!("blk.{i}.{name}.weight");
        let post_norm = if has_post {
            Some((
                vector(&mut g, &mut used, &block("post_attention_norm"), width)?,
                vector(&mut g, &mut used, &block("post_ffw_norm"), width)?,
            ))
        } else {
            None
        };
        let query_key_norm = if has_head_norm {
            Some((
                vector(&mut g, &mut used, &block("attn_q_norm"), head_dim)?,
                vector(&mut g, &mut used, &block("attn_k_norm"), head_dim)?,
            ))
        } else {
            None
        };
        blocks.push(GemmaLayer {
            attention_norm: vector(&mut g, &mut used, &block("attn_norm"), width)?,
            qkv: qkv(&mut g, &mut used, &config, i)?,
            query_key_norm,
            attention_output: matrix(
                &mut g,
                &mut used,
                &block("attn_output"),
                width,
                config.query_width()?,
            )?,
            feed_forward_norm: vector(&mut g, &mut used, &block("ffn_norm"), width)?,
            gate: matrix(
                &mut g,
                &mut used,
                &block("ffn_gate"),
                config.feed_forward,
                width,
            )?,
            up: matrix(
                &mut g,
                &mut used,
                &block("ffn_up"),
                config.feed_forward,
                width,
            )?,
            down: matrix(
                &mut g,
                &mut used,
                &block("ffn_down"),
                width,
                config.feed_forward,
            )?,
            post_norm,
        });
    }
    if let Some(t) = g.tensors().iter().find(|t| !used.contains(&t.name)) {
        return Err(unsupported(format!("unconsumed Gemma tensor {}", t.name)));
    }
    let gemma = GemmaModel::new_with_rope(
        config,
        mode,
        GemmaWeights {
            token_embedding,
            layers: blocks,
            output_norm,
            output,
        },
        scaling,
    )?;
    Ok(Model {
        runtime: Executor::Decoder(Arc::new(llama_model_runtime::Model::Gemma(gemma))),
        tokenizer,
        id,
        template,
        decoded_weight_bytes,
        context_limit,
        embedding_pooling: None,
    })
}
