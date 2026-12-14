//! Native dense Qwen3 GGUF graph loading.
use crate::loader::{
    details, float, matrix, require_causal, rope_scaling, uint, unsupported, vector,
};
use crate::{Error, Executor, LoadOptions, Model, Result};
use llama_gguf::{GgufSet, Value};
use llama_model_runtime::{Qwen3Config, Qwen3Layer, Qwen3Model, Qwen3Weights};
use llama_tokenizer::Tokenizer;
use std::{collections::BTreeSet, path::Path, sync::Arc};

use crate::dense_loader::{qkv, validate_active_vector_storage};

pub(super) fn load(mut g: GgufSet, path: &Path, options: &LoadOptions) -> Result<Model> {
    let metadata = g.metadata();
    let arch = metadata
        .get("general.architecture")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::Invalid("missing architecture".into()))?;
    let field = |key: &str| format!("{arch}.{key}");
    let layout = crate::qwen_vl_loader::Layout::read(&g, arch)?;
    match metadata.get("general.type") {
        None => {}
        Some(Value::String(kind)) if kind == "model" => {}
        Some(Value::String(kind)) => return Err(unsupported(format!("GGUF general.type={kind}"))),
        Some(_) => return Err(Error::Invalid("general.type must be a string".into())),
    }
    let tokenizer = Tokenizer::from_metadata(metadata)?;
    let layers = uint(metadata, &field("block_count"), None)?;
    if layers == 0 || layers > 512 {
        return Err(Error::Invalid("layer count must be 1..=512".into()));
    }
    let train_context = uint(metadata, &field("context_length"), None)?;
    if !metadata.contains_key(&field("attention.layer_norm_rms_epsilon")) {
        return Err(Error::Invalid(format!(
            "missing {arch}.attention.layer_norm_rms_epsilon"
        )));
    }
    for key in [
        &field("attention.head_count"),
        &field("attention.head_count_kv"),
        &field("feed_forward_length"),
    ] {
        if matches!(metadata.get(key), Some(Value::Array { .. })) {
            return Err(unsupported(format!("per-layer array {key}")));
        }
    }
    let heads = uint(metadata, &field("attention.head_count"), None)?;
    let width = uint(metadata, &field("embedding_length"), None)?;
    let default_head = width
        .checked_div(heads)
        .ok_or_else(|| Error::Invalid("qwen3 attention head count must be positive".into()))?;
    let key_length = uint(metadata, &field("attention.key_length"), Some(default_head))?;
    let value_length = uint(
        metadata,
        &field("attention.value_length"),
        Some(default_head),
    )?;
    let config = Qwen3Config {
        vocabulary: tokenizer.vocabulary_size(),
        width,
        feed_forward: uint(metadata, &field("feed_forward_length"), None)?,
        heads,
        head_dim: key_length,
        kv_heads: uint(metadata, &field("attention.head_count_kv"), Some(heads))?,
        max_context: train_context.min(options.context_length),
        rms_epsilon: float(metadata, &field("attention.layer_norm_rms_epsilon"), 1e-5)?,
        rope_base: float(metadata, &field("rope.freq_base"), 10000.)?,
    };
    config.validate()?;
    let head_dim = config.head_dim()?;
    let query_width = config.query_width()?;
    if value_length != head_dim {
        return Err(unsupported(
            "Qwen3 requires equal key and value head lengths",
        ));
    }
    if uint(metadata, &field("rope.dimension_count"), Some(head_dim))? != head_dim {
        return Err(unsupported("Qwen3 requires full-head NeoX RoPE"));
    }
    for key in [
        &field("attention.sliding_window"),
        &field("expert_count"),
        &field("expert_used_count"),
    ] {
        if uint(metadata, key, Some(0))? != 0 {
            return Err(unsupported(format!("nonzero {key}")));
        }
    }
    require_causal(metadata, arch, true)?;
    let scaling = rope_scaling(metadata, arch)?;
    for tensor in g.tensors() {
        if tensor.name.starts_with("cls.")
            || tensor.name.starts_with("dense_2.")
            || tensor.name == "output.bias"
        {
            return Err(unsupported(format!(
                "Qwen3 LM slice does not execute {}",
                tensor.name
            )));
        }
    }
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
    let output_norm = vector(&mut g, &mut used, "output_norm.weight", config.width)?;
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
        let qkv = qkv(&mut g, &mut used, &config, index)?;
        weights.push(Qwen3Layer {
            attention_norm: vector(&mut g, &mut used, &key("attn_norm.weight"), config.width)?,
            qkv,
            attention_output: matrix(
                &mut g,
                &mut used,
                &key("attn_output.weight"),
                config.width,
                query_width,
            )?,
            query_norm: vector(&mut g, &mut used, &key("attn_q_norm.weight"), head_dim)?,
            key_norm: vector(&mut g, &mut used, &key("attn_k_norm.weight"), head_dim)?,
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
    let model = Qwen3Model::new_with_rope(
        config,
        Qwen3Weights {
            token_embedding,
            layers: weights,
            output_norm,
            output,
        },
        scaling,
    )?;
    Ok(Model {
        runtime: Executor::Decoder(Arc::new(
            layout.bind(llama_model_runtime::Model::Qwen3(model))?,
        )),
        tokenizer,
        id,
        template,
        decoded_weight_bytes,
        context_limit: train_context.min(options.context_length),
        embedding_pooling: None,
    })
}
