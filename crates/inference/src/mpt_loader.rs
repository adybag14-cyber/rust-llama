//! Owned MPT GGUF admission for the frozen causal, nonflash CPU graph.
use crate::loader::{bias, details, float, matrix, require_causal, uint, unsupported, vector};
use crate::{Error, Executor, LoadOptions, Model, Result};
use llama_gguf::{GgufSet, Value};
use llama_model_runtime::{MptConfig, MptLayer, MptModel, MptWeights};
use llama_tokenizer::Tokenizer;
use std::{collections::BTreeSet, path::Path, sync::Arc};

fn optional_vector(
    g: &mut GgufSet,
    used: &mut BTreeSet<String>,
    name: &str,
    width: usize,
    active: bool,
) -> Result<Option<Vec<f32>>> {
    if active && g.tensor(name).is_some_and(|t| t.dtype.id() != 0) {
        return Err(unsupported(format!(
            "MPT active norm/bias/scale tensor {name} requires F32 storage"
        )));
    }
    bias(g, used, name, width)
}
fn active_vector(
    g: &mut GgufSet,
    used: &mut BTreeSet<String>,
    name: &str,
    width: usize,
) -> Result<Vec<f32>> {
    if g.tensor(name).is_some_and(|t| t.dtype.id() != 0) {
        return Err(unsupported(format!(
            "MPT active norm tensor {name} requires F32 storage"
        )));
    }
    vector(g, used, name, width)
}
pub(super) fn load(mut g: GgufSet, path: &Path, options: &LoadOptions) -> Result<Model> {
    let metadata = g.metadata();
    let tokenizer = Tokenizer::from_metadata(metadata)?;
    let layers = uint(metadata, "mpt.block_count", None)?;
    if layers == 0 || layers > 512 {
        return Err(Error::Invalid("layer count must be 1..=512".into()));
    }
    for key in [
        "mpt.attention.head_count",
        "mpt.attention.head_count_kv",
        "mpt.feed_forward_length",
    ] {
        if matches!(metadata.get(key), Some(Value::Array { .. })) {
            return Err(unsupported(format!("per-layer array {key}")));
        }
    }
    if !metadata.contains_key("mpt.attention.layer_norm_epsilon") {
        return Err(Error::Invalid(
            "missing mpt.attention.layer_norm_epsilon".into(),
        ));
    }
    let heads = uint(metadata, "mpt.attention.head_count", None)?;
    let train_context = uint(metadata, "mpt.context_length", None)?;
    let config = MptConfig {
        vocabulary: tokenizer.vocabulary_size(),
        width: uint(metadata, "mpt.embedding_length", None)?,
        feed_forward: uint(metadata, "mpt.feed_forward_length", None)?,
        heads,
        kv_heads: uint(metadata, "mpt.attention.head_count_kv", Some(heads))?,
        positions: train_context,
        max_context: train_context.min(options.context_length),
        norm_epsilon: float(metadata, "mpt.attention.layer_norm_epsilon", 1e-5)?,
        max_alibi_bias: float(metadata, "mpt.attention.max_alibi_bias", 0.0)?,
        clamp_qkv: float(metadata, "mpt.attention.clamp_kqv", 0.0)?,
    };
    config.validate()?;
    let output_width = uint(metadata, "mpt.embedding_length_out", Some(0))?;
    if output_width != 0 && output_width != config.width {
        return Err(unsupported(
            "MPT output embedding width differs from the model width",
        ));
    }
    for key in ["mpt.attention.key_length", "mpt.attention.value_length"] {
        if uint(metadata, key, Some(config.head_dim()?))? != config.head_dim()? {
            return Err(unsupported(format!("nonstandard {key}")));
        }
    }
    for key in [
        "mpt.attention.sliding_window",
        "mpt.expert_count",
        "mpt.expert_used_count",
        "mpt.expert_group_count",
        "mpt.pooling_type",
    ] {
        if uint(metadata, key, Some(0))? != 0 {
            return Err(unsupported(format!("nonzero {key}")));
        }
    }
    require_causal(metadata, "mpt", true)?;
    let (id, template, decoded_weight_bytes) = details(&g, path, options)?;
    let mut used = BTreeSet::new();
    let token_embedding = matrix(
        &mut g,
        &mut used,
        "token_embd.weight",
        config.vocabulary,
        config.width,
    )?;
    let position_embedding = if g.tensor("position_embd.weight").is_some() {
        Some(matrix(
            &mut g,
            &mut used,
            "position_embd.weight",
            config.positions,
            config.width,
        )?)
    } else {
        None
    };
    let output_norm = active_vector(&mut g, &mut used, "output_norm.weight", config.width)?;
    let output_norm_bias =
        optional_vector(&mut g, &mut used, "output_norm.bias", config.width, true)?;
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
    let mut weights = Vec::new();
    weights
        .try_reserve_exact(layers)
        .map_err(|_| Error::Invalid("MPT layer descriptor allocation".into()))?;
    for index in 0..layers {
        let key = |name: &str| format!("blk.{index}.{name}");
        let qnorm_active = g.tensor(&key("attn_q_norm.weight")).is_some();
        weights.push(MptLayer {
            attention_norm: active_vector(
                &mut g,
                &mut used,
                &key("attn_norm.weight"),
                config.width,
            )?,
            attention_norm_bias: optional_vector(
                &mut g,
                &mut used,
                &key("attn_norm.bias"),
                config.width,
                true,
            )?,
            qkv: matrix(
                &mut g,
                &mut used,
                &key("attn_qkv.weight"),
                config.qkv_width()?,
                config.width,
            )?,
            qkv_bias: optional_vector(
                &mut g,
                &mut used,
                &key("attn_qkv.bias"),
                config.qkv_width()?,
                true,
            )?,
            query_norm: optional_vector(
                &mut g,
                &mut used,
                &key("attn_q_norm.weight"),
                config.width,
                qnorm_active,
            )?,
            query_norm_bias: optional_vector(
                &mut g,
                &mut used,
                &key("attn_q_norm.bias"),
                config.width,
                qnorm_active,
            )?,
            key_norm: optional_vector(
                &mut g,
                &mut used,
                &key("attn_k_norm.weight"),
                config.width,
                qnorm_active,
            )?,
            key_norm_bias: optional_vector(
                &mut g,
                &mut used,
                &key("attn_k_norm.bias"),
                config.width,
                qnorm_active,
            )?,
            attention_output: matrix(
                &mut g,
                &mut used,
                &key("attn_output.weight"),
                config.width,
                config.width,
            )?,
            attention_output_bias: optional_vector(
                &mut g,
                &mut used,
                &key("attn_output.bias"),
                config.width,
                true,
            )?,
            feed_forward_norm: active_vector(
                &mut g,
                &mut used,
                &key("ffn_norm.weight"),
                config.width,
            )?,
            feed_forward_norm_bias: optional_vector(
                &mut g,
                &mut used,
                &key("ffn_norm.bias"),
                config.width,
                true,
            )?,
            up: matrix(
                &mut g,
                &mut used,
                &key("ffn_up.weight"),
                config.feed_forward,
                config.width,
            )?,
            up_bias: optional_vector(
                &mut g,
                &mut used,
                &key("ffn_up.bias"),
                config.feed_forward,
                true,
            )?,
            down: matrix(
                &mut g,
                &mut used,
                &key("ffn_down.weight"),
                config.width,
                config.feed_forward,
            )?,
            down_bias: optional_vector(
                &mut g,
                &mut used,
                &key("ffn_down.bias"),
                config.width,
                true,
            )?,
            activation_scales: optional_vector(
                &mut g,
                &mut used,
                &key("ffn.act.scales"),
                config.feed_forward,
                true,
            )?,
        });
    }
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
    let model = MptModel::new(
        config,
        MptWeights {
            token_embedding,
            position_embedding,
            layers: weights,
            output_norm,
            output_norm_bias,
            output,
        },
    )?;
    Ok(Model {
        runtime: Executor::Decoder(Arc::new(llama_model_runtime::Model::Mpt(model))),
        tokenizer,
        id,
        template,
        decoded_weight_bytes,
        context_limit: train_context.min(options.context_length),
        embedding_pooling: None,
    })
}
