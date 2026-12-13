//! GGUF Domyn Edge, from upstream 4a32c88f. Array flags are not periods.
use crate::{
    Error, Executor, LoadOptions, Model, Result,
    dense_loader::{qkv, validate_active_vector_storage},
    loader::{details, float, matrix, require_causal, rope_scaling, uint, unsupported, vector},
};
use llama_gguf::{GgufSet, Value};
use llama_model_runtime::{
    DenseConfig, DomynEdgeConfig, DomynEdgeLayer, DomynEdgeModel, DomynEdgeWeights,
};
use llama_tokenizer::Tokenizer;
use std::{collections::BTreeSet, path::Path, sync::Arc};

pub(super) fn load(mut g: GgufSet, path: &Path, options: &LoadOptions) -> Result<Model> {
    let metadata = g.metadata();
    const ARCH: &str = "domynedge";
    let key = |s: &str| format!("{ARCH}.{s}");
    let read = |s: &str, default| uint(metadata, &key(s), default);
    let layers = read("block_count", None)?;
    if !(1..=512).contains(&layers) {
        return Err(Error::Invalid(
            "Domyn Edge layers must be in 1..=512".into(),
        ));
    }
    for name in ["expert_count", "expert_used_count", "pooling_type"] {
        if read(name, Some(0))? != 0 {
            return Err(unsupported(format!("nonzero {}", key(name))));
        }
    }
    require_causal(metadata, ARCH, true)?;
    let scaling = rope_scaling(metadata, ARCH)?;
    let flags = |field: &str| -> Result<Vec<bool>> {
        match metadata.get(&key(field)) {
            Some(Value::Array {
                element_type: 7,
                values,
            }) if values.len() == layers => values
                .iter()
                .map(|v| match v {
                    Value::Bool(flag) => Ok(*flag),
                    _ => Err(Error::Invalid(format!("invalid {} flag", key(field)))),
                })
                .collect(),
            _ => Err(Error::Invalid(format!(
                "{} needs one BOOL per layer",
                key(field)
            ))),
        }
    };
    let heads = read("attention.head_count", None)?;
    let width = read("embedding_length", None)?;
    let default = width
        .checked_div(heads)
        .ok_or_else(|| Error::Invalid("zero attention heads".into()))?;
    let head_dim = read("attention.key_length", Some(default))?;
    let local_head_dim = read("attention.key_length_swa", Some(head_dim))?;
    if read("attention.value_length", Some(default))? != head_dim
        || read("attention.value_length_swa", Some(head_dim))? != local_head_dim
    {
        return Err(unsupported(
            "Domyn Edge requires equal K and V head dimensions per attention type",
        ));
    }
    let epsilon = key("attention.layer_norm_rms_epsilon");
    if !metadata.contains_key(&epsilon) {
        return Err(Error::Invalid(format!("missing {epsilon}")));
    }
    let tokenizer = Tokenizer::from_metadata(metadata)?;
    let vocabulary = tokenizer.vocabulary_size();
    if read("vocab_size", Some(vocabulary))? != vocabulary {
        return Err(Error::Invalid("Domyn vocabulary length mismatch".into()));
    }
    let context_limit = read("context_length", None)?.min(options.context_length);
    let global = DenseConfig {
        vocabulary,
        width,
        heads,
        head_dim,
        kv_heads: read("attention.head_count_kv", Some(heads))?,
        feed_forward: read("feed_forward_length", None)?,
        max_context: context_limit,
        rms_epsilon: float(metadata, &epsilon, 1e-6)?,
        rope_base: float(metadata, &key("rope.freq_base"), 10000.)?,
    };
    let policy = DomynEdgeConfig {
        global,
        local_head_dim,
        global_rotation: read("rope.dimension_count", Some(head_dim))?,
        local_rotation: read("rope.dimension_count_swa", None)?,
        window: read("attention.sliding_window", None)?,
        local: flags("attention.sliding_window_pattern")?,
        rotate: flags("attention.rope_pattern")?,
    };
    policy.validate()?;
    validate_active_vector_storage(&g, layers)?;
    let (id, template, decoded_weight_bytes) = details(&g, path, options)?;
    let mut used = BTreeSet::new();
    let token_embedding = matrix(&mut g, &mut used, "token_embd.weight", vocabulary, width)?;
    let output_norm = vector(&mut g, &mut used, "output_norm.weight", width)?;
    let output = if g.tensor("output.weight").is_some() {
        Some(matrix(
            &mut g,
            &mut used,
            "output.weight",
            vocabulary,
            width,
        )?)
    } else {
        None
    };
    let mut blocks = Vec::with_capacity(layers);
    for i in 0..layers {
        let block = |name: &str| format!("blk.{i}.{name}.weight");
        let c = policy.layer(i)?;
        blocks.push(DomynEdgeLayer {
            attention_norm: vector(&mut g, &mut used, &block("attn_norm"), width)?,
            qkv: qkv(&mut g, &mut used, &c, i)?,
            key_norm: vector(&mut g, &mut used, &block("attn_k_norm"), c.head_dim)?,
            attention_output: matrix(
                &mut g,
                &mut used,
                &block("attn_output"),
                width,
                c.query_width()?,
            )?,
            post_attention_norm: vector(&mut g, &mut used, &block("post_attention_norm"), width)?,
            feed_forward_norm: vector(&mut g, &mut used, &block("ffn_norm"), width)?,
            gate: matrix(&mut g, &mut used, &block("ffn_gate"), c.feed_forward, width)?,
            up: matrix(&mut g, &mut used, &block("ffn_up"), c.feed_forward, width)?,
            down: matrix(&mut g, &mut used, &block("ffn_down"), width, c.feed_forward)?,
            post_ffn_norm: vector(&mut g, &mut used, &block("post_ffw_norm"), width)?,
        });
    }
    if let Some(t) = g.tensors().iter().find(|t| !used.contains(&t.name)) {
        return Err(unsupported(format!(
            "unconsumed Domyn Edge tensor {}",
            t.name
        )));
    }
    let model = DomynEdgeModel::new(
        policy,
        DomynEdgeWeights {
            token_embedding,
            layers: blocks,
            output_norm,
            output,
        },
        scaling,
    )?;
    Ok(Model {
        runtime: Executor::Decoder(Arc::new(llama_model_runtime::Model::DomynEdge(Box::new(
            model,
        )))),
        tokenizer,
        id,
        template,
        decoded_weight_bytes,
        context_limit,
        embedding_pooling: None,
    })
}
