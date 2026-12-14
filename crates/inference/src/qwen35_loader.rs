//! Dense text-only Qwen3.5 GGUF loading. No MTP, visual input, experts or per-layer head counts.
use crate::loader::{details, float, matrix, require_causal, uint, unsupported, vector};
use crate::mamba_loader::scalar_matrix;
use crate::{Error, Executor, LoadOptions, Model, Result};
use llama_gguf::{GgufSet, Value};
use llama_model_runtime::{
    Qwen3Config, Qwen35Config, Qwen35Layer, Qwen35Model, Qwen35Weights,
    qwen35::{DeltaAttention, FullAttention, Mixer},
};
use llama_tokenizer::Tokenizer;
use std::{collections::BTreeSet, path::Path, sync::Arc};

fn recurrent_layers(g: &GgufSet, count: usize) -> Result<Vec<bool>> {
    let m = g.metadata();
    let key = "qwen35.attention.recurrent_layers";
    if let Some(v) = m.get(key) {
        let bad = || Error::Invalid(format!("expected {count} boolean flags for {key}"));
        let Value::Array {
            element_type: 7,
            values,
        } = v
        else {
            return Err(bad());
        };
        if values.len() != count {
            return Err(bad());
        }
        return values
            .iter()
            .map(|v| match v {
                Value::Bool(b) => Ok(*b),
                _ => Err(bad()),
            })
            .collect();
    }
    let interval = uint(m, "qwen35.full_attention_interval", Some(4))?;
    if interval == 0 {
        return Err(Error::Invalid("zero full attention interval".into()));
    }
    Ok((1..=count).map(|i| i % interval != 0).collect())
}

fn check_rotary(g: &GgufSet, rotary_width: usize) -> Result<()> {
    let bad = || Error::Invalid("Qwen3.5 requires four valid interleaved RoPE sections".into());
    let Some(Value::Array {
        element_type: 5,
        values,
    }) = g.metadata().get("qwen35.rope.dimension_sections")
    else {
        return Err(bad());
    };
    if values.len() != 4 {
        return Err(bad());
    }
    let mut n = 0usize;
    for (index, section) in values.iter().enumerate() {
        let Value::I32(v) = section else {
            return Err(bad());
        };
        if *v < 0 || (index == 3 && *v != 0) {
            return Err(bad());
        }
        n = n.checked_add(*v as usize).ok_or_else(bad)?;
    }
    if n != rotary_width / 2 {
        return Err(bad());
    }
    Ok(())
}

pub(super) fn load(mut g: GgufSet, path: &Path, options: &LoadOptions) -> Result<Model> {
    let m = g.metadata();
    require_causal(m, "qwen35", true)?;
    let count = uint(m, "qwen35.block_count", None)?;
    if !(2..=512).contains(&count) {
        return Err(Error::Invalid("Qwen3.5 layer count must be 2..=512".into()));
    }
    for key in [
        "qwen35.expert_count",
        "qwen35.expert_used_count",
        "qwen35.attention.sliding_window",
    ] {
        if uint(m, key, Some(0))? != 0 {
            return Err(unsupported(format!("nonzero {key}")));
        }
    }
    for key in m.keys() {
        if key.starts_with("qwen35.rope.scaling.")
            || matches!(
                key.as_str(),
                "qwen35.attention.scale"
                    | "qwen35.attention.logit_softcapping"
                    | "qwen35.final_logit_softcapping"
            )
        {
            return Err(unsupported(format!("unsupported Qwen3.5 scaling {key}")));
        }
    }
    let eps = "qwen35.attention.layer_norm_rms_epsilon";
    if !m.contains_key(eps) {
        return Err(Error::Invalid(format!("missing {eps}")));
    }
    let tokenizer = Tokenizer::from_metadata(m)?;
    let c = Qwen35Config {
        dense: Qwen3Config {
            vocabulary: tokenizer.vocabulary_size(),
            width: uint(m, "qwen35.embedding_length", None)?,
            feed_forward: uint(m, "qwen35.feed_forward_length", None)?,
            heads: uint(m, "qwen35.attention.head_count", None)?,
            head_dim: uint(m, "qwen35.attention.key_length", None)?,
            kv_heads: uint(m, "qwen35.attention.head_count_kv", None)?,
            max_context: uint(m, "qwen35.context_length", None)?.min(options.context_length),
            rms_epsilon: float(m, eps, 1e-6)?,
            rope_base: float(m, "qwen35.rope.freq_base", 10000.)?,
        },
        rotary_width: uint(m, "qwen35.rope.dimension_count", None)?,
        kernel: uint(m, "qwen35.ssm.conv_kernel", None)?,
        state_size: uint(m, "qwen35.ssm.state_size", None)?,
        key_heads: uint(m, "qwen35.ssm.group_count", None)?,
        value_heads: uint(m, "qwen35.ssm.time_step_rank", None)?,
        inner: uint(m, "qwen35.ssm.inner_size", None)?,
    };
    c.validate()?;
    let d = &c.dense;
    if uint(m, "qwen35.attention.value_length", Some(d.head_dim))? != d.head_dim {
        return Err(unsupported("unequal Qwen3.5 key/value dimensions"));
    }
    check_rotary(&g, c.rotary_width)?;
    let recurrent = recurrent_layers(&g, count)?;
    crate::dense_loader::validate_active_vector_storage(&g, count)?;
    for (i, delta) in recurrent.iter().enumerate() {
        if *delta {
            for name in ["ssm_dt.bias", "ssm_a", "ssm_norm.weight"] {
                crate::dense_loader::require_f32_if_present(&g, &format!("blk.{i}.{name}"))?;
            }
        }
    }
    let (id, template, decoded_weight_bytes) = details(&g, path, options)?;
    let mut used = BTreeSet::new();
    let token_embedding = matrix(
        &mut g,
        &mut used,
        "token_embd.weight",
        d.vocabulary,
        d.width,
    )?;
    let output_norm = vector(&mut g, &mut used, "output_norm.weight", d.width)?;
    let output = if g.tensor("output.weight").is_some() {
        Some(matrix(
            &mut g,
            &mut used,
            "output.weight",
            d.vocabulary,
            d.width,
        )?)
    } else {
        None
    };
    let mut layers = Vec::with_capacity(count);
    for (i, delta) in recurrent.into_iter().enumerate() {
        let key = |name: &str| format!("blk.{i}.{name}");
        let mixer = if delta {
            Mixer::Delta(DeltaAttention {
                qkv: matrix(
                    &mut g,
                    &mut used,
                    &key("attn_qkv.weight"),
                    c.channels()?,
                    d.width,
                )?,
                gate: matrix(
                    &mut g,
                    &mut used,
                    &key("attn_gate.weight"),
                    c.inner,
                    d.width,
                )?,
                convolution: scalar_matrix(
                    &mut g,
                    &mut used,
                    &key("ssm_conv1d.weight"),
                    c.channels()?,
                    c.kernel,
                )?,
                beta: matrix(
                    &mut g,
                    &mut used,
                    &key("ssm_beta.weight"),
                    c.value_heads,
                    d.width,
                )?,
                alpha: matrix(
                    &mut g,
                    &mut used,
                    &key("ssm_alpha.weight"),
                    c.value_heads,
                    d.width,
                )?,
                dt_bias: vector(&mut g, &mut used, &key("ssm_dt.bias"), c.value_heads)?,
                a: vector(&mut g, &mut used, &key("ssm_a"), c.value_heads)?,
                norm: vector(&mut g, &mut used, &key("ssm_norm.weight"), c.state_size)?,
                output: matrix(&mut g, &mut used, &key("ssm_out.weight"), d.width, c.inner)?,
            })
        } else {
            Mixer::Full(FullAttention {
                query_gate: matrix(
                    &mut g,
                    &mut used,
                    &key("attn_q.weight"),
                    c.gated_query_width()?,
                    d.width,
                )?,
                key: matrix(
                    &mut g,
                    &mut used,
                    &key("attn_k.weight"),
                    d.kv_width()?,
                    d.width,
                )?,
                value: matrix(
                    &mut g,
                    &mut used,
                    &key("attn_v.weight"),
                    d.kv_width()?,
                    d.width,
                )?,
                output: matrix(
                    &mut g,
                    &mut used,
                    &key("attn_output.weight"),
                    d.width,
                    d.query_width()?,
                )?,
                query_norm: vector(&mut g, &mut used, &key("attn_q_norm.weight"), d.head_dim)?,
                key_norm: vector(&mut g, &mut used, &key("attn_k_norm.weight"), d.head_dim)?,
            })
        };
        layers.push(Qwen35Layer {
            input_norm: vector(&mut g, &mut used, &key("attn_norm.weight"), d.width)?,
            mixer,
            post_norm: vector(
                &mut g,
                &mut used,
                &key("post_attention_norm.weight"),
                d.width,
            )?,
            gate: matrix(
                &mut g,
                &mut used,
                &key("ffn_gate.weight"),
                d.feed_forward,
                d.width,
            )?,
            up: matrix(
                &mut g,
                &mut used,
                &key("ffn_up.weight"),
                d.feed_forward,
                d.width,
            )?,
            down: matrix(
                &mut g,
                &mut used,
                &key("ffn_down.weight"),
                d.width,
                d.feed_forward,
            )?,
        });
    }
    if let Some(t) = g.tensors().iter().find(|t| !used.contains(&t.name)) {
        return Err(unsupported(format!("unconsumed Qwen3.5 tensor {}", t.name)));
    }
    let context_limit = d.max_context;
    let model = Qwen35Model::new(
        c,
        Qwen35Weights {
            token_embedding,
            output_norm,
            output,
            layers,
        },
    )?;
    Ok(Model {
        runtime: Executor::Decoder(Arc::new(llama_model_runtime::Model::Qwen35(model))),
        tokenizer,
        id,
        template,
        decoded_weight_bytes,
        context_limit,
        embedding_pooling: None,
    })
}
