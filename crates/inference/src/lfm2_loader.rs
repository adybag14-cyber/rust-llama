//! Causal language models only. ColBERT, decision heads and centred
//! noncausal convolutions require a different output/memory contract.
use crate::{
    Error, Executor, LoadOptions, Model, Result,
    dense_loader::qkv,
    loader::{details, float, matrix, require_causal, uint, unsupported, vector},
    mamba_loader::scalar_matrix,
    moe_loader::expert_stack,
};
use llama_gguf::{GgufSet, Value};
use llama_model_runtime::{
    Expert, Lfm2Config, Lfm2Layer, Lfm2Model, Lfm2Weights,
    dense::DenseConfig,
    lfm2::{Attention, FeedForward, Gating, Mixer, Routing, ShortConv},
};
use llama_tokenizer::Tokenizer;
use std::{collections::BTreeSet, path::Path, sync::Arc};

fn kv_layout(g: &GgufSet, key: &str, count: usize) -> Result<(usize, Vec<bool>)> {
    let bad = || Error::Invalid(format!("{key} must list {count} nonnegative head counts"));
    let Some(Value::Array {
        element_type,
        values,
    }) = g.metadata().get(key)
    else {
        return Err(bad());
    };
    if values.len() != count {
        return Err(bad());
    }
    let mut heads = 0usize;
    let mut recurrent = Vec::with_capacity(count);
    for v in values {
        let n = match (element_type, v) {
            (4, Value::U32(x)) => *x as usize,
            (5, Value::I32(x)) => usize::try_from(*x).map_err(|_| bad())?,
            _ => return Err(bad()),
        };
        if n != 0 {
            if heads != 0 && heads != n {
                return Err(unsupported("LFM2 with variable nonzero KV head count"));
            }
            heads = n;
        }
        recurrent.push(n == 0);
    }
    if heads == 0 || !recurrent.contains(&true) {
        return Err(unsupported("non-hybrid LFM2"));
    }
    Ok((heads, recurrent))
}

fn load_ffn(
    g: &mut GgufSet,
    used: &mut BTreeSet<String>,
    i: usize,
    c: &Lfm2Config,
) -> Result<FeedForward> {
    let w = c.dense.width;
    let name = |key: &str| format!("blk.{i}.ffn_{key}.weight");
    let Some(r) = c.routing.filter(|r| i >= r.dense_layers) else {
        let n = c.dense.feed_forward;
        return Ok(FeedForward::Dense(Expert {
            gate: matrix(g, used, &name("gate"), n, w)?,
            up: matrix(g, used, &name("up"), n, w)?,
            down: matrix(g, used, &name("down"), w, n)?,
        }));
    };
    let gate = expert_stack::<1>(g, used, &name("gate_exps"), r.experts, r.hidden, w)?;
    let up = expert_stack::<1>(g, used, &name("up_exps"), r.experts, r.hidden, w)?;
    let down = expert_stack::<1>(g, used, &name("down_exps"), r.experts, w, r.hidden)?;
    let experts = gate
        .into_iter()
        .zip(up)
        .zip(down)
        .map(|((gate, up), down)| Expert { gate, up, down })
        .collect();
    Ok(FeedForward::Routed {
        router: matrix(g, used, &name("gate_inp"), r.experts, w)?,
        selection_bias: vector(g, used, &format!("blk.{i}.exp_probs_b.bias"), r.experts)?,
        experts,
    })
}

pub(super) fn load(mut g: GgufSet, path: &Path, options: &LoadOptions) -> Result<Model> {
    let m = g.metadata();
    let arch = m
        .get("general.architecture")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::Invalid("missing architecture".into()))?;
    let name = |key: &str| format!("{arch}.{key}");
    let read = |key: &str, default| uint(m, &name(key), default);
    require_causal(m, arch, true)?;
    let count = read("block_count", None)?;
    if !(2..=512).contains(&count) {
        return Err(Error::Invalid("LFM2 layer count must be 2..=512".into()));
    }
    for key in [
        "decision_block_count",
        "expert_group_count",
        "expert_group_used_count",
        "attention.sliding_window",
    ] {
        if read(key, Some(0))? != 0 {
            return Err(unsupported(format!("nonzero {}", name(key))));
        }
    }
    let prefix = format!("{arch}.");
    for key in m.keys().filter_map(|k| k.strip_prefix(&prefix)) {
        if key.starts_with("rope.scaling.")
            || matches!(
                key,
                "attention.scale"
                    | "attention.logit_softcapping"
                    | "final_logit_softcapping"
                    | "expert_weights_norm"
                    | "expert_group_scale"
                    | "rope.dimension_sections"
            )
        {
            return Err(unsupported(format!(
                "LFM2 scaling or routing {}",
                name(key)
            )));
        }
    }
    let w = read("embedding_length", None)?;
    let heads = read("attention.head_count", None)?;
    if heads == 0 || !w.is_multiple_of(heads) {
        return Err(Error::Invalid("LFM2 attention head geometry".into()));
    }
    let head_dim = w / heads;
    for key in [
        "attention.key_length",
        "attention.value_length",
        "rope.dimension_count",
    ] {
        if read(key, Some(head_dim))? != head_dim {
            return Err(unsupported(format!("nonstandard {}", name(key))));
        }
    }
    let (kv_heads, recurrent) = kv_layout(&g, &name("attention.head_count_kv"), count)?;
    let eps = name("attention.layer_norm_rms_epsilon");
    if !m.contains_key(&eps) {
        return Err(Error::Invalid(format!("missing {eps}")));
    }
    let routing = if arch == "lfm2moe" {
        let dense_layers = read("leading_dense_block_count", Some(0))?;
        if dense_layers >= count {
            return Err(Error::Invalid("no LFM2 expert layers".into()));
        }
        Some(Routing {
            dense_layers,
            experts: read("expert_count", None)?,
            used: read("expert_used_count", None)?,
            hidden: read("expert_feed_forward_length", None)?,
            // Both supported LFM2-MoE loaders read gating and dense lead,
            // but unlike other MoEs do not consume expert_weights_scale.
            gating: match read("expert_gating_func", None)? {
                1 => Gating::Softmax,
                2 => Gating::Sigmoid,
                _ => return Err(unsupported("LFM2 expert gating function")),
            },
        })
    } else {
        for key in ["expert_count", "expert_used_count", "expert_gating_func"] {
            if read(key, Some(0))? != 0 {
                return Err(unsupported(format!("dense LFM2 with {key}")));
            }
        }
        None
    };
    let tokenizer = Tokenizer::from_metadata(m)?;
    if read("vocab_size", Some(tokenizer.vocabulary_size()))? != tokenizer.vocabulary_size() {
        return Err(Error::Invalid("LFM2 vocabulary size mismatch".into()));
    }
    let c = Lfm2Config {
        dense: DenseConfig {
            vocabulary: tokenizer.vocabulary_size(),
            width: w,
            heads,
            kv_heads,
            head_dim,
            feed_forward: read("feed_forward_length", None)?,
            max_context: read("context_length", None)?.min(options.context_length),
            rms_epsilon: float(m, &eps, 1e-6)?,
            rope_base: float(m, &name("rope.freq_base"), 10000.)?,
        },
        kernel: read("shortconv.l_cache", None)?,
        routing,
    };
    c.validate()?;
    let d = &c.dense;
    let (id, template, decoded_weight_bytes) = details(&g, path, options)?;
    let mut used = BTreeSet::new();
    let token_embedding = matrix(&mut g, &mut used, "token_embd.weight", d.vocabulary, w)?;
    let output_norm = vector(&mut g, &mut used, "token_embd_norm.weight", w)?;
    let output = if g.tensor("output.weight").is_some() {
        Some(matrix(&mut g, &mut used, "output.weight", d.vocabulary, w)?)
    } else {
        None
    };
    let mut layers = Vec::with_capacity(count);
    for (i, conv) in recurrent.into_iter().enumerate() {
        let wt = |key: &str| format!("blk.{i}.{key}.weight");
        let mixer = if conv {
            Mixer::Conv(Box::new(ShortConv {
                input: matrix(&mut g, &mut used, &wt("shortconv.in_proj"), 3 * w, w)?,
                kernel: scalar_matrix(&mut g, &mut used, &wt("shortconv.conv"), w, c.kernel)?,
                output: matrix(&mut g, &mut used, &wt("shortconv.out_proj"), w, w)?,
            }))
        } else {
            Mixer::Full(Box::new(Attention {
                qkv: qkv(&mut g, &mut used, d, i)?,
                query_norm: vector(&mut g, &mut used, &wt("attn_q_norm"), head_dim)?,
                key_norm: vector(&mut g, &mut used, &wt("attn_k_norm"), head_dim)?,
                output: matrix(&mut g, &mut used, &wt("attn_output"), w, w)?,
            }))
        };
        layers.push(Lfm2Layer {
            input_norm: vector(&mut g, &mut used, &wt("attn_norm"), w)?,
            mixer,
            post_norm: vector(&mut g, &mut used, &wt("ffn_norm"), w)?,
            ffn: load_ffn(&mut g, &mut used, i, &c)?,
        });
    }
    if let Some(t) = g.tensors().iter().find(|t| !used.contains(&t.name)) {
        return Err(unsupported(format!("unconsumed LFM2 tensor {}", t.name)));
    }
    let context_limit = d.max_context;
    let model = Lfm2Model::new(
        c,
        Lfm2Weights {
            token_embedding,
            output_norm,
            output,
            layers,
        },
    )?;
    Ok(Model {
        runtime: Executor::Decoder(Arc::new(llama_model_runtime::Model::Lfm2(model))),
        tokenizer,
        id,
        template,
        decoded_weight_bytes,
        context_limit,
        embedding_pooling: None,
    })
}
