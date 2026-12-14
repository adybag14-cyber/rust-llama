//! Hybrid Qwen3.5, Qwen3.5-MoE and Qwen3-Next text GGUF loading.
use crate::loader::{details, float, matrix, require_causal, uint, unsupported, vector};
use crate::mamba_loader::scalar_matrix;
use crate::{Error, Executor, LoadOptions, Model, Result};
use llama_gguf::{GgufSet, Value};
use llama_model_runtime::{
    Expert, Qwen3Config, Qwen35Config, Qwen35Layer, Qwen35Model, Qwen35Weights, SharedExpert,
    qwen35::{
        DeltaAttention, DeltaInput, Family, FeedForward, FullAttention, Mixer, Rates, Routing,
    },
};
use llama_tokenizer::Tokenizer;
use std::{collections::BTreeSet, path::Path, sync::Arc};

fn recurrent_layers(g: &GgufSet, arch: &str, count: usize) -> Result<Vec<bool>> {
    let m = g.metadata();
    let key = format!("{arch}.attention.recurrent_layers");
    if let Some(v) = m.get(&key) {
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
    let interval = uint(m, &format!("{arch}.full_attention_interval"), Some(4))?;
    if interval == 0 {
        return Err(Error::Invalid("zero full attention interval".into()));
    }
    Ok((1..=count).map(|i| i % interval != 0).collect())
}

fn check_rotary(g: &GgufSet, arch: &str, rotary_width: usize) -> Result<()> {
    let bad = || Error::Invalid("Qwen3.5 requires four valid interleaved RoPE sections".into());
    let Some(Value::Array {
        element_type: 5,
        values,
    }) = g.metadata().get(&format!("{arch}.rope.dimension_sections"))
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

fn load_ffn(
    g: &mut GgufSet,
    used: &mut BTreeSet<String>,
    i: usize,
    c: &Qwen35Config,
) -> Result<FeedForward> {
    let w = c.dense.width;
    let name = |key: &str| format!("blk.{i}.ffn_{key}.weight");
    let Some(r) = c.family.routing() else {
        let n = c.dense.feed_forward;
        return Ok(FeedForward::Dense(Expert {
            gate: matrix(g, used, &name("gate"), n, w)?,
            up: matrix(g, used, &name("up"), n, w)?,
            down: matrix(g, used, &name("down"), w, n)?,
        }));
    };
    use crate::moe_loader::expert_stack;
    let n = r.expert_width;
    let count = r.experts;
    let combined = name("gate_up_exps");
    let (gates, ups) = if g.tensor(&combined).is_some() {
        let mut panels = expert_stack::<2>(g, used, &combined, count, n, w)?.into_iter();
        let mut next = || {
            panels
                .next()
                .ok_or_else(|| Error::Invalid("incomplete hybrid gate/up pair".into()))
        };
        let mut gates = Vec::with_capacity(count);
        let mut ups = Vec::with_capacity(count);
        for _ in 0..count {
            gates.push(next()?);
            ups.push(next()?);
        }
        (gates, ups)
    } else {
        (
            expert_stack::<1>(g, used, &name("gate_exps"), count, n, w)?,
            expert_stack::<1>(g, used, &name("up_exps"), count, n, w)?,
        )
    };
    let downs = expert_stack::<1>(g, used, &name("down_exps"), count, w, n)?;
    let experts = gates
        .into_iter()
        .zip(ups)
        .zip(downs)
        .map(|((gate, up), down)| Expert { gate, up, down })
        .collect();
    let shared = Box::new(SharedExpert {
        router: matrix(g, used, &name("gate_inp_shexp"), 1, w)?,
        expert: Expert {
            gate: matrix(g, used, &name("gate_shexp"), r.shared_width, w)?,
            up: matrix(g, used, &name("up_shexp"), r.shared_width, w)?,
            down: matrix(g, used, &name("down_shexp"), w, r.shared_width)?,
        },
    });
    Ok(FeedForward::Routed {
        router: matrix(g, used, &name("gate_inp"), r.experts, w)?,
        experts,
        shared,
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
        return Err(Error::Invalid("hybrid layer count must be 2..=512".into()));
    }
    for key in [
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
                    | "expert_group_scale"
                    | "expert_weights_norm"
                    | "expert_gating_func"
            )
        {
            return Err(unsupported(format!(
                "hybrid scaling or routing {}",
                name(key)
            )));
        }
    }
    let eps = name("attention.layer_norm_rms_epsilon");
    if !m.contains_key(&eps) {
        return Err(Error::Invalid(format!("missing {eps}")));
    }
    let experts = read("expert_count", Some(0))?;
    let used = read("expert_used_count", Some(0))?;
    let ffn = read("feed_forward_length", Some(0))?;
    let family = match arch {
        "qwen35" if experts == 0 && used == 0 => Family::Dense,
        "qwen35moe" | "qwen3next" => {
            let scale = float(m, &name("expert_weights_scale"), 1.)?;
            if scale != 1.0 && scale != 0.0 {
                return Err(unsupported("hybrid expert weight rescaling"));
            }
            let hidden = read("expert_feed_forward_length", Some(0))?;
            let shared = read("expert_shared_feed_forward_length", Some(0))?;
            let r = Routing {
                experts,
                used,
                expert_width: if hidden == 0 {
                    ffn.checked_div(used)
                        .ok_or_else(|| Error::Invalid("zero used experts".into()))?
                } else {
                    hidden
                },
                shared_width: if shared == 0 { ffn } else { shared },
            };
            if arch == "qwen3next" {
                Family::Next(r)
            } else {
                Family::Moe(r)
            }
        }
        _ => return Err(unsupported("hybrid model type or experts")),
    };
    let tokenizer = Tokenizer::from_metadata(m)?;
    let c = Qwen35Config {
        family,
        dense: Qwen3Config {
            vocabulary: tokenizer.vocabulary_size(),
            width: read("embedding_length", None)?,
            feed_forward: family.routing().map_or(ffn, |r| r.expert_width),
            heads: read("attention.head_count", None)?,
            head_dim: read("attention.key_length", None)?,
            kv_heads: read("attention.head_count_kv", None)?,
            max_context: read("context_length", None)?.min(options.context_length),
            rms_epsilon: float(m, &eps, 1e-6)?,
            rope_base: float(m, &name("rope.freq_base"), 10000.)?,
        },
        rotary_width: read("rope.dimension_count", None)?,
        kernel: read("ssm.conv_kernel", None)?,
        state_size: read("ssm.state_size", None)?,
        key_heads: read("ssm.group_count", None)?,
        value_heads: read("ssm.time_step_rank", None)?,
        inner: read("ssm.inner_size", None)?,
    };
    c.validate()?;
    let d = &c.dense;
    if read("attention.value_length", Some(d.head_dim))? != d.head_dim {
        return Err(unsupported("unequal hybrid key/value dimensions"));
    }
    if matches!(family, Family::Next(_)) {
        if m.contains_key(&name("rope.dimension_sections")) {
            return Err(unsupported("Qwen3-Next multi-axis rotary"));
        }
    } else {
        check_rotary(&g, arch, c.rotary_width)?;
    }
    let recurrent = recurrent_layers(&g, arch, count)?;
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
                input: if matches!(family, Family::Dense)
                    && g.tensor(&key("attn_qkv_gate.weight")).is_some()
                {
                    DeltaInput::Joined(matrix(
                        &mut g,
                        &mut used,
                        &key("attn_qkv_gate.weight"),
                        c.channels()?
                            .checked_add(c.inner)
                            .ok_or_else(|| Error::Invalid("hybrid projection overflow".into()))?,
                        d.width,
                    )?)
                } else {
                    DeltaInput::Split {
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
                    }
                },
                convolution: scalar_matrix(
                    &mut g,
                    &mut used,
                    &key("ssm_conv1d.weight"),
                    c.channels()?,
                    c.kernel,
                )?,
                rates: if matches!(family, Family::Next(_)) {
                    Rates::Grouped(matrix(
                        &mut g,
                        &mut used,
                        &key("ssm_ba.weight"),
                        c.value_heads
                            .checked_mul(2)
                            .ok_or_else(|| Error::Invalid("grouped projection overflow".into()))?,
                        d.width,
                    )?)
                } else if matches!(family, Family::Dense)
                    && g.tensor(&key("ssm_beta_alpha.weight")).is_some()
                {
                    Rates::Joined(matrix(
                        &mut g,
                        &mut used,
                        &key("ssm_beta_alpha.weight"),
                        c.value_heads
                            .checked_mul(2)
                            .ok_or_else(|| Error::Invalid("hybrid rate overflow".into()))?,
                        d.width,
                    )?)
                } else {
                    Rates::Split {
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
                    }
                },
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
            ffn: load_ffn(&mut g, &mut used, i, &c)?,
        });
    }
    if let Some(t) = g.tensors().iter().find(|t| !used.contains(&t.name)) {
        return Err(unsupported(format!("unconsumed hybrid tensor {}", t.name)));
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
