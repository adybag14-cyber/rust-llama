//! Loader for the related but non-interchangeable dense causal families.
//! Validate shapes before reading each weight and reject unused tensors.
use crate::{
    Error, Executor, LoadOptions, Model, Result,
    dense_loader::{qkv, validate_active_vector_storage},
    gemma_loader::pattern,
    loader::{
        details, float, matrix, require_causal, rope_scaling, same_shape, uint, unsupported, vector,
    },
};
use llama_gguf::GgufSet;
use llama_model_runtime::{
    DenseConfig, SlidingWindow,
    transformer::{Block, Family, Family::*, Linear, Norm, Policy, Transformer, Weights},
};
use llama_tokenizer::Tokenizer;
use std::{collections::BTreeSet, path::Path, sync::Arc};

struct Reader {
    g: GgufSet,
    used: BTreeSet<String>,
    kind: Family,
}
impl Reader {
    fn norm(&mut self, name: &str, width: usize) -> Result<Norm> {
        if self.kind == Olmo {
            return Ok(Norm::Unweighted);
        }
        let weight = vector(
            &mut self.g,
            &mut self.used,
            &format!("{name}.weight"),
            width,
        )?;
        if self.kind.uses_layer_norm() {
            let b = format!("{name}.bias");
            let bias = if self.kind == StableLm
                && name.ends_with(".ffn_norm")
                && self.g.tensor(&b).is_none()
            {
                vec![0.; width]
            } else {
                vector(&mut self.g, &mut self.used, &b, width)?
            };
            Ok(Norm::Layer { weight, bias })
        } else {
            Ok(Norm::Rms(weight))
        }
    }
    fn linear(&mut self, name: &str, rows: usize, cols: usize, biased: bool) -> Result<Linear> {
        let weight = matrix(
            &mut self.g,
            &mut self.used,
            &format!("{name}.weight"),
            rows,
            cols,
        )?;
        let bias = biased
            .then(|| vector(&mut self.g, &mut self.used, &format!("{name}.bias"), rows))
            .transpose()?;
        Ok(Linear { weight, bias })
    }
    fn head_scale(&mut self, name: &str, dim: usize, heads: usize) -> Result<Option<Vec<f32>>> {
        match self.kind {
            Olmo2 => Ok(Some(vector(
                &mut self.g,
                &mut self.used,
                name,
                dim.checked_mul(heads)
                    .ok_or_else(|| Error::Invalid("head width overflow".into()))?,
            )?)),
            StableLm => {
                let Some(t) = self.g.tensor(name) else {
                    return Ok(None);
                };
                if !same_shape(&t.dimensions, &[dim as u64, heads as u64]) {
                    return Err(Error::Invalid(format!(
                        "expected {name} shape [{dim},{heads}]"
                    )));
                }
                self.used.insert(name.into());
                Ok(Some(self.g.read_f32(name)?))
            }
            _ => Ok(None),
        }
    }
    fn block(&mut self, c: &DenseConfig, i: usize) -> Result<Block> {
        let name = |n: &str| format!("blk.{i}.{n}");
        let (attn, ffn) = if self.kind == Olmo2 {
            ("post_attention_norm", "post_ffw_norm")
        } else {
            ("attn_norm", "ffn_norm")
        };
        let biased = self.kind.gelu();
        let ffn_norm = if self.kind.single_norm()
            || (self.kind == StableLm && self.g.tensor(&name("ffn_norm.weight")).is_none())
        {
            None
        } else {
            Some(self.norm(&name(ffn), c.width)?)
        };
        let up = if self.kind == Phi3 {
            c.feed_forward
                .checked_mul(2)
                .ok_or_else(|| Error::Invalid("Phi-3 FFN width overflow".into()))?
        } else {
            c.feed_forward
        };
        Ok(Block {
            attention_norm: self.norm(&name(attn), c.width)?,
            qkv: qkv(&mut self.g, &mut self.used, c, i)?,
            query_norm: self.head_scale(&name("attn_q_norm.weight"), c.head_dim, c.heads)?,
            key_norm: self.head_scale(&name("attn_k_norm.weight"), c.head_dim, c.kv_heads)?,
            attention_output: self.linear(&name("attn_output"), c.width, c.width, biased)?,
            ffn_norm,
            gate: self
                .kind
                .gated()
                .then(|| {
                    matrix(
                        &mut self.g,
                        &mut self.used,
                        &name("ffn_gate.weight"),
                        c.feed_forward,
                        c.width,
                    )
                })
                .transpose()?,
            up: self.linear(&name("ffn_up"), up, c.width, biased)?,
            down: self.linear(&name("ffn_down"), c.width, c.feed_forward, biased)?,
        })
    }
    fn factors(&mut self, rot: usize, long: bool) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        let mut selected = Vec::new();
        let mut alternate = None;
        for (name, use_it) in [
            ("rope_factors_long.weight", long),
            ("rope_factors_short.weight", !long),
            ("rope_freqs.weight", true),
        ] {
            if (self.kind == Phi3 && name.starts_with("rope_factors_")
                || self.kind == Exaone && name == "rope_freqs.weight")
                && let Some(t) = self.g.tensor(name)
            {
                if t.dtype.id() != 0 {
                    return Err(unsupported(format!("non-F32 {name}")));
                }
                let data = vector(&mut self.g, &mut self.used, name, rot / 2)?;
                if data.iter().any(|x| !x.is_finite() || *x <= 0.0) {
                    return Err(Error::Invalid(format!("invalid divisor in {name}")));
                }
                if use_it {
                    selected = data;
                } else {
                    alternate = Some(data);
                }
            }
        }
        if self.kind == Phi3 && !selected.is_empty() && alternate.is_none() {
            alternate = Some(Vec::new());
        }
        Ok((selected, alternate))
    }
}

pub(super) fn load(g: GgufSet, path: &Path, options: &LoadOptions, kind: Family) -> Result<Model> {
    let m = g.metadata();
    let arch = kind.name();
    let key = |s: &str| format!("{arch}.{s}");
    let read = |s: &str, default| uint(m, &key(s), default);
    let layers = read("block_count", None)?;
    if !(1..=512).contains(&layers) {
        return Err(Error::Invalid("layer count must be 1..=512".into()));
    }
    for name in ["expert_count", "expert_used_count", "pooling_type"] {
        if read(name, Some(0))? != 0 {
            return Err(unsupported(format!("nonzero {}", key(name))));
        }
    }
    require_causal(m, arch, true)?;
    let scaling = rope_scaling(m, arch)?;
    let mut epsilon = key("attention.layer_norm_rms_epsilon");
    if kind.uses_layer_norm() || matches!(kind, Exaone | Qwen) && !m.contains_key(&epsilon) {
        epsilon = key("attention.layer_norm_epsilon");
    }
    if !m.contains_key(&epsilon) {
        return Err(Error::Invalid(format!("missing {epsilon}")));
    }
    let width = read("embedding_length", None)?;
    let heads = read("attention.head_count", None)?;
    let head_dim = width
        .checked_div(heads)
        .ok_or_else(|| Error::Invalid("zero attention heads".into()))?;
    for name in [
        "attention.key_length",
        "attention.value_length",
        "attention.key_length_swa",
        "attention.value_length_swa",
    ] {
        if read(name, Some(head_dim))? != head_dim {
            return Err(unsupported(format!("nonstandard {}", key(name))));
        }
    }
    let rot = read("rope.dimension_count", Some(head_dim))?;
    let tokenizer = Tokenizer::from_metadata(m)?;
    let context_limit = read("context_length", None)?.min(options.context_length);
    let mut feed_forward = read("feed_forward_length", None)?;
    if kind == Qwen {
        if !feed_forward.is_multiple_of(2) {
            return Err(Error::Invalid(
                "original Qwen needs an even FFN metadata width".into(),
            ));
        }
        feed_forward /= 2;
    }
    let config = DenseConfig {
        vocabulary: tokenizer.vocabulary_size(),
        width,
        feed_forward,
        heads,
        head_dim,
        kv_heads: read("attention.head_count_kv", Some(heads))?,
        max_context: context_limit,
        rms_epsilon: float(m, &epsilon, 1e-6)?,
        rope_base: float(m, &key("rope.freq_base"), 10000.)?,
    };
    config.validate()?;
    let size = read("attention.sliding_window", Some(0))?;
    // phi3.cpp intentionally disables SWA. olmo2.cpp uses the global
    // base on both paths and disables YaRN on local layers.
    let sliding = if size != 0 && kind == Olmo2 {
        Some(SlidingWindow {
            size,
            local: pattern(m.get(&key("attention.sliding_window_pattern")), layers, 4)?,
            rope_base: config.rope_base,
        })
    } else if size != 0 && kind != Phi3 {
        return Err(unsupported(format!("sliding window for {arch}")));
    } else {
        None
    };
    let clamp = float(m, &key("attention.clamp_kqv"), 0.)?;
    let policy = Policy {
        family: kind,
        rotary_dimensions: rot,
        clamp_qkv: (clamp != 0.).then_some(clamp),
        sliding,
    };
    validate_active_vector_storage(&g, layers)?;
    if let Some(t) = g
        .tensors()
        .iter()
        .find(|t| t.name.ends_with(".bias") && t.dtype.id() != 0)
    {
        return Err(unsupported(format!("non-F32 bias {}", t.name)));
    }
    let (id, template, decoded_weight_bytes) = details(&g, path, options)?;
    let mut r = Reader {
        g,
        used: BTreeSet::new(),
        kind,
    };
    let threshold = scaling.original_context.unwrap_or(config.max_context);
    let long = context_limit > threshold;
    let (factors, alternate) = r.factors(rot, long)?;
    let token_embedding = matrix(
        &mut r.g,
        &mut r.used,
        "token_embd.weight",
        config.vocabulary,
        width,
    )?;
    let output_norm = r.norm("output_norm", width)?;
    let output = if kind.can_tie() && r.g.tensor("output.weight").is_none() {
        None
    } else {
        Some(r.linear("output", config.vocabulary, width, kind == Phi2)?)
    };
    let layers = (0..layers)
        .map(|i| r.block(&config, i))
        .collect::<Result<Vec<_>>>()?;
    if let Some(t) = r.g.tensors().iter().find(|t| !r.used.contains(&t.name)) {
        return Err(unsupported(format!("unconsumed {arch} tensor {}", t.name)));
    }
    let model = Transformer::new_with_alternate(
        config,
        policy,
        Weights {
            token_embedding,
            output_norm,
            output,
            layers,
        },
        scaling,
        factors,
        alternate.map(|other| (threshold, !long, other)),
    )?;
    Ok(Model {
        runtime: Executor::Decoder(Arc::new(llama_model_runtime::Model::Transformer(Box::new(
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
