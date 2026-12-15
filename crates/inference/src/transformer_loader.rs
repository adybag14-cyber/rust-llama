//! Loader for the related but non-interchangeable dense causal families.
//! Validate shapes before reading each weight and reject unused tensors.
use crate::{
    Error, Executor, LoadOptions, Model, Result,
    dense_loader::{qkv, validate_active_vector_storage},
    loader::{
        details, float, matrix, require_causal, rope_scaling, same_shape, uint, unsupported, vector,
    },
};
use llama_gguf::{GgufSet, Value};
use llama_model_runtime::{
    DenseConfig, SlidingWindow,
    transformer::{
        Block, Family, Family::*, Linear, Modifiers, MptLayer, Norm, Policy, PositionInputs,
        Transformer, Weights,
    },
};
use llama_tokenizer::Tokenizer;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
    sync::Arc,
};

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
            let optional = self.kind == Mpt
                || self.kind == StableLm && name.ends_with(".ffn_norm")
                || self.kind == Falcon && name.ends_with(".attn_norm_2");
            let bias = if optional && self.g.tensor(&b).is_none() {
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
        let biased = biased
            || (name != "output"
                && self.kind.optional_bias()
                && self.g.tensor(&format!("{name}.bias")).is_some());
        let bias = biased
            .then(|| vector(&mut self.g, &mut self.used, &format!("{name}.bias"), rows))
            .transpose()?;
        Ok(Linear { weight, bias })
    }
    fn head_scale(&mut self, name: &str, dim: usize, heads: usize) -> Result<Option<Vec<f32>>> {
        match self.kind {
            MainCoder => Ok(Some(vector(&mut self.g, &mut self.used, name, dim)?)),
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
        } else if self.kind == SeedOss {
            ("attn_norm", "post_attention_norm")
        } else {
            ("attn_norm", "ffn_norm")
        };
        let biased = self.kind.requires_bias();
        // In Falcon-40B and related GGUFs, attn_norm is the FFN input
        // while attn_norm_2 is the QKV input. The common variant has only
        // the former and shares it between branches.
        let dual = self.kind == Falcon && self.g.tensor(&name("attn_norm_2.weight")).is_some();
        let (attn, ffn) = if dual {
            ("attn_norm_2", "attn_norm")
        } else {
            (attn, ffn)
        };
        let ffn_norm = if self.kind.single_norm()
            || self.kind == Falcon && !dual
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
            attention_output: self.linear(
                &name("attn_output"),
                c.width,
                c.query_width()?,
                biased,
            )?,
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
    fn mpt_layer(&mut self, config: &DenseConfig, i: usize) -> Result<MptLayer> {
        let query = format!("blk.{i}.attn_q_norm");
        let key = format!("blk.{i}.attn_k_norm");
        let qk_norm = match (
            self.g.tensor(&format!("{query}.weight")).is_some(),
            self.g.tensor(&format!("{key}.weight")).is_some(),
        ) {
            (false, false) => None,
            (true, true) if config.heads == config.kv_heads => Some((
                self.norm(&query, config.width)?,
                self.norm(&key, config.width)?,
            )),
            _ => {
                return Err(unsupported(
                    "MPT expects matched full-width Q/K layer norms",
                ));
            }
        };
        let name = format!("blk.{i}.ffn.act.scales");
        let activation_divisors = if let Some(t) = self.g.tensor(&name) {
            if t.dtype.id() != 0 {
                return Err(unsupported("MPT requires F32 activation divisors"));
            }
            Some(vector(
                &mut self.g,
                &mut self.used,
                &name,
                config.feed_forward,
            )?)
        } else {
            None
        };
        Ok(MptLayer {
            qk_norm,
            activation_divisors,
        })
    }
    fn factors(&mut self, rot: usize, long: bool) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        let paired = self.kind == Phi3
            || matches!(self.kind, Granite | MiniCpm | Mistral3 | Deci)
                && matches!(self.g.metadata().get(&format!("{}.rope.scaling.type",self.kind.name())),
                Some(llama_gguf::Value::String(kind)) if kind=="longrope");
        let mut selected = Vec::new();
        let mut alternate = None;
        for (name, use_it) in [
            ("rope_factors_long.weight", long),
            ("rope_factors_short.weight", !long),
            ("rope_freqs.weight", true),
        ] {
            if (paired && name.starts_with("rope_factors_")
                || !paired && self.kind.frequency_factors() && name == "rope_freqs.weight")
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
        if paired && !selected.is_empty() && alternate.is_none() {
            alternate = Some(Vec::new());
        }
        Ok((selected, alternate))
    }
}

fn olmo2_sliding_layers(metadata: &BTreeMap<String, Value>, layers: usize) -> Result<Vec<bool>> {
    let mut result = vec![false; layers];
    // The source reads this FLOAT32 only for positive windows, then OLMo2's
    // get_rope_params overrides its value with the global base for every layer.
    float(metadata, "olmo2.rope.freq_base_swa", 10000.0)?;
    let key = "olmo2.attention.sliding_window_pattern";
    if let Some(Value::Array {
        element_type,
        values,
    }) = metadata.get(key)
    {
        if values.len() > 512 || !matches!(*element_type, 4 | 5 | 7) {
            return Err(Error::Invalid(format!(
                "{key} requires at most 512 BOOL/UINT32/INT32 elements"
            )));
        }
        for (index, value) in values.iter().enumerate() {
            let active = match (*element_type, value) {
                (4, Value::U32(value)) => *value != 0,
                (5, Value::I32(value)) => *value != 0,
                (7, Value::Bool(value)) => *value,
                _ => return Err(Error::Invalid(format!("{key} element type mismatch"))),
            };
            if let Some(layer) = result.get_mut(index) {
                *layer = active;
            }
        }
    } else {
        let pattern = uint(metadata, key, Some(4))?;
        for (index, active) in result.iter_mut().enumerate() {
            *active = pattern == 0 || index % pattern < pattern - 1;
        }
    }
    // A positive window with no active layer aborts original context creation.
    // The checked loader rejects that combination before model allocation.
    if !result.iter().any(|&active| active) {
        return Err(unsupported("OLMo2 positive window without a sliding layer"));
    }
    Ok(result)
}

pub(super) fn load(g: GgufSet, path: &Path, options: &LoadOptions, kind: Family) -> Result<Model> {
    let m = g.metadata();
    let arch = kind.name();
    let key = |s: &str| format!("{arch}.{s}");
    let layers = uint(m, &key("block_count"), None)?;
    let serial_family = matches!(
        arch,
        "xverse"
            | "internlm2"
            | "exaone"
            | "smollm3"
            | "granite"
            | "minicpm"
            | "arcee"
            | "orion"
            | "codeshell"
            | "olmo"
            | "olmo2"
    );
    let read = |s: &str, default| {
        if serial_family
            && matches!(
                s,
                "attention.head_count"
                    | "attention.head_count_kv"
                    | "feed_forward_length"
                    | "expert_used_count"
            )
        {
            if matches!(kind, Olmo | Olmo2)
                && let Some(Value::Array { element_type, .. }) = m.get(&key(s))
                && *element_type != 4
            {
                return Err(Error::Invalid(format!(
                    "{} requires UINT32 elements",
                    key(s)
                )));
            }
            crate::loader::uniform_u32(m, &key(s), layers, default)
        } else {
            uint(m, &key(s), default)
        }
    };
    if !(1..=512).contains(&layers) {
        return Err(Error::Invalid("layer count must be 1..=512".into()));
    }
    for name in ["expert_count", "expert_used_count"] {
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
    // An empty OLMo embedding is malformed, not a request for an
    // alternative rotary layout. Reject it before comparing overrides.
    if matches!(kind, Olmo | Olmo2) && width == 0 {
        return Err(Error::Invalid("zero OLMo embedding width".into()));
    }
    let heads = read("attention.head_count", None)?;
    let inferred = width
        .checked_div(heads)
        .ok_or_else(|| Error::Invalid("zero attention heads".into()))?;
    // Upstream infers K and V independently. A lone key_length
    // override must not silently widen V as well.
    if (!kind.variable_head_width() || !m.contains_key(&key("attention.key_length")))
        && !width.is_multiple_of(heads)
    {
        return Err(Error::Invalid(
            "cannot infer integral attention width".into(),
        ));
    }
    let head_dim = if kind.variable_head_width() {
        read("attention.key_length", Some(inferred))?
    } else {
        inferred
    };
    if read("attention.value_length", Some(inferred))? != head_dim {
        return Err(unsupported("separate value-head width"));
    }
    for name in [
        "attention.key_length",
        "attention.key_length_swa",
        "attention.value_length_swa",
    ] {
        if read(name, Some(head_dim))? != head_dim {
            return Err(unsupported(format!("nonstandard {}", key(name))));
        }
    }
    let rot = read("rope.dimension_count", Some(head_dim))?;
    if matches!(kind, Olmo | Olmo2)
        && (rot != head_dim || read("expert_group_count", Some(0))? != 0)
    {
        return Err(unsupported(
            "nonstandard OLMo rotary width or expert grouping",
        ));
    }
    let tokenizer = Tokenizer::from_metadata(m)?;
    let train_context = read("context_length", None)?;
    let context_limit = train_context.min(options.context_length);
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
        if size > i32::MAX as usize {
            return Err(Error::Invalid(
                "OLMo2 window exceeds signed context domain".into(),
            ));
        }
        Some(SlidingWindow {
            size,
            local: olmo2_sliding_layers(m, layers)?,
            rope_base: config.rope_base,
        })
    } else if size != 0 && kind != Phi3 {
        return Err(unsupported(format!("sliding window for {arch}")));
    } else {
        None
    };
    let optional = |name: &str| {
        let name = key(name);
        m.contains_key(&name)
            .then(|| float(m, &name, 0.))
            .transpose()
    };
    let mut modifiers = Modifiers::default();
    if matches!(kind, Granite | MiniCpm | Mistral3) {
        let inactive = kind == Granite
            && matches!(m.get(&key("deepstack_mapping")),
                Some(llama_gguf::Value::Array{element_type:5,values})
                if values.len()<=512 && values.iter().all(|x|matches!(x,llama_gguf::Value::I32(n) if *n<0))
            );
        if (m.contains_key(&key("deepstack_mapping")) && !inactive)
            || read("expert_shared_feed_forward_length", Some(0))? != 0
        {
            return Err(unsupported(format!("{arch} deepstack or shared experts")));
        }
        if kind == Mistral3 {
            if read("realtime_delay_tokens", Some(0))? != 0 {
                return Err(unsupported("Mistral3 realtime input"));
            }
            modifiers.yarn_log_multiplier = optional("rope.scaling.yarn_log_multiplier")?;
            modifiers.temperature_scale = optional("attention.temperature_scale")?;
        } else {
            modifiers.embedding_scale = optional("embedding_scale")?;
            modifiers.residual_scale = optional("residual_scale")?;
            modifiers.logit_divisor = optional("logit_scale")?;
        }
        if kind == Granite {
            modifiers.attention_scale = optional("attention.scale")?;
            modifiers.disable_rotary = match m.get(&key("rope.scaling.finetuned")) {
                None => false,
                Some(llama_gguf::Value::Bool(v)) => !*v,
                Some(_) => {
                    return Err(Error::Invalid(
                        "granite.rope.scaling.finetuned must be a boolean".into(),
                    ));
                }
            };
            if modifiers.logit_divisor.is_none() {
                return Err(Error::Invalid("missing granite.logit_scale".into()));
            }
        }
    }
    // Deci's graph checks hparams.f_attention_scale but neither source
    // loader reads deci.attention.scale. Keep the default scale here too.
    // OLMo clamps only for a positive threshold. OLMo2 never reads it.
    let clamp = if kind == Olmo2 {
        0.
    } else {
        let value = float(m, &key("attention.clamp_kqv"), 0.)?;
        if kind == Olmo && value < 0. {
            0.
        } else {
            value
        }
    };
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
        // The serial graphs ignore an incomplete Q/K/V bias triplet on
        // a fused projection. Active projections (including fused weights
        // with three separate biases) were checked above. All source
        // tensors must still be consumed and have the expected shape.
        .find(|t| {
            let qkv = [".attn_q.bias", ".attn_k.bias", ".attn_v.bias"]
                .iter()
                .any(|suffix| t.name.ends_with(suffix));
            t.name.ends_with(".bias") && t.dtype.id() != 0 && !(serial_family && qkv)
        })
    {
        return Err(unsupported(format!("non-F32 bias {}", t.name)));
    }
    let max_alibi_bias = if matches!(kind, Mpt | Jais) {
        float(m, &key("attention.max_alibi_bias"), 0.)?
    } else {
        0.
    };
    let (id, template, decoded_weight_bytes) = details(&g, path, options)?;
    let mut r = Reader {
        g,
        used: BTreeSet::new(),
        kind,
    };
    let threshold = scaling.original_context.unwrap_or(config.max_context);
    let long = context_limit > threshold;
    let (factors, alternate) = r.factors(rot, long)?;
    // The original CodeShell loader duplicates output.weight in the
    // embedding slot when token_embd.weight is absent, not vice versa.
    let reverse_tie = kind == CodeShell && r.g.tensor("token_embd.weight").is_none();
    let token_embedding = matrix(
        &mut r.g,
        &mut r.used,
        if reverse_tie {
            "output.weight"
        } else {
            "token_embd.weight"
        },
        config.vocabulary,
        width,
    )?;
    let output_norm = r.norm("output_norm", width)?;
    let output = if reverse_tie
        || (kind != CodeShell && kind.can_tie() && r.g.tensor("output.weight").is_none())
    {
        None
    } else {
        Some(r.linear("output", config.vocabulary, width, kind == Phi2)?)
    };
    if matches!(kind, Granite | MiniCpm | Mistral3 | Deci | Jais) {
        for i in 0..layers {
            let name = format!("blk.{i}.ffn_gate.bias");
            modifiers.gate_biases.push(
                r.g.tensor(&name)
                    .is_some()
                    .then(|| vector(&mut r.g, &mut r.used, &name, config.feed_forward))
                    .transpose()?,
            );
        }
        if modifiers.gate_biases.iter().all(Option::is_none) {
            modifiers.gate_biases.clear();
        }
    }
    let positions = if !kind.uses_rotary_layout() {
        let name = "position_embd.weight";
        let embedding = if kind == StarCoder || kind == Mpt && r.g.tensor(name).is_some() {
            // Validate against the stored training length, not the shorter
            // execution limit requested by the caller.
            Some(matrix(&mut r.g, &mut r.used, name, train_context, width)?)
        } else {
            None
        };
        let mpt_layers = if kind == Mpt {
            (0..layers)
                .map(|i| r.mpt_layer(&config, i))
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        Some(PositionInputs {
            embedding,
            max_alibi_bias,
            mpt_layers,
        })
    } else {
        None
    };
    let layers = (0..layers)
        .map(|i| r.block(&config, i))
        .collect::<Result<Vec<_>>>()?;
    if let Some(t) = r.g.tensors().iter().find(|t| !r.used.contains(&t.name)) {
        return Err(unsupported(format!("unconsumed {arch} tensor {}", t.name)));
    }
    let weights = Weights {
        token_embedding,
        output_norm,
        output,
        layers,
    };
    let model = if let Some(positions) = positions {
        Transformer::new_with_positions(config, policy, weights, modifiers, positions)?
    } else {
        Transformer::new_with_modifiers(
            config,
            policy,
            weights,
            scaling,
            factors,
            alternate.map(|other| (threshold, !long, other)),
            modifiers,
        )?
    };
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
