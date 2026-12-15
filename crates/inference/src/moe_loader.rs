//! Causal sparse FFN families, using GGUF's expert-major third axis.
use crate::{
    Error, Executor, LoadOptions, Model, Result,
    dense_loader::{qkv, validate_active_vector_storage},
    loader::{
        bias, details, float, matrix, require_causal, rope_scaling, same_shape, uint, unsupported,
        vector,
    },
};
use llama_gguf::{Endian, GgufSet, Value};
use llama_model_runtime::{
    DenseConfig, Expert, GraniteMoe, Matrix, MoeConfig, MoeKind, MoeLayer, MoeModel, MoeWeights,
    SharedExpert,
};
use llama_tokenizer::Tokenizer;
use std::{collections::BTreeSet, path::Path, sync::Arc};

/// Read one expert at a time. Preserve the source storage and activation
/// conversion instead of conflating the whole rank-three tensor with a matvec.
pub(super) fn expert_stack<const PARTS: usize>(
    g: &mut GgufSet,
    used: &mut BTreeSet<String>,
    name: &str,
    count: usize,
    rows: usize,
    cols: usize,
) -> Result<Vec<Matrix>> {
    let t = g
        .tensor(name)
        .ok_or_else(|| Error::Invalid(format!("missing expert tensor {name}")))?;
    // Merged gate/up tensors store two consecutive projection panels
    // inside each expert. Split on row boundaries, never packed blocks.
    const {
        assert!(PARTS == 1 || PARTS == 2);
    }
    let total_rows = rows
        .checked_mul(PARTS)
        .ok_or_else(|| Error::Invalid("expert panel height overflow".into()))?;
    if !same_shape(
        &t.dimensions,
        &[cols as u64, total_rows as u64, count as u64],
    ) {
        return Err(Error::Invalid(format!(
            "{name} expected [{cols}, {total_rows}, {count}], found {:?}",
            t.dimensions
        )));
    }
    let dtype = t.dtype;
    let panels = count
        .checked_mul(PARTS)
        .ok_or_else(|| Error::Invalid("expert panel count overflow".into()))?;
    let per_panel = dtype
        .row_bytes(cols)
        .map_err(|e| Error::Invalid(e.to_string()))?
        .checked_mul(rows)
        .ok_or_else(|| Error::Invalid("expert byte count overflow".into()))?;
    if per_panel == 0 || per_panel.checked_mul(panels).map(|n| n as u64) != Some(t.byte_len) {
        return Err(Error::Invalid(format!(
            "invalid expert storage span for {name}"
        )));
    }
    let swap = g.tensor_endian(name) == Some(Endian::Big);
    let mut matrices = Vec::with_capacity(panels);
    for panel in 0..panels {
        let mut raw = Vec::new();
        raw.try_reserve_exact(per_panel)
            .map_err(|_| Error::Invalid("expert allocation failed".into()))?;
        raw.resize(per_panel, 0);
        // The complete span was checked before any read.
        g.read_tensor_range(name, (panel * per_panel) as u64, &mut raw)?;
        if swap {
            llama_gguf::endian::swap_blocks(dtype, &mut raw)?;
        }
        matrices.push(Matrix::from_quantized(rows, cols, dtype, raw)?);
    }
    used.insert(name.into());
    Ok(matrices)
}

pub(super) fn load(mut g: GgufSet, path: &Path, options: &LoadOptions) -> Result<Model> {
    let m = g.metadata();
    let arch = m
        .get("general.architecture")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::Invalid("missing architecture".into()))?;
    let kind = match arch {
        "llama" => MoeKind::Llama,
        "granitemoe" => MoeKind::Granite,
        "olmoe" => MoeKind::OlmoE,
        "qwen2moe" => MoeKind::Qwen2,
        "qwen3moe" | "qwen3vlmoe" => MoeKind::Qwen3,
        _ => return Err(unsupported("unknown MoE architecture")),
    };
    let layout = crate::qwen_vl_loader::Layout::read(&g, arch)?;
    let key = |suffix: &str| format!("{arch}.{suffix}");
    let layers = uint(m, &key("block_count"), None)?;
    let read = |suffix: &str, default| {
        if (kind == MoeKind::Qwen2 || arch == "qwen3moe")
            && matches!(
                suffix,
                "attention.head_count"
                    | "attention.head_count_kv"
                    | "expert_used_count"
                    | "feed_forward_length"
                    | "expert_feed_forward_length"
            )
        {
            if arch == "qwen3moe"
                && let Some(Value::Array { element_type, .. }) = m.get(&key(suffix))
                && *element_type != 4
            {
                return Err(Error::Invalid(format!(
                    "{} requires UINT32 elements",
                    key(suffix)
                )));
            }
            crate::loader::uniform_u32(m, &key(suffix), layers, default)
        } else {
            uint(m, &key(suffix), default)
        }
    };
    if !(1..=512).contains(&layers) {
        return Err(Error::Invalid("MoE layer count must be 1..=512".into()));
    }
    require_causal(m, arch, true)?;
    if read("attention.sliding_window", Some(0))? != 0 {
        return Err(unsupported(format!(
            "nonzero {}",
            key("attention.sliding_window")
        )));
    }
    let groups = read("expert_group_count", Some(0))?;
    let used_groups = read("expert_group_used_count", Some(0))?;
    if arch == "qwen3moe" {
        // One group is the ungrouped text architecture. Preserve the
        // typed metadata read but the graph never applies used_groups.
        let total = read("expert_count", None)?;
        let used = read("expert_used_count", None)?;
        if !(1..=1024).contains(&total) || !(1..=total).contains(&used) || groups >= total {
            return Err(Error::Invalid(
                "invalid Qwen3-MoE expert or group count".into(),
            ));
        }
        if groups > 1 {
            return Err(unsupported("Qwen3-MoE grouped expert routing"));
        }
    } else if groups != 0 || used_groups != 0 {
        return Err(unsupported("MoE expert grouping"));
    }
    let att_scale = float(m, &key("attention.scale"), 0.0)?;
    let mut granite = if kind == MoeKind::Granite {
        if !m.contains_key(&key("logit_scale")) {
            return Err(Error::Invalid("missing granitemoe.logit_scale".into()));
        }
        Some(GraniteMoe {
            embedding_scale: float(m, &key("embedding_scale"), 0.)?,
            residual_scale: float(m, &key("residual_scale"), 0.)?,
            attention_scale: att_scale,
            logit_divisor: float(m, &key("logit_scale"), 0.)?,
            shared: Vec::new(),
        })
    } else {
        if att_scale != 0.0 {
            return Err(unsupported("custom MoE attention scale"));
        }
        None
    };
    if matches!(kind, MoeKind::Granite | MoeKind::OlmoE) {
        if float(m, &key("expert_weights_scale"), 1.)? != 1.
            || read("leading_dense_block_count", Some(0))? != 0
            || m.contains_key(&key("deepstack_mapping"))
        {
            return Err(unsupported(
                "unsupported MoE scaling, dense prefix or DeepStack",
            ));
        }
        if read("expert_count", Some(0))? == 0 {
            return Err(unsupported("expected a routed MoE graph"));
        }
    }
    for suffix in ["attention.qk_norm", "attention.qk_norm_rms"] {
        if m.get(&key(suffix))
            .is_some_and(|v| v.as_bool() != Some(false))
        {
            return Err(unsupported(key(suffix)));
        }
    }
    let heads = read("attention.head_count", None)?;
    let width = read("embedding_length", None)?;
    let default_head_dim = width
        .checked_div(heads)
        .ok_or_else(|| Error::Invalid("zero MoE attention heads".into()))?;
    let head_dim = if matches!(kind, MoeKind::Qwen3 | MoeKind::Granite) {
        read("attention.key_length", Some(default_head_dim))?
    } else {
        default_head_dim
    };
    for suffix in [
        "attention.key_length",
        "attention.value_length",
        "rope.dimension_count",
    ] {
        if read(suffix, Some(head_dim))? != head_dim {
            return Err(unsupported(format!("nonstandard MoE {}", key(suffix))));
        }
    }
    let experts = read("expert_count", None)?;
    let active = read("expert_used_count", None)?;
    // Qwen2-MoE can give both routed and shared widths explicitly.
    // Text Qwen3-MoE needs no dense FFN width when the expert width
    // is explicit. Keep the vision model's admission rules separate.
    let ffn = read(
        "feed_forward_length",
        (kind == MoeKind::Qwen2 || arch == "qwen3moe").then_some(0),
    )?;
    let explicit = read("expert_feed_forward_length", Some(0))?;
    let hidden = if matches!(kind, MoeKind::Llama | MoeKind::Granite | MoeKind::OlmoE) {
        if explicit != 0 && explicit != ffn {
            return Err(unsupported("incompatible expert FFN widths"));
        }
        ffn
    } else if explicit != 0 {
        explicit
    } else {
        ffn.checked_div(active)
            .ok_or_else(|| Error::Invalid("zero active experts".into()))?
    };
    let shared = read("expert_shared_feed_forward_length", Some(0))?;
    let shared_width = match kind {
        MoeKind::Qwen2 => Some(if shared == 0 { ffn } else { shared }),
        MoeKind::Granite if shared != 0 => Some(shared),
        _ if shared != 0 => return Err(unsupported("unexpected shared expert")),
        _ => None,
    };
    let epsilon = key("attention.layer_norm_rms_epsilon");
    if !m.contains_key(&epsilon) {
        return Err(Error::Invalid(format!("missing {epsilon}")));
    }
    let scaling = rope_scaling(m, arch)?;
    let tokenizer = Tokenizer::from_metadata(m)?;
    let context_limit = read("context_length", None)?.min(options.context_length);
    let config = MoeConfig {
        kind,
        experts,
        used: active,
        shared_width,
        attention: DenseConfig {
            vocabulary: tokenizer.vocabulary_size(),
            width,
            heads,
            kv_heads: read("attention.head_count_kv", Some(heads))?,
            head_dim,
            feed_forward: hidden,
            max_context: context_limit,
            rms_epsilon: float(m, &epsilon, 1e-5)?,
            rope_base: float(m, &key("rope.freq_base"), 10000.0)?,
        },
    };
    config.validate()?;
    validate_active_vector_storage(&g, layers)?;
    if let Some(t) = g.tensors().iter().find(|t| {
        (t.name.ends_with(".attn_output.bias") || t.name == "rope_freqs.weight")
            && t.dtype.id() != 0
    }) {
        return Err(unsupported(format!("{} requires F32 storage", t.name)));
    }
    let (id, template, decoded_weight_bytes) = details(&g, path, options)?;
    let mut used = BTreeSet::new();
    let token_embedding = matrix(
        &mut g,
        &mut used,
        "token_embd.weight",
        tokenizer.vocabulary_size(),
        width,
    )?;
    let output_norm = vector(&mut g, &mut used, "output_norm.weight", width)?;
    let output =
        if matches!(kind, MoeKind::Qwen2 | MoeKind::OlmoE) || g.tensor("output.weight").is_some() {
            Some(matrix(
                &mut g,
                &mut used,
                "output.weight",
                tokenizer.vocabulary_size(),
                width,
            )?)
        } else {
            None
        };
    let mut blocks = Vec::with_capacity(layers);
    for i in 0..layers {
        let name = |suffix: &str| format!("blk.{i}.{suffix}.weight");
        let mut stack = |key: &str, rows, cols| {
            expert_stack::<1>(&mut g, &mut used, &name(key), experts, rows, cols)
        };
        let gates = stack("ffn_gate_exps", hidden, width)?;
        let ups = stack("ffn_up_exps", hidden, width)?;
        let downs = stack("ffn_down_exps", width, hidden)?;
        let experts = gates
            .into_iter()
            .zip(ups)
            .zip(downs)
            .map(|((gate, up), down)| Expert { gate, up, down })
            .collect();
        let shared = if let Some(n) = shared_width {
            let expert = Expert {
                gate: matrix(&mut g, &mut used, &name("ffn_gate_shexp"), n, width)?,
                up: matrix(&mut g, &mut used, &name("ffn_up_shexp"), n, width)?,
                down: matrix(&mut g, &mut used, &name("ffn_down_shexp"), width, n)?,
            };
            if let Some(granite) = &mut granite {
                granite.shared.push(expert);
                None
            } else {
                Some(SharedExpert {
                    router: matrix(&mut g, &mut used, &name("ffn_gate_inp_shexp"), 1, width)?,
                    expert,
                })
            }
        } else {
            None
        };
        let query_key_norm = if matches!(kind, MoeKind::Qwen3 | MoeKind::OlmoE) {
            let n = if kind == MoeKind::OlmoE {
                width
            } else {
                head_dim
            };
            Some((
                vector(&mut g, &mut used, &name("attn_q_norm"), n)?,
                vector(&mut g, &mut used, &name("attn_k_norm"), n)?,
            ))
        } else {
            None
        };
        blocks.push(MoeLayer {
            attention_norm: vector(&mut g, &mut used, &name("attn_norm"), width)?,
            qkv: qkv(&mut g, &mut used, &config.attention, i)?,
            query_key_norm,
            attention_output: matrix(
                &mut g,
                &mut used,
                &name("attn_output"),
                width,
                config.attention.query_width()?,
            )?,
            attention_bias: bias(
                &mut g,
                &mut used,
                &format!("blk.{i}.attn_output.bias"),
                width,
            )?,
            feed_forward_norm: vector(&mut g, &mut used, &name("ffn_norm"), width)?,
            router: matrix(
                &mut g,
                &mut used,
                &name("ffn_gate_inp"),
                config.experts,
                width,
            )?,
            experts,
            shared,
        });
    }
    let factors = if matches!(kind, MoeKind::Llama | MoeKind::Granite)
        && g.tensor("rope_freqs.weight").is_some()
    {
        vector(&mut g, &mut used, "rope_freqs.weight", head_dim / 2)?
    } else {
        Vec::new()
    };
    if let Some(t) = g.tensors().iter().find(|t| !used.contains(&t.name)) {
        return Err(unsupported(format!("unconsumed MoE tensor {}", t.name)));
    }
    let weights = MoeWeights {
        token_embedding,
        layers: blocks,
        output_norm,
        output,
    };
    let moe = if let Some(granite) = granite {
        MoeModel::new_granite(config, weights, scaling, factors, granite)?
    } else {
        MoeModel::new(config, weights, scaling, factors)?
    };
    Ok(Model {
        runtime: Executor::Decoder(Arc::new(
            layout.bind(llama_model_runtime::Model::Moe(Box::new(moe)))?,
        )),
        tokenizer,
        id,
        template,
        decoded_weight_bytes,
        context_limit,
        embedding_pooling: None,
    })
}
