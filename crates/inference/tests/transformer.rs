//! Independent current upstream captures for dense causal decoder graphs.
use llama_gguf::Value;
use llama_inference::Model;
use llama_model_runtime::{Context, ContextOptions};
#[path = "support/native_profile.rs"]
mod native_profile;
#[path = "support/tiny.rs"]
mod tiny;
use tiny::{Tiny, batch};

const CASES: [&str; 45] = [
    "phi2-biased",
    "phi2-fused-partial",
    "phi2-half",
    "phi3-fused",
    "phi3-tied-partial",
    "phi3-half",
    "phi3-long",
    "phi3-short",
    "phi3-window",
    "starcoder2-biased",
    "starcoder2-tied",
    "starcoder2-fused",
    "stablelm-biased",
    "stablelm-both-partial",
    "stablelm-qonly",
    "stablelm-konly",
    "stablelm-parallel",
    "stablelm-fused",
    "internlm2-full",
    "internlm2-half",
    "internlm2-fused",
    "qwen-biased",
    "qwen-half",
    "exaone-tied",
    "exaone-freq",
    "exaone-fused",
    "plamo-full",
    "plamo-half",
    "smollm3-tied",
    "smollm3-fused",
    "smollm3-linear",
    "olmo-tied",
    "olmo-clamp",
    "olmo-clamp-fused",
    "olmo2-full",
    "olmo2-half",
    "olmo2-window",
    "olmo2-local-linear",
    "olmo2-yarn",
    "olmo2-legacy",
    "olmo2-yarn-swa",
    "olmo2-legacy-swa",
    "baichuan-base",
    "baichuan-7b",
    "baichuan-13b",
];

const ADDITIONAL: [&str; 53] = [
    "granite-default",
    "granite-scaled",
    "granite-disabled",
    "granite-biased",
    "granite-tied",
    "granite-freq",
    "granite-wide",
    "granite-zero",
    "minicpm-default",
    "minicpm-scaled",
    "minicpm-biased",
    "minicpm-tied",
    "minicpm-zero",
    "minicpm-half",
    "mistral3-fused",
    "mistral3-biased",
    "mistral3-tied",
    "mistral3-temp",
    "mistral3-temp-fused",
    "mistral3-wide",
    "mistral3-linear",
    "orion-full",
    "orion-fused",
    "orion-half",
    "nemotron-biased",
    "nemotron-half",
    "nemotron-fused-partial",
    "nemotron-wide",
    "arcee-tied",
    "arcee-fused",
    "arcee-freq",
    "maincoder-full",
    "maincoder-tied",
    "maincoder-fused",
    "maincoder-half",
    "seed_oss-biased",
    "seed_oss-tied",
    "seed_oss-fused",
    "xverse-full",
    "xverse-fused",
    "xverse-half",
    "mistral3-yarn",
    "mistral3-yarn-unit",
    "mistral3-yarn-fused",
    "mistral3-yarn-short",
    "mistral3-yarn-off",
    "mistral3-yarn-step",
    "minicpm-long",
    "minicpm-short",
    "granite-long",
    "granite-short",
    "mistral3-long",
    "mistral3-short",
];

const ROTARY: [&str; 29] = [
    "falcon-base",
    "falcon-full",
    "falcon-half",
    "falcon-tied",
    "falcon-dual",
    "falcon-dual-no-bias",
    "falcon-linear",
    "codeshell-full",
    "codeshell-fused",
    "codeshell-reverse",
    "codeshell-half",
    "codeshell-linear",
    "jais2-full",
    "jais2-fused",
    "jais2-biased",
    "jais2-half",
    "jais2-tied",
    "jais2-wide",
    "deci-full",
    "deci-fused",
    "deci-tied",
    "deci-half",
    "deci-wide",
    "deci-biased",
    "deci-scaled",
    "deci-freq",
    "deci-linear",
    "deci-long",
    "deci-short",
];

const POSITIONAL: [&str; 29] = [
    "starcoder-base",
    "starcoder-full",
    "starcoder-half",
    "starcoder-tied",
    "refact-base",
    "refact-full",
    "refact-half",
    "refact-tied",
    "refact-wide",
    "refact-fused",
    "jais-base",
    "jais-full",
    "jais-half",
    "jais-alibi",
    "jais-fraction",
    "mpt-base",
    "mpt-full",
    "mpt-half",
    "mpt-tied",
    "mpt-biased",
    "mpt-alibi",
    "mpt-fraction",
    "mpt-clamp",
    "mpt-norm",
    "mpt-norm-bias",
    "mpt-abs",
    "mpt-abs-alibi",
    "mpt-awq",
    "mpt-all",
];

fn make(case: &str) -> Tiny {
    let (arch, mode) = case.split_once('-').unwrap();
    let mut metadata = tiny::metadata(case);
    if arch == "phi3"
        && let Some(Value::Array { values, .. }) = metadata.get_mut("tokenizer.ggml.tokens")
    {
        // Phi-3's tokenizer installs RSTRIP exceptions by exact token name.
        values[3] = Value::String("<|endoftext|>".into());
    }
    let layers = match (arch, mode) {
        ("baichuan", "7b") => 32,
        ("baichuan", "13b") => 40,
        ("smollm3", _) => 5,
        ("olmo2", _) => 4,
        _ => 2,
    };
    let kv = if arch == "qwen"
        || matches!(mode, "full" | "both-partial" | "norm" | "norm-bias" | "all")
    {
        2u64
    } else {
        1
    };
    let gelu = matches!(
        arch,
        "phi2" | "starcoder2" | "codeshell" | "falcon" | "starcoder" | "mpt"
    );
    let ln = gelu || matches!(arch, "stablelm" | "orion" | "nemotron" | "jais2" | "jais");
    let mpt_bias = matches!(mode, "biased" | "norm-bias" | "all");
    let ln_bias = ln && (arch != "mpt" || mpt_bias);
    let relu2 = matches!(arch, "arcee" | "nemotron" | "jais2");
    let wide = mode == "wide";
    let dim = if wide { 16u64 } else { 8 };
    let dense_bias =
        gelu && !matches!(arch, "falcon" | "mpt") || arch == "mpt" && mpt_bias || arch == "jais";
    let with_bias = dense_bias
        || arch == "jais2"
        || mode == "biased"
            && matches!(
                arch,
                "nemotron" | "mistral3" | "minicpm" | "granite" | "deci"
            );
    let biased = dense_bias || mode == "biased" || arch == "qwen";
    let fused =
        mode.contains("fused") || matches!(arch, "qwen" | "falcon" | "starcoder" | "mpt" | "jais");
    let epsilon =
        if ln || arch == "olmo" || ((arch == "exaone" || arch == "qwen") && mode == "half") {
            "layer_norm_epsilon"
        } else {
            "layer_norm_rms_epsilon"
        };
    metadata.insert(format!("{arch}.attention.{epsilon}"), Value::F32(1e-5));
    for (key, value) in [
        ("block_count", layers),
        ("context_length", 512),
        ("embedding_length", 16),
        ("feed_forward_length", if arch == "qwen" { 48 } else { 24 }),
        ("attention.head_count", 2),
        ("attention.head_count_kv", kv),
        (
            "rope.dimension_count",
            if mode.contains("partial") { 4 } else { dim },
        ),
    ] {
        metadata.insert(format!("{arch}.{key}"), Value::U32(value as u32));
    }
    if wide {
        for field in ["key_length", "value_length"] {
            metadata.insert(format!("{arch}.attention.{field}"), Value::U32(dim as u32));
        }
    }
    if arch == "granite" || matches!(arch, "minicpm") && mode != "default" && mode != "half" {
        metadata.insert(
            format!("{arch}.logit_scale"),
            Value::F32(if mode == "default" { 1. } else { 1.375 }),
        );
        if mode != "default" {
            let active = mode != "zero";
            for (field, gain) in [("embedding_scale", 2.5), ("residual_scale", 0.625)] {
                metadata.insert(
                    format!("{arch}.{field}"),
                    Value::F32(if active { gain } else { 0. }),
                );
            }
            if arch == "granite" {
                metadata.insert(
                    "granite.attention.scale".into(),
                    Value::F32(if active { 0.725 } else { 0. }),
                );
                metadata.insert(
                    "granite.rope.scaling.finetuned".into(),
                    Value::Bool(mode != "disabled"),
                );
            }
        }
    }
    if matches!(arch, "jais" | "mpt") && matches!(mode, "alibi" | "fraction" | "abs-alibi" | "all")
    {
        metadata.insert(
            format!("{arch}.attention.max_alibi_bias"),
            Value::F32(if mode == "fraction" { 3.75 } else { 8. }),
        );
    }
    if arch == "deci" && mode == "scaled" {
        metadata.insert("deci.attention.scale".into(), Value::F32(0.6125));
    }
    if mode.starts_with("temp") {
        metadata.insert(
            "mistral3.attention.temperature_scale".into(),
            Value::F32(0.325),
        );
        metadata.insert(
            "mistral3.rope.scaling.original_context_length".into(),
            Value::U32(3),
        );
    }
    if mode.contains("clamp") || mode == "all" {
        metadata.insert(format!("{arch}.attention.clamp_kqv"), Value::F32(0.0625));
    }
    if mode.starts_with("yarn") || mode.starts_with("legacy") {
        metadata.insert(
            format!("{arch}.rope.scaling.type"),
            Value::String("yarn".into()),
        );
        metadata.insert(format!("{arch}.rope.scaling.factor"), Value::F32(3.));
        metadata.insert(
            format!("{arch}.rope.scaling.original_context_length"),
            Value::U32(128),
        );
        if mode.starts_with("legacy") {
            metadata.insert(format!("{arch}.rope.scaling.attn_factor"), Value::F32(1.17));
        }
    }
    if arch == "mistral3" && mode.starts_with("yarn") {
        let mult = match mode {
            "yarn-unit" => 1.0,
            "yarn-fused" => 0.3125,
            _ => 1.25,
        };
        metadata.insert(
            "mistral3.rope.scaling.yarn_log_multiplier".into(),
            Value::F32(mult),
        );
        if mode == "yarn-short" {
            metadata.insert("mistral3.rope.scaling.factor".into(), Value::F32(0.75));
        }
        if mode == "yarn-off" {
            metadata.insert(
                "mistral3.rope.scaling.yarn_ext_factor".into(),
                Value::F32(0.0),
            );
        }
        if mode == "yarn-step" {
            metadata.insert(
                "mistral3.attention.temperature_scale".into(),
                Value::F32(0.125),
            );
            metadata.insert(
                "mistral3.rope.scaling.original_context_length".into(),
                Value::U32(3),
            );
        }
    }
    if mode == "window" || mode == "local-linear" || mode.ends_with("-swa") {
        metadata.insert(format!("{arch}.attention.sliding_window"), Value::U32(3));
    }
    if mode.contains("linear") {
        metadata.insert(
            format!("{arch}.rope.scaling.type"),
            Value::String("linear".into()),
        );
        metadata.insert(format!("{arch}.rope.scaling.factor"), Value::F32(3.));
    }
    if matches!(mode, "long" | "short") {
        metadata.insert(
            format!("{arch}.rope.scaling.type"),
            Value::String("longrope".into()),
        );
        metadata.insert(
            format!("{arch}.rope.scaling.original_context_length"),
            Value::U32(if mode == "long" { 128 } else { 512 }),
        );
    }
    let mut tensors = Vec::new();
    {
        let mut add = tiny::generator(&mut tensors, mode == "half");
        if mode != "reverse" {
            add("token_embd.weight".into(), &[16, 16]);
        }
        if arch != "olmo" {
            add("output_norm.weight".into(), &[16]);
        }
        if ln_bias {
            add("output_norm.bias".into(), &[16]);
        }
        if arch == "starcoder" || arch == "mpt" && matches!(mode, "abs" | "abs-alibi" | "all") {
            add("position_embd.weight".into(), &[16, 512]);
        }
        if !mode.starts_with("tied") {
            add("output.weight".into(), &[16, 16]);
        }
        if arch == "phi2" {
            add("output.bias".into(), &[16]);
        }
        if matches!(mode, "long" | "short") {
            add("rope_factors_long.weight".into(), &[4]);
            add("rope_factors_short.weight".into(), &[4]);
        }
        if mode == "freq" {
            add("rope_freqs.weight".into(), &[4]);
        }
        for i in 0..layers {
            let mut push = |name: &str, shape: &[u64], bias: bool| {
                add(format!("blk.{i}.{name}.weight"), shape);
                if bias {
                    add(format!("blk.{i}.{name}.bias"), &[*shape.last().unwrap()]);
                }
            };
            if arch != "olmo" {
                push(
                    if arch == "olmo2" {
                        "post_attention_norm"
                    } else {
                        "attn_norm"
                    },
                    &[16],
                    ln_bias,
                );
            }
            if arch == "falcon" && mode.starts_with("dual") {
                push("attn_norm_2", &[16], mode == "dual");
            }
            if fused {
                push("attn_qkv", &[16, (2 + 2 * kv) * dim], biased);
            } else {
                push("attn_q", &[16, 2 * dim], biased);
                push("attn_k", &[16, dim * kv], biased);
                push("attn_v", &[16, dim * kv], biased);
            }
            if arch == "olmo2" {
                push("attn_q_norm", &[16], false);
                push("attn_k_norm", &[8 * kv], false);
            }
            if arch == "stablelm" {
                if mode.starts_with("both") || mode == "qonly" {
                    push("attn_q_norm", &[8, 2], false);
                }
                if mode.starts_with("both") || mode == "konly" {
                    push("attn_k_norm", &[8, kv], false);
                }
            }
            if arch == "mpt" && matches!(mode, "norm" | "norm-bias" | "all") {
                push("attn_q_norm", &[16], mpt_bias);
                push("attn_k_norm", &[16], mpt_bias);
            }
            if arch == "maincoder" {
                push("attn_q_norm", &[dim], false);
                push("attn_k_norm", &[dim], false);
            }
            push("attn_output", &[2 * dim, 16], with_bias);
            if !matches!(arch, "phi2" | "plamo" | "olmo" | "falcon") && mode != "parallel" {
                push(
                    if arch == "olmo2" {
                        "post_ffw_norm"
                    } else if arch == "seed_oss" {
                        "post_attention_norm"
                    } else {
                        "ffn_norm"
                    },
                    &[16],
                    ln_bias && mode != "qonly",
                );
            }
            if !gelu && !relu2 && arch != "phi3" {
                push("ffn_gate", &[16, 24], with_bias);
            }
            push(
                "ffn_up",
                &[16, if arch == "phi3" { 48 } else { 24 }],
                with_bias,
            );
            push("ffn_down", &[24, 16], with_bias);
            if arch == "mpt" && matches!(mode, "awq" | "all") {
                add(format!("blk.{i}.ffn.act.scales"), &[24]);
            }
        }
    }
    for t in &mut tensors {
        if mode == "half" && t.name.ends_with(".bias") {
            t.data = t
                .data
                .as_chunks::<2>()
                .0
                .iter()
                .flat_map(|&b| llama_quant::f16_to_f32(u16::from_le_bytes(b)).to_le_bytes())
                .collect();
            t.dtype = llama_quant::DType::from_id(0).unwrap();
        }
        if t.name.ends_with(".ffn.act.scales") {
            t.data = (0..24)
                .flat_map(|j| (0.25 + j as f32 / 32.0).to_le_bytes())
                .collect();
        }
        if t.name.starts_with("rope_") {
            let base = if t.name == "rope_factors_short.weight" {
                1.25
            } else {
                2.5f32
            };
            t.data = [base, base + 0.5, base + 1., base + 2.]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect();
        }
    }
    Tiny { metadata, tensors }
}

#[test]
fn transformer_logits_and_embeddings_match_native_profiles() {
    tiny::compare(
        &CASES,
        make,
        native_profile::source_profile(
            include_str!("../../../fixtures/inference/transformer/rows-msvc.tsv"),
            include_str!("../../../fixtures/inference/transformer/rows-gnu.tsv"),
        ),
    );
}

#[path = "support/window.rs"]
mod window;

#[test]
fn family_registry_and_cache_rollback() {
    use llama_model_runtime::{registry, transformer::Family};
    for family in Family::ALL {
        let arch = family.name();
        let case = CASES
            .iter()
            .chain(&ADDITIONAL)
            .chain(&ROTARY)
            .chain(&POSITIONAL)
            .find(|case| case.split_once('-').unwrap().0 == arch)
            .unwrap();
        let runtime = make(case).model().runtime_model().unwrap();
        assert_eq!(runtime.architecture().name, arch);
        assert_eq!(
            registry::require_execution_slice(arch).unwrap(),
            registry::ExecutionSlice::TransformerF32
        );
        let mut ctx = Context::new(runtime.clone(), ContextOptions::default()).unwrap();
        let input = batch();
        ctx.decode_batch(&input[..2]).unwrap();
        let state = ctx.save_state().unwrap();
        let mut calls = 0;
        let result = ctx.decode_batch_with_cancel(&input[2..], || {
            calls += 1;
            calls == 5
        });
        assert!(matches!(result, Err(llama_model_runtime::Error::Cancelled)));
        assert_eq!(ctx.save_state().unwrap(), state);
        let expected = ctx.decode_batch(&input[2..]).unwrap();
        let mut restored = Context::new(runtime, ContextOptions::default()).unwrap();
        restored.restore_state(&state).unwrap();
        assert_eq!(restored.decode_batch(&input[2..]).unwrap(), expected);
    }
    window::check("olmo2-window", make);
}

#[test]
fn rejects_wrong_family_shapes_and_unused_weights() {
    for (case, name) in [
        ("maincoder-full", "blk.0.attn_k_norm.weight"),
        ("seed_oss-tied", "blk.1.post_attention_norm.weight"),
        ("nemotron-biased", "blk.1.attn_norm.bias"),
        ("phi2-biased", "output.bias"),
        ("phi3-fused", "blk.0.ffn_up.weight"),
        ("olmo2-full", "blk.1.attn_k_norm.weight"),
        ("qwen-half", "blk.1.attn_qkv.bias"),
        ("plamo-full", "output.weight"),
        ("starcoder2-fused", "blk.0.attn_output.bias"),
        ("stablelm-qonly", "blk.0.attn_q_norm.weight"),
    ] {
        let mut m = make(case);
        let t = m.tensors.iter_mut().find(|t| t.name == name).unwrap();
        if case == "stablelm-qonly" {
            t.dimensions = vec![16];
        } else if case == "phi3-fused" {
            t.dimensions = vec![32, 24];
        } else {
            t.name = "unexpected.weight".into();
        }
        assert!(Model::load(&m.file().0).is_err(), "{case} {name}");
    }
    for (case, field, value) in [
        ("granite-scaled", "embedding_scale", Value::F32(f32::NAN)),
        (
            "granite-scaled",
            "attention.scale",
            Value::F32(f32::INFINITY),
        ),
        (
            "granite-scaled",
            "residual_scale",
            Value::F32(f32::NEG_INFINITY),
        ),
        ("granite-default", "rope.scaling.finetuned", Value::U32(0)),
        ("granite-default", "logit_scale", Value::F32(0.)),
        (
            "minicpm-default",
            "logit_scale",
            Value::F32(f32::from_bits(1)),
        ),
        ("granite-default", "deepstack_mapping", Value::U32(2)),
        (
            "minicpm-default",
            "expert_shared_feed_forward_length",
            Value::U32(3),
        ),
        ("mistral3-temp", "realtime_delay_tokens", Value::U32(2)),
        (
            "mistral3-temp",
            "rope.scaling.yarn_log_multiplier",
            Value::F32(-0.75),
        ),
        (
            "mistral3-temp",
            "attention.temperature_scale",
            Value::F32(f32::INFINITY),
        ),
        ("nemotron-wide", "attention.value_length", Value::U32(8)),
        ("olmo-clamp", "attention.clamp_kqv", Value::F32(-0.1)),
        (
            "olmo2-window",
            "attention.sliding_window_pattern",
            Value::Bool(false),
        ),
        ("phi3-fused", "expert_count", Value::U32(3)),
        ("qwen-biased", "feed_forward_length", Value::U32(49)),
        ("qwen-biased", "attention.head_count_kv", Value::U32(1)),
        ("starcoder2-biased", "rope.dimension_count", Value::U32(4)),
        ("phi2-biased", "rope.dimension_count", Value::U32(7)),
    ] {
        let mut m = make(case);
        m.metadata.insert(
            format!("{}.{}", case.split_once('-').unwrap().0, field),
            value,
        );
        assert!(Model::load(&m.file().0).is_err(), "{case} {field}");
    }
    for (case, key) in [
        ("granite-wide", "granite.attention.value_length"),
        ("granite-default", "granite.logit_scale"),
    ] {
        let mut bad = make(case);
        bad.metadata.remove(key).unwrap();
        assert!(Model::load(&bad.file().0).is_err(), "{case}: missing {key}");
    }
    let mut bad = make("maincoder-full");
    bad.tensors
        .iter_mut()
        .find(|t| t.name == "blk.0.attn_k_norm.weight")
        .unwrap()
        .data[..4]
        .fill(0);
    assert!(Model::load(&bad.file().0).is_err());
    let mut bad = make("phi3-long");
    bad.tensors
        .iter_mut()
        .find(|t| t.name == "rope_factors_short.weight")
        .unwrap()
        .data[..4]
        .fill(0);
    assert!(Model::load(&bad.file().0).is_err());
}

#[test]
fn phi3_chooses_divisors_per_requested_context() {
    longrope_divisors("phi3");
}

#[test]
fn asymmetric_tying_and_family_specific_layouts_are_checked() {
    for (case, remove) in [
        ("codeshell-full", "output.weight"),
        ("codeshell-reverse", "output.weight"),
        ("falcon-dual", "blk.1.attn_norm_2.weight"),
        ("jais2-fused", "blk.0.ffn_down.bias"),
        ("deci-biased", "blk.0.ffn_gate.weight"),
    ] {
        let mut m = make(case);
        let before = m.tensors.len();
        m.tensors.retain(|t| t.name != remove);
        assert_eq!(m.tensors.len() + 1, before);
        assert!(Model::load(&m.file().0).is_err(), "{case}");
    }
    // Original Falcon declares fused, unbiased QKV only. A permissive
    // loader would incorrectly treat these as generic dense attention.
    for mode in ["biased", "separate"] {
        let mut m = make("falcon-base");
        if mode == "biased" {
            tiny::generator(&mut m.tensors, false)("blk.1.attn_qkv.bias".into(), &[32]);
        } else {
            m.tensors.retain(|t| t.name != "blk.0.attn_qkv.weight");
            let mut add = tiny::generator(&mut m.tensors, false);
            for (suffix, width) in [("q", 16), ("k", 8), ("v", 8)] {
                add(format!("blk.0.attn_{suffix}.weight"), &[16, width]);
            }
        }
        assert!(Model::load(&m.file().0).is_err(), "falcon-{mode}");
    }
    let mut deci = make("deci-full");
    deci.metadata
        .insert("deci.attention.head_count_kv".into(), Value::U32(0));
    assert!(Model::load(&deci.file().0).is_err());
}

#[test]
fn absolute_positions_and_alibi_inputs_are_shape_checked_and_bound_to_state() {
    for (case, name) in [
        ("starcoder-full", "position_embd.weight"),
        ("starcoder-base", "blk.1.attn_qkv.bias"),
        ("jais-base", "blk.1.ffn_gate.bias"),
        ("mpt-norm", "blk.0.attn_k_norm.weight"),
        ("mpt-norm-bias", "blk.1.attn_q_norm.weight"),
    ] {
        let mut model = make(case);
        let before = model.tensors.len();
        model.tensors.retain(|t| t.name != name);
        assert_eq!(before, model.tensors.len() + 1);
        assert!(Model::load(&model.file().0).is_err(), "{case} {name}");
    }
    for value in [f32::NAN, -1., f32::INFINITY] {
        let mut model = make("mpt-abs");
        model
            .metadata
            .insert("mpt.attention.max_alibi_bias".into(), Value::F32(value));
        assert!(Model::load(&model.file().0).is_err());
    }
    let mut model = make("mpt-awq");
    let divisor = model
        .tensors
        .iter_mut()
        .find(|t| t.name.ends_with(".ffn.act.scales"))
        .unwrap();
    divisor.data[..4].fill(0);
    assert!(Model::load(&model.file().0).is_err());

    // Validate the full learned table, even if execution requests only
    // the prefix. A changed row outside this prefix still binds the state.
    for name in [
        "position_embd.weight",
        "blk.0.attn_k_norm.bias",
        "blk.1.ffn.act.scales",
    ] {
        let mut model = make("mpt-all");
        let load = |m: &Tiny| {
            let model = Model::load_with_options(
                &m.file().0,
                &llama_inference::LoadOptions {
                    context_length: 16,
                    ..Default::default()
                },
            )
            .unwrap();
            Context::new(model.runtime_model().unwrap(), ContextOptions::default()).unwrap()
        };
        let mut before = load(&model);
        before.decode_batch(&batch()[..3]).unwrap();
        let state = before.save_state().unwrap();
        let tensor = model.tensors.iter_mut().find(|t| t.name == name).unwrap();
        let last = tensor.data.len() - 4;
        tensor.data[last..].copy_from_slice(&2.75_f32.to_le_bytes());
        let mut after = load(&model);
        let empty = after.save_state().unwrap();
        assert!(after.restore_state(&state).is_err(), "{name}");
        assert_eq!(after.save_state().unwrap(), empty);
    }
}

#[test]
fn scaled_decoder_longrope_binds_to_each_sequence_capacity() {
    for arch in ["minicpm", "mistral3", "granite", "deci"] {
        longrope_divisors(arch);
    }
}

fn longrope_divisors(arch: &str) {
    use llama_inference::LoadOptions;
    let full = make(&format!("{arch}-long"));
    let short = Model::load_with_options(
        &full.file().0,
        &LoadOptions {
            context_length: 128,
            ..Default::default()
        },
    )
    .unwrap();
    let rows = |m: Model| {
        Context::new(m.runtime_model().unwrap(), Default::default())
            .unwrap()
            .decode_batch(&batch())
            .unwrap()
    };
    let expected = rows(make(&format!("{arch}-short")).model());
    assert_eq!(rows(short), expected);
    assert_ne!(rows(full.model()), expected);
    // Both native contexts share a single immutable model loaded for the long plan.
    use llama_model_runtime::{NativeBatchToken, NativeContext, NativeContextOptions};
    let mut both = make(&format!("{arch}-long"));
    both.metadata.insert(
        format!("{arch}.rope.scaling.original_context_length"),
        Value::U32(256),
    );
    let shared = both.model().runtime_model().unwrap();
    let tokens = batch()
        .into_iter()
        .map(NativeBatchToken::from)
        .collect::<Vec<_>>();
    let decode = |maximum_sequences| {
        NativeContext::new(
            shared.clone(),
            NativeContextOptions {
                context_tokens: 512,
                maximum_sequences,
                microbatch_tokens: 4,
                maximum_batch_tokens: 8,
                unified: false,
            },
        )
        .unwrap()
        .decode_batch(&tokens)
        .unwrap()
    };
    assert_eq!(decode(2), expected);
    assert_eq!(decode(1), rows(full.model()));
}

fn prediction_bytes(rows: &[llama_model_runtime::TokenOutput]) -> Vec<u8> {
    assert_eq!(rows.len(), 8);
    let mut data = Vec::new();
    for logits in [true, false] {
        for row in rows {
            let values = if logits { &row.logits } else { &row.embedding };
            let values = values.as_ref().unwrap();
            assert_eq!(values.len(), 16);
            for value in values {
                assert!(value.is_finite());
                data.extend_from_slice(&value.to_le_bytes());
            }
        }
    }
    data
}

/// Each digest concatenates every generated logit, then every raw embedding,
/// across all eight positions. Both controls run without consulting Rust values.
#[test]
fn additional_decoders_match_independent_cpu_profiles() {
    check_profiles(
        &ADDITIONAL,
        native_profile::source_profile(
            include_str!("../../../fixtures/inference/transformer/additional-msvc.tsv"),
            include_str!("../../../fixtures/inference/transformer/additional-gnu.tsv"),
        ),
    );
}

#[test]
fn rotary_families_match_independent_cpu_profiles() {
    check_profiles(
        &ROTARY,
        native_profile::source_profile(
            include_str!("../../../fixtures/inference/transformer/rotary-msvc.tsv"),
            include_str!("../../../fixtures/inference/transformer/rotary-gnu.tsv"),
        ),
    );
}

#[test]
fn positional_families_match_independent_cpu_profiles() {
    check_profiles(
        &POSITIONAL,
        native_profile::source_profile(
            include_str!("../../../fixtures/inference/transformer/positional-msvc.tsv"),
            include_str!("../../../fixtures/inference/transformer/positional-gnu.tsv"),
        ),
    );
}

fn check_profiles(cases: &[&str], capture: &str) {
    use llama_conformance::digest::sha256;
    use llama_model_runtime::{
        Input, NativeBatchToken, NativeContext, NativeContextOptions, NativeExecutionOptions,
        NativeKvType::{F16, F32},
        NativeProfile::Upstream4a32c88f,
    };
    let profiles = [
        (F32, false),
        (F16, false),
        (F16, true),
        (F32, false),
        (F32, false),
    ];
    assert_eq!(capture.lines().count(), cases.len() + 1);
    let mut total = 0;
    for (&case, line) in cases.iter().zip(capture.lines().skip(1)) {
        let fields: Vec<_> = line.split('\t').collect();
        assert_eq!(fields.len(), profiles.len() + 3);
        assert_eq!(fields[0], case);
        let example = make(case);
        assert_eq!(
            sha256(&example.bytes()),
            fields[1],
            "{case} generator drift"
        );
        let runtime = example.model().runtime_model().unwrap();
        assert_eq!(runtime.architecture().name, case.split_once('-').unwrap().0);
        let family = llama_model_runtime::transformer::Family::ALL
            .into_iter()
            .find(|f| f.name() == runtime.architecture().name)
            .unwrap();
        assert_eq!(
            family.rope_type(),
            fields[2].parse::<i32>().unwrap(),
            "{case}"
        );
        let mut inputs = batch();
        for (mode, (kv, flash_attention)) in profiles.into_iter().enumerate() {
            if mode == 3 {
                for token in &mut inputs {
                    token.input = Input::Embedding(
                        (0..16)
                            .map(|j| (((13 * token.position + 7 * j) % 31) as f32 - 15.) / 64.)
                            .collect(),
                    );
                }
            } else if mode == 4 {
                inputs = batch();
            }
            let mut ctx = NativeContext::new_with_profile(
                runtime.clone(),
                NativeContextOptions {
                    context_tokens: 512,
                    maximum_sequences: 1,
                    microbatch_tokens: 512,
                    maximum_batch_tokens: 512,
                    unified: false,
                },
                kv,
                kv,
                NativeExecutionOptions {
                    flash_attention,
                    ..Default::default()
                },
                Upstream4a32c88f,
            )
            .unwrap();
            let mut tokens: Vec<_> = inputs.iter().cloned().map(NativeBatchToken::from).collect();
            let mut rows = Vec::new();
            for (chunk, slice) in tokens.chunks_mut(3).enumerate() {
                if mode == 4 && chunk == 2 {
                    assert!(ctx.remove_range(0, 0, 2).unwrap());
                    ctx.shift_range(0, 2, 6, -2).unwrap();
                    for t in slice.iter_mut() {
                        t.position -= 2;
                    }
                }
                rows.extend(ctx.decode_batch(slice).unwrap());
            }
            let bytes = prediction_bytes(&rows);
            if matches!(mode, 0 | 3) {
                let strict = Context::new(
                    runtime.clone(),
                    ContextOptions {
                        microbatch_tokens: 3,
                        ..Default::default()
                    },
                )
                .unwrap()
                .decode_batch(&inputs)
                .unwrap();
                assert_eq!(
                    sha256(&prediction_bytes(&strict)),
                    sha256(&bytes),
                    "{case} strict vs native mode {mode}"
                );
            }
            if cfg!(all(
                target_arch = "x86_64",
                any(
                    all(target_os = "windows", target_env = "msvc"),
                    all(target_os = "linux", target_env = "gnu")
                )
            )) {
                assert_eq!(sha256(&bytes), fields[mode + 3], "{case} profile {mode}");
            }
            total += bytes.len() / 4;
        }
    }
    assert_eq!(total, cases.len() * 5 * 8 * 32);
    println!(
        "Additional CPU: {total} values across {} models and five profiles",
        cases.len()
    );
}

#[test]
fn scaled_decoder_states_are_bound_to_graph_modifiers() {
    for (case, key, value) in [
        (
            "jais-alibi",
            "jais.attention.max_alibi_bias",
            Value::F32(3.75),
        ),
        ("mpt-all", "mpt.attention.max_alibi_bias", Value::F32(0.0)),
        (
            "mistral3-yarn",
            "mistral3.rope.scaling.yarn_log_multiplier",
            Value::F32(0.25),
        ),
        ("granite-scaled", "granite.embedding_scale", Value::F32(1.5)),
        (
            "granite-scaled",
            "granite.attention.scale",
            Value::F32(0.75),
        ),
        (
            "granite-scaled",
            "granite.rope.scaling.finetuned",
            Value::Bool(false),
        ),
        ("minicpm-scaled", "minicpm.logit_scale", Value::F32(4.0)),
        ("minicpm-scaled", "minicpm.residual_scale", Value::F32(2.0)),
        (
            "mistral3-temp",
            "mistral3.attention.temperature_scale",
            Value::F32(0.875),
        ),
    ] {
        let mut source = make(case);
        let mut ctx = Context::new(
            source.model().runtime_model().unwrap(),
            ContextOptions::default(),
        )
        .unwrap();
        ctx.decode_batch(&batch()[..3]).unwrap();
        let state = ctx.save_state().unwrap();
        assert_ne!(
            source.metadata.insert(key.into(), value.clone()),
            Some(value)
        );
        let mut changed = Context::new(
            source.model().runtime_model().unwrap(),
            ContextOptions::default(),
        )
        .unwrap();
        let before = changed.save_state().unwrap();
        assert!(changed.restore_state(&state).is_err(), "{case}: {key}");
        assert_eq!(changed.save_state().unwrap(), before);
    }
}
