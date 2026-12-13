//! Independent current upstream captures for twelve dense causal decoder graphs.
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
    let kv = if arch == "qwen" || mode == "full" || mode == "both-partial" {
        2u64
    } else {
        1
    };
    let gelu = matches!(arch, "phi2" | "starcoder2");
    let ln = gelu || arch == "stablelm";
    let biased = gelu || mode == "biased" || arch == "qwen";
    let fused = mode.contains("fused") || arch == "qwen";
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
            if mode.contains("partial") { 4 } else { 8 },
        ),
    ] {
        metadata.insert(format!("{arch}.{key}"), Value::U32(value as u32));
    }
    if mode.contains("clamp") {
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
        add("token_embd.weight".into(), &[16, 16]);
        if arch != "olmo" {
            add("output_norm.weight".into(), &[16]);
        }
        if ln {
            add("output_norm.bias".into(), &[16]);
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
                    ln,
                );
            }
            if fused {
                push("attn_qkv", &[16, 16 + kv * 16], biased);
            } else {
                push("attn_q", &[16, 16], biased);
                push("attn_k", &[16, 8 * kv], biased);
                push("attn_v", &[16, 8 * kv], biased);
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
            push("attn_output", &[16, 16], gelu);
            if !matches!(arch, "phi2" | "plamo" | "olmo") && mode != "parallel" {
                push(
                    if arch == "olmo2" {
                        "post_ffw_norm"
                    } else {
                        "ffn_norm"
                    },
                    &[16],
                    ln && mode != "qonly",
                );
            }
            if !gelu && arch != "phi3" {
                push("ffn_gate", &[16, 24], false);
            }
            push("ffn_up", &[16, if arch == "phi3" { 48 } else { 24 }], gelu);
            push("ffn_down", &[24, 16], gelu);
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
    use llama_inference::LoadOptions;
    let full = make("phi3-long");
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
    let expected = rows(make("phi3-short").model());
    assert_eq!(rows(short), expected);
    assert_ne!(rows(full.model()), expected);
    // Both native contexts share a single immutable model loaded for the long plan.
    use llama_model_runtime::{NativeBatchToken, NativeContext, NativeContextOptions};
    let mut both = make("phi3-long");
    both.metadata.insert(
        "phi3.rope.scaling.original_context_length".into(),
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
