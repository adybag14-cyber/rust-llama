//! End-to-end sparse FFNs, generated independently of the reference CPU.
use llama_gguf::Value;
use llama_inference::{LoadOptions, Model};
use llama_model_runtime::{Context, ContextOptions};
use llama_quant::DType;
#[path = "support/tiny.rs"]
mod tiny;
use tiny::{Tiny, batch};
#[path = "support/native_profile.rs"]
mod native_profile;

const CASES: [&str; 15] = [
    "llama-bias",
    "qwen3moe-equal",
    "qwen2moe-all",
    "llama-mixtral",
    "llama-top1",
    "llama-tied",
    "llama-q8",
    "qwen2moe-shared",
    "qwen2moe-fallback",
    "qwen2moe-f16",
    "qwen2moe-q8",
    "qwen3moe-fused",
    "qwen3moe-top3",
    "qwen3moe-tied",
    "qwen3moe-q8",
];
fn routed(case: &str) -> Tiny {
    let (arch, variant) = case.split_once('-').unwrap();
    let width: u64 = if variant == "q8" { 32 } else { 16 };
    let head = width / 2;
    let experts = 4;
    let active = match variant {
        "top1" => 1,
        "top3" => 3,
        "all" => 4,
        _ => 2,
    };
    let expert_width = if variant == "q8" { 32 } else { 12 };
    let ffn = if arch == "llama" {
        expert_width
    } else {
        expert_width * active
    };
    let shared_width = if variant == "fallback" { ffn } else { 20 };
    let mut metadata = tiny::metadata(case);
    for (name, n) in [
        ("context_length", 512),
        ("embedding_length", width),
        ("attention.head_count", 2),
        ("attention.head_count_kv", 1),
        ("block_count", 2),
        ("feed_forward_length", ffn),
        ("expert_count", experts),
        ("expert_used_count", active),
    ] {
        metadata.insert(format!("{arch}.{name}"), Value::U32(n as u32));
    }
    if arch != "llama" && variant != "fallback" {
        metadata.insert(
            format!("{arch}.expert_feed_forward_length"),
            Value::U32(expert_width as u32),
        );
    }
    if arch == "qwen2moe" && variant != "fallback" {
        metadata.insert(
            format!("{arch}.expert_shared_feed_forward_length"),
            Value::U32(shared_width as u32),
        );
    }
    metadata.insert(
        format!("{arch}.attention.layer_norm_rms_epsilon"),
        Value::F32(1e-5),
    );
    if variant == "top3" {
        metadata.insert(
            format!("{arch}.rope.scaling.type"),
            Value::String("yarn".into()),
        );
        metadata.insert(format!("{arch}.rope.scaling.factor"), Value::F32(4.0));
    }
    let mut tensors = Vec::new();
    {
        let mut tensor = tiny::generator(&mut tensors, false);
        tensor("token_embd.weight".into(), &[width, 16]);
        tensor("output_norm.weight".into(), &[width]);
        if variant != "tied" {
            tensor("output.weight".into(), &[width, 16]);
        }
        for i in 0..2 {
            let mut block =
                |name: &str, dims: &[u64]| tensor(format!("blk.{i}.{name}.weight"), dims);
            block("attn_norm", &[width]);
            if variant == "fused" {
                block("attn_qkv", &[width, width + head * 2]);
            } else {
                block("attn_q", &[width, width]);
                block("attn_k", &[width, head]);
                block("attn_v", &[width, head]);
            }
            if arch == "qwen3moe" {
                block("attn_q_norm", &[head]);
                block("attn_k_norm", &[head]);
            }
            block("attn_output", &[width, width]);
            block("ffn_norm", &[width]);
            block("ffn_gate_inp", &[width, experts]);
            block("ffn_gate_exps", &[width, expert_width, experts]);
            block("ffn_up_exps", &[width, expert_width, experts]);
            block("ffn_down_exps", &[expert_width, width, experts]);
            if variant == "bias" {
                tensor(format!("blk.{i}.attn_output.bias"), &[width]);
            } else if arch == "qwen2moe" {
                block("ffn_gate_inp_shexp", &[width]);
                block("ffn_gate_shexp", &[width, shared_width]);
                block("ffn_up_shexp", &[width, shared_width]);
                block("ffn_down_shexp", &[shared_width, width]);
                for (key, n) in [("q", width), ("k", head), ("v", head)] {
                    tensor(format!("blk.{i}.attn_{key}.bias"), &[n]);
                }
            }
        }
    }
    if variant == "equal" {
        for t in tensors
            .iter_mut()
            .filter(|t| t.name.ends_with("ffn_gate_inp.weight"))
        {
            t.data.fill(0);
        }
    }
    if matches!(variant, "f16" | "q8") {
        for t in tensors
            .iter_mut()
            .filter(|t| t.name.ends_with("_exps.weight"))
        {
            let values: Vec<_> = t
                .data
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect();
            t.dtype = if variant == "q8" {
                DType::Q8_0
            } else {
                DType::F16
            };
            t.data = llama_quant::quantize(t.dtype, &values).unwrap();
        }
    }
    Tiny { metadata, tensors }
}

#[test]
fn routing_validation_rejects_bad_counts_layouts_and_extra_experts() {
    for (name, value) in [
        ("expert_count", 0),
        ("expert_count", 1025),
        ("expert_used_count", 0),
        ("expert_used_count", 5),
        ("attention.sliding_window", 5),
        ("expert_group_count", 2),
        ("expert_shared_feed_forward_length", 1),
        ("expert_feed_forward_length", 99),
        ("attention.key_length", 4),
        ("rope.dimension_count", 2),
        ("block_count", 513),
    ] {
        let mut tiny = routed("qwen3moe-fused");
        tiny.metadata
            .insert(format!("qwen3moe.{name}"), Value::U32(value));
        assert!(Model::load(&tiny.file().0).is_err(), "{name}");
    }
    let mut tiny = routed("llama-mixtral");
    let x = tiny
        .tensors
        .iter_mut()
        .find(|t| t.name == "blk.1.ffn_down_exps.weight")
        .unwrap();
    x.dimensions.swap(1, 2);
    assert!(Model::load(&tiny.file().0).is_err());
    let mut tiny = routed("qwen2moe-shared");
    tiny.tensors
        .retain(|t| t.name != "blk.1.ffn_gate_inp_shexp.weight");
    assert!(Model::load(&tiny.file().0).is_err());
    let mut tiny = routed("qwen3moe-fused");
    tiny.tensors
        .retain(|t| t.name != "blk.0.attn_k_norm.weight");
    assert!(Model::load(&tiny.file().0).is_err());
    let mut tiny = routed("qwen2moe-f16");
    tiny.metadata
        .insert("qwen2moe.expert_count".into(), Value::I32(4));
    assert!(Model::load(&tiny.file().0).is_err());
    let tiny = routed("llama-q8");
    let limited = LoadOptions {
        max_decoded_weight_bytes: 1024,
        ..Default::default()
    };
    assert!(Model::load_with_options(&tiny.file().0, &limited).is_err());
}

#[test]
fn branches_rollback_after_partial_routing_and_cannot_reuse_another_top_k_state() {
    for case in ["llama-mixtral", "qwen2moe-q8", "qwen3moe-fused"] {
        let mut tiny = routed(case);
        let model = tiny.model().runtime_model().unwrap();
        let mut context = Context::new(model.clone(), ContextOptions::default()).unwrap();
        let input = batch();
        context.decode_batch(&input[..3]).unwrap();
        let before = context.save_state().unwrap();
        let mut count = 0;
        let cancelled = context.decode_batch_with_cancel(&input[3..], || {
            count += 1;
            count == 5
        });
        assert_eq!(
            cancelled.unwrap_err(),
            llama_model_runtime::Error::Cancelled
        );
        assert_eq!(before, context.save_state().unwrap());
        let output = context.decode_batch(&input[3..]).unwrap();
        let mut restored = Context::new(model, ContextOptions::default()).unwrap();
        restored.restore_state(&before).unwrap();
        assert_eq!(restored.decode_batch(&input[3..]).unwrap(), output);
        let arch = case.split('-').next().unwrap();
        tiny.metadata
            .insert(format!("{arch}.expert_used_count"), Value::U32(1));
        let mut different = Context::new(
            tiny.model().runtime_model().unwrap(),
            ContextOptions::default(),
        )
        .unwrap();
        assert!(different.restore_state(&before).is_err());
    }
}

#[test]
fn undefined_shared_gate_rolls_back_after_the_second_layer() {
    let mut tiny = routed("qwen2moe-shared");
    tiny.tensors
        .iter_mut()
        .find(|t| t.name == "blk.1.ffn_gate_inp_shexp.weight")
        .unwrap()
        .data
        .fill(0);
    let mut ctx = Context::new(
        tiny.model().runtime_model().unwrap(),
        ContextOptions::default(),
    )
    .unwrap();
    let before = ctx.save_state().unwrap();
    assert!(matches!(
        ctx.decode_batch(&batch()),
        Err(llama_model_runtime::Error::NonFinite(_))
    ));
    assert_eq!(ctx.save_state().unwrap(), before);
    assert_eq!(ctx.reserved_state_bytes(), 0);
}

#[test]
fn moe_logits_and_embeddings_match_native_profiles() {
    tiny::compare(
        &CASES,
        routed,
        native_profile::source_profile(
            include_str!("../../../fixtures/inference/moe/rows-msvc.tsv"),
            include_str!("../../../fixtures/inference/moe/rows-gnu.tsv"),
        ),
    );
}

#[test]
fn endian_normalization_preserves_packed_expert_slices_and_context() {
    use llama_gguf::{Endian, GgufSet, ShardLimits, endian};
    for key in CASES {
        let raw = routed(key).bytes();
        let mut big = Vec::new();
        endian::convert(std::io::Cursor::new(&raw), &mut big, Endian::Big).unwrap();
        let results = |bytes| {
            let gguf = GgufSet::from_bytes(bytes, ShardLimits::default()).unwrap();
            let model = Model::load_from_gguf(gguf, &LoadOptions::default()).unwrap();
            let mut context = Context::new(
                model.runtime_model().unwrap(),
                ContextOptions {
                    microbatch_tokens: 3,
                    ..Default::default()
                },
            )
            .unwrap();
            let outputs = context.decode_batch(&batch()).unwrap();
            (outputs, context.save_state().unwrap())
        };
        let (expected, state) = results(raw);
        let (actual, reloaded) = results(big);
        assert_eq!(actual, expected, "{key}");
        assert_eq!(reloaded, state, "{key}");
    }
}
