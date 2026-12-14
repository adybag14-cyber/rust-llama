//! Frozen and current causal LiquidAI differential fixtures.
#[allow(dead_code)]
#[path = "support/tiny.rs"]
mod tiny;
use llama_gguf::Value;
use llama_quant::DType;
use tiny::Tiny;

const CASES: [&str; 12] = [
    "pair",
    "middle",
    "half",
    "q8",
    "fused",
    "groups",
    "moe-pair",
    "moe-middle",
    "moe-half",
    "moe-q8",
    "moe-fused",
    "moe-groups",
];
fn tiny_model(label: &str) -> Tiny {
    let (arch, case) = match label.strip_prefix("moe-") {
        None => ("lfm2", label),
        Some(k) => ("lfm2moe", k),
    };
    let (width, heads, groups, kernel, format, tied, kv) = match case {
        "pair" => (16u64, 2u64, 2u64, 3u64, DType::F32, true, vec![0, 2]),
        "middle" => (16, 4, 1, 5, DType::F32, false, vec![1, 0, 0, 1]),
        "half" => (32, 4, 2, 3, DType::F16, false, vec![0, 0, 2, 0, 2]),
        "q8" => (32, 4, 2, 4, DType::Q8_0, true, vec![2, 0, 2, 0]),
        "fused" => (32, 4, 2, 2, DType::F32, false, vec![0, 2, 0]),
        "groups" => (32, 8, 2, 4, DType::F32, true, vec![0, 2, 0, 2]),
        _ => panic!("unknown LFM2 fixture"),
    };
    let active = match case {
        "middle" => 1u32,
        "half" => 3,
        _ => 2,
    };
    let lead = u32::from(matches!(case, "middle" | "half" | "q8"));
    let special = case == "groups";
    let expert_width = if case == "half" { 2 * width } else { width };
    let mut metadata = tiny::metadata(&format!("{arch}-{case}"));
    if arch == "lfm2moe" {
        for (key, n) in [
            ("expert_count", 4),
            ("expert_used_count", active),
            ("expert_feed_forward_length", expert_width as u32),
            ("leading_dense_block_count", lead),
            ("expert_gating_func", if special { 1 } else { 2 }),
        ] {
            metadata.insert(format!("{arch}.{key}"), Value::U32(n));
        }
        // Deliberately present but unused in both upstream LFM2 loaders.
        if special {
            metadata.insert(format!("{arch}.expert_weights_scale"), Value::F32(1.25));
        }
    }
    for (key, n) in [
        ("block_count", kv.len() as u64),
        ("embedding_length", width),
        ("context_length", 512),
        ("feed_forward_length", 2 * width),
        ("attention.head_count", heads),
        ("shortconv.l_cache", kernel),
    ] {
        metadata.insert(format!("{arch}.{key}"), Value::U32(n as u32));
    }
    metadata.insert(
        format!("{arch}.attention.head_count_kv"),
        Value::Array {
            element_type: 5,
            values: kv.iter().copied().map(Value::I32).collect(),
        },
    );
    metadata.insert(format!("{arch}.rope.freq_base"), Value::F32(1_000_000.));
    metadata.insert(
        format!("{arch}.attention.layer_norm_rms_epsilon"),
        Value::F32(1e-5),
    );
    let mut tensors = Vec::new();
    {
        let mut gen_tensor = tiny::generator(&mut tensors, false);
        gen_tensor("token_embd.weight".into(), &[width, tiny::VOCAB as u64]);
        gen_tensor("token_embd_norm.weight".into(), &[width]);
        if !tied {
            gen_tensor("output.weight".into(), &[width, tiny::VOCAB as u64]);
        }
        for (i, nkv) in kv.into_iter().enumerate() {
            let mut add = |name: &str, dims: &[u64]| gen_tensor(format!("blk.{i}.{name}"), dims);
            add("attn_norm.weight", &[width]);
            add("ffn_norm.weight", &[width]);
            if arch == "lfm2moe" && i >= lead as usize {
                add("ffn_gate_inp.weight", &[width, 4]);
                add("ffn_gate_exps.weight", &[width, expert_width, 4]);
                add("ffn_up_exps.weight", &[width, expert_width, 4]);
                add("ffn_down_exps.weight", &[expert_width, width, 4]);
                add("exp_probs_b.bias", &[4]);
            } else {
                add("ffn_gate.weight", &[width, 2 * width]);
                add("ffn_up.weight", &[width, 2 * width]);
                add("ffn_down.weight", &[2 * width, width]);
            }
            if nkv == 0 {
                add("shortconv.in_proj.weight", &[width, 3 * width]);
                add("shortconv.conv.weight", &[kernel, width]);
                add("shortconv.out_proj.weight", &[width, width]);
            } else {
                let dim = width / heads;
                if case == "fused" {
                    add("attn_qkv.weight", &[width, width + 2 * groups * dim]);
                } else {
                    add("attn_q.weight", &[width, width]);
                    add("attn_k.weight", &[width, groups * dim]);
                    add("attn_v.weight", &[width, groups * dim]);
                }
                add("attn_q_norm.weight", &[dim]);
                add("attn_k_norm.weight", &[dim]);
                add("attn_output.weight", &[width, width]);
            }
        }
    }
    for t in &mut tensors {
        if format != DType::F32
            && t.dimensions.len() >= 2
            && !t.name.ends_with(".shortconv.conv.weight")
            && !t.name.ends_with(".ffn_gate_inp.weight")
        {
            let floats = t
                .data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect::<Vec<_>>();
            t.data = llama_quant::quantize(format, &floats).unwrap();
            t.dtype = format;
        }
    }
    Tiny { metadata, tensors }
}

#[path = "support/hybrid.rs"]
mod hybrid;
use hybrid::{check_reference, check_rollback, context};
use llama_inference::Model;

const REFERENCES: &str = include_str!("../../../fixtures/inference/lfm2/logits.tsv");

#[test]
fn original_dense_and_routed_rows() {
    for case in CASES {
        check_reference(case, &tiny_model(case), REFERENCES);
    }
}

#[test]
fn convolution_history_is_transactional_across_forks_and_restores() {
    for case in ["middle", "moe-half"] {
        let model = tiny_model(case).model();
        let before = check_rollback(&model);
        for name in [
            "blk.1.shortconv.conv.weight",
            "blk.1.shortconv.in_proj.weight",
            "blk.1.exp_probs_b.bias",
        ] {
            if case == "middle" && name.ends_with("bias") {
                continue;
            }
            let mut altered = tiny_model(case);
            altered
                .tensors
                .iter_mut()
                .find(|t| t.name == name)
                .unwrap()
                .data[1] ^= 1;
            let mut other = context(&altered.model());
            let empty = other.save_state().unwrap();
            assert!(other.restore_state(&before).is_err());
            assert_eq!(empty, other.save_state().unwrap());
        }
    }
}

#[test]
fn only_kv_layers_grow() {
    let batch = tiny::batch();
    for case in ["middle", "moe-middle"] {
        let mut c = context(&tiny_model(case).model());
        c.decode_batch(&batch[..1]).unwrap();
        let bytes = c.state_bytes();
        let snapshot = c.save_state().unwrap().len();
        c.decode_batch(&batch[1..]).unwrap();
        // 7 more positions × 2 attention layers × key and value × one four-wide head.
        let delta = 7 * 2 * 2 * 4 * size_of::<f32>();
        assert_eq!(c.state_bytes(), bytes + delta);
        assert_eq!(c.save_state().unwrap().len(), snapshot + delta);
    }
}

#[test]
fn invalid_and_unsupported_graphs_are_not_silently_reinterpreted() {
    for kv in [
        vec![1, 0, 1],
        vec![1, 0, 0, -1],
        vec![1, 0, 0, 2],
        vec![0; 4],
        vec![1; 4],
    ] {
        let mut g = tiny_model("middle");
        g.metadata.insert(
            "lfm2.attention.head_count_kv".into(),
            Value::Array {
                element_type: 5,
                values: kv.into_iter().map(Value::I32).collect(),
            },
        );
        assert!(Model::load(&g.file().0).is_err());
    }
    for (key, n) in [
        ("shortconv.l_cache", 1),
        ("shortconv.l_cache", u32::MAX),
        ("attention.head_count", 0),
        ("attention.key_length", 1),
        ("attention.sliding_window", 1),
        ("decision_block_count", 1),
        ("block_count", u32::MAX),
        ("embedding_length", u32::MAX),
        ("expert_count", u32::MAX),
        ("expert_used_count", 0),
        ("expert_used_count", 5),
        ("expert_feed_forward_length", u32::MAX),
        ("expert_gating_func", 4),
        ("leading_dense_block_count", 5),
    ] {
        let mut g = tiny_model("moe-half");
        g.metadata.insert(format!("lfm2moe.{key}"), Value::U32(n));
        assert!(Model::load(&g.file().0).is_err(), "{key}={n}");
    }
    let mut g = tiny_model("middle");
    g.metadata
        .insert("lfm2.attention.causal".into(), Value::Bool(false));
    assert!(Model::load(&g.file().0).is_err());
    let mut g = tiny_model("moe-middle");
    g.tensors.retain(|t| t.name != "blk.1.exp_probs_b.bias");
    assert!(Model::load(&g.file().0).is_err());
    let mut g = tiny_model("pair");
    let t = g
        .tensors
        .iter_mut()
        .find(|t| t.name == "blk.0.shortconv.conv.weight")
        .unwrap();
    t.dtype = DType::F16;
    t.data.truncate(t.data.len() / 2);
    assert!(Model::load(&g.file().0).is_err());
}
