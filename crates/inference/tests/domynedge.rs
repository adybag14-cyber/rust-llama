//! Domyn Edge variable-width full/local attention and independent RoPE.
use llama_gguf::Value;
use llama_inference::Model;
use llama_model_runtime::{Context, ContextOptions};
#[path = "support/native_profile.rs"]
mod native_profile;
#[path = "support/tiny.rs"]
mod tiny;
#[path = "support/window.rs"]
mod window;
use tiny::{Tiny, array, batch};

const CASES: [&str; 12] = [
    "domynedge-nonpow2",
    "domynedge-2kv",
    "domynedge-gqa",
    "domynedge-swa",
    "domynedge-swawide",
    "domynedge-fused",
    "domynedge-untied",
    "domynedge-half",
    "domynedge-partial",
    "domynedge-independent",
    "domynedge-linear",
    "domynedge-full",
];
fn edge(case: &str) -> Tiny {
    let (_, mode) = case.split_once('-').unwrap();
    let mut metadata = tiny::metadata(case);
    let (full, local) = match mode {
        "swawide" => (4u64, 8u64),
        "nonpow2" => (12, 6),
        _ => (8, 4),
    };
    let (heads, kv) = match mode {
        "2kv" => (2, 2),
        "gqa" => (4, 2),
        _ => (2, 1),
    };
    let mask = [true, false, true, false];
    let rotate = match mode {
        "independent" => [false, true, true, false],
        "full" => [true, true, true, true],
        _ => mask,
    };
    for (key, value) in [
        ("block_count", 4),
        ("context_length", 64),
        ("embedding_length", 16),
        ("feed_forward_length", 24),
        ("attention.head_count", heads),
        ("attention.head_count_kv", kv),
        ("attention.key_length", full),
        ("attention.value_length", full),
        ("attention.key_length_swa", local),
        ("attention.value_length_swa", local),
        ("rope.dimension_count", full),
        (
            "rope.dimension_count_swa",
            if mode == "partial" { 2 } else { local },
        ),
        (
            "attention.sliding_window",
            if mode == "untied" { 1 } else { 3 },
        ),
    ] {
        metadata.insert(format!("domynedge.{key}"), Value::U32(value as u32));
    }
    for (key, values) in [("sliding_window_pattern", mask), ("rope_pattern", rotate)] {
        metadata.insert(
            format!("domynedge.attention.{key}"),
            array(7, values.into_iter().map(Value::Bool)),
        );
    }
    metadata.insert(
        "domynedge.attention.layer_norm_rms_epsilon".into(),
        Value::F32(1e-6),
    );
    if mode == "linear" {
        metadata.insert(
            "domynedge.rope.scaling.type".into(),
            Value::String("linear".into()),
        );
        metadata.insert("domynedge.rope.scaling.factor".into(), Value::F32(3.));
    }
    let mut tensors = Vec::new();
    {
        let mut add = tiny::generator(&mut tensors, mode == "half");
        add("token_embd.weight".into(), &[16, 16]);
        add("output_norm.weight".into(), &[16]);
        if mode == "untied" {
            add("output.weight".into(), &[16, 16]);
        }
        for (i, is_local) in mask.into_iter().enumerate() {
            let h = if is_local { local } else { full };
            let mut block = |name: &str, dims: &[u64]| add(format!("blk.{i}.{name}.weight"), dims);
            block("attn_norm", &[16]);
            if mode == "fused" {
                block("attn_qkv", &[16, 4 * h]);
            } else {
                block("attn_q", &[16, heads * h]);
                block("attn_k", &[16, kv * h]);
                block("attn_v", &[16, kv * h]);
            }
            block("attn_k_norm", &[h]);
            block("attn_output", &[heads * h, 16]);
            block("post_attention_norm", &[16]);
            block("ffn_norm", &[16]);
            block("ffn_gate", &[16, 24]);
            block("ffn_up", &[16, 24]);
            block("ffn_down", &[24, 16]);
            block("post_ffw_norm", &[16]);
        }
    }
    Tiny { metadata, tensors }
}

#[test]
fn domynedge_logits_and_embeddings_match_native_profiles() {
    tiny::compare(
        &CASES,
        edge,
        native_profile::source_profile(
            include_str!("../../../fixtures/inference/domynedge/rows-msvc.tsv"),
            include_str!("../../../fixtures/inference/domynedge/rows-gnu.tsv"),
        ),
    );
}

#[test]
fn variable_width_swa_preserves_transactional_state() {
    for case in [
        "domynedge-swawide",
        "domynedge-gqa",
        "domynedge-independent",
    ] {
        window::check(case, edge);
    }
    let mut context = Context::new(
        edge("domynedge-swa").model().runtime_model().unwrap(),
        ContextOptions::default(),
    )
    .unwrap();
    context.decode_batch(&batch()[..3]).unwrap();
    let bytes = context.save_state().unwrap();
    let mut other = Context::new(
        edge("domynedge-independent")
            .model()
            .runtime_model()
            .unwrap(),
        ContextOptions::default(),
    )
    .unwrap();
    assert!(other.restore_state(&bytes).is_err());
    assert_eq!(other.sequence_count(), 0);
}

#[test]
fn invalid_rotation_and_window_geometry_is_not_silently_defaulted() {
    for (key, value) in [
        ("rope.dimension_count_swa", Value::U32(6)),
        ("rope.dimension_count_swa", Value::U32(3)),
        ("rope.dimension_count", Value::U32(10)),
        ("attention.value_length_swa", Value::U32(8)),
        ("attention.sliding_window", Value::U32(0)),
        ("attention.sliding_window_pattern", Value::U32(2)),
        (
            "attention.rope_pattern",
            array(7, [Value::Bool(true)].into_iter()),
        ),
        ("attention.rope_pattern", array(4, (0..4).map(Value::U32))),
    ] {
        let mut m = edge("domynedge-swa");
        m.metadata.insert(format!("domynedge.{key}"), value);
        assert!(Model::load(&m.file().0).is_err(), "{key}");
    }
    for key in [
        "rope.dimension_count_swa",
        "attention.rope_pattern",
        "attention.sliding_window_pattern",
    ] {
        let mut m = edge("domynedge-swa");
        m.metadata.remove(&format!("domynedge.{key}"));
        assert!(Model::load(&m.file().0).is_err(), "{key}");
    }
    let mut m = edge("domynedge-swa");
    m.tensors
        .iter_mut()
        .find(|t| t.name == "blk.0.attn_k_norm.weight")
        .unwrap()
        .name = "blk.0.attn_q_norm.weight".into();
    assert!(Model::load(&m.file().0).is_err());
}
