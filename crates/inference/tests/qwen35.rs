//! Independent scalar CPU comparisons for dense text Qwen3.5, including
//! interleaved cache kinds, grouped gated delta and packed projections.
#[allow(dead_code)]
#[path = "support/tiny.rs"]
mod tiny;
use llama_gguf::Value;
use llama_quant::DType;
use tiny::Tiny;

const CASES: [&str; 5] = ["pair", "groups", "flags", "half", "q8"];
fn tiny_model(case: &str) -> Tiny {
    let (width, heads, groups, state, kernel, format, tied, recurrent) = match case {
        "pair" => (
            16u64,
            2u64,
            2u64,
            8u64,
            4u64,
            DType::F32,
            true,
            vec![true, false],
        ),
        "groups" => (
            32,
            4,
            2,
            16,
            4,
            DType::F32,
            false,
            vec![true, true, true, false],
        ),
        "flags" => (
            16,
            4,
            2,
            8,
            4,
            DType::F32,
            false,
            vec![false, true, true, false, true],
        ),
        "half" => (
            32,
            4,
            4,
            16,
            4,
            DType::F16,
            true,
            vec![true, false, true, false],
        ),
        "q8" => (32, 4, 2, 16, 4, DType::Q8_0, false, vec![true, true, false]),
        _ => panic!("unknown case {case}"),
    };
    let inner = heads * state;
    let channels = inner + 2 * groups * state;
    let mut metadata = tiny::metadata(&format!("qwen35-{case}"));
    for (name, n) in [
        ("context_length", 512),
        ("embedding_length", width),
        ("block_count", recurrent.len() as u64),
        ("feed_forward_length", width * 2),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 16),
        ("attention.value_length", 16),
        ("rope.dimension_count", 8),
        ("ssm.inner_size", inner),
        ("ssm.conv_kernel", kernel),
        ("ssm.state_size", state),
        ("ssm.time_step_rank", heads),
        ("ssm.group_count", groups),
    ] {
        metadata.insert(format!("qwen35.{name}"), Value::U32(n as u32));
    }
    if case == "flags" {
        metadata.insert(
            "qwen35.attention.recurrent_layers".into(),
            Value::Array {
                element_type: 7,
                values: recurrent.iter().copied().map(Value::Bool).collect(),
            },
        );
    } else if case != "groups" {
        metadata.insert(
            "qwen35.full_attention_interval".into(),
            Value::U32(if case == "q8" { 3 } else { 2 }),
        );
    }
    metadata.insert(
        "qwen35.rope.dimension_sections".into(),
        Value::Array {
            element_type: 5,
            values: [2, 1, 1, 0].into_iter().map(Value::I32).collect(),
        },
    );
    metadata.insert("qwen35.rope.freq_base".into(), Value::F32(10_000_000.));
    metadata.insert(
        "qwen35.attention.layer_norm_rms_epsilon".into(),
        Value::F32(1e-6),
    );
    let mut tensors = Vec::new();
    {
        let mut gen_tensor = tiny::generator(&mut tensors, false);
        gen_tensor("token_embd.weight".into(), &[width, tiny::VOCAB as u64]);
        gen_tensor("output_norm.weight".into(), &[width]);
        if !tied {
            gen_tensor("output.weight".into(), &[width, tiny::VOCAB as u64]);
        }
        for (i, delta) in recurrent.into_iter().enumerate() {
            let mut add = |name: &str, dims: &[u64]| gen_tensor(format!("blk.{i}.{name}"), dims);
            add("attn_norm.weight", &[width]);
            add("post_attention_norm.weight", &[width]);
            add("ffn_gate.weight", &[width, 2 * width]);
            add("ffn_up.weight", &[width, 2 * width]);
            add("ffn_down.weight", &[2 * width, width]);
            if delta {
                add("attn_qkv.weight", &[width, channels]);
                add("attn_gate.weight", &[width, inner]);
                add("ssm_conv1d.weight", &[kernel, channels]);
                add("ssm_dt.bias", &[heads]);
                add("ssm_a", &[heads]);
                add("ssm_norm.weight", &[state]);
                add("ssm_alpha.weight", &[width, heads]);
                add("ssm_beta.weight", &[width, heads]);
                add("ssm_out.weight", &[inner, width]);
            } else {
                add("attn_q.weight", &[width, 128]);
                add("attn_k.weight", &[width, 32]);
                add("attn_v.weight", &[width, 32]);
                add("attn_q_norm.weight", &[16]);
                add("attn_k_norm.weight", &[16]);
                add("attn_output.weight", &[64, width]);
            }
        }
    }
    for t in &mut tensors {
        let floats = || {
            t.data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&bytes| f32::from_le_bytes(bytes))
        };
        if t.name.ends_with(".ssm_a") {
            t.data = floats().flat_map(|v| (v - 0.5).to_le_bytes()).collect();
        } else if t.name.ends_with(".ssm_dt.bias") {
            t.data = floats().flat_map(|v| (v - 2.0).to_le_bytes()).collect();
        } else if format != DType::F32
            && t.dimensions.len() == 2
            && !t.name.ends_with(".ssm_conv1d.weight")
        {
            t.data = llama_quant::quantize(format, &floats().collect::<Vec<_>>()).unwrap();
            t.dtype = format;
        }
    }
    Tiny { metadata, tensors }
}

#[path = "support/ssm_profile.rs"]
mod ssm_profile;
use llama_conformance::digest::sha256;
use llama_inference::Model;
use llama_model_runtime::{Context, ContextOptions};

const REFERENCES: &str = include_str!("../../../fixtures/inference/qwen35/logits.tsv");

fn context(m: &Model) -> Context {
    Context::new(
        m.runtime_model().unwrap(),
        ContextOptions {
            maximum_sequences: 2,
            ..Default::default()
        },
    )
    .unwrap()
}

#[test]
fn gated_attention_matches_original() {
    let provider = ssm_profile::host();
    let host = provider.unwrap_or("gnu");
    for case in CASES {
        let gguf = tiny_model(case);
        let m = gguf.model();
        let key = format!("{case}\t{host}\t");
        let mut reference = REFERENCES
            .lines()
            .filter_map(|line| line.strip_prefix(&key));
        let (model_sha, hex) = reference.next().unwrap().split_once('\t').unwrap();
        assert!(reference.next().is_none());
        assert_eq!(model_sha, sha256(&gguf.bytes()));
        let mut c = context(&m);
        let batch = tiny::batch();
        let rows = c.decode_batch(&batch).unwrap();
        let mut one = context(&m);
        for (token, row) in batch.iter().zip(&rows) {
            let mut token_row = one.decode_batch(std::slice::from_ref(token)).unwrap();
            assert_eq!(token_row.len(), 1);
            assert_eq!(token_row[0].batch_index, 0);
            token_row[0].batch_index = row.batch_index;
            assert_eq!(&token_row[0], row);
        }
        assert_eq!(c.save_state().unwrap(), one.save_state().unwrap());
        let actual = rows
            .iter()
            .flat_map(|r| r.logits.as_ref().unwrap())
            .chain(rows.iter().flat_map(|r| r.embedding.as_ref().unwrap()));
        let expected: Vec<_> = hex
            .split_ascii_whitespace()
            .map(|w| u32::from_str_radix(w, 16).unwrap())
            .collect();
        let actual = actual.copied().collect::<Vec<_>>();
        assert_eq!(actual.len(), expected.len());
        for (idx, (&got, &want)) in actual.iter().zip(&expected).enumerate() {
            let error = (got - f32::from_bits(want)).abs();
            assert!(
                got.is_finite()
                    && if provider.is_some() {
                        got.to_bits() == want
                    } else {
                        error <= 3e-5
                    },
                "{key} index {idx}: {got} vs {} (delta {error})",
                f32::from_bits(want)
            );
        }
    }
}

#[test]
fn both_memory_kinds_rollback_together_and_forks_are_independent() {
    let m = tiny_model("flags").model();
    let mut c = context(&m);
    let batch = tiny::batch();
    c.decode_batch(&batch[..4]).unwrap();
    let before = c.save_state().unwrap();
    let checkpoint = c.checkpoint().unwrap();
    c.truncate_sequence(0, 4).unwrap();
    assert!(c.truncate_sequence(0, 3).is_err());
    assert_eq!(c.save_state().unwrap(), before);
    for threshold in 0..60 {
        let mut calls = 0;
        let result = c.decode_batch_with_cancel(&batch[4..], || {
            calls += 1;
            calls > threshold
        });
        match result {
            Err(llama_model_runtime::Error::Cancelled) => {
                assert_eq!(before, c.save_state().unwrap())
            }
            Ok(_) => c.restore_checkpoint(&checkpoint).unwrap(),
            Err(e) => panic!("{e}"),
        }
    }
    c.fork_sequence(0, 1).unwrap();
    let original = c.decode_batch(&batch[4..]).unwrap();
    let fork = batch[4..]
        .iter()
        .cloned()
        .map(|mut t| {
            t.sequence = 1;
            t
        })
        .collect::<Vec<_>>();
    let replay = c.decode_batch(&fork).unwrap();
    for (a, b) in original.iter().zip(replay) {
        assert_eq!(a.logits, b.logits);
        assert_eq!(a.embedding, b.embedding);
    }
    c.restore_state(&before).unwrap();
    assert_eq!(original, c.decode_batch(&batch[4..]).unwrap());
    for cut in [1, 7, 32, before.len() / 2, before.len() - 1] {
        let last = c.save_state().unwrap();
        assert!(c.restore_state(&before[..cut]).is_err());
        assert_eq!(last, c.save_state().unwrap());
    }
    let mut altered = tiny_model("flags");
    let changed = altered
        .tensors
        .iter_mut()
        .find(|t| t.name == "blk.2.ssm_a")
        .unwrap();
    changed.data[1] ^= 1;
    let mut other = context(&altered.model());
    let empty = other.save_state().unwrap();
    assert!(other.restore_state(&before).is_err());
    assert_eq!(empty, other.save_state().unwrap());
}

#[test]
fn only_full_layers_grow_with_position_and_state_is_bounded() {
    let m = tiny_model("flags").model();
    let batch = tiny::batch();
    let mut c = context(&m);
    c.decode_batch(&batch[..1]).unwrap();
    let one = c.state_bytes();
    let serialized = c.save_state().unwrap().len();
    c.decode_batch(&batch[1..]).unwrap();
    // 7 more positions, 2 full-attention layers, K and V, 2 heads, 16 channels.
    let delta = 7 * 2 * 2 * 2 * 16 * size_of::<f32>();
    assert_eq!(c.state_bytes(), one + delta);
    let complete = c.save_state().unwrap();
    assert_eq!(complete.len(), serialized + delta);
    let mut small = Context::new(
        m.runtime_model().unwrap(),
        ContextOptions {
            maximum_sequences: 2,
            max_state_bytes: c.state_bytes() - 1,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(small.decode_batch(&batch).is_err());
    assert!(small.restore_state(&complete).is_err());
    assert_eq!(small.sequence_count(), 0);
    assert_eq!(small.reserved_state_bytes(), 0);
    small.decode_batch(&batch[..1]).unwrap();
    let initial = small.save_state();
    assert!(initial.is_err()); // not enough room for the additional copy
    assert!(small.fork_sequence(0, 1).is_err());
    assert_eq!(small.sequence_count(), 1);
    assert_eq!(small.next_position(0), Some(1));
}

#[test]
fn incompatible_geometry_or_weights_fail_closed() {
    for (name, value) in [
        ("ssm.group_count", 0),
        ("ssm.group_count", 3),
        ("ssm.time_step_rank", 7),
        ("ssm.time_step_rank", 0),
        ("ssm.inner_size", u32::MAX),
        ("ssm.state_size", 0),
        ("ssm.conv_kernel", 0),
        ("attention.head_count", 1),
        ("feed_forward_length", 2),
        ("expert_count", 8),
        ("full_attention_interval", 0),
        ("full_attention_interval", 1),
        ("full_attention_interval", 5),
        ("attention.value_length", 15),
        ("attention.recurrent_layers", 1),
        ("rope.dimension_count", 0),
        ("rope.dimension_count", 7),
        ("rope.dimension_count", 20),
        ("rope.dimension_sections", 0),
        ("rope.scaling.factor", 2),
    ] {
        let mut g = tiny_model("groups");
        g.metadata
            .insert(format!("qwen35.{name}"), Value::U32(value));
        assert!(Model::load(&g.file().0).is_err(), "{name}={value}");
    }
    for sections in [[0, 0, 0, 0], [1, 1, 1, 1], [-1, 3, 2, 0]] {
        let mut g = tiny_model("pair");
        g.metadata.insert(
            "qwen35.rope.dimension_sections".into(),
            tiny::array(5, sections.into_iter().map(Value::I32)),
        );
        assert!(Model::load(&g.file().0).is_err());
    }
    let mut g = tiny_model("pair");
    let id = g
        .tensors
        .iter()
        .position(|t| t.name == "blk.1.attn_q.weight")
        .unwrap();
    g.tensors[id].dimensions.reverse();
    assert!(Model::load(&g.file().0).is_err());
    g.tensors[id].dimensions.reverse();
    let mut extra = g.tensors.remove(id);
    assert!(Model::load(&g.file().0).is_err());
    extra.name = "blk.0.attn_q.weight".to_owned();
    let mut g = tiny_model("pair");
    g.tensors.push(extra);
    assert!(Model::load(&g.file().0).is_err());
    let mut g = tiny_model("pair");
    let t = g
        .tensors
        .iter_mut()
        .find(|t| t.name == "blk.0.ssm_a")
        .unwrap();
    t.dtype = DType::F16;
    t.data.truncate(t.data.len() / 2);
    assert!(Model::load(&g.file().0).is_err());
}
