//! Independent scalar CPU comparisons for dense text Qwen3.5, including
//! interleaved cache kinds, grouped gated delta and packed projections.
#[allow(dead_code)]
#[path = "support/tiny.rs"]
mod tiny;
use llama_gguf::Value;
use llama_quant::DType;
use tiny::Tiny;

const CASES: [&str; 5] = ["pair", "groups", "flags", "half", "q8"];
const ROUTED: [&str; 12] = [
    "moe-groups",
    "moe-flags",
    "moe-half",
    "moe-q8",
    "next-groups",
    "next-flags",
    "next-half",
    "next-q8",
    "next-fused",
    "moe-fused",
    "next-q8f",
    "moe-q8f",
];
fn tiny_model(label: &str) -> Tiny {
    let (arch, case) = if let Some(k) = label.strip_prefix("moe-") {
        ("qwen35moe", k)
    } else if let Some(k) = label.strip_prefix("next-") {
        ("qwen3next", k)
    } else {
        ("qwen35", label)
    };
    let fused = matches!(case, "fused" | "q8f");
    let case = match case {
        "fused" => "half",
        "q8f" => "q8",
        name => name,
    };
    let next = arch == "qwen3next";
    let routed = arch != "qwen35";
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
    let mut metadata = tiny::metadata(&format!("{arch}-{case}"));
    let active = match case {
        "flags" => 1,
        "half" => 3,
        _ => 2,
    };
    let expert_width = if case == "half" { 2 * width } else { width };
    if routed {
        for (key, n) in [
            ("expert_count", 4),
            ("expert_used_count", active),
            ("expert_feed_forward_length", expert_width),
            ("expert_shared_feed_forward_length", width),
        ] {
            metadata.insert(format!("{arch}.{key}"), Value::U32(n as u32));
        }
    }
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
        metadata.insert(format!("{arch}.{name}"), Value::U32(n as u32));
    }
    if case == "flags" {
        metadata.insert(
            format!("{arch}.attention.recurrent_layers"),
            Value::Array {
                element_type: 7,
                values: recurrent.iter().copied().map(Value::Bool).collect(),
            },
        );
    } else if case != "groups" {
        metadata.insert(
            format!("{arch}.full_attention_interval"),
            Value::U32(if case == "q8" { 3 } else { 2 }),
        );
    }
    if !next {
        metadata.insert(
            format!("{arch}.rope.dimension_sections"),
            Value::Array {
                element_type: 5,
                values: [2, 1, 1, 0].into_iter().map(Value::I32).collect(),
            },
        );
    }
    metadata.insert(format!("{arch}.rope.freq_base"), Value::F32(10_000_000.));
    metadata.insert(
        format!("{arch}.attention.layer_norm_rms_epsilon"),
        Value::F32(1e-6),
    );
    let recurrent_count = recurrent.len();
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
            if routed {
                add("ffn_gate_inp.weight", &[width, 4]);
                add("ffn_gate_exps.weight", &[width, expert_width, 4]);
                add("ffn_up_exps.weight", &[width, expert_width, 4]);
                add("ffn_down_exps.weight", &[expert_width, width, 4]);
                add("ffn_gate_inp_shexp.weight", &[width]);
                for key in [
                    "ffn_gate_shexp.weight",
                    "ffn_up_shexp.weight",
                    "ffn_down_shexp.weight",
                ] {
                    add(key, &[width, width]);
                }
            } else {
                add("ffn_gate.weight", &[width, 2 * width]);
                add("ffn_up.weight", &[width, 2 * width]);
                add("ffn_down.weight", &[2 * width, width]);
            }
            if delta {
                add("attn_qkv.weight", &[width, channels]);
                add("attn_gate.weight", &[width, inner]);
                add("ssm_conv1d.weight", &[kernel, channels]);
                add("ssm_dt.bias", &[heads]);
                add("ssm_a", &[heads]);
                add("ssm_norm.weight", &[state]);
                if next {
                    add("ssm_ba.weight", &[width, 2 * heads]);
                } else {
                    add("ssm_alpha.weight", &[width, heads]);
                    add("ssm_beta.weight", &[width, heads]);
                }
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
        } else if case == "flags" && t.name.ends_with(".ffn_gate_inp_shexp.weight") {
            t.data.fill(0);
        } else if format != DType::F32
            && t.dimensions.len() >= 2
            && !t.name.ends_with(".ssm_conv1d.weight")
            && !t.name.ends_with(".ffn_gate_inp.weight")
        {
            t.data = llama_quant::quantize(format, &floats().collect::<Vec<_>>()).unwrap();
            t.dtype = format;
        }
    }
    if fused {
        for i in 0..recurrent_count {
            let up = tensors.remove(
                tensors
                    .iter()
                    .position(|t| t.name == format!("blk.{i}.ffn_up_exps.weight"))
                    .unwrap(),
            );
            let gate = tensors
                .iter_mut()
                .find(|t| t.name == format!("blk.{i}.ffn_gate_exps.weight"))
                .unwrap();
            assert_eq!(gate.dimensions, up.dimensions);
            assert_eq!(gate.dtype, up.dtype);
            gate.name = format!("blk.{i}.ffn_gate_up_exps.weight");
            gate.dimensions[1] *= 2;
            let stride = up.data.len() / 4;
            gate.data = gate
                .data
                .chunks_exact(stride)
                .zip(up.data.chunks_exact(stride))
                .flat_map(|(g, u)| g.iter().chain(u))
                .copied()
                .collect();
        }
    }
    Tiny { metadata, tensors }
}
#[path = "support/ssm_profile.rs"]
mod ssm_profile;
use llama_conformance::digest::sha256;
use llama_inference::Model;
use llama_model_runtime::{Context, ContextOptions};

const REFERENCES: &str = concat!(
    include_str!("../../../fixtures/inference/qwen35/logits.tsv"),
    include_str!("../../../fixtures/inference/qwen35/routed.tsv"),
    include_str!("../../../fixtures/inference/qwen35/fused.tsv")
);

fn join(g: &mut Tiny, left: &str, right: &str, both: &str) {
    let left = format!(".{left}.weight");
    let right = format!(".{right}.weight");
    let both = format!(".{both}.weight");
    while let Some(i) = g.tensors.iter().position(|t| t.name.ends_with(&right)) {
        let b = g.tensors.remove(i);
        let prefix = b.name.strip_suffix(&right).unwrap();
        let a = g
            .tensors
            .iter_mut()
            .find(|t| t.name == format!("{prefix}{left}"))
            .unwrap();
        assert_eq!(a.dimensions[0], b.dimensions[0]);
        assert_eq!(a.dtype, b.dtype);
        a.dimensions[1] += b.dimensions[1];
        a.data.extend(b.data);
        a.name = format!("{prefix}{both}");
    }
}
fn joined_model(case: &str, inputs: bool, rates: bool) -> Tiny {
    let mut g = tiny_model(case);
    if inputs {
        join(&mut g, "attn_qkv", "attn_gate", "attn_qkv_gate");
    }
    if rates {
        join(&mut g, "ssm_beta", "ssm_alpha", "ssm_beta_alpha");
    }
    g
}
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
    for case in CASES.into_iter().chain(ROUTED) {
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
fn joined_delta_rows_keep_split_logits_and_reject_ambiguous_weights() {
    for case in CASES {
        let mut split = context(&tiny_model(case).model());
        let batch = tiny::batch();
        let rows = split.decode_batch(&batch).unwrap();
        for (inputs, rates) in [(true, false), (false, true), (true, true)] {
            let mut c = context(&joined_model(case, inputs, rates).model());
            assert_eq!(c.decode_batch(&batch).unwrap(), rows);
            assert!(c.restore_state(&split.save_state().unwrap()).is_err());
        }
    }
    for key in [".attn_gate.weight", ".ssm_beta.weight"] {
        let mut g = joined_model("half", true, true);
        let extra = tiny_model("half")
            .tensors
            .into_iter()
            .find(|t| t.name.ends_with(key))
            .unwrap();
        g.tensors.push(extra);
        assert!(Model::load(&g.file().0).is_err(), "{key}");
    }
    for key in [".attn_qkv_gate.weight", ".ssm_beta_alpha.weight"] {
        let mut g = joined_model("groups", true, true);
        let tensor = g
            .tensors
            .iter_mut()
            .find(|t| t.name.ends_with(key))
            .unwrap();
        tensor.dimensions.swap(0, 1);
        assert!(Model::load(&g.file().0).is_err(), "{key}");
    }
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

#[test]
fn routed_geometry_and_checkpoint_boundaries() {
    let batch = tiny::batch();
    for (prefix, arch) in [("moe", "qwen35moe"), ("next", "qwen3next")] {
        let split = tiny_model(&format!("{prefix}-q8")).model();
        assert_eq!(split.runtime_model().unwrap().architecture().name, arch);
        let fused = tiny_model(&format!("{prefix}-q8f")).model();
        let mut a = context(&split);
        let mut b = context(&fused);
        a.decode_batch(&batch[..3]).unwrap();
        b.restore_state(&a.save_state().unwrap()).unwrap();
        assert_eq!(
            a.decode_batch(&batch[3..]).unwrap(),
            b.decode_batch(&batch[3..]).unwrap()
        );
        for (suffix, n) in [
            ("expert_count", 0),
            ("expert_count", 1025),
            ("expert_used_count", 0),
            ("expert_used_count", 5),
            ("expert_feed_forward_length", u32::MAX),
            ("expert_shared_feed_forward_length", 1),
            ("expert_group_count", 2),
        ] {
            let mut g = tiny_model(&format!("{prefix}-groups"));
            g.metadata.insert(format!("{arch}.{suffix}"), Value::U32(n));
            assert!(Model::load(&g.file().0).is_err(), "{arch} {suffix}={n}");
        }
        let mut g = tiny_model(&format!("{prefix}-fused"));
        let duplicate = tiny_model(&format!("{prefix}-half"))
            .tensors
            .into_iter()
            .find(|t| t.name == "blk.0.ffn_gate_exps.weight")
            .unwrap();
        g.tensors.push(duplicate);
        assert!(Model::load(&g.file().0).is_err());
        let mut g = tiny_model(&format!("{prefix}-groups"));
        let stale = if prefix == "next" {
            "blk.0.ssm_ba.weight"
        } else {
            "blk.0.ssm_alpha.weight"
        };
        g.tensors.retain(|t| t.name != stale);
        assert!(Model::load(&g.file().0).is_err());
    }
    let mut a = context(&tiny_model("next-flags").model());
    let mut b = context(&tiny_model("moe-flags").model());
    a.decode_batch(&batch).unwrap();
    let empty = b.save_state().unwrap();
    assert!(b.restore_state(&a.save_state().unwrap()).is_err());
    assert_eq!(empty, b.save_state().unwrap());
}
