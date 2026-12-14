//! Independent scalar CPU captures (fixtures/inference/mamba2). The generated
//! files include groups sharing B/C across heads, vector tails and quantized
//! projection weights. No bundled model weights or reference implementation.
#[path = "support/ssm_profile.rs"]
mod ssm_profile;
#[allow(dead_code)]
#[path = "support/tiny.rs"]
mod tiny;
use llama_gguf::Value;
use llama_quant::DType;
use tiny::Tiny;

const CASES: [&str; 5] = ["single", "groups", "tail", "half", "q8"];
fn tiny_model(case: &str) -> Tiny {
    let (width, heads, groups, state, kernel, format, tied) = match case {
        "single" => (16u64, 4u64, 1u64, 4u64, 4u64, DType::F32, true),
        "groups" => (16, 4, 2, 5, 4, DType::F32, false),
        "tail" => (12, 8, 2, 3, 2, DType::F32, true),
        "half" => (32, 8, 4, 16, 3, DType::F16, true),
        "q8" => (32, 8, 2, 8, 4, DType::Q8_0, false),
        _ => panic!("unknown case {case}"),
    };
    let inner = 2 * width;
    let channels = inner + 2 * groups * state;
    let mut metadata = tiny::metadata(&format!("mamba2-{case}"));
    for (name, n) in [
        ("context_length", 512),
        ("embedding_length", width),
        ("block_count", 2),
        ("feed_forward_length", 0),
        ("attention.head_count", 0),
        ("ssm.inner_size", inner),
        ("ssm.conv_kernel", kernel),
        ("ssm.state_size", state),
        ("ssm.time_step_rank", heads),
        ("ssm.group_count", groups),
    ] {
        metadata.insert(format!("mamba2.{name}"), Value::U32(n as u32));
    }
    metadata.insert(
        "mamba2.attention.layer_norm_rms_epsilon".into(),
        Value::F32(1e-5),
    );
    let mut tensors = Vec::new();
    {
        let mut gen_tensor = tiny::generator(&mut tensors, false);
        gen_tensor("token_embd.weight".into(), &[width, tiny::VOCAB as u64]);
        gen_tensor("output_norm.weight".into(), &[width]);
        if !tied {
            gen_tensor("output.weight".into(), &[width, tiny::VOCAB as u64]);
        }
        for i in 0..2 {
            let mut add = |name: &str, dims: &[u64]| gen_tensor(format!("blk.{i}.{name}"), dims);
            add("attn_norm.weight", &[width]);
            add("ssm_in.weight", &[width, inner + channels + heads]);
            add("ssm_conv1d.weight", &[kernel, channels]);
            add("ssm_conv1d.bias", &[channels]);
            add("ssm_dt.bias", &[heads]);
            add("ssm_a", &[1, heads]);
            add("ssm_d", &[1, heads]);
            add("ssm_norm.weight", &[inner / groups, groups]);
            add("ssm_out.weight", &[inner, width]);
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
            && (matches!(t.name.as_str(), "token_embd.weight" | "output.weight")
                || t.name.ends_with(".ssm_in.weight")
                || t.name.ends_with(".ssm_out.weight"))
        {
            t.data = llama_quant::quantize(format, &floats().collect::<Vec<_>>()).unwrap();
            t.dtype = format;
        }
    }
    Tiny { metadata, tensors }
}

use llama_conformance::digest::sha256;
use llama_inference::{Model, SsmMath};
use llama_model_runtime::{Context, ContextOptions};
const REFERENCES: &str = include_str!("../../../fixtures/inference/mamba2/logits.tsv");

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
fn grouped_decoder_matches_both_original_profiles() {
    let provider = ssm_profile::host();
    let host = provider.unwrap_or("gnu");
    for case in CASES {
        let gguf = tiny_model(case);
        let mut m = gguf.model();
        for (algorithm, profile) in [("frozen", SsmMath::Frozen), ("log1p", SsmMath::Log1p)] {
            m.set_ssm_math(profile).unwrap();
            let key = format!("{case}\t{host}\t{algorithm}\t");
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
            let strict = provider.is_some();
            for (idx, (&got, &want)) in actual.iter().zip(&expected).enumerate() {
                let error = (got - f32::from_bits(want)).abs();
                assert!(
                    got.is_finite()
                        && if strict {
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
}

#[test]
fn state_cancellation_branches_and_profile_identity() {
    let mut m = tiny_model("groups").model();
    let mut c = context(&m);
    let batch = tiny::batch();
    assert!(m.set_ssm_math(SsmMath::Log1p).is_err());
    c.decode_batch(&batch[..4]).unwrap();
    let before = c.save_state().unwrap();
    let checkpoint = c.checkpoint().unwrap();
    for threshold in 0..24 {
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
    drop(c);
    drop(checkpoint);
    m.set_ssm_math(SsmMath::Log1p).unwrap();
    let mut other = context(&m);
    let empty = other.save_state().unwrap();
    assert!(other.restore_state(&before).is_err());
    assert_eq!(empty, other.save_state().unwrap());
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
        ("ssm.dt_b_c_rms", 1),
    ] {
        let mut g = tiny_model("groups");
        g.metadata
            .insert(format!("mamba2.{name}"), Value::U32(value));
        assert!(Model::load(&g.file().0).is_err(), "{name}={value}");
    }
    let mut g = tiny_model("groups");
    let id = g
        .tensors
        .iter()
        .position(|t| t.name == "blk.0.ssm_a")
        .unwrap();
    g.tensors[id].dimensions.reverse();
    assert!(Model::load(&g.file().0).is_err());
    g.tensors[id].dimensions.reverse();
    let mut extra = g.tensors.remove(id);
    assert!(Model::load(&g.file().0).is_err());
    extra.name = "blk.0.attn_q.weight".to_owned();
    let mut g = tiny_model("groups");
    g.tensors.push(extra);
    assert!(Model::load(&g.file().0).is_err());
}
