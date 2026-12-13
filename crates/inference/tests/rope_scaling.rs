//! Full-context, windowed, adjacent, split-half and partial-head rotary profiles.
use llama_gguf::Value;
use llama_inference::{LoadOptions, Model};
use llama_model_runtime::{Context, ContextOptions};
use llama_quant::DType;
#[path = "support/tiny.rs"]
mod tiny;
#[path = "support/tiny_gemma.rs"]
mod tiny_gemma;
use tiny::{Tensor, Tiny, batch};
#[path = "support/native_profile.rs"]
mod native_profile;
const CASES: [&str; 14] = [
    "llama-linear",
    "llama-legacy",
    "llama-none",
    "llama-frequencies",
    "llama-yarn",
    "llama-blend",
    "qwen2-legacy",
    "qwen2-yarn",
    "qwen3-gain",
    "qwen3-yarn",
    "gptneox-yarn",
    "gemma-linear",
    "gemma2-yarn",
    "gemma3-yarn",
];

fn decoder(case: &str) -> Tiny {
    let arch = case.split('-').next().unwrap();
    if arch.starts_with("gemma") {
        return Tiny::gemma(arch);
    }
    let mut metadata = tiny::metadata(case);
    let neox = arch == "gptneox";
    for (key, value) in [
        ("context_length", 512),
        ("embedding_length", 16),
        ("block_count", 2),
        ("feed_forward_length", 20),
        ("attention.head_count", 2),
        ("attention.head_count_kv", 1),
        ("attention.key_length", 8),
        ("attention.value_length", 8),
        ("rope.dimension_count", if neox { 6 } else { 8 }),
    ] {
        metadata.insert(format!("{arch}.{key}"), Value::U32(value));
    }
    metadata.insert(format!("{arch}.rope.freq_base"), Value::F32(81.0));
    if neox {
        metadata.insert("gptneox.use_parallel_residual".into(), Value::Bool(true));
        metadata.insert(
            "gptneox.attention.layer_norm_epsilon".into(),
            Value::F32(1e-5),
        );
    } else {
        metadata.insert(
            format!("{arch}.attention.layer_norm_rms_epsilon"),
            Value::F32(1e-5),
        );
    }
    let mut tensors = Vec::new();
    {
        let mut tensor = tiny::generator(&mut tensors, false);
        tensor("token_embd.weight".into(), &[16, 16]);
        tensor("output_norm.weight".into(), &[16]);
        tensor("output.weight".into(), &[16, 16]);
        if neox {
            tensor("output_norm.bias".into(), &[16]);
        }
        for i in 0..2 {
            let mut block = |key: &str, dims: &[u64]| {
                tensor(format!("blk.{i}.{key}.weight"), dims);
                if neox || (arch == "qwen2" && matches!(key, "attn_q" | "attn_k" | "attn_v")) {
                    tensor(format!("blk.{i}.{key}.bias"), &[*dims.last().unwrap()]);
                }
            };
            block("attn_norm", &[16]);
            if neox {
                block("attn_qkv", &[16, 32]);
            } else {
                block("attn_q", &[16, 16]);
                block("attn_k", &[16, 8]);
                block("attn_v", &[16, 8]);
                if arch == "qwen3" {
                    block("attn_q_norm", &[8]);
                    block("attn_k_norm", &[8]);
                }
            }
            block("attn_output", &[16, 16]);
            block("ffn_norm", &[16]);
            if !neox {
                block("ffn_gate", &[16, 20]);
            }
            block("ffn_up", &[16, 20]);
            block("ffn_down", &[20, 16]);
        }
    }
    Tiny { metadata, tensors }
}

fn scaled(case: &str) -> Tiny {
    let mut tiny = decoder(case);
    let (arch, flavor) = case.split_once('-').unwrap();
    tiny.metadata
        .insert("general.name".into(), Value::String(case.into()));
    let mut option = |name: &str, value: Value| {
        tiny.metadata.insert(format!("{arch}.rope.{name}"), value);
    };
    match flavor {
        "none" => {
            option("scaling.type", Value::String("none".into()));
            option("scaling.factor", Value::F32(3.0));
        }
        "linear" => {
            option("scaling.type", Value::String("linear".into()));
            option("scaling.factor", Value::F32(2.5));
            option("scale_linear", Value::F32(3.0));
        }
        "legacy" => option("scale_linear", Value::F32(2.5)),
        "gain" => {
            option("scaling.attn_factor", Value::F32(0.5));
            option("scaling.yarn_attn_factor", Value::F32(1.25));
        }
        "yarn" | "blend" => {
            option("scaling.type", Value::String("yarn".into()));
            option("scaling.factor", Value::F32(3.5));
            option("scaling.original_context_length", Value::U32(64));
            if flavor == "blend" {
                option("scaling.yarn_ext_factor", Value::F32(0.625));
                option("scaling.yarn_beta_fast", Value::F32(2.0));
                option("scaling.yarn_beta_slow", Value::F32(0.75));
                option("scaling.attn_factor", Value::F32(0.75));
                option("scaling.yarn_attn_factor", Value::F32(2.0));
            }
        }
        "frequencies" => {}
        _ => panic!("unknown fixture"),
    }
    if matches!(flavor, "blend" | "frequencies") {
        tiny.tensors.push(Tensor {
            name: "rope_freqs.weight".into(),
            dimensions: vec![4],
            dtype: DType::F32,
            data: [1.0f32, 1.5, 3.25, 8.0]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        });
    }
    tiny
}

#[test]
fn scaling_validates_metadata_vectors_and_extreme_inputs() {
    for (key, value) in [
        ("factor", Value::F32(-1.0)),
        ("factor", Value::F32(f32::from_bits(1))),
        ("factor", Value::F32(f32::NAN)),
        ("attn_factor", Value::F32(-0.5)),
        ("attn_factor", Value::F64(1.0)),
        ("original_context_length", Value::U32(0)),
        ("original_context_length", Value::U64(64)),
        ("yarn_ext_factor", Value::F32(1.5)),
        ("yarn_beta_fast", Value::F32(0.0)),
        ("yarn_beta_slow", Value::F32(-1.0)),
        ("yarn_attn_factor", Value::F32(f32::INFINITY)),
        ("type", Value::String("dynamic".into())),
    ] {
        let mut tiny = scaled("llama-yarn");
        tiny.metadata
            .insert(format!("llama.rope.scaling.{key}"), value);
        assert!(Model::load(&tiny.file().0).is_err(), "{key}");
    }
    for value in [0.0, -2.0, f32::NAN, f32::INFINITY] {
        let mut tiny = scaled("llama-frequencies");
        tiny.tensors.last_mut().unwrap().data[..4].copy_from_slice(&value.to_le_bytes());
        assert!(Model::load(&tiny.file().0).is_err());
    }
    let mut tiny = scaled("llama-frequencies");
    tiny.tensors.last_mut().unwrap().dimensions = vec![2, 2];
    assert!(Model::load(&tiny.file().0).is_err());
    let vector = tiny.tensors.last_mut().unwrap();
    vector.dimensions = vec![4];
    vector.dtype = DType::F16;
    vector.data.truncate(8);
    assert!(Model::load(&tiny.file().0).is_err());
}

#[test]
fn rotary_changes_state_identity_and_preserves_training_context() {
    let model = |case| scaled(case).model().runtime_model().unwrap();
    let baseline = model("llama-none");
    let mut source = Context::new(baseline.clone(), ContextOptions::default()).unwrap();
    source.decode_batch(&batch()).unwrap();
    let state = source.save_state().unwrap();
    assert_eq!(
        baseline.fingerprint(),
        decoder("llama")
            .model()
            .runtime_model()
            .unwrap()
            .fingerprint()
    );
    assert_eq!(
        model("llama-legacy").fingerprint(),
        model("llama-linear").fingerprint()
    );
    for case in [
        "llama-linear",
        "llama-frequencies",
        "llama-yarn",
        "llama-blend",
    ] {
        let different = model(case);
        assert_ne!(baseline.fingerprint(), different.fingerprint());
        let mut ctx = Context::new(different, ContextOptions::default()).unwrap();
        assert!(ctx.restore_state(&state).is_err());
    }
    // No explicit original context: a smaller consumer cannot change the ramp.
    let mut tiny = scaled("qwen3-yarn");
    tiny.metadata
        .remove("qwen3.rope.scaling.original_context_length");
    let file = tiny.file();
    let run = |context_length| {
        let model = Model::load_with_options(
            &file.0,
            &LoadOptions {
                context_length,
                ..LoadOptions::default()
            },
        )
        .unwrap();
        Context::new(model.runtime_model().unwrap(), ContextOptions::default())
            .unwrap()
            .decode_batch(&batch())
            .unwrap()
    };
    assert_eq!(run(512), run(8));
}

#[test]
fn scaled_rotary_logits_and_embeddings_match_native_profiles() {
    tiny::compare(
        &CASES,
        scaled,
        native_profile::source_profile(
            include_str!("../../../fixtures/inference/rope/rows-msvc.tsv"),
            include_str!("../../../fixtures/inference/rope/rows-gnu.tsv"),
        ),
    );
}

#[test]
fn native_scaled_llama_shifts_preserve_reference_key_rotations() {
    use llama_model_runtime::{NativeBatchToken, NativeContext, NativeContextOptions};
    let captures = native_profile::source_profile(
        include_str!("../../../fixtures/inference/rope/shift-msvc.tsv"),
        include_str!("../../../fixtures/inference/rope/shift-gnu.tsv"),
    );
    let mut compared = 0;
    let mut exact = 0;
    let mut max_abs = 0f32;
    for case in CASES.into_iter().filter(|c| c.starts_with("llama-")) {
        let mut ctx = NativeContext::new_with_profile(
            scaled(case).model().runtime_model().unwrap(),
            NativeContextOptions {
                context_tokens: 512,
                maximum_sequences: 1,
                maximum_batch_tokens: 512,
                microbatch_tokens: 512,
                unified: true,
            },
            llama_model_runtime::NativeKvType::F32,
            llama_model_runtime::NativeKvType::F32,
            Default::default(),
            llama_model_runtime::NativeProfile::Upstream4a32c88f,
        )
        .unwrap();
        let mut reference = captures
            .lines()
            .skip(1)
            .filter(|line| line.split('\t').next() == Some(case));
        for (i, token) in batch().into_iter().enumerate() {
            if i == 4 {
                ctx.shift_range(0, 2, 4, 2).unwrap();
            }
            if i == 6 {
                ctx.shift_range(0, 4, -1, -1).unwrap();
            }
            let mut item = NativeBatchToken::from(token);
            item.position += match i {
                0..4 => 0,
                4..6 => 2,
                _ => 1,
            };
            let rows = ctx.decode_batch(&[item]).unwrap();
            let actual = rows[0].logits.as_ref().unwrap();
            let mut fields = reference.next().unwrap().split('\t');
            assert_eq!(fields.next(), Some(case));
            assert_eq!(fields.next().unwrap().parse::<usize>().unwrap(), i);
            let values: Vec<f32> = fields
                .next()
                .unwrap()
                .split_whitespace()
                .map(|word| word.parse().unwrap())
                .collect();
            assert_eq!(actual.len(), values.len());
            for (&got, want) in actual.iter().zip(values) {
                let d = (got - want).abs();
                assert!(d <= 3e-5, "{case} shifted row {i}: {got} vs {want}");
                exact += usize::from(got.to_bits() == want.to_bits());
                max_abs = max_abs.max(d);
                compared += 1;
            }
        }
        assert!(reference.next().is_none());
    }
    assert_eq!(compared, 6 * 8 * 16);
    println!("Native scaled KV CPU: {compared} values; {exact} bit-exact; max abs {max_abs:e}");
    if cfg!(all(
        target_arch = "x86_64",
        any(
            all(target_os = "windows", target_env = "msvc"),
            all(target_os = "linux", target_env = "gnu")
        )
    )) {
        assert_eq!(exact, compared);
    }
}
