//! Host-independent loader and diagnostic checks. These do not stand in
//! for the profile-specific full-logit and expert comparisons.
use llama_inference::{LoadOptions, Model};
use llama_model_runtime::{BatchToken, Context, ContextOptions};
use std::{error::Error, fs, path::Path};

fn check(path: &Path, routed: bool) -> Result<(), Box<dyn Error>> {
    let loaded = Model::load_with_options(
        path,
        &LoadOptions {
            context_length: 64,
            max_decoded_weight_bytes: 64 * 1024 * 1024,
        },
    )?;
    let model = loaded.runtime_model()?;
    let stem = path.file_stem().unwrap().to_str().unwrap();
    let expected = if routed {
        "qwen2moe"
    } else {
        stem.split('-').next().unwrap()
    };
    if model.architecture().name != expected {
        return Err(format!("{} rather than {expected}", model.architecture().name).into());
    }
    if routed {
        let llama_model_runtime::Model::Moe(moe) = model.as_ref() else {
            return Err("not routed through the MoE model".into());
        };
        let config = moe.routing();
        let width = config.attention.width;
        let zero = vec![0_f32; width];
        let trace = moe.trace_qwen2_experts(0, &zero)?;
        if !trace.shared_gate[0].is_nan() || !trace.output.iter().all(|x| x.is_nan()) {
            return Err("zero shared input must classify the original SiLU(x)/x as 0/0".into());
        }
        if trace.weighted_experts.len() != config.used * width
            || trace.selected_experts.len() != config.used
            || trace
                .selected_experts
                .iter()
                .enumerate()
                .any(|(i, &v)| i32::try_from(i) != Ok(v))
        {
            return Err("unstable equal-probability ordering or missing expert products".into());
        }
        if moe.trace_qwen2_experts(moe.layer_count(), &zero).is_ok()
            || moe.trace_qwen2_experts(0, &zero[1..]).is_ok()
        {
            return Err("out-of-bounds trace accepted".into());
        }
    }
    let mut context = Context::new(
        model,
        ContextOptions {
            maximum_sequences: 1,
            microbatch_tokens: 8,
            maximum_batch_tokens: 8,
            max_state_bytes: 8 * 1024 * 1024,
        },
    )?;
    let outputs = context.decode_batch(&[BatchToken::token(0, 0, 1)])?;
    let row = outputs
        .first()
        .and_then(|out| out.logits.as_ref())
        .ok_or("missing logits")?;
    if outputs.len() != 1
        || row.len() != loaded.vocabulary_size()
        || !row.iter().all(|v| v.is_finite())
        || context.next_position(0) != Some(1)
    {
        return Err("incomplete or non-finite decode step".into());
    }
    Ok(())
}

#[test]
fn current_dispatcher_admits_every_original_small_checkpoint() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/inference");
    let mut errors = Vec::new();
    for (name, count) in [("qwen2moe", 21), ("serial", 119)] {
        let mut paths: Vec<_> = fs::read_dir(root.join(name).join("models"))
            .unwrap()
            .map(|item| item.unwrap().path())
            .filter(|p| p.extension().is_some_and(|v| v == "gguf"))
            .collect();
        paths.sort();
        assert_eq!(paths.len(), count, "{name} model inventory");
        for path in paths {
            if let Err(error) = check(&path, name == "qwen2moe") {
                errors.push(format!(
                    "{}: {error}",
                    path.file_name().unwrap().to_string_lossy()
                ));
            }
        }
    }
    assert!(
        errors.is_empty(),
        "{} failed case(s):\n{}",
        errors.len(),
        errors.join("\n")
    );
}

#[test]
fn active_single_and_complete_fused_bias_groups_must_still_be_f32() {
    // I32 occupies the same four bytes as F32, leaving all GGUF offsets
    // intact. Check for the precise storage rejection, not a parse failure.
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/inference/serial/models");
    let options = LoadOptions {
        context_length: 64,
        max_decoded_weight_bytes: 64 * 1024 * 1024,
    };
    for (name, key) in [
        ("xverse-f32-fused-mha-bias", "blk.0.attn_qkv.bias"),
        ("xverse-bf16-fused-separate-biases", "blk.0.attn_q.bias"),
    ] {
        let mut bytes = fs::read(root.join(format!("{name}.gguf"))).unwrap();
        let offsets: Vec<usize> = bytes
            .windows(key.len())
            .enumerate()
            .filter(|(_, w)| *w == key.as_bytes())
            .map(|(offset, _)| offset)
            .collect();
        assert_eq!(offsets.len(), 1, "{name}: unique {key}");
        let start = offsets[0] + key.len();
        let dimensions = u32::from_le_bytes(bytes[start..start + 4].try_into().unwrap()) as usize;
        assert_eq!(dimensions, 1);
        let dtype = start + 4 + 8 * dimensions;
        assert_eq!(&bytes[dtype..dtype + 4], &0_u32.to_le_bytes());
        bytes[dtype..dtype + 4].copy_from_slice(&llama_quant::DType::I32.id().to_le_bytes());
        let file = llama_gguf::GgufSet::from_bytes(bytes, Default::default()).unwrap();
        match Model::load_from_gguf(file, &options) {
            Err(llama_inference::Error::Unsupported(reason)) => {
                assert_eq!(
                    reason,
                    format!("dense decoder active norm/bias tensor {key} requires F32 storage")
                );
            }
            _ => panic!("{name}: active non-F32 descriptor not rejected at admission"),
        }
    }
}

#[test]
fn rotary_admission_checks_apply_even_when_the_layer_does_not_rotate() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/inference/serial/models/granite-rotary-disabled.gguf");
    let loaded = Model::load_with_options(
        path,
        &LoadOptions {
            context_length: 64,
            max_decoded_weight_bytes: 64 * 1024 * 1024,
        },
    )
    .unwrap();
    let runtime = loaded.runtime_model().unwrap();
    let llama_model_runtime::Model::Transformer(model) = runtime.as_ref() else {
        panic!("expected Granite")
    };
    let head = model.config().head_dim;
    let mut values = vec![-0.0; head];
    let copy = model.trace_serial_rotary(0, &values, 3).unwrap();
    assert!(!copy.enabled);
    assert!(
        copy.values
            .iter()
            .all(|x| x.to_bits() == (-0.0_f32).to_bits())
    );
    assert!(
        model
            .trace_serial_rotary(model.layer_count(), &values, 0)
            .is_err()
    );
    assert!(model.trace_serial_rotary(0, &[], 0).is_err());
    assert!(model.trace_serial_rotary(0, &values[1..], 0).is_err());
    assert!(
        model
            .trace_serial_rotary(0, &values, i32::MAX as usize + 1)
            .is_err()
    );
    values[0] = f32::NAN;
    assert!(model.trace_serial_rotary(0, &values, 0).is_err());
}
