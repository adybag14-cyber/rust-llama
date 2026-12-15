//! Host-independent reachability and rejection checks, not a substitute
//! for the corresponding original native arithmetic on each host profile.
use llama_inference::{LoadOptions, Model};
use llama_model_runtime::{BatchToken, Context, ContextOptions, Model as Native};
use std::{error::Error, fs, path::Path};

fn exercise(path: &Path, family: &str) -> Result<(), Box<dyn Error>> {
    let options = LoadOptions {
        context_length: 64,
        max_decoded_weight_bytes: 64 * 1024 * 1024,
    };
    let model = if family == "olmo" {
        Model::load_olmo_with_legacy_clamp(path, &options)?
    } else {
        Model::load_with_options(path, &options)?
    };
    let inner = model.runtime_model()?;
    assert_eq!(inner.architecture().name, family);
    match inner.as_ref() {
        Native::Moe(moe) if family == "qwen3moe" => {
            let cfg = moe.routing();
            let width = cfg.attention.width;
            let mut input = vec![0.; width];
            let trace = moe.trace_qwen3_experts(0, &input)?;
            assert_eq!(trace.selected_weights.len(), cfg.used);
            assert_eq!(trace.selected_experts.len(), cfg.used);
            assert_eq!(trace.output.len(), width);
            assert!(trace.output.iter().all(|&f| f == 0.));
            assert_eq!(trace.weighted_experts.len(), width * cfg.used);
            assert_eq!(trace.probabilities.len(), cfg.experts);
            assert!(trace.probabilities.windows(2).all(|p| p[0] == p[1]));
            for (position, id) in trace.selected_experts.into_iter().enumerate() {
                assert_eq!(usize::try_from(id)?, position);
            }
            assert!((trace.selected_weights.iter().sum::<f32>() - 1.).abs() < 1e-6);
            assert!(moe.trace_qwen2_experts(0, &input).is_err());
            assert!(moe.trace_qwen3_experts(moe.layer_count(), &input).is_err());
            assert!(moe.trace_qwen3_experts(0, &input[1..]).is_err());
            input[0] = f32::NAN;
            assert!(moe.trace_qwen3_experts(0, &input).is_err());
        }
        Native::Transformer(dense) if family == "olmo2" || family == "olmo" => {
            let c = dense.config();
            for i in 0..dense.layer_count() {
                let scales = dense.olmo2_rms_rows(i);
                if family == "olmo" {
                    assert!(scales.is_none());
                } else {
                    let rows = scales.ok_or("missing OLMo2 learned RMS weights")?;
                    assert_eq!(
                        rows.map(<[f32]>::len),
                        [c.width, c.kv_width()?, c.width, c.width, c.width]
                    );
                    assert!(rows.into_iter().flatten().all(|n| n.is_finite()));
                }
            }
            assert!(dense.olmo2_rms_rows(dense.layer_count()).is_none());
        }
        _ => return Err("unexpected native path".into()),
    }
    let mut context = Context::new(
        inner,
        ContextOptions {
            maximum_sequences: 1,
            microbatch_tokens: 8,
            maximum_batch_tokens: 8,
            max_state_bytes: 8 * 1024 * 1024,
        },
    )?;
    let outputs =
        context.decode_batch(&[BatchToken::token(0, 0, 1), BatchToken::token(0, 1, 2)])?;
    assert_eq!(outputs.len(), 2);
    for out in outputs {
        let row = out.logits.ok_or("missing output logits")?;
        assert_eq!(row.len(), model.vocabulary_size());
        assert!(row.iter().all(|x| x.is_finite()));
    }
    assert_eq!(context.next_position(0), Some(2));
    Ok(())
}

#[test]
fn inspect_all_original_olmo_and_qwen3moe_paths_before_native_replay() {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/inference");
    let mut failures = Vec::new();
    for (name, count) in [("olmo", 23), ("olmo2", 40), ("qwen3moe", 21)] {
        let mut inputs: Vec<_> = fs::read_dir(fixtures.join(name).join("models"))
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|p| p.extension().is_some_and(|e| e == "gguf"))
            .collect();
        inputs.sort();
        assert_eq!(inputs.len(), count, "{name}");
        for path in inputs {
            if let Err(e) = exercise(&path, name) {
                failures.push(format!(
                    "{name}/{}: {e}",
                    path.file_name().unwrap().to_string_lossy()
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
