//! Mutation tests based on original-generated inputs; no fabricated expectations.
//! Activate with all original models and the generated SHA table, never before.
use llama_conformance::digest::sha256;
use llama_gguf::{Gguf, Limits, TensorData, TensorInfo, Value, write};
use llama_inference::{Error, LoadOptions, Model};
use llama_model_runtime::{Model as RuntimeModel, SerialVocabulary};
use llama_quant::DType;
use std::{
    collections::BTreeMap,
    fs,
    fs::OpenOptions,
    io::Cursor,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

#[allow(dead_code)]
struct Case {
    name: &'static str,
    architecture: &'static str,
    architecture_id: usize,
    model_bytes: u64,
    model_sha256: &'static str,
    msvc_logits_bytes: u64,
    msvc_logits_sha256: &'static str,
    msvc_rope_bytes: u64,
    msvc_rope_sha256: &'static str,
    gnu_logits_bytes: u64,
    gnu_logits_sha256: &'static str,
    gnu_rope_bytes: u64,
    gnu_rope_sha256: &'static str,
}
include!("data/serial_original_cases.rs");
const FAMILIES: &[&str] = &[
    "xverse",
    "internlm2",
    "exaone",
    "smollm3",
    "granite",
    "minicpm",
    "arcee",
    "orion",
    "codeshell",
];
static NEXT: AtomicU64 = AtomicU64::new(0);

fn input(name: &str) -> Vec<u8> {
    let case = CASES
        .iter()
        .find(|case| case.name == name)
        .expect("sealed original case");
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/inference/serial/models")
        .join(format!("{name}.gguf"));
    let bytes = fs::read(path).expect("original fixture package must be present");
    assert_eq!(bytes.len() as u64, case.model_bytes);
    assert_eq!(sha256(&bytes), case.model_sha256);
    bytes
}
struct Temporary(PathBuf);
impl Temporary {
    fn changed(
        name: &str,
        edit: impl FnOnce(&mut BTreeMap<String, Value>, &mut Vec<TensorInfo>, &mut Vec<Vec<u8>>),
    ) -> Self {
        let mut source = Gguf::read(Cursor::new(input(name)), Limits::default()).unwrap();
        let mut infos = source.tensors.clone();
        let mut payloads: Vec<_> = infos
            .iter()
            .map(|info| source.read_tensor(&info.name).unwrap())
            .collect();
        edit(&mut source.metadata, &mut infos, &mut payloads);
        assert_eq!(infos.len(), payloads.len());
        let tensors: Vec<_> = infos
            .iter()
            .zip(&payloads)
            .map(|(info, data)| TensorData {
                name: &info.name,
                dimensions: &info.dimensions,
                dtype: info.dtype,
                data,
            })
            .collect();
        let path = std::env::temp_dir().join(format!(
            "rust-llama-serial-{}-{}.gguf",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .unwrap();
        // Install ownership immediately after exclusive creation, so a writer
        // panic still removes this one test file. Never remove a preexisting file.
        let owned = Self(path);
        write(file, &source.metadata, &tensors).unwrap();
        owned
    }
}
impl Drop for Temporary {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}
fn remove(infos: &mut Vec<TensorInfo>, bytes: &mut Vec<Vec<u8>>, name: &str) {
    let index = infos.iter().position(|info| info.name == name).unwrap();
    infos.remove(index);
    bytes.remove(index);
}
fn add_vector(
    infos: &mut Vec<TensorInfo>,
    bytes: &mut Vec<Vec<u8>>,
    name: &str,
    count: usize,
    dtype: DType,
) {
    let mut info = infos[0].clone();
    info.name = name.into();
    info.dimensions = vec![count as u64];
    info.dtype = dtype;
    let values = vec![0.125; count];
    let payload = if dtype == DType::F32 {
        values.iter().flat_map(|x: &f32| x.to_le_bytes()).collect()
    } else {
        llama_quant::quantize(dtype, &values).unwrap()
    };
    infos.push(info);
    bytes.push(payload);
}

#[test]
fn missing_actual_norm_weights_and_affine_biases_reject_for_every_family() {
    for family in FAMILIES {
        let case = format!("{family}-f32-split-gqa");
        for tensor in [
            "output_norm.weight",
            "blk.0.attn_norm.weight",
            "blk.0.ffn_norm.weight",
        ] {
            let missing = Temporary::changed(&case, |_, infos, bytes| remove(infos, bytes, tensor));
            assert!(
                Model::load(&missing.0).is_err(),
                "{family} missing {tensor}"
            );
        }
        if matches!(*family, "orion" | "codeshell") {
            for tensor in [
                "output_norm.bias",
                "blk.0.attn_norm.bias",
                "blk.0.ffn_norm.bias",
            ] {
                let missing =
                    Temporary::changed(&case, |_, infos, bytes| remove(infos, bytes, tensor));
                assert!(
                    Model::load(&missing.0).is_err(),
                    "{family} missing affine {tensor}"
                );
            }
        }
    }
}
#[test]
fn vocabulary_ties_preserve_source_direction_and_one_owner() {
    for family in ["xverse", "internlm2", "orion", "codeshell"] {
        let case = format!("{family}-f32-split-gqa");
        let missing = Temporary::changed(&case, |_, infos, bytes| {
            remove(infos, bytes, "output.weight")
        });
        assert!(
            Model::load(&missing.0).is_err(),
            "{family} independent output required"
        );
    }
    for family in [
        "exaone",
        "smollm3",
        "granite",
        "minicpm",
        "arcee",
        "codeshell",
    ] {
        let tied = Temporary::changed(&format!("{family}-tied-vocabulary"), |_, _, _| {});
        let loaded = Model::load(&tied.0).unwrap();
        let runtime = loaded.runtime_model().unwrap();
        let RuntimeModel::Serial(model) = runtime.as_ref() else {
            panic!("closed serial model")
        };
        if family == "codeshell" {
            assert!(matches!(
                &model.weights().vocabulary,
                SerialVocabulary::EmbeddingFromOutput { .. }
            ));
            assert!(model.weight("output.weight").is_some());
            assert!(model.weight("token_embd.weight").is_none());
        } else {
            assert!(matches!(
                &model.weights().vocabulary,
                SerialVocabulary::OutputFromEmbedding { .. }
            ));
            assert!(model.weight("token_embd.weight").is_some());
            assert!(model.weight("output.weight").is_none());
        }
    }
}
#[test]
fn codeshell_attention_and_feed_forward_biases_are_mandatory() {
    for tensor in [
        "blk.0.attn_output.bias",
        "blk.0.ffn_up.bias",
        "blk.0.ffn_down.bias",
    ] {
        let missing = Temporary::changed("codeshell-f32-split-gqa", |_, infos, bytes| {
            remove(infos, bytes, tensor)
        });
        assert!(Model::load(&missing.0).is_err(), "missing {tensor}");
    }
}
#[test]
fn unexpected_gate_norm_bias_scale_and_factor_bank_tensors_are_rejected() {
    for (case, tensor, count) in [
        ("arcee-f32-split-gqa", "blk.0.ffn_gate.weight", 32),
        ("xverse-f32-split-gqa", "blk.0.attn_norm.bias", 32),
        ("orion-f32-split-gqa", "blk.0.ffn_up.bias", 64),
        ("granite-f32-split-gqa", "blk.0.attn_q.scale", 1),
        ("minicpm-f32-split-gqa", "rope_factors_long.weight", 4),
        ("smollm3-f32-split-gqa", "rope_freqs.weight", 4),
    ] {
        let extra = Temporary::changed(case, |_, infos, bytes| {
            add_vector(infos, bytes, tensor, count, DType::F32)
        });
        assert!(
            matches!(Model::load(&extra.0), Err(Error::Unsupported(_))),
            "{case} {tensor}"
        );
    }
}
#[test]
fn active_low_precision_vectors_reject_and_partial_fused_groups_remain_owned() {
    let bad = Temporary::changed("xverse-f32-split-gqa", |_, infos, bytes| {
        add_vector(infos, bytes, "blk.0.attn_q.bias", 32, DType::F16)
    });
    assert!(matches!(Model::load(&bad.0), Err(Error::Unsupported(_))));
    let partial = Temporary::changed("internlm2-fused-ignored-partial-f16", |_, _, _| {});
    let removed = Temporary::changed("internlm2-fused-ignored-partial-f16", |_, infos, bytes| {
        for layer in 0..2 {
            for role in ["q", "k"] {
                remove(infos, bytes, &format!("blk.{layer}.attn_{role}.bias"));
            }
        }
    });
    let partial = Model::load(&partial.0).unwrap();
    let removed = Model::load(&removed.0).unwrap();
    assert_ne!(
        partial.runtime_model().unwrap().fingerprint(),
        removed.runtime_model().unwrap().fingerprint()
    );
    assert_eq!(
        partial.logits_for_tokens(&[1, 7]).unwrap(),
        removed.logits_for_tokens(&[1, 7]).unwrap()
    );
    let dual = Temporary::changed("exaone-f32-fused-mha-bias", |_, infos, bytes| {
        add_vector(infos, bytes, "blk.0.attn_q.bias", 32, DType::F32)
    });
    assert!(matches!(Model::load(&dual.0), Err(Error::Unsupported(_))));
}
#[test]
fn wrong_matrix_shapes_and_weight_budgets_fail_before_inference() {
    let wrong = Temporary::changed("orion-f32-split-gqa", |_, infos, _| {
        infos
            .iter_mut()
            .find(|info| info.name == "token_embd.weight")
            .unwrap()
            .dimensions
            .reverse();
    });
    assert!(Model::load(&wrong.0).is_err());
    let original = Temporary::changed("granite-f32-split-gqa", |_, _, _| {});
    assert!(
        Model::load_with_options(
            &original.0,
            &LoadOptions {
                context_length: 64,
                max_decoded_weight_bytes: 1
            }
        )
        .is_err()
    );
}
