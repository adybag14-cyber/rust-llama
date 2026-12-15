//! Checked OLMo GGUF boundaries, using independently generated original inputs.
use llama_gguf::{Gguf, Limits, TensorData, TensorInfo, Value, write};
use llama_inference::{Error, LoadOptions, Model};
use llama_quant::DType;
use std::{
    collections::BTreeMap,
    fs::OpenOptions,
    io::Cursor,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

const TINY: &[u8] = include_bytes!("../../../fixtures/inference/olmo/models/f32-gqa.gguf");
const DEFAULTS: &[u8] =
    include_bytes!("../../../fixtures/inference/olmo/models/head-defaults.gguf");
const FUSED: &[u8] = include_bytes!("../../../fixtures/inference/olmo/models/fused-no-bias.gguf");
const PARTIAL: &[u8] =
    include_bytes!("../../../fixtures/inference/olmo/models/ignored-f16-partial-bias.gguf");
static NEXT_FILE: AtomicU64 = AtomicU64::new(0);

struct TemporaryModel(PathBuf);
impl TemporaryModel {
    fn changed_from(
        bytes: &[u8],
        edit: impl FnOnce(&mut BTreeMap<String, Value>, &mut Vec<TensorInfo>, &mut Vec<Vec<u8>>),
    ) -> Self {
        let mut gguf = Gguf::read(Cursor::new(bytes), Limits::default()).unwrap();
        let mut infos = gguf.tensors.clone();
        let mut payloads: Vec<_> = infos
            .iter()
            .map(|info| gguf.read_tensor(&info.name).unwrap())
            .collect();
        edit(&mut gguf.metadata, &mut infos, &mut payloads);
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
            "rust-llama-olmo-{}-{}.gguf",
            std::process::id(),
            NEXT_FILE.fetch_add(1, Ordering::Relaxed)
        ));
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .unwrap();
        write(file, &gguf.metadata, &tensors).unwrap();
        Self(path)
    }
    fn changed(
        edit: impl FnOnce(&mut BTreeMap<String, Value>, &mut Vec<TensorInfo>, &mut Vec<Vec<u8>>),
    ) -> Self {
        Self::changed_from(TINY, edit)
    }
}
impl Drop for TemporaryModel {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}
fn metadata_error(key: &str, value: Option<Value>) -> Error {
    let temporary = TemporaryModel::changed(|metadata, _, _| {
        if let Some(value) = value {
            metadata.insert(key.into(), value);
        } else {
            assert!(metadata.remove(key).is_some());
        }
    });
    Model::load(&temporary.0).unwrap_err()
}
fn array(values: Vec<u32>) -> Value {
    Value::Array {
        element_type: 4,
        values: values.into_iter().map(Value::U32).collect(),
    }
}

#[test]
fn olmo_loader_required_dimensions_and_exact_gguf_types_reject_malformed_metadata() {
    for key in [
        "olmo.block_count",
        "olmo.context_length",
        "olmo.embedding_length",
        "olmo.feed_forward_length",
        "olmo.attention.head_count",
    ] {
        assert!(
            matches!(metadata_error(key, None), Error::Invalid(_)),
            "missing {key}"
        );
        assert!(
            matches!(metadata_error(key, Some(Value::U32(0))), Error::Invalid(_)),
            "zero {key}"
        );
        for value in [Value::U8(2), Value::U16(2), Value::U64(2), Value::I32(2)] {
            assert!(
                matches!(metadata_error(key, Some(value)), Error::Invalid(_)),
                "typed {key}"
            );
        }
    }
    assert!(matches!(
        metadata_error("olmo.attention.layer_norm_epsilon", None),
        Error::Invalid(_)
    ));
    for (key, value) in [
        ("olmo.block_count", Value::U32(513)),
        ("olmo.embedding_length", Value::U32(31)),
        ("olmo.attention.head_count_kv", Value::U32(0)),
        ("olmo.attention.head_count_kv", Value::U32(3)),
        ("olmo.attention.layer_norm_epsilon", Value::F64(1e-5)),
        ("olmo.attention.layer_norm_epsilon", Value::F32(0.0)),
        ("olmo.attention.layer_norm_epsilon", Value::F32(f32::NAN)),
        ("olmo.attention.clamp_kqv", Value::F32(f32::INFINITY)),
        ("olmo.attention.clamp_kqv", Value::F64(0.125)),
        ("olmo.rope.freq_base", Value::F32(0.0)),
        ("olmo.attention.causal", Value::U32(1)),
        ("olmo.pooling_type", Value::I32(0)),
        ("general.type", Value::I32(0)),
    ] {
        assert!(
            matches!(metadata_error(key, Some(value)), Error::Invalid(_)),
            "{key}"
        );
    }
}

#[test]
fn olmo_loader_uniform_layer_arrays_are_supported_and_varying_arrays_are_explicit() {
    let baseline = TemporaryModel::changed(|_, _, _| {});
    let expected = Model::load(&baseline.0)
        .unwrap()
        .logits_for_tokens(&[1, 2, 3])
        .unwrap();
    let uniform = TemporaryModel::changed(|metadata, _, _| {
        for (key, value) in [
            ("olmo.feed_forward_length", 32),
            ("olmo.attention.head_count", 2),
            ("olmo.attention.head_count_kv", 1),
        ] {
            metadata.insert(key.into(), array(vec![value; 2]));
        }
    });
    assert_eq!(
        Model::load(&uniform.0)
            .unwrap()
            .logits_for_tokens(&[1, 2, 3])
            .unwrap(),
        expected
    );
    for (key, first) in [
        ("olmo.feed_forward_length", 32),
        ("olmo.attention.head_count", 2),
        ("olmo.attention.head_count_kv", 1),
    ] {
        assert!(matches!(
            metadata_error(key, Some(array(vec![first, first + 1]))),
            Error::Unsupported(_)
        ));
        assert!(matches!(
            metadata_error(key, Some(array(vec![first]))),
            Error::Invalid(_)
        ));
        assert!(matches!(
            metadata_error(
                key,
                Some(Value::Array {
                    element_type: 10,
                    values: vec![Value::U64(first as u64); 2]
                })
            ),
            Error::Invalid(_)
        ));
    }
}

#[test]
fn olmo_loader_unavailable_execution_modes_fail_before_generation() {
    for (key, value) in [
        (
            "general.architecture",
            Value::String("invalid-family".into()),
        ),
        ("general.type", Value::String("adapter".into())),
        ("olmo.attention.causal", Value::Bool(false)),
        (
            "olmo.rope.scaling.type",
            Value::String("unavailable".into()),
        ),
        ("olmo.rope.dimension_count", Value::U32(8)),
        ("olmo.attention.key_length", Value::U32(8)),
        ("olmo.attention.value_length", Value::U32(8)),
        ("olmo.pooling_type", Value::U32(4)),
        ("olmo.expert_count", Value::U32(1)),
        ("olmo.expert_used_count", Value::U32(1)),
        ("olmo.expert_group_count", Value::U32(1)),
        ("olmo.nextn_predict_layers", Value::U32(1)),
        ("prism.hadamard.version", Value::U32(1)),
    ] {
        assert!(
            matches!(metadata_error(key, Some(value)), Error::Unsupported(_)),
            "{key}"
        );
    }
}

#[test]
fn olmo_loader_source_defaults_disabled_clamps_and_rope_precedence_keep_the_graph() {
    let baseline = TemporaryModel::changed(|_, _, _| {});
    let expected = Model::load(&baseline.0)
        .unwrap()
        .logits_for_tokens(&[1, 2, 3])
        .unwrap();
    let variants = vec![
        vec![("olmo.attention.clamp_kqv", Value::F32(0.0))],
        vec![("olmo.attention.clamp_kqv", Value::F32(-0.125))],
        vec![("olmo.pooling_type", Value::U32(u32::MAX))],
        vec![
            ("olmo.rope.scaling.factor", Value::F32(1.0)),
            ("olmo.rope.scale_linear", Value::F32(2.0)),
        ],
        vec![
            ("olmo.rope.scaling.type", Value::String("none".into())),
            ("olmo.rope.scale_linear", Value::F32(2.0)),
        ],
    ];
    for edits in variants {
        let negative = edits.iter().any(|(key, value)| {
            *key == "olmo.attention.clamp_kqv" && matches!(value, Value::F32(x) if *x < 0.)
        });
        let changed = TemporaryModel::changed(|metadata, _, _| {
            for (key, value) in edits {
                metadata.insert(key.into(), value);
            }
        });
        let loaded = if negative {
            assert!(Model::load(&changed.0).is_err());
            Model::load_olmo_with_legacy_clamp(&changed.0, &LoadOptions::default())
        } else {
            Model::load(&changed.0)
        };
        assert_eq!(
            loaded.unwrap().logits_for_tokens(&[1, 2, 3]).unwrap(),
            expected
        );
    }
    let defaults = TemporaryModel::changed_from(DEFAULTS, |_, _, _| {});
    let default_model = Model::load(&defaults.0).unwrap();
    let runtime = default_model.runtime_model().unwrap();
    let llama_model_runtime::Model::Transformer(model) = runtime.as_ref() else {
        panic!("OLMo model required")
    };
    assert_eq!(model.config().heads, model.config().kv_heads);
    assert_eq!(model.config().head_dim, 16);
    assert_eq!(model.config().rope_base.to_bits(), 10000.0_f32.to_bits());
}

fn add_bias(
    infos: &mut Vec<TensorInfo>,
    payloads: &mut Vec<Vec<u8>>,
    name: &str,
    count: usize,
    dtype: DType,
) {
    let mut info = infos[0].clone();
    info.name = name.into();
    info.dimensions = vec![count as u64];
    info.dtype = dtype;
    let values = vec![0.125; count];
    let bytes = if dtype == DType::F32 {
        values
            .iter()
            .flat_map(|value: &f32| value.to_le_bytes())
            .collect()
    } else {
        llama_quant::quantize(dtype, &values).unwrap()
    };
    infos.push(info);
    payloads.push(bytes);
}

#[test]
fn olmo_loader_active_low_precision_biases_reject_but_ignored_partial_fused_biases_are_owned() {
    let bad = TemporaryModel::changed(|_, infos, payloads| {
        add_bias(infos, payloads, "blk.0.attn_v.bias", 16, DType::F16)
    });
    assert!(matches!(Model::load(&bad.0), Err(Error::Unsupported(_))));
    let bad = TemporaryModel::changed_from(FUSED, |_, infos, payloads| {
        add_bias(infos, payloads, "blk.0.attn_q.bias", 32, DType::F32);
        add_bias(infos, payloads, "blk.0.attn_k.bias", 16, DType::F32);
        add_bias(infos, payloads, "blk.0.attn_v.bias", 16, DType::F16);
    });
    assert!(matches!(Model::load(&bad.0), Err(Error::Unsupported(_))));
    let baseline = TemporaryModel::changed_from(FUSED, |_, _, _| {});
    let partial = TemporaryModel::changed_from(PARTIAL, |_, _, _| {});
    let baseline = Model::load(&baseline.0).unwrap();
    let partial = Model::load(&partial.0).unwrap();
    assert_eq!(
        baseline.logits_for_tokens(&[1, 2, 3]).unwrap(),
        partial.logits_for_tokens(&[1, 2, 3]).unwrap()
    );
    assert_ne!(
        baseline.runtime_model().unwrap().fingerprint(),
        partial.runtime_model().unwrap().fingerprint()
    );
}

#[test]
fn olmo_loader_required_shapes_unconsumed_affine_tensors_and_weight_budgets_fail_explicitly() {
    let original = Gguf::read(Cursor::new(TINY), Limits::default()).unwrap();
    for tensor in &original.tensors {
        let missing = TemporaryModel::changed(|_, infos, payloads| {
            let index = infos
                .iter()
                .position(|info| info.name == tensor.name)
                .unwrap();
            infos.remove(index);
            payloads.remove(index);
        });
        assert!(Model::load(&missing.0).is_err(), "missing {}", tensor.name);
    }
    let wrong = TemporaryModel::changed(|_, infos, _| {
        infos
            .iter_mut()
            .find(|tensor| tensor.name == "token_embd.weight")
            .unwrap()
            .dimensions
            .reverse();
    });
    assert!(matches!(Model::load(&wrong.0), Err(Error::Invalid(_))));
    for name in [
        "output_norm.weight",
        "blk.0.attn_norm.weight",
        "blk.0.ffn_norm.weight",
        "output.bias",
        "blk.0.attn_q.scale",
    ] {
        let extra = TemporaryModel::changed(|_, infos, payloads| {
            add_bias(infos, payloads, name, 32, DType::F32)
        });
        assert!(
            matches!(Model::load(&extra.0), Err(Error::Unsupported(_))),
            "{name}"
        );
    }
    let model = TemporaryModel::changed(|_, _, _| {});
    assert!(matches!(
        Model::load_with_options(
            &model.0,
            &LoadOptions {
                context_length: 32,
                max_decoded_weight_bytes: 1
            }
        ),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        Model::load_with_options(
            &model.0,
            &LoadOptions {
                context_length: 0,
                max_decoded_weight_bytes: 1 << 20
            }
        ),
        Err(Error::Invalid(_))
    ));
}

#[test]
fn olmo_loader_requested_context_is_capped_and_the_tied_output_is_the_embedding_matrix() {
    let temporary = TemporaryModel::changed(|_, _, _| {});
    for (requested, expected) in [(32, 32), (256, 128)] {
        let loaded = Model::load_with_options(
            &temporary.0,
            &LoadOptions {
                context_length: requested,
                max_decoded_weight_bytes: 1 << 20,
            },
        )
        .unwrap();
        assert_eq!(loaded.context_length(), expected);
        let runtime = loaded.runtime_model().unwrap();
        let llama_model_runtime::Model::Transformer(model) = runtime.as_ref() else {
            panic!("OLMo model required")
        };
        assert_eq!(model.config().max_context, expected);
        assert_eq!(model.architecture().name, "olmo");
        // The current matrix accessor resolves both names. These must
        // be two references to the same matrix, not two copies.
        assert!(std::ptr::eq(
            model.weight("output.weight").unwrap(),
            model.weight("token_embd.weight").unwrap(),
        ));
        let mut context = llama_model_runtime::Context::new(
            runtime.clone(),
            llama_model_runtime::ContextOptions::default(),
        )
        .unwrap();
        let output = context
            .decode_batch(&[llama_model_runtime::BatchToken::token(0, 0, 1)])
            .unwrap();
        let expected_logits = model
            .weight("token_embd.weight")
            .unwrap()
            .multiply(output[0].embedding.as_ref().unwrap())
            .unwrap();
        assert_eq!(output[0].logits.as_ref().unwrap(), &expected_logits);
    }
}

#[test]
fn olmo_loader_current_olmo_scaling_aliases_and_embeddings_preserve_the_newer_executor() {
    // Missing MoE parameters are not made valid by changing the name.
    assert!(matches!(
        metadata_error("general.architecture", Some(Value::String("olmoe".into()))),
        Error::Invalid(_) | Error::Unsupported(_)
    ));
    let logits = |key: &str, value: Value| {
        let f = TemporaryModel::changed(|m, _, _| {
            m.insert(key.into(), value);
        });
        Model::load(&f.0)
            .unwrap()
            .logits_for_tokens(&[1, 2, 3, 4])
            .unwrap()
    };
    let base = logits("olmo.pooling_type", Value::U32(1));
    let linear = logits("olmo.rope.scaling.factor", Value::F32(2.0));
    assert_eq!(linear, logits("olmo.rope.scale_linear", Value::F32(2.0)));
    assert_ne!(linear, base);
    let gain = logits("olmo.rope.scaling.attn_factor", Value::F32(0.5));
    assert_ne!(gain, base);
    let yarn = logits("olmo.rope.scaling.type", Value::String("yarn".into()));
    assert!(yarn.iter().flatten().all(|x| x.is_finite()));
    assert_eq!(yarn.len(), base.len());
}

#[test]
fn olmo_clamp_compatibility_is_explicit_and_bounded() {
    let options = LoadOptions::default();
    let negative = TemporaryModel::changed(|metadata, _, _| {
        metadata.insert("olmo.attention.clamp_kqv".into(), Value::F32(-0.1));
    });
    assert!(Model::load_with_options(&negative.0, &options).is_err());
    let set = llama_gguf::GgufSet::open(&negative.0).unwrap();
    assert!(Model::load_from_gguf(set, &options).is_err());
    let reference = TemporaryModel::changed(|_, _, _| {});
    let expected = Model::load(&reference.0)
        .unwrap()
        .logits_for_tokens(&[1, 7, 3])
        .unwrap();
    let admitted = Model::load_olmo_with_legacy_clamp(&negative.0, &options).unwrap();
    assert_eq!(admitted.logits_for_tokens(&[1, 7, 3]).unwrap(), expected);

    let bounded = LoadOptions {
        max_decoded_weight_bytes: 1,
        ..LoadOptions::default()
    };
    assert!(Model::load_olmo_with_legacy_clamp(&negative.0, &bounded).is_err());
    let wrong = TemporaryModel::changed(|metadata, _, _| {
        metadata.insert("general.architecture".into(), Value::String("olmo2".into()));
    });
    assert!(
        matches!(Model::load_olmo_with_legacy_clamp(&wrong.0, &options),
                     Err(Error::Unsupported(message)) if message.contains("requires OLMo"))
    );

    for value in [
        Value::F32(f32::NEG_INFINITY),
        Value::F32(f32::NAN),
        Value::F64(-0.1),
    ] {
        let invalid = TemporaryModel::changed(|metadata, _, _| {
            metadata.insert("olmo.attention.clamp_kqv".into(), value);
        });
        assert!(Model::load_olmo_with_legacy_clamp(&invalid.0, &options).is_err());
    }
}
