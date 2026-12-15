//! Checked OLMo2 GGUF boundaries, using independently generated original inputs.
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

const TINY: &[u8] = include_bytes!("../../../fixtures/inference/olmo2/models/f32-gqa.gguf");
const DEFAULTS: &[u8] =
    include_bytes!("../../../fixtures/inference/olmo2/models/head-defaults.gguf");
const FUSED: &[u8] = include_bytes!("../../../fixtures/inference/olmo2/models/fused-no-bias.gguf");
const PARTIAL: &[u8] =
    include_bytes!("../../../fixtures/inference/olmo2/models/ignored-f16-partial-bias.gguf");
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
            "rust-llama-olmo2-{}-{}.gguf",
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
fn olmo2_loader_required_dimensions_and_exact_gguf_types_reject_malformed_metadata() {
    for key in [
        "olmo2.block_count",
        "olmo2.context_length",
        "olmo2.embedding_length",
        "olmo2.feed_forward_length",
        "olmo2.attention.head_count",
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
        metadata_error("olmo2.attention.layer_norm_rms_epsilon", None),
        Error::Invalid(_)
    ));
    for (key, value) in [
        ("olmo2.block_count", Value::U32(513)),
        ("olmo2.embedding_length", Value::U32(31)),
        ("olmo2.attention.head_count_kv", Value::U32(0)),
        ("olmo2.attention.head_count_kv", Value::U32(3)),
        ("olmo2.attention.layer_norm_rms_epsilon", Value::F64(1e-5)),
        ("olmo2.attention.layer_norm_rms_epsilon", Value::F32(0.0)),
        (
            "olmo2.attention.layer_norm_rms_epsilon",
            Value::F32(f32::NAN),
        ),
        ("olmo2.rope.freq_base", Value::F32(0.0)),
        ("olmo2.attention.causal", Value::U32(1)),
        ("olmo2.rope.scaling.type", Value::U32(1)),
        ("olmo2.rope.scaling.factor", Value::F64(2.0)),
        ("olmo2.rope.scaling.attn_factor", Value::F32(f32::INFINITY)),
        ("olmo2.pooling_type", Value::I32(0)),
        ("general.type", Value::I32(0)),
    ] {
        assert!(
            matches!(metadata_error(key, Some(value)), Error::Invalid(_)),
            "{key}"
        );
    }
}

#[test]
fn olmo2_loader_uniform_layer_dimensions_are_supported_and_varying_arrays_are_explicit() {
    let baseline = TemporaryModel::changed(|_, _, _| {});
    let expected = Model::load(&baseline.0)
        .unwrap()
        .logits_for_tokens(&[1, 2, 3])
        .unwrap();
    let uniform = TemporaryModel::changed(|metadata, _, _| {
        for (key, value) in [
            ("olmo2.feed_forward_length", 32),
            ("olmo2.attention.head_count", 2),
            ("olmo2.attention.head_count_kv", 1),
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
        ("olmo2.feed_forward_length", 32),
        ("olmo2.attention.head_count", 2),
        ("olmo2.attention.head_count_kv", 1),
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
fn olmo2_loader_scalar_bool_signed_unsigned_and_short_window_patterns_share_source_decisions() {
    let mut expected = None;
    for pattern in [
        Value::U32(2),
        array(vec![1, 0]),
        array(vec![7, 0]),
        array(vec![1]),
        array(vec![1, 0, 1, 0]),
        Value::Array {
            element_type: 5,
            values: vec![Value::I32(-1), Value::I32(0)],
        },
        Value::Array {
            element_type: 7,
            values: vec![Value::Bool(true), Value::Bool(false)],
        },
    ] {
        let temporary = TemporaryModel::changed(|metadata, _, _| {
            metadata.insert("olmo2.attention.sliding_window".into(), Value::U32(3));
            metadata.insert("olmo2.attention.sliding_window_pattern".into(), pattern);
        });
        let loaded = Model::load(&temporary.0).unwrap();
        let runtime = loaded.runtime_model().unwrap();
        let llama_model_runtime::Model::Transformer(model) = runtime.as_ref() else {
            panic!("OLMo2 model required")
        };
        assert_eq!(model.olmo2_profile().unwrap().sliding_window, 3);
        assert_eq!(model.olmo2_profile().unwrap().sliding_layers, [true, false]);
        let actual = loaded.logits_for_tokens(&[1, 7, 2, 11, 3, 5]).unwrap();
        if let Some(expected) = &expected {
            assert_eq!(&actual, expected);
        } else {
            expected = Some(actual);
        }
    }
    for pattern in [None, Some(Value::U32(0))] {
        let temporary = TemporaryModel::changed(|metadata, _, _| {
            metadata.insert("olmo2.attention.sliding_window".into(), Value::U32(3));
            if let Some(pattern) = pattern {
                metadata.insert("olmo2.attention.sliding_window_pattern".into(), pattern);
            }
        });
        let loaded = Model::load(&temporary.0).unwrap();
        let runtime = loaded.runtime_model().unwrap();
        let llama_model_runtime::Model::Transformer(model) = runtime.as_ref() else {
            panic!("OLMo2 model required")
        };
        assert_eq!(model.olmo2_profile().unwrap().sliding_layers, [true, true]);
    }
}

#[test]
fn olmo2_loader_invalid_or_nonexecuting_windows_reject_before_generation() {
    for pattern in [
        Value::U32(1),
        array(vec![]),
        array(vec![0, 0]),
        array(vec![0, 0, 1]),
        array(vec![1; 513]),
        Value::String("wrong type".into()),
        Value::Array {
            element_type: 10,
            values: vec![Value::U64(1), Value::U64(0)],
        },
    ] {
        let temporary = TemporaryModel::changed(|metadata, _, _| {
            metadata.insert("olmo2.attention.sliding_window".into(), Value::U32(3));
            metadata.insert("olmo2.attention.sliding_window_pattern".into(), pattern);
        });
        assert!(Model::load(&temporary.0).is_err());
    }
    for window in [
        Value::U32(i32::MAX as u32 + 1),
        Value::U64(3),
        Value::I32(3),
    ] {
        assert!(matches!(
            metadata_error("olmo2.attention.sliding_window", Some(window)),
            Error::Invalid(_)
        ));
    }
    let bad_base = TemporaryModel::changed(|metadata, _, _| {
        metadata.insert("olmo2.attention.sliding_window".into(), Value::U32(3));
        metadata.insert("olmo2.rope.freq_base_swa".into(), Value::F64(7.0));
    });
    assert!(matches!(Model::load(&bad_base.0), Err(Error::Invalid(_))));
}

#[test]
fn olmo2_loader_ignored_clamp_disabled_pattern_and_overridden_swa_base_do_not_change_logits() {
    for window in [0, 3] {
        let base = TemporaryModel::changed(|metadata, _, _| {
            metadata.insert("olmo2.attention.sliding_window".into(), Value::U32(window));
        });
        let expected = Model::load(&base.0)
            .unwrap()
            .logits_for_tokens(&[1, 7, 2, 11, 3])
            .unwrap();
        let changed = TemporaryModel::changed(|metadata, _, _| {
            metadata.insert("olmo2.attention.sliding_window".into(), Value::U32(window));
            metadata.insert(
                "olmo2.attention.clamp_kqv".into(),
                Value::String("not consumed by OLMo2".into()),
            );
            if window == 0 {
                metadata.insert(
                    "olmo2.attention.sliding_window_pattern".into(),
                    Value::String("ignored".into()),
                );
                metadata.insert(
                    "olmo2.rope.freq_base_swa".into(),
                    Value::String("ignored".into()),
                );
            } else {
                metadata.insert("olmo2.rope.freq_base_swa".into(), Value::F32(7.0));
            }
        });
        assert_eq!(
            Model::load(&changed.0)
                .unwrap()
                .logits_for_tokens(&[1, 7, 2, 11, 3])
                .unwrap(),
            expected
        );
    }
}

#[test]
fn olmo2_loader_global_rope_factor_precedence_and_context_defaults_are_resolved() {
    for (scaling, factor, old, expected, yarn) in [
        ("linear", None, None, 1.0_f32, false),
        ("linear", None, Some(3.0), 1.0 / 3.0, false),
        ("linear", Some(2.0), Some(3.0), 0.5, false),
        ("linear", Some(0.0), Some(3.0), 1.0, false),
        ("none", Some(2.0), Some(3.0), 1.0, false),
        ("yarn", Some(2.0), None, 0.5, true),
        ("longrope", Some(2.0), None, 0.5, false),
        ("linear", Some(-2.0), None, -0.5, false),
    ] {
        let temporary = TemporaryModel::changed(|metadata, _, _| {
            metadata.insert(
                "olmo2.rope.scaling.type".into(),
                Value::String(scaling.into()),
            );
            if let Some(factor) = factor {
                metadata.insert("olmo2.rope.scaling.factor".into(), Value::F32(factor));
            }
            if let Some(old) = old {
                metadata.insert("olmo2.rope.scale_linear".into(), Value::F32(old));
            }
            metadata.insert(
                "olmo2.rope.scaling.original_context_length".into(),
                Value::U32(0),
            );
            metadata.insert("olmo2.rope.scaling.attn_factor".into(), Value::F32(0.75));
        });
        let loaded = Model::load(&temporary.0).unwrap();
        let runtime = loaded.runtime_model().unwrap();
        let llama_model_runtime::Model::Transformer(model) = runtime.as_ref() else {
            panic!("OLMo2 model required")
        };
        assert_eq!(
            model.olmo2_profile().unwrap().frequency_scale.to_bits(),
            expected.to_bits()
        );
        assert_eq!(model.olmo2_profile().unwrap().original_context, 128);
        assert_eq!(model.olmo2_profile().unwrap().attention_factor, 0.75);
        assert_eq!(model.olmo2_profile().unwrap().yarn, yarn);
        assert!(model.olmo2_profile().unwrap().factors.is_empty());
    }
    let defaults = TemporaryModel::changed_from(DEFAULTS, |_, _, _| {});
    let loaded = Model::load(&defaults.0).unwrap();
    let runtime = loaded.runtime_model().unwrap();
    let llama_model_runtime::Model::Transformer(model) = runtime.as_ref() else {
        panic!("OLMo2 model required")
    };
    assert_eq!(model.config().heads, model.config().kv_heads);
    assert_eq!(model.olmo2_profile().unwrap().dimensions, 16);
    assert_eq!(model.olmo2_profile().unwrap().base, 10000.0);
}

#[test]
fn olmo2_loader_unavailable_execution_modes_fail_before_generation() {
    for (key, value) in [
        (
            "general.architecture",
            Value::String("invalid-family".into()),
        ),
        ("general.type", Value::String("adapter".into())),
        ("olmo2.attention.causal", Value::Bool(false)),
        ("olmo2.rope.scaling.type", Value::String("unknown".into())),
        ("olmo2.rope.dimension_count", Value::U32(8)),
        ("olmo2.attention.key_length", Value::U32(8)),
        ("olmo2.attention.value_length", Value::U32(8)),
        ("olmo2.pooling_type", Value::U32(4)),
        ("olmo2.expert_count", Value::U32(1)),
        ("olmo2.expert_used_count", Value::U32(1)),
        ("olmo2.expert_group_count", Value::U32(1)),
        ("olmo2.nextn_predict_layers", Value::U32(1)),
        ("prism.hadamard.version", Value::U32(1)),
    ] {
        assert!(
            matches!(metadata_error(key, Some(value)), Error::Unsupported(_)),
            "{key}"
        );
    }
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
fn olmo2_loader_active_norm_storage_is_checked_before_decode() {
    for name in [
        "output_norm.weight",
        "blk.0.attn_q_norm.weight",
        "blk.0.attn_k_norm.weight",
        "blk.0.post_attention_norm.weight",
        "blk.0.post_ffw_norm.weight",
    ] {
        let temporary = TemporaryModel::changed(|_, infos, payloads| {
            let index = infos.iter().position(|info| info.name == name).unwrap();
            let values: Vec<_> = payloads[index]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            infos[index].dtype = DType::F16;
            payloads[index] = llama_quant::quantize(DType::F16, &values).unwrap();
        });
        assert!(
            matches!(Model::load(&temporary.0), Err(Error::Unsupported(_))),
            "{name}"
        );
    }
}
#[test]
fn olmo2_loader_active_low_precision_biases_reject_but_ignored_partial_fused_biases_are_owned() {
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
fn olmo2_loader_required_shapes_unconsumed_affine_tensors_and_weight_budgets_fail_explicitly() {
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
        "rope_factors_long.weight",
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
fn olmo2_loader_requested_context_is_capped_and_output_is_required_independent_storage() {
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
            panic!("OLMo2 model required")
        };
        assert_eq!(model.config().max_context, expected);
        assert!(model.weight("output.weight").is_some());
        assert!(model.weight("token_embd.weight").is_some());
        let mut context = llama_model_runtime::Context::new(
            runtime.clone(),
            llama_model_runtime::ContextOptions::default(),
        )
        .unwrap();
        let output = context
            .decode_batch(&[llama_model_runtime::BatchToken::token(0, 0, 1)])
            .unwrap();
        let expected_logits = model
            .weight("output.weight")
            .unwrap()
            .multiply(output[0].embedding.as_ref().unwrap())
            .unwrap();
        assert_eq!(output[0].logits.as_ref().unwrap(), &expected_logits);
    }
}

#[test]
fn olmo2_loader_newer_olmoe_and_mean_pooling_have_independent_boundaries() {
    // The old loader lacked OLMoE. Changing only the family label does
    // not supply expert weights, and must not make the dense file run.
    assert!(matches!(
        metadata_error("general.architecture", Some(Value::String("olmoe".into()))),
        Error::Invalid(_) | Error::Unsupported(_)
    ));
    let file = TemporaryModel::changed(|m, _, _| {
        m.insert("olmo2.pooling_type".into(), Value::U32(1));
    });
    let model = Model::load(&file.0).unwrap();
    assert_eq!(
        model.default_embedding_pooling(),
        Some(llama_inference::Pooling::Mean)
    );
    assert!(
        model
            .embed_tokens(&[1, 2, 3], llama_inference::Pooling::Mean, &|| false)
            .is_ok()
    );
}
