//! Candidate-only contract and state tests. These do not replace original rows.
use super::*;
use crate::{
    BatchToken, Context, ContextOptions, Input, Lora, Model, NativeContext, NativeContextOptions,
    OutputSelection,
};
use std::sync::Arc;

const FAMILIES: [SerialFamily; 9] = [
    SerialFamily::Xverse,
    SerialFamily::InternLM2,
    SerialFamily::Exaone,
    SerialFamily::SmolLM3,
    SerialFamily::Granite,
    SerialFamily::MiniCPM,
    SerialFamily::Arcee,
    SerialFamily::Orion,
    SerialFamily::CodeShell,
];

fn matrix(rows: usize, columns: usize, salt: usize) -> Matrix {
    Matrix::new(
        rows,
        columns,
        (0..rows * columns)
            .map(|index| (((index + salt) * 13 % 29) as i32 - 14) as f32 / 64.0)
            .collect(),
    )
    .unwrap()
}
fn config(family: SerialFamily) -> SerialConfig {
    SerialConfig {
        family,
        vocabulary: 6,
        width: 8,
        feed_forward: 12,
        heads: 2,
        kv_heads: 1,
        max_context: 64,
        norm_epsilon: 1e-5,
        rope: SerialRope {
            dimensions: 4,
            base: 17.0,
            frequency_scale: 0.75,
            attention_factor: 1.0,
            original_context: 64,
            yarn: false,
        },
        rope_enabled: true,
        attention_scale: (family == SerialFamily::Granite).then_some(0.375),
        scales: family.has_architectural_scales().then_some(SerialScales {
            embedding: 1.25,
            residual: 0.75,
            logit: 1.5,
        }),
    }
}
fn norm(c: &SerialConfig, salt: usize) -> SerialNorm {
    let weight = (0..c.width)
        .map(|i| 0.75 + ((i + salt) % 4) as f32 / 8.0)
        .collect();
    if matches!(c.family, SerialFamily::Orion | SerialFamily::CodeShell) {
        SerialNorm::Affine {
            weight,
            bias: (0..c.width)
                .map(|i| ((i + salt) % 5) as f32 / 32.0 - 0.0625)
                .collect(),
        }
    } else {
        SerialNorm::Rms { weight }
    }
}
fn weights(c: &SerialConfig, count: usize) -> SerialWeights {
    let layers = (0..count)
        .map(|index| {
            let feed_forward = match c.family {
                SerialFamily::Arcee => SerialFfn::ReluSquared {
                    up: matrix(c.feed_forward, c.width, index + 5),
                    down: matrix(c.width, c.feed_forward, index + 6),
                },
                SerialFamily::CodeShell => SerialFfn::Gelu {
                    up: matrix(c.feed_forward, c.width, index + 5),
                    down: matrix(c.width, c.feed_forward, index + 6),
                    up_bias: vec![0.03125; c.feed_forward],
                    down_bias: vec![-0.015625; c.width],
                },
                _ => SerialFfn::SwiGlu {
                    gate: matrix(c.feed_forward, c.width, index + 4),
                    up: matrix(c.feed_forward, c.width, index + 5),
                    down: matrix(c.width, c.feed_forward, index + 6),
                    gate_bias: None,
                    up_bias: None,
                    down_bias: None,
                },
            };
            SerialLayer {
                attention_norm: norm(c, index),
                qkv: PhiQkv::Separate {
                    query: matrix(c.width, c.width, index + 1),
                    key: matrix(c.kv_width().unwrap(), c.width, index + 2),
                    value: matrix(c.kv_width().unwrap(), c.width, index + 3),
                    query_bias: Some(vec![0.015625; c.width]),
                    key_bias: None,
                    value_bias: None,
                },
                attention_output: matrix(c.width, c.width, index + 7),
                attention_output_bias: (c.family == SerialFamily::CodeShell)
                    .then(|| vec![0.03125; c.width]),
                feed_forward_norm: norm(c, index + 1),
                feed_forward,
            }
        })
        .collect();
    SerialWeights {
        vocabulary: SerialVocabulary::Independent {
            token_embedding: matrix(c.vocabulary, c.width, 19),
            output: matrix(c.vocabulary, c.width, 23),
        },
        layers,
        output_norm: norm(c, 3),
        rope_factors: None,
    }
}
fn model(family: SerialFamily) -> SerialModel {
    let c = config(family);
    let count = if family == SerialFamily::SmolLM3 {
        5
    } else {
        2
    };
    let w = weights(&c, count);
    SerialModel::new(c, w).unwrap()
}
fn context(model: Arc<Model>) -> Context {
    Context::new(
        model,
        ContextOptions {
            max_state_bytes: 1 << 20,
            microbatch_tokens: 2,
            ..ContextOptions::default()
        },
    )
    .unwrap()
}
fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

#[test]
fn family_identity_is_exact_without_changing_registry_admission() {
    for (family, index, name) in [
        (SerialFamily::Xverse, 65, "xverse"),
        (SerialFamily::InternLM2, 48, "internlm2"),
        (SerialFamily::Exaone, 97, "exaone"),
        (SerialFamily::SmolLM3, 127, "smollm3"),
        (SerialFamily::Granite, 104, "granite"),
        (SerialFamily::MiniCPM, 49, "minicpm"),
        (SerialFamily::Arcee, 117, "arcee"),
        (SerialFamily::Orion, 47, "orion"),
        (SerialFamily::CodeShell, 46, "codeshell"),
    ] {
        let model = Model::Serial(model(family));
        assert_eq!(family.architecture_index(), index);
        assert_eq!(family.name(), name);
        assert_eq!(model.architecture().id as usize, index);
        assert_eq!(model.architecture().name, name);
        // There is deliberately no assertion of an executable-slice count.
        assert!(matches!(
            NativeContext::new(
                Arc::new(model),
                NativeContextOptions {
                    context_tokens: 8,
                    maximum_sequences: 1,
                    microbatch_tokens: 4,
                    maximum_batch_tokens: 4,
                    unified: true,
                }
            ),
            Err(Error::Unsupported(_))
        ));
    }
}

#[test]
fn geometry_and_metadata_cannot_construct_another_family_policy() {
    for family in FAMILIES {
        let ordinary = model(family);
        for (width, heads, kv_heads) in [(0, 2, 1), (8, 0, 1), (8, 3, 1), (8, 2, 0), (8, 2, 3)] {
            let mut c = ordinary.config().clone();
            c.width = width;
            c.heads = heads;
            c.kv_heads = kv_heads;
            assert!(c.validate().is_err(), "{} invalid geometry", family.name());
        }
        let mut c = ordinary.config().clone();
        c.rope.dimensions = 2;
        assert!(matches!(c.validate(), Err(Error::Unsupported(_))));
        let mut c = ordinary.config().clone();
        c.rope_enabled = false;
        assert_eq!(c.validate().is_ok(), family == SerialFamily::Granite);
        let mut c = ordinary.config().clone();
        c.attention_scale = Some(0.25);
        assert_eq!(c.validate().is_ok(), family == SerialFamily::Granite);
        let mut c = ordinary.config().clone();
        c.scales = if family.has_architectural_scales() {
            None
        } else {
            Some(SerialScales {
                embedding: 1.0,
                residual: 1.0,
                logit: 1.0,
            })
        };
        assert!(c.validate().is_err());
    }
    let mut c = config(SerialFamily::Granite);
    for bad in [0.0, -0.0, f32::NAN, f32::INFINITY, f32::from_bits(1)] {
        c.scales.as_mut().unwrap().logit = bad;
        assert!(c.validate().is_err());
    }
    let mut c = config(SerialFamily::Xverse);
    c.rope.original_context = i32::MAX as usize + 1;
    assert!(matches!(c.validate(), Err(Error::InvalidConfig(_))));
    let mut c = config(SerialFamily::Exaone);
    c.rope.yarn = true;
    c.rope.frequency_scale = f32::from_bits(1);
    assert!(matches!(c.validate(), Err(Error::InvalidConfig(_))));
}

#[test]
fn norm_activation_and_bias_ownership_are_validated_by_family() {
    for family in FAMILIES {
        let ordinary = model(family);
        let c = ordinary.config().clone();
        let mut w = ordinary.weights().clone();
        w.output_norm = match w.output_norm {
            SerialNorm::Rms { weight } => SerialNorm::Affine {
                weight,
                bias: vec![0.0; c.width],
            },
            SerialNorm::Affine { weight, .. } => SerialNorm::Rms { weight },
        };
        assert!(SerialModel::new(c.clone(), w).is_err());
        let mut w = ordinary.weights().clone();
        w.layers[0].attention_output_bias = Some(vec![0.0; c.width]);
        assert_eq!(
            SerialModel::new(c.clone(), w).is_ok(),
            matches!(
                family,
                SerialFamily::Granite | SerialFamily::MiniCPM | SerialFamily::CodeShell
            )
        );
        let mut w = ordinary.weights().clone();
        w.layers[0].attention_output_bias = None;
        assert_eq!(
            SerialModel::new(c.clone(), w).is_ok(),
            family != SerialFamily::CodeShell
        );
        let mut w = ordinary.weights().clone();
        w.layers[0].feed_forward = if family == SerialFamily::Arcee {
            SerialFfn::Gelu {
                up: matrix(c.feed_forward, c.width, 0),
                down: matrix(c.width, c.feed_forward, 1),
                up_bias: vec![0.0; c.feed_forward],
                down_bias: vec![0.0; c.width],
            }
        } else {
            SerialFfn::ReluSquared {
                up: matrix(c.feed_forward, c.width, 0),
                down: matrix(c.width, c.feed_forward, 1),
            }
        };
        assert!(SerialModel::new(c.clone(), w).is_err());
        let mut w = ordinary.weights().clone();
        if let SerialFfn::SwiGlu { up_bias, .. } = &mut w.layers[0].feed_forward {
            *up_bias = Some(vec![0.125; c.feed_forward]);
            assert_eq!(
                SerialModel::new(c.clone(), w).is_ok(),
                family.has_architectural_scales()
            );
        }
    }
    let ordinary = model(SerialFamily::CodeShell);
    let mut w = ordinary.weights().clone();
    if let SerialFfn::Gelu { up_bias, .. } = &mut w.layers[0].feed_forward {
        up_bias.clear();
    }
    assert!(SerialModel::new(ordinary.config().clone(), w).is_err());
}

#[test]
fn vocabulary_ties_keep_one_owner_and_original_source_name() {
    for family in FAMILIES {
        let ordinary = model(family);
        for reverse in [false, true] {
            let c = ordinary.config().clone();
            let mut w = ordinary.weights().clone();
            let physical = matrix(c.vocabulary, c.width, 19);
            w.vocabulary = if reverse {
                SerialVocabulary::EmbeddingFromOutput { output: physical }
            } else {
                SerialVocabulary::OutputFromEmbedding {
                    token_embedding: physical,
                }
            };
            let allowed = if reverse {
                family == SerialFamily::CodeShell
            } else {
                matches!(
                    family,
                    SerialFamily::Exaone
                        | SerialFamily::SmolLM3
                        | SerialFamily::Granite
                        | SerialFamily::MiniCPM
                        | SerialFamily::Arcee
                )
            };
            let result = SerialModel::new(c, w);
            assert_eq!(
                result.is_ok(),
                allowed,
                "{} reverse={reverse}",
                family.name()
            );
            if let Ok(tied) = result {
                let physical_name = if reverse {
                    "output.weight"
                } else {
                    "token_embd.weight"
                };
                let absent_name = if reverse {
                    "token_embd.weight"
                } else {
                    "output.weight"
                };
                assert!(tied.weight(physical_name).is_some());
                assert!(tied.weight(absent_name).is_none());
                assert!(std::ptr::eq(
                    tied.weights.vocabulary.embedding(),
                    tied.weights.vocabulary.output()
                ));
                assert_ne!(ordinary.fingerprint(), tied.fingerprint());
                assert!(tied.validate_lora_target(physical_name).is_err());
                assert!(tied.validate_lora_target(absent_name).is_err());
                let target = Model::Serial(tied);
                let (a, b) = if reverse {
                    (matrix(1, 8, 1), matrix(6, 1, 2))
                } else {
                    (matrix(6, 1, 1), matrix(8, 1, 2))
                };
                let adapters = AdapterSet {
                    lora: vec![Lora {
                        target: physical_name.into(),
                        a,
                        b,
                        alpha: 1.0,
                        scale: 1.0,
                    }],
                    ..AdapterSet::default()
                };
                assert!(matches!(
                    adapters.validate(&target),
                    Err(Error::InvalidAdapter(_))
                ));
            }
        }
    }
}

#[test]
fn retained_inactive_fused_biases_affect_identity_but_not_projection() {
    let c = config(SerialFamily::Exaone);
    let mut w = weights(&c, 2);
    w.layers[0].qkv = PhiQkv::Fused {
        projection: matrix(c.qkv_width().unwrap(), c.width, 31),
        bias: None,
        query_bias: None,
        key_bias: None,
        value_bias: None,
    };
    let base = SerialModel::new(c.clone(), w.clone()).unwrap();
    if let PhiQkv::Fused { query_bias, .. } = &mut w.layers[0].qkv {
        *query_bias = Some(vec![0.25; c.width]);
    }
    let partial = SerialModel::new(c.clone(), w).unwrap();
    assert_ne!(base.fingerprint(), partial.fingerprint());
    let input = base.embedding(1).unwrap();
    let a = base
        .project_layer(0, &input, 7, &AdapterSet::default())
        .unwrap();
    let b = partial
        .project_layer(0, &input, 7, &AdapterSet::default())
        .unwrap();
    assert_eq!(a.query, b.query);
    assert_eq!(a.key, b.key);
    assert_eq!(a.value, b.value);
    let mut conflict = partial.weights().clone();
    if let PhiQkv::Fused { bias, .. } = &mut conflict.layers[0].qkv {
        *bias = Some(vec![0.0; c.qkv_width().unwrap()]);
    }
    assert!(SerialModel::new(c, conflict).is_err());
}

#[test]
fn rotary_pairings_skips_and_factor_ownership_use_the_actual_adapter() {
    let input = [0.25, -0.5, 0.75, 1.25, -1.5, 0.0625, -0.125, 0.5];
    let normal = model(SerialFamily::Xverse)
        .rotary_projection(0, &input, 19)
        .unwrap();
    let neox = model(SerialFamily::Orion)
        .rotary_projection(0, &input, 19)
        .unwrap();
    assert_ne!(normal, neox);
    let smol = model(SerialFamily::SmolLM3);
    assert_eq!(
        bits(&smol.rotary_projection(3, &input, 19).unwrap()),
        bits(&input)
    );
    assert_eq!(smol.rotary_projection(4, &input, 19).unwrap(), normal);
    let mut c = config(SerialFamily::Granite);
    c.rope_enabled = false;
    let mut w = weights(&c, 2);
    w.rope_factors = Some(vec![1.5, -0.75]);
    let disabled = SerialModel::new(c, w).unwrap();
    let signed = [-0.0, 0.0, 0.5, -0.5];
    assert_eq!(
        bits(&disabled.rotary_projection(0, &signed, 47).unwrap()),
        bits(&signed)
    );
    for family in FAMILIES {
        let ordinary = model(family);
        let mut w = ordinary.weights().clone();
        w.rope_factors = Some(vec![1.5, -0.75]);
        let result = SerialModel::new(ordinary.config().clone(), w);
        assert_eq!(result.is_ok(), family.permits_factors());
        if let Ok(factored) = result {
            assert_ne!(
                factored.rotary_projection(0, &input, 19).unwrap(),
                ordinary.rotary_projection(0, &input, 19).unwrap()
            );
            assert_ne!(factored.fingerprint(), ordinary.fingerprint());
        }
    }
}

#[test]
fn zero_scale_omits_operations_and_logit_reciprocal_stays_separate() {
    for family in [SerialFamily::Granite, SerialFamily::MiniCPM] {
        let mut c = config(family);
        c.scales = Some(SerialScales {
            embedding: -0.0,
            residual: 0.0,
            logit: 3.0,
        });
        let w = weights(&c, 2);
        let m = SerialModel::new(c, w).unwrap();
        assert!(m.policy.embedding_scale.is_none());
        assert!(m.policy.residual_scale.is_none());
        let original = [-0.0, 0.0, 0.125, -2.0];
        let mut values = original;
        scale(&mut values, m.policy.embedding_scale);
        scale(&mut values, m.policy.residual_scale);
        assert_eq!(bits(&values), bits(&original));
        let input = m.embedding(2).unwrap();
        let (embedding, logits) = m.finish_hidden(&input, &AdapterSet::default()).unwrap();
        let unscaled = m.weights.vocabulary.output().multiply(&embedding).unwrap();
        let expected: Vec<f32> = unscaled
            .iter()
            .map(|value| value * (1.0f32 / 3.0))
            .collect();
        assert_eq!(bits(&logits), bits(&expected));
    }
}

#[test]
fn batched_and_incremental_decodes_share_all_family_state_paths() {
    for family in FAMILIES {
        let m = Arc::new(Model::Serial(model(family)));
        let mut batched = context(m.clone());
        let mut individual = context(m.clone());
        let batch: Vec<_> = [0, 2, 4, 1]
            .into_iter()
            .enumerate()
            .map(|(position, token)| BatchToken::token(0, position, token))
            .collect();
        let expected: Vec<_> = batch
            .iter()
            .flat_map(|item| individual.decode_batch(std::slice::from_ref(item)).unwrap())
            .collect();
        let actual = batched.decode_batch(&batch).unwrap();
        for (actual, expected) in actual.iter().zip(&expected) {
            assert_eq!(actual.logits, expected.logits, "{} logits", family.name());
            assert_eq!(
                actual.embedding,
                expected.embedding,
                "{} embedding",
                family.name()
            );
        }
        assert_eq!(
            batched.save_state().unwrap(),
            individual.save_state().unwrap()
        );
        let prior = batched.state_bytes();
        batched.decode_batch(&[BatchToken::token(0, 4, 3)]).unwrap();
        let Model::Serial(m) = m.as_ref() else {
            unreachable!()
        };
        assert_eq!(
            batched.state_bytes() - prior,
            m.layer_count() * m.config().kv_width().unwrap() * 2 * 4
        );
    }
}

#[test]
fn cancellation_after_layer_work_drops_all_staged_sequence_changes() {
    // Five-layer SmolLM3 exercises cancellation across a NoPE layer and its
    // following rotary layer, plus an existing and a newly created sequence.
    let m = Arc::new(Model::Serial(model(SerialFamily::SmolLM3)));
    let mut seed = context(m.clone());
    seed.decode_batch(&[BatchToken::token(0, 0, 0)]).unwrap();
    let original = seed.save_state().unwrap();
    let mut cancelled = 0;
    let mut completed = false;
    for stop_at in 1..64 {
        let mut tested = context(m.clone());
        tested.restore_state(&original).unwrap();
        let reserved = tested.reserved_state_bytes();
        let mut calls = 0;
        let result = tested.decode_batch_with_cancel(
            &[BatchToken::token(0, 1, 1), BatchToken::token(7, 0, 2)],
            || {
                calls += 1;
                calls == stop_at
            },
        );
        match result {
            Err(Error::Cancelled) => {
                cancelled += 1;
                assert_eq!(tested.save_state().unwrap(), original);
                assert_eq!(tested.reserved_state_bytes(), reserved);
                assert_eq!(tested.next_position(7), None);
            }
            Ok(outputs) => {
                assert_eq!(outputs.len(), 2);
                completed = true;
                break;
            }
            result => panic!("unexpected serial cancellation result {result:?}"),
        }
    }
    assert!(completed && cancelled >= 12);
}

#[test]
fn forks_truncation_budgets_and_family_fingerprints_remain_transactional() {
    for family in FAMILIES {
        let original_model = model(family);
        let m = Arc::new(Model::Serial(original_model.clone()));
        let mut tested = context(m.clone());
        tested
            .decode_batch(&[BatchToken::token(0, 0, 0), BatchToken::token(0, 1, 1)])
            .unwrap();
        let original = tested.save_state().unwrap();
        let checkpoint = tested.checkpoint().unwrap();
        tested.fork_sequence(0, 7).unwrap();
        let rows = tested
            .decode_batch(&[BatchToken::token(0, 2, 2), BatchToken::token(7, 2, 2)])
            .unwrap();
        assert_eq!(rows[0].logits, rows[1].logits);
        tested.restore_checkpoint(&checkpoint).unwrap();
        assert_eq!(tested.save_state().unwrap(), original);
        assert_eq!(
            tested.decode_batch(&[BatchToken::token(0, 2, 2)]).unwrap()[0].logits,
            rows[0].logits
        );
        tested.truncate_sequence(0, 2).unwrap();
        assert_eq!(tested.save_state().unwrap(), original);
        let mut changed = original_model.config().clone();
        changed.rope.frequency_scale = 0.25;
        let changed = SerialModel::new(changed, original_model.weights().clone()).unwrap();
        let mut other = context(Arc::new(Model::Serial(changed)));
        assert!(matches!(
            other.restore_state(&original),
            Err(Error::InvalidState(_))
        ));
        assert!(matches!(
            other.restore_checkpoint(&checkpoint),
            Err(Error::InvalidState(_))
        ));
        assert_eq!(other.sequence_count(), 0);
        let mut tiny = Context::new(
            m,
            ContextOptions {
                max_state_bytes: 1,
                ..ContextOptions::default()
            },
        )
        .unwrap();
        assert!(matches!(
            tiny.decode_batch(&[BatchToken::token(0, 0, 0)]),
            Err(Error::InvalidState(_))
        ));
        assert_eq!(tiny.sequence_count(), 0);
        assert_eq!(tiny.reserved_state_bytes(), 0);
    }
    let original = model(SerialFamily::Xverse);
    let mut changed = original.config().clone();
    changed.family = SerialFamily::InternLM2;
    let changed = SerialModel::new(changed, original.weights().clone()).unwrap();
    assert_ne!(original.fingerprint(), changed.fingerprint());
    let mut source = context(Arc::new(Model::Serial(original)));
    source.decode_batch(&[BatchToken::token(0, 0, 0)]).unwrap();
    let mut other = context(Arc::new(Model::Serial(changed)));
    assert!(matches!(
        other.restore_state(&source.save_state().unwrap()),
        Err(Error::InvalidState(_))
    ));
}

#[test]
fn dense_embedding_scales_follow_lora_and_apply_to_explicit_embeddings() {
    for family in [SerialFamily::Granite, SerialFamily::MiniCPM] {
        let base = model(family);
        let token = 2;
        let raw = base.embedding(token).unwrap();
        let m = Arc::new(Model::Serial(base));
        let expected = context(m.clone())
            .decode_batch(&[BatchToken::token(0, 0, token)])
            .unwrap();
        for output in [
            OutputSelection::None,
            OutputSelection::Logits,
            OutputSelection::Embedding,
            OutputSelection::Both,
        ] {
            let actual = context(m.clone())
                .decode_batch(&[BatchToken {
                    sequence: 0,
                    position: 0,
                    input: Input::Embedding(raw.clone()),
                    output,
                }])
                .unwrap();
            if output == OutputSelection::None {
                assert!(actual.is_empty());
                continue;
            }
            assert_eq!(
                actual[0].logits,
                matches!(output, OutputSelection::Logits | OutputSelection::Both).then(|| expected
                    [0]
                .logits
                .clone()
                .unwrap())
            );
            assert_eq!(
                actual[0].embedding,
                matches!(output, OutputSelection::Embedding | OutputSelection::Both)
                    .then(|| expected[0].embedding.clone().unwrap())
            );
        }
        let adapters = AdapterSet {
            lora: vec![Lora {
                target: "token_embd.weight".into(),
                a: matrix(6, 1, 1),
                b: matrix(8, 1, 3),
                alpha: 1.0,
                scale: 0.5,
            }],
            ..AdapterSet::default()
        };
        let adapted_input = adapters.embedding(token, raw).unwrap();
        let expected = context(m.clone())
            .decode_batch(&[BatchToken {
                sequence: 0,
                position: 0,
                input: Input::Embedding(adapted_input),
                output: OutputSelection::Both,
            }])
            .unwrap();
        let mut tested = context(m);
        tested.replace_adapters_and_reset(adapters).unwrap();
        let actual = tested
            .decode_batch(&[BatchToken::token(0, 0, token)])
            .unwrap();
        assert_eq!(actual[0].logits, expected[0].logits);
        assert_eq!(actual[0].embedding, expected[0].embedding);
    }
}

mod original;
