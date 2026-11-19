//! OLMo2 owned Context, adapter and loader-independent model boundaries.
use llama_model_runtime::*;
use std::sync::Arc;

fn matrix(rows: usize, columns: usize, salt: usize) -> Matrix {
    Matrix::new(
        rows,
        columns,
        (0..rows * columns)
            .map(|i| (((i + salt) * 13 % 29) as i32 - 14) as f32 / 32.0)
            .collect(),
    )
    .unwrap()
}
fn ordinary() -> Olmo2Model {
    let config = Olmo2Config {
        vocabulary: 4,
        width: 4,
        feed_forward: 6,
        heads: 2,
        kv_heads: 1,
        max_context: 16,
        norm_epsilon: 1e-5,
        rope: PhiRope {
            dimensions: 2,
            base: 7.0,
            frequency_scale: 0.5,
            attention_factor: 0.75,
            original_context: 16,
            yarn: false,
            factors: None,
        },
        sliding_window: 3,
        sliding_layers: vec![true, false],
    };
    let layers = (0..2)
        .map(|i| Olmo2Layer {
            qkv: Olmo2Qkv::Separate {
                query: matrix(4, 4, i + 1),
                key: matrix(2, 4, i + 2),
                value: matrix(2, 4, i + 3),
                query_bias: None,
                key_bias: None,
                value_bias: None,
            },
            query_norm: vec![1.0, 0.75, 1.25, 0.5],
            key_norm: vec![0.75, 1.25],
            post_attention_norm: vec![0.5, 1.0, 1.25, 0.75],
            post_feed_forward_norm: vec![1.25, 1.0, 0.75, 0.5],
            attention_output: matrix(4, 4, i + 4),
            gate: matrix(6, 4, i + 5),
            up: matrix(6, 4, i + 6),
            down: matrix(4, 6, i + 7),
        })
        .collect();
    Olmo2Model::new(
        config,
        Olmo2Weights {
            token_embedding: matrix(4, 4, 11),
            layers,
            output_norm: vec![0.75, 1.0, 1.25, 0.5],
            output: matrix(4, 4, 12),
        },
    )
    .unwrap()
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

#[test]
fn configuration_shapes_and_nonfinite_values_fail_before_decoding() {
    let model = ordinary();
    for (width, heads, kv_heads) in [
        (0, 2, 1),
        (4, 0, 1),
        (4, 3, 1),
        (4, 2, 0),
        (4, 2, 3),
        (6, 2, 1),
    ] {
        let mut config = model.config().clone();
        config.width = width;
        config.heads = heads;
        config.kv_heads = kv_heads;
        assert!(Olmo2Model::new(config, model.weights().clone()).is_err());
    }
    for bad in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        let mut config = model.config().clone();
        config.norm_epsilon = bad;
        assert!(matches!(
            Olmo2Model::new(config, model.weights().clone()),
            Err(Error::InvalidConfig(_))
        ));
    }
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut config = model.config().clone();
        config.rope.frequency_scale = bad;
        assert!(Olmo2Model::new(config, model.weights().clone()).is_err());
    }
    for (window, flags) in [
        (0, vec![true, false]),
        (3, vec![false, false]),
        (i32::MAX as usize + 1, vec![true, false]),
        (3, Vec::new()),
    ] {
        let mut config = model.config().clone();
        config.sliding_window = window;
        config.sliding_layers = flags;
        assert!(Olmo2Model::new(config, model.weights().clone()).is_err());
    }
    let mut config = model.config().clone();
    config.rope.factors = Some(vec![1.0]);
    assert!(matches!(
        Olmo2Model::new(config, model.weights().clone()),
        Err(Error::Unsupported(_))
    ));
    for field in 0..5 {
        let mut weights = model.weights().clone();
        match field {
            0 => weights.layers[0].query_norm.pop(),
            1 => weights.layers[0].key_norm.pop(),
            2 => weights.layers[0].post_attention_norm.pop(),
            3 => weights.layers[0].post_feed_forward_norm.pop(),
            _ => weights.output_norm.pop(),
        };
        assert!(matches!(
            Olmo2Model::new(model.config().clone(), weights),
            Err(Error::Shape(_))
        ));
    }
    let mut weights = model.weights().clone();
    weights.layers[0].down = matrix(3, 6, 0);
    assert!(matches!(
        Olmo2Model::new(model.config().clone(), weights),
        Err(Error::Shape(_))
    ));
    let mut weights = model.weights().clone();
    weights.layers.clear();
    assert!(matches!(
        Olmo2Model::new(model.config().clone(), weights),
        Err(Error::InvalidConfig(_))
    ));
}

#[test]
fn olmo2_registry_is_distinct_from_olmo_and_native_context() {
    let model = Model::Olmo2(ordinary());
    assert_eq!(model.architecture().id, 71);
    assert_eq!(model.architecture().name, "olmo2");
    assert_eq!(
        registry::require_execution_slice("olmo2").unwrap(),
        registry::ExecutionSlice::Olmo2DenseF32
    );
    assert_eq!(
        registry::require_execution_slice("olmo").unwrap(),
        registry::ExecutionSlice::OlmoDenseF32
    );
    assert!(matches!(
        NativeContext::new(
            Arc::new(model),
            NativeContextOptions {
                context_tokens: 8,
                maximum_sequences: 1,
                microbatch_tokens: 4,
                maximum_batch_tokens: 4,
                unified: true
            }
        ),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn prefill_and_incremental_decodes_publish_identical_state() {
    let model = Arc::new(Model::Olmo2(ordinary()));
    let mut batched = context(model.clone());
    let mut individual = context(model);
    let batch: Vec<_> = [0, 2, 1, 3]
        .into_iter()
        .enumerate()
        .map(|(position, token)| BatchToken::token(0, position, token))
        .collect();
    let expected: Vec<_> = batch
        .iter()
        .flat_map(|token| {
            individual
                .decode_batch(std::slice::from_ref(token))
                .unwrap()
        })
        .collect();
    let actual = batched.decode_batch(&batch).unwrap();
    for (actual, expected) in actual.iter().zip(&expected) {
        assert_eq!(actual.logits, expected.logits);
        assert_eq!(actual.embedding, expected.embedding);
    }
    assert_eq!(
        batched.save_state().unwrap(),
        individual.save_state().unwrap()
    );
    let before = batched.state_bytes();
    batched.decode_batch(&[BatchToken::token(0, 4, 2)]).unwrap();
    assert_eq!(batched.state_bytes() - before, 2 * 2 * 2 * 4);
}

#[test]
fn sliding_masks_preserve_owned_history_for_truncation_and_replay() {
    let model = Arc::new(Model::Olmo2(ordinary()));
    let mut tested = context(model);
    let prefix: Vec<_> = (0..4)
        .map(|position| BatchToken::token(0, position, (position % 4) as u32))
        .collect();
    tested.decode_batch(&prefix).unwrap();
    let before = tested.save_state().unwrap();
    let bytes = tested.state_bytes();
    let suffix: Vec<_> = (4..8)
        .map(|position| BatchToken::token(0, position, (position % 4) as u32))
        .collect();
    let original = tested.decode_batch(&suffix).unwrap();
    // Both full and sliding layers retain all K/V rows under strict ownership.
    assert_eq!(tested.state_bytes() - bytes, 4 * 2 * 2 * 2 * 4);
    tested.truncate_sequence(0, 4).unwrap();
    assert_eq!(tested.save_state().unwrap(), before);
    let replay = tested.decode_batch(&suffix).unwrap();
    for (actual, expected) in replay.iter().zip(&original) {
        assert_eq!(actual.embedding, expected.embedding);
        assert_eq!(actual.logits, expected.logits);
    }
}

#[test]
fn cancellation_rolls_back_all_sequences_and_releases_staged_reservations() {
    let model = Arc::new(Model::Olmo2(ordinary()));
    let mut seed = context(model.clone());
    seed.decode_batch(&[BatchToken::token(0, 0, 0)]).unwrap();
    let state = seed.save_state().unwrap();
    let mut failures = 0;
    let mut completed = false;
    for stop_at in 1..64 {
        let mut tested = context(model.clone());
        tested.restore_state(&state).unwrap();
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
                failures += 1;
                assert_eq!(tested.save_state().unwrap(), state);
                assert_eq!(tested.reserved_state_bytes(), reserved);
            }
            Ok(outputs) => {
                assert_eq!(outputs.len(), 2);
                completed = true;
                break;
            }
            result => panic!("unexpected cancellation result {result:?}"),
        }
    }
    assert!(completed && failures >= 8);
}

#[test]
fn fork_truncate_checkpoint_and_model_identity_are_transactional() {
    let native = ordinary();
    let model = Arc::new(Model::Olmo2(native.clone()));
    let mut tested = context(model);
    tested
        .decode_batch(&[BatchToken::token(0, 0, 0), BatchToken::token(0, 1, 1)])
        .unwrap();
    let state = tested.save_state().unwrap();
    let checkpoint = tested.checkpoint().unwrap();
    tested.fork_sequence(0, 7).unwrap();
    let outputs = tested
        .decode_batch(&[BatchToken::token(0, 2, 2), BatchToken::token(7, 2, 2)])
        .unwrap();
    assert_eq!(outputs[0].logits, outputs[1].logits);
    tested.restore_checkpoint(&checkpoint).unwrap();
    assert_eq!(tested.save_state().unwrap(), state);
    assert_eq!(
        outputs[0].logits,
        tested.decode_batch(&[BatchToken::token(0, 2, 2)]).unwrap()[0].logits
    );
    tested.truncate_sequence(0, 2).unwrap();
    assert_eq!(tested.save_state().unwrap(), state);
    let mut config = native.config().clone();
    config.sliding_window = 1;
    let changed = Olmo2Model::new(config, native.weights().clone()).unwrap();
    assert_ne!(native.fingerprint(), changed.fingerprint());
    let mut other = context(Arc::new(Model::Olmo2(changed)));
    assert!(matches!(
        other.restore_state(&state),
        Err(Error::InvalidState(_))
    ));
    assert!(matches!(
        other.restore_checkpoint(&checkpoint),
        Err(Error::InvalidState(_))
    ));
    assert_eq!(other.sequence_count(), 0);
}

#[test]
fn budget_and_context_limit_fail_before_state_publication() {
    let model = Arc::new(Model::Olmo2(ordinary()));
    let mut tiny = Context::new(
        model.clone(),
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
    let mut tested = context(model);
    let batch: Vec<_> = (0..16)
        .map(|position| BatchToken::token(0, position, 1))
        .collect();
    tested.decode_batch(&batch).unwrap();
    let before = tested.save_state().unwrap();
    assert!(matches!(
        tested.decode_batch(&[BatchToken::token(0, 16, 2)]),
        Err(Error::ContextFull { maximum: 16 })
    ));
    assert_eq!(tested.save_state().unwrap(), before);
    assert!(tested.peak_reserved_state_bytes() <= tested.state_budget_bytes());
}

#[test]
fn explicit_embeddings_and_output_selections_share_the_same_decode() {
    let native = ordinary();
    let embedding = native.weights().token_embedding.row(2).unwrap().to_vec();
    let model = Arc::new(Model::Olmo2(native));
    let expected = context(model.clone())
        .decode_batch(&[BatchToken::token(0, 0, 2)])
        .unwrap();
    for selection in [
        OutputSelection::None,
        OutputSelection::Logits,
        OutputSelection::Embedding,
        OutputSelection::Both,
    ] {
        let mut tested = context(model.clone());
        let outputs = tested
            .decode_batch(&[BatchToken {
                sequence: 0,
                position: 0,
                input: Input::Embedding(embedding.clone()),
                output: selection,
            }])
            .unwrap();
        if selection == OutputSelection::None {
            assert!(outputs.is_empty());
        } else {
            assert_eq!(outputs.len(), 1);
            assert_eq!(
                outputs[0].logits,
                matches!(selection, OutputSelection::Logits | OutputSelection::Both)
                    .then(|| expected[0].logits.clone().unwrap())
            );
            assert_eq!(
                outputs[0].embedding,
                matches!(
                    selection,
                    OutputSelection::Embedding | OutputSelection::Both
                )
                .then(|| expected[0].embedding.clone().unwrap())
            );
        }
        assert_eq!(tested.next_position(0), Some(1));
    }
}

#[test]
fn output_overflow_rolls_back_earlier_tokens_and_other_sequences() {
    let config = Olmo2Config {
        vocabulary: 2,
        width: 2,
        feed_forward: 2,
        heads: 1,
        kv_heads: 1,
        max_context: 8,
        norm_epsilon: 1e-5,
        rope: PhiRope {
            dimensions: 2,
            base: 10000.0,
            frequency_scale: 1.0,
            attention_factor: 1.0,
            original_context: 8,
            yarn: false,
            factors: None,
        },
        sliding_window: 0,
        sliding_layers: vec![false],
    };
    let zero = || Matrix::zeros(2, 2).unwrap();
    let layer = Olmo2Layer {
        qkv: Olmo2Qkv::Separate {
            query: zero(),
            key: zero(),
            value: zero(),
            query_bias: None,
            key_bias: None,
            value_bias: None,
        },
        attention_output: zero(),
        query_norm: vec![1.0; 2],
        key_norm: vec![1.0; 2],
        post_attention_norm: vec![1.0; 2],
        post_feed_forward_norm: vec![1.0; 2],
        gate: zero(),
        up: zero(),
        down: zero(),
    };
    let native = Olmo2Model::new(
        config,
        Olmo2Weights {
            token_embedding: Matrix::new(2, 2, vec![1.0, 1.0, -1.0, 1.0]).unwrap(),
            layers: vec![layer],
            output_norm: vec![1.0; 2],
            output: Matrix::new(2, 2, vec![-f32::MAX, f32::MAX, 0.0, 0.0]).unwrap(),
        },
    )
    .unwrap();
    let mut tested = context(Arc::new(Model::Olmo2(native)));
    let before = tested.save_state().unwrap();
    let result = tested.decode_batch(&[
        BatchToken::token(0, 0, 0),
        BatchToken::token(1, 0, 0),
        BatchToken::token(0, 1, 1),
    ]);
    assert!(matches!(result, Err(Error::NonFinite(_))), "{result:?}");
    assert_eq!(tested.save_state().unwrap(), before);
    assert_eq!(tested.sequence_count(), 0);
}

#[test]
fn required_output_and_embedding_adapters_preserve_state_contracts() {
    let untied = ordinary();
    let model = Arc::new(Model::Olmo2(untied.clone()));
    assert!(model.weight("token_embd.weight").is_some());
    let mut baseline = context(model.clone());
    let initial = baseline
        .decode_batch(&[BatchToken::token(0, 0, 1)])
        .unwrap();
    let state = baseline.save_state().unwrap();
    let adapter = Lora {
        target: "output.weight".into(),
        a: Matrix::new(1, 4, vec![1.0, 0.0, 0.0, 0.0]).unwrap(),
        b: Matrix::new(4, 1, vec![1.0; 4]).unwrap(),
        alpha: 2.0,
        scale: 0.25,
    };
    let mut tested = context(model.clone());
    tested
        .replace_adapters_and_reset(AdapterSet {
            lora: vec![adapter],
            ..AdapterSet::default()
        })
        .unwrap();
    let actual = tested.decode_batch(&[BatchToken::token(0, 0, 1)]).unwrap();
    let delta = initial[0].embedding.as_ref().unwrap()[0] * 0.5;
    for (actual, original) in actual[0]
        .logits
        .as_ref()
        .unwrap()
        .iter()
        .zip(initial[0].logits.as_ref().unwrap())
    {
        assert!((*actual - (*original + delta)).abs() <= 1e-6);
    }
    assert!(matches!(
        tested.restore_state(&state),
        Err(Error::InvalidState(_))
    ));
    let mut controls = AdapterSet::default();
    controls
        .control_vectors
        .insert(1, vec![0.1, -0.2, 0.3, -0.4]);
    tested.replace_adapters_and_reset(controls).unwrap();
    assert_eq!(tested.sequence_count(), 0);
    assert_ne!(
        tested.decode_batch(&[BatchToken::token(0, 0, 1)]).unwrap()[0].logits,
        initial[0].logits
    );

    let correction = [0.1, 0.2, -0.3, 0.4];
    let embedding_adapter = Lora {
        target: "token_embd.weight".into(),
        a: Matrix::new(4, 1, vec![0.0, 1.0, 0.0, 0.0]).unwrap(),
        b: Matrix::new(4, 1, correction.to_vec()).unwrap(),
        alpha: 0.0,
        scale: 0.5,
    };
    let mut embedded = context(model.clone());
    embedded
        .replace_adapters_and_reset(AdapterSet {
            lora: vec![embedding_adapter],
            ..AdapterSet::default()
        })
        .unwrap();
    let mut expected_input = untied.weights().token_embedding.row(1).unwrap().to_vec();
    for (value, delta) in expected_input.iter_mut().zip(correction) {
        *value += 0.5 * delta;
    }
    let expected = context(model)
        .decode_batch(&[BatchToken {
            sequence: 0,
            position: 0,
            input: Input::Embedding(expected_input),
            output: OutputSelection::Both,
        }])
        .unwrap();
    let actual = embedded
        .decode_batch(&[BatchToken::token(0, 0, 1)])
        .unwrap();
    assert_eq!(actual[0].embedding, expected[0].embedding);
    assert_eq!(actual[0].logits, expected[0].logits);
}
