//! Qwen3-MoE state, ownership and admission contracts. Numerical qualification
//! uses independent frozen-original captures through qwen3moe_check.
use llama_model_runtime::*;
use llama_tensor::{DType, Tensor, TensorDesc};
use std::sync::Arc;

fn matrix(rows: usize, cols: usize, seed: usize) -> Matrix {
    Matrix::new(
        rows,
        cols,
        (0..rows * cols)
            .map(|i| (((i + seed) * 13 % 17) as i32 - 8) as f32 / 32.0)
            .collect(),
    )
    .unwrap()
}
fn bank(input: usize, output: usize, experts: usize, seed: usize) -> Tensor {
    Tensor::from_f32(
        [input, output, experts, 1],
        &(0..input * output * experts)
            .map(|i| (((i + seed) * 11 % 23) as i32 - 11) as f32 / 64.0)
            .collect::<Vec<_>>(),
    )
    .unwrap()
}
fn ordinary(used: usize) -> Qwen3MoeModel {
    let config = Qwen3MoeConfig {
        attention: Qwen3Config {
            vocabulary: 3,
            width: 3,
            feed_forward: 5,
            heads: 2,
            head_dim: 4,
            kv_heads: 1,
            max_context: 64,
            rms_epsilon: 1e-5,
            rope_base: 10000.0,
        },
        experts: 4,
        experts_used: used,
    };
    let layers = (0..2)
        .map(|i| Qwen3MoeLayer {
            attention_norm: vec![1.0, 0.75, 1.25],
            qkv: Qwen3Qkv::Separate {
                query: matrix(8, 3, i + 1),
                key: matrix(4, 3, i + 2),
                value: matrix(4, 3, i + 3),
                query_bias: None,
                key_bias: None,
                value_bias: None,
            },
            attention_output: matrix(3, 8, i + 4),
            query_norm: vec![1.0, 0.5, 1.25, 0.75],
            key_norm: vec![0.75, 1.5, 0.5, 1.0],
            feed_forward_norm: vec![1.0; 3],
            router: matrix(4, 3, i + 5),
            gate: bank(3, 5, 4, i + 6),
            up: bank(3, 5, 4, i + 7),
            down: bank(5, 3, 4, i + 8),
        })
        .collect();
    Qwen3MoeModel::new(
        config,
        Qwen3MoeWeights {
            token_embedding: matrix(3, 3, 9),
            layers,
            output_norm: vec![1.0; 3],
            output: None,
        },
    )
    .unwrap()
}
fn context(model: Arc<Model>) -> Context {
    Context::new(
        model,
        ContextOptions {
            max_state_bytes: 1 << 20,
            microbatch_tokens: 4,
            ..ContextOptions::default()
        },
    )
    .unwrap()
}

#[test]
fn expert_counts_banks_and_nonfinite_weights_fail_before_decoding() {
    let good = ordinary(2);
    for (experts, used) in [(0, 1), (1025, 1), (4, 0), (4, 5)] {
        let mut config = good.config().clone();
        config.experts = experts;
        config.experts_used = used;
        assert!(matches!(
            Qwen3MoeModel::new(config, good.weights().clone()),
            Err(Error::InvalidConfig(_))
        ));
    }
    let mut weights = good.weights().clone();
    weights.layers[0].up = bank(3, 5, 3, 0);
    assert!(matches!(
        Qwen3MoeModel::new(good.config().clone(), weights),
        Err(Error::Shape(_))
    ));
    let mut weights = good.weights().clone();
    let mut values = weights.layers[0].gate.to_f32().unwrap();
    values[3] = f32::NAN;
    weights.layers[0].gate = Tensor::from_f32([3, 5, 4, 1], &values).unwrap();
    assert!(matches!(
        Qwen3MoeModel::new(good.config().clone(), weights),
        Err(Error::NonFinite(_))
    ));
    let mut weights = good.weights().clone();
    weights.layers[0].down = Tensor::from_bytes(
        TensorDesc::contiguous(DType::I32, [5, 3, 4, 1]).unwrap(),
        vec![0; 5 * 3 * 4 * 4],
    )
    .unwrap();
    assert!(matches!(
        Qwen3MoeModel::new(good.config().clone(), weights),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn prefill_and_incremental_decode_keep_the_same_complete_cache_state() {
    for used in 1..=4 {
        let model = Arc::new(Model::Qwen3Moe(ordinary(used)));
        assert_eq!(model.architecture().name, "qwen3moe");
        let mut batched = context(model.clone());
        let mut individual = context(model);
        let batch: Vec<_> = [0, 2, 1, 0]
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
        assert_eq!(batched.next_position(0), Some(4));
        let before = batched.state_bytes();
        batched.decode_batch(&[BatchToken::token(0, 4, 2)]).unwrap();
        assert_eq!(batched.state_bytes() - before, 2 * 2 * 4 * 4);
    }
}

#[test]
fn cancellation_preserves_all_sequences_and_reservations() {
    let model = Arc::new(Model::Qwen3Moe(ordinary(3)));
    let mut seed = context(model.clone());
    seed.decode_batch(&[BatchToken::token(0, 0, 0)]).unwrap();
    let before = seed.save_state().unwrap();
    let mut failures = 0;
    let mut completed = false;
    for stop_at in 1..80 {
        let mut tested = context(model.clone());
        tested.restore_state(&before).unwrap();
        let reservation = tested.reserved_state_bytes();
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
                assert_eq!(tested.save_state().unwrap(), before);
                assert_eq!(tested.reserved_state_bytes(), reservation);
            }
            Ok(outputs) => {
                assert_eq!(outputs.len(), 2);
                completed = true;
                break;
            }
            other => panic!("unexpected cancellation result: {other:?}"),
        }
    }
    assert!(completed && failures >= 8);
}

#[test]
fn fork_truncate_restore_and_expert_identity_are_transactional() {
    let native = ordinary(2);
    let model = Arc::new(Model::Qwen3Moe(native.clone()));
    let mut tested = context(model.clone());
    tested
        .decode_batch(&[BatchToken::token(0, 0, 0), BatchToken::token(0, 1, 1)])
        .unwrap();
    let state = tested.save_state().unwrap();
    let checkpoint = tested.checkpoint().unwrap();
    tested.fork_sequence(0, 7).unwrap();
    let first = tested
        .decode_batch(&[BatchToken::token(0, 2, 2), BatchToken::token(7, 2, 2)])
        .unwrap();
    assert_eq!(first[0].logits, first[1].logits);
    tested.restore_checkpoint(&checkpoint).unwrap();
    assert_eq!(tested.save_state().unwrap(), state);
    let replay = tested.decode_batch(&[BatchToken::token(0, 2, 2)]).unwrap();
    assert_eq!(first[0].logits, replay[0].logits);
    tested.truncate_sequence(0, 2).unwrap();
    assert_eq!(tested.save_state().unwrap(), state);
    let mut changed = native.weights().clone();
    let mut values = changed.layers[0].gate.to_f32().unwrap();
    values[0] += 0.25;
    changed.layers[0].gate = Tensor::from_f32([3, 5, 4, 1], &values).unwrap();
    let changed = Qwen3MoeModel::new(native.config().clone(), changed).unwrap();
    assert_ne!(native.fingerprint(), changed.fingerprint());
    let mut other = context(Arc::new(Model::Qwen3Moe(changed)));
    assert!(matches!(
        other.restore_state(&state),
        Err(Error::InvalidState(_))
    ));
    assert_eq!(other.sequence_count(), 0);
}

#[test]
fn expert_adapters_and_physical_context_are_explicitly_unadmitted() {
    let model = Arc::new(Model::Qwen3Moe(ordinary(2)));
    assert!(model.weight("blk.0.ffn_gate_exps.weight").is_none());
    assert!(model.weight("blk.0.ffn_gate_inp.weight").is_some());
    let adapter = AdapterSet {
        lora: vec![Lora {
            target: "blk.0.ffn_gate_exps.weight".into(),
            a: matrix(1, 3, 1),
            b: matrix(5, 1, 2),
            alpha: 0.0,
            scale: 1.0,
        }],
        ..AdapterSet::default()
    };
    assert!(matches!(
        adapter.validate(&model),
        Err(Error::InvalidAdapter(_))
    ));
    assert!(matches!(
        NativeContext::new(
            model,
            NativeContextOptions {
                context_tokens: 8,
                maximum_sequences: 1,
                microbatch_tokens: 4,
                maximum_batch_tokens: 4,
                unified: true,
            },
        ),
        Err(Error::Unsupported(_))
    ));
}
