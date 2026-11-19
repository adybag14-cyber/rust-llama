//! Qwen2-MoE state, ownership and admission contracts. Numerical qualification
//! uses independent frozen-original captures through qwen2moe_check.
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
fn ordinary(used: usize) -> Qwen2MoeModel {
    let config = Qwen2MoeConfig {
        attention: Qwen2Config {
            vocabulary: 3,
            width: 4,
            feed_forward: 5,
            heads: 2,
            kv_heads: 1,
            max_context: 64,
            rms_epsilon: 1e-5,
            rope_base: 10000.0,
        },
        experts: 4,
        experts_used: used,
        shared_feed_forward: 7,
    };
    let layers = (0..2)
        .map(|i| Qwen2MoeLayer {
            attention_norm: vec![1.0, 0.75, 1.25, 0.5],
            qkv: Qwen2Qkv::Separate {
                query: matrix(4, 4, i + 1),
                key: matrix(2, 4, i + 2),
                value: matrix(2, 4, i + 3),
                query_bias: None,
                key_bias: None,
                value_bias: None,
            },
            attention_output: matrix(4, 4, i + 4),
            feed_forward_norm: vec![1.0; 4],
            router: matrix(4, 4, i + 5),
            gate: bank(4, 5, 4, i + 6),
            up: bank(4, 5, 4, i + 7),
            down: bank(5, 4, 4, i + 8),
            shared_router: Matrix::new(1, 4, vec![1.0, 0.0, 0.0, 0.0]).unwrap(),
            shared_gate: matrix(7, 4, i + 9),
            shared_up: matrix(7, 4, i + 10),
            shared_down: matrix(4, 7, i + 11),
        })
        .collect();
    Qwen2MoeModel::new(
        config,
        Qwen2MoeWeights {
            token_embedding: matrix(3, 4, 9),
            layers,
            output_norm: vec![1.0; 4],
            output: matrix(3, 4, 12),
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
            Qwen2MoeModel::new(config, good.weights().clone()),
            Err(Error::InvalidConfig(_))
        ));
    }
    let mut weights = good.weights().clone();
    weights.layers[0].up = bank(4, 5, 3, 0);
    assert!(matches!(
        Qwen2MoeModel::new(good.config().clone(), weights),
        Err(Error::Shape(_))
    ));
    let mut weights = good.weights().clone();
    let mut values = weights.layers[0].gate.to_f32().unwrap();
    values[3] = f32::NAN;
    weights.layers[0].gate = Tensor::from_f32([4, 5, 4, 1], &values).unwrap();
    assert!(matches!(
        Qwen2MoeModel::new(good.config().clone(), weights),
        Err(Error::NonFinite(_))
    ));
    let mut weights = good.weights().clone();
    weights.layers[0].down = Tensor::from_bytes(
        TensorDesc::contiguous(DType::I32, [5, 4, 4, 1]).unwrap(),
        vec![0; 5 * 4 * 4 * 4],
    )
    .unwrap();
    assert!(matches!(
        Qwen2MoeModel::new(good.config().clone(), weights),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn prefill_and_incremental_decode_keep_the_same_complete_cache_state() {
    for used in 1..=4 {
        let model = Arc::new(Model::Qwen2Moe(ordinary(used)));
        assert_eq!(model.architecture().name, "qwen2moe");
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
        assert_eq!(batched.state_bytes() - before, 2 * 2 * 2 * 4);
    }
}

#[test]
fn cancellation_preserves_all_sequences_and_reservations() {
    let model = Arc::new(Model::Qwen2Moe(ordinary(3)));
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
    let model = Arc::new(Model::Qwen2Moe(native.clone()));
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
    changed.layers[0].gate = Tensor::from_f32([4, 5, 4, 1], &values).unwrap();
    let changed = Qwen2MoeModel::new(native.config().clone(), changed).unwrap();
    assert_ne!(native.fingerprint(), changed.fingerprint());
    let mut other = context(Arc::new(Model::Qwen2Moe(changed)));
    assert!(matches!(
        other.restore_state(&state),
        Err(Error::InvalidState(_))
    ));
    assert_eq!(other.sequence_count(), 0);
}

#[test]
fn expert_adapters_and_physical_context_are_explicitly_unadmitted() {
    let model = Arc::new(Model::Qwen2Moe(ordinary(2)));
    assert!(model.weight("blk.0.ffn_gate_exps.weight").is_none());
    assert!(model.weight("blk.0.ffn_gate_inp.weight").is_some());
    let adapter = AdapterSet {
        lora: vec![Lora {
            target: "blk.0.ffn_gate_exps.weight".into(),
            a: matrix(1, 4, 1),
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

#[test]
fn compact_dense_weights_remain_compact_through_identity_and_decoding() {
    fn compact(rows: usize, columns: usize) -> Matrix {
        let half_words = [0x3000_u16, 0x3400, 0x3800, 0x3c00];
        let bytes: Vec<_> = (0..rows * columns)
            .flat_map(|index| half_words[index % half_words.len()].to_le_bytes())
            .collect();
        Matrix::from_quantized_compact(rows, columns, DType::F16, bytes).unwrap()
    }
    let source = ordinary(2);
    let mut weights = source.weights().clone();
    weights.token_embedding = compact(3, 4);
    weights.output = compact(3, 4);
    for layer in &mut weights.layers {
        layer.qkv = Qwen2Qkv::Separate {
            query: compact(4, 4),
            key: compact(2, 4),
            value: compact(2, 4),
            query_bias: None,
            key_bias: None,
            value_bias: None,
        };
        layer.attention_output = compact(4, 4);
        layer.router = compact(4, 4);
        layer.shared_router = compact(1, 4);
        layer.shared_gate = compact(7, 4);
        layer.shared_up = compact(7, 4);
        layer.shared_down = compact(4, 7);
    }
    let native = Qwen2MoeModel::new(source.config().clone(), weights).unwrap();
    let model = Arc::new(Model::Qwen2Moe(native));
    let checked = || {
        let Model::Qwen2Moe(native) = model.as_ref() else {
            panic!("wrong model")
        };
        assert!(!native.weights().token_embedding.has_decoded_values());
        assert!(!native.weights().output.has_decoded_values());
        for index in 0..native.layer_count() {
            for field in [
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
                "ffn_gate_inp.weight",
                "ffn_gate_inp_shexp.weight",
                "ffn_gate_shexp.weight",
                "ffn_up_shexp.weight",
                "ffn_down_shexp.weight",
            ] {
                assert!(
                    !native
                        .weight(&format!("blk.{index}.{field}"))
                        .unwrap()
                        .has_decoded_values(),
                    "{field}"
                );
            }
        }
    };
    checked();
    let mut tested = context(model.clone());
    tested
        .decode_batch(&[BatchToken::token(0, 0, 0), BatchToken::token(0, 1, 1)])
        .unwrap();
    checked();
}

#[test]
fn selected_routing_mass_is_not_renormalized_and_shared_branch_is_separate() {
    let seed = ordinary(2);
    let mut weights = seed.weights().clone();
    weights.layers[0].router = Matrix::new(4, 4, vec![0.0; 16]).unwrap();
    let model = Qwen2MoeModel::new(seed.config().clone(), weights).unwrap();
    let trace = model.trace_experts(0, &[1.0, 0.5, -0.25, 0.75]).unwrap();
    // A uniform four-expert router assigns exactly 1/4 to each selected slot.
    // Selecting two retains total mass 1/2; Qwen3-MoE would renormalize to one.
    assert_eq!(trace.probabilities, vec![0.25; 4]);
    assert_eq!(trace.selected_weights, vec![0.25; 2]);
    assert_eq!(trace.shared_router_logits, vec![1.0]);
    assert_eq!(trace.routed_output.len(), 4);
    assert_eq!(trace.shared_output.len(), 4);
    assert!(trace.weighted_shared_output.iter().any(|x| *x != 0.0));
    let mut weights = model.weights().clone();
    weights.layers[0].shared_down = Matrix::new(4, 7, vec![0.0; 28]).unwrap();
    let without_shared = Qwen2MoeModel::new(model.config().clone(), weights).unwrap();
    let no_shared = without_shared
        .trace_experts(0, &[1.0, 0.5, -0.25, 0.75])
        .unwrap();
    assert_eq!(no_shared.selected_experts, trace.selected_experts);
    assert_eq!(no_shared.routed_output, trace.routed_output);
    assert_ne!(no_shared.output, trace.output);
}

#[test]
fn zero_shared_gate_preserves_ieee_source_behavior_and_rolls_back_decode() {
    let native = ordinary(2);
    let trace = native.trace_experts(0, &[0.0; 4]).unwrap();
    assert_eq!(trace.shared_router_logits[0], 0.0);
    assert!(trace.shared_gate[0].is_nan());
    assert!(trace.weighted_shared_output.iter().all(|x| x.is_nan()));
    let mut context = context(Arc::new(Model::Qwen2Moe(native)));
    context.decode_batch(&[BatchToken::token(0, 0, 0)]).unwrap();
    let before = context.save_state().unwrap();
    let reserved = context.reserved_state_bytes();
    let result = context.decode_batch(&[
        BatchToken::token(0, 1, 1),
        BatchToken {
            sequence: 7,
            position: 0,
            input: Input::Embedding(vec![0.0; 4]),
            output: OutputSelection::Logits,
        },
    ]);
    assert!(matches!(result, Err(Error::NonFinite(_))));
    assert_eq!(context.save_state().unwrap(), before);
    assert_eq!(context.reserved_state_bytes(), reserved);
    assert_eq!(context.next_position(7), None);
}

#[test]
fn shared_weights_are_part_of_identity_and_adapter_validation() {
    let native = ordinary(2);
    let original = Arc::new(Model::Qwen2Moe(native.clone()));
    let state = context(original.clone()).save_state().unwrap();
    let mut weights = native.weights().clone();
    weights.layers[0].shared_router = Matrix::new(1, 4, vec![2.0, 0.0, 0.0, 0.0]).unwrap();
    let changed = Qwen2MoeModel::new(native.config().clone(), weights).unwrap();
    assert_ne!(native.fingerprint(), changed.fingerprint());
    assert!(matches!(
        context(Arc::new(Model::Qwen2Moe(changed))).restore_state(&state),
        Err(Error::InvalidState(_))
    ));
    for name in [
        "ffn_gate_inp_shexp.weight",
        "ffn_gate_shexp.weight",
        "ffn_up_shexp.weight",
        "ffn_down_shexp.weight",
    ] {
        assert!(original.weight(&format!("blk.0.{name}")).is_some());
    }
    let adapter = AdapterSet {
        lora: vec![Lora {
            target: "blk.0.ffn_gate_inp_shexp.weight".into(),
            a: matrix(1, 4, 1),
            b: matrix(1, 1, 2),
            alpha: 0.0,
            scale: 1.0,
        }],
        ..AdapterSet::default()
    };
    adapter.validate(&original).unwrap();
}
