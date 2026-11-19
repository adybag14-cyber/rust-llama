//! Metadata and source-assertion tests for automatic backward expansion.
//!
//! Expected publication order is transcribed from the frozen ggml.c helpers,
//! not obtained by executing the candidate. Numerical parity is covered by the
//! separately imported original composition corpus.
use llama_tensor::{
    AccumulatorSpec, BackwardLimits, BackwardPlan, DType, ForwardTensor, Graph, Op, PlannedStorage,
    PlannedValue, Result, Tensor, TensorDesc, TensorError, UnaryOp,
};

fn desc(shape: [usize; 4]) -> TensorDesc {
    TensorDesc::contiguous(DType::F32, shape).unwrap()
}

fn input(shape: [usize; 4], parameter: bool) -> ForwardTensor {
    ForwardTensor {
        desc: desc(shape),
        op: None,
        sources: Vec::new(),
        copy_destination: None,
        parameter,
        loss: false,
        has_view_source: false,
    }
}

fn operation(shape: [usize; 4], op: Op, sources: &[usize]) -> ForwardTensor {
    ForwardTensor {
        desc: desc(shape),
        op: Some(op),
        sources: sources.to_vec(),
        copy_destination: None,
        parameter: false,
        loss: false,
        has_view_source: false,
    }
}

fn sum_loss(forward: &mut Vec<ForwardTensor>, source: usize) {
    let mut loss = operation([1; 4], Op::Sum, &[source]);
    loss.loss = true;
    forward.push(loss);
}

fn build(forward: &[ForwardTensor], retained: &[usize]) -> Result<BackwardPlan> {
    let mut targets = retained.to_vec();
    targets.extend(
        forward
            .iter()
            .enumerate()
            .filter_map(|(index, node)| (node.loss && !retained.contains(&index)).then_some(index)),
    );
    let accumulators: Vec<_> = targets
        .into_iter()
        .map(|tensor| AccumulatorSpec {
            tensor,
            desc: desc(forward[tensor].desc.ne),
        })
        .collect();
    BackwardPlan::build(
        forward,
        &accumulators,
        BackwardLimits {
            max_plan_nodes: 1024,
            max_storage_bytes: 16 * 1024 * 1024,
        },
    )
}

#[test]
fn explicit_copy_and_contiguous_shapes_are_checked() {
    for op in [
        Op::Copy {
            dtype: DType::F32,
            shape: [3, 2, 1, 1],
        },
        Op::ContiguousShape {
            shape: [3, 2, 1, 1],
        },
    ] {
        let mut forward = vec![input([2, 3, 1, 1], true), operation([3, 2, 1, 1], op, &[0])];
        sum_loss(&mut forward, 1);
        let plan = build(&forward, &[]).unwrap();
        let gradient = plan.gradients()[0].unwrap();
        assert_eq!(plan.nodes()[gradient.index()].desc.ne, [2, 3, 1, 1]);
        forward[1].desc = desc([2, 3, 1, 1]);
        assert!(matches!(
            build(&forward, &[]),
            Err(TensorError::Parameters(_))
        ));
    }
}

#[test]
fn direct_cast_raw_self_destination_is_metadata_only() {
    for op in [
        Op::Copy {
            dtype: DType::F32,
            shape: [2, 3, 1, 1],
        },
        Op::Cast { dtype: DType::F32 },
    ] {
        let mut forward = vec![input([2, 3, 1, 1], true), operation([2, 3, 1, 1], op, &[0])];
        forward[1].copy_destination = Some(1);
        sum_loss(&mut forward, 1);
        let plan = build(&forward, &[]).unwrap();
        let PlannedValue::Compute { sources, .. } = &plan.nodes()[1].value else {
            panic!("cast must remain a numerical operation");
        };
        assert_eq!(sources.iter().map(|id| id.index()).collect::<Vec<_>>(), [0]);
        assert!(plan.gradients()[0].is_some());
        forward[1].sources[0] = 1;
        assert!(matches!(
            build(&forward, &[]),
            Err(TensorError::Parameters(_))
        ));
    }
}

#[test]
fn copy_destination_gradient_is_checked_at_the_reverse_event() {
    let mut forward = vec![
        input([2, 3, 1, 1], true),
        input([3, 2, 1, 1], true),
        operation(
            [3, 2, 1, 1],
            Op::Copy {
                dtype: DType::F32,
                shape: [3, 2, 1, 1],
            },
            &[0],
        ),
    ];
    forward[2].copy_destination = Some(1);
    forward[2].has_view_source = true;
    sum_loss(&mut forward, 2);
    // The source prunes the destination from propagation, but its final
    // reverse-time check still requires an existing gradient if it is a param.
    assert!(matches!(
        build(&forward, &[]),
        Err(TensorError::Parameters(_))
    ));
    let plan = build(&forward, &[1]).unwrap();
    let retained = plan.gradients()[1].unwrap();
    assert!(matches!(
        plan.nodes()[retained.index()].value,
        PlannedValue::AccumulatorInput { accumulator: 0 }
    ));
    assert_eq!(plan.accumulator_outputs()[0], Some(retained));
    forward[1].parameter = false;
    assert!(build(&forward, &[]).is_ok());
}

#[test]
fn shared_nodes_preserve_repeated_rename_events_and_accumulator_storage() {
    // Frozen helper order: SUM -> ADD's src0 -> ADD's src1 -> DUP -> SQR.
    let mut forward = vec![
        input([3, 1, 1, 1], true),
        operation([3, 1, 1, 1], Op::Square, &[0]),
        operation([3, 1, 1, 1], Op::Dup, &[1]),
        operation([3, 1, 1, 1], Op::Add, &[1, 2]),
    ];
    sum_loss(&mut forward, 3);
    let plan = build(&forward, &[0]).unwrap();
    let events: Vec<_> = plan
        .gradient_events()
        .iter()
        .map(|event| {
            (
                event.tensor,
                event.gradient.index(),
                event.after_nodes,
                event.accumulator,
            )
        })
        .collect();
    assert_eq!(
        events,
        [
            (3, 7, 8, None),
            (1, 7, 8, None),
            (2, 7, 8, None),
            (1, 8, 9, None),
            (0, 11, 12, Some(0))
        ]
    );
    assert_eq!(plan.nodes()[7].gradient_for, Some(2));
    assert_eq!(
        plan.nodes()[11].storage,
        PlannedStorage::Accumulator { accumulator: 0 }
    );
    let PlannedValue::Compute { op, sources } = &plan.nodes()[8].value else {
        panic!("second fan-out contribution must remain an addition");
    };
    assert!(matches!(op, Op::Add));
    assert_eq!(
        sources.iter().map(|id| id.index()).collect::<Vec<_>>(),
        [7, 7]
    );
}

#[test]
fn first_negative_contribution_has_no_synthetic_zero_accumulator() {
    let mut forward = vec![
        input([3, 1, 1, 1], true),
        operation([3, 1, 1, 1], Op::Unary(UnaryOp::NEG), &[0]),
    ];
    sum_loss(&mut forward, 1);
    let plan = build(&forward, &[]).unwrap();
    let gradient = plan.gradients()[0].unwrap();
    assert!(matches!(
        plan.nodes()[gradient.index()].value,
        PlannedValue::Compute {
            op: Op::Unary(UnaryOp::NEG),
            ..
        }
    ));
    assert_eq!(
        plan.nodes()[gradient.index()].storage,
        PlannedStorage::Fresh
    );
}

#[test]
fn first_view_contribution_preserves_source_times_zero() {
    let shape = [2, 1, 1, 1];
    let strides = desc(shape).nb;
    let mut forward = vec![
        input([8, 1, 1, 1], true),
        operation(
            shape,
            Op::View {
                shape,
                strides,
                offset: 8,
            },
            &[0],
        ),
    ];
    forward[1].has_view_source = true;
    sum_loss(&mut forward, 1);
    let plan = build(&forward, &[]).unwrap();
    let gradient = plan.gradients()[0].unwrap();
    let PlannedValue::Compute { op, sources } = &plan.nodes()[gradient.index()].value else {
        panic!("view contribution must be a byte accumulation");
    };
    assert!(matches!(op, Op::Acc { offset: 8, .. }));
    let PlannedValue::Compute { op, sources } = &plan.nodes()[sources[0].index()].value else {
        panic!("missing source-times-zero base");
    };
    let Op::Scale { scale, bias } = op else {
        panic!("base must preserve SCALE");
    };
    assert_eq!(scale.to_bits(), 0.0_f32.to_bits());
    assert_eq!(bias.to_bits(), 0.0_f32.to_bits());
    assert_eq!(sources.iter().map(|id| id.index()).collect::<Vec<_>>(), [0]);
}

#[test]
fn zero_bias_scale_preserves_signed_zero_for_view_gradient_bases() {
    let mut graph = Graph::new();
    let input = graph.input(Tensor::from_f32([3, 1, 1, 1], &[-2.0, -0.0, 2.0]).unwrap());
    for bias in [0.0, -0.0] {
        let output = graph.op(Op::Scale { scale: 0.0, bias }, &[input]).unwrap();
        let values = graph.evaluate(output).unwrap().to_f32().unwrap();
        // Frozen ops.cpp:4895 calls only ggml_vec_scale_f32 for b == 0.
        assert_eq!(
            values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            [0x8000_0000, 0x8000_0000, 0]
        );
    }
}

#[test]
fn transposed_rhs_remains_valid_through_backward_construction() {
    let mut forward = vec![
        input([4, 3, 1, 1], true),
        input([3, 2, 1, 1], false),
        operation([3, 4, 1, 1], Op::Transpose, &[0]),
        operation([2, 4, 1, 1], Op::MatMul, &[1, 2]),
    ];
    forward[2].desc = TensorDesc::with_strides(DType::F32, [3, 4, 1, 1], [16, 4, 48, 48]).unwrap();
    forward[2].has_view_source = true;
    sum_loss(&mut forward, 3);
    let plan = build(&forward, &[]).unwrap();
    assert_eq!(
        plan.nodes()[plan.gradients()[0].unwrap().index()].desc.ne,
        [4, 3, 1, 1]
    );
    forward[3].desc = desc([4, 2, 1, 1]);
    assert!(matches!(
        build(&forward, &[]),
        Err(TensorError::Parameters(_))
    ));
}

#[test]
fn nonzero_softmax_bias_survives_planning_and_fails_only_at_execution() {
    let mut forward = vec![
        input([2, 2, 1, 1], true),
        input([2, 2, 1, 1], false),
        operation(
            [2, 2, 1, 1],
            Op::SoftmaxExt {
                scale: 0.5,
                max_bias: 2.0,
                with_mask: true,
                with_sinks: false,
            },
            &[0, 1],
        ),
    ];
    sum_loss(&mut forward, 2);
    let plan = build(&forward, &[]).unwrap();
    let gradient = plan.gradients()[0].unwrap();
    let PlannedValue::Compute {
        op: Op::SoftmaxBackExt { scale, max_bias },
        ..
    } = &plan.nodes()[gradient.index()].value
    else {
        panic!("missing extended softmax backward");
    };
    assert_eq!(scale.to_bits(), 0.5_f32.to_bits());
    assert_eq!(max_bias.to_bits(), 2.0_f32.to_bits());
    let graph = plan
        .instantiate(
            &[
                (
                    0,
                    Tensor::from_f32([2, 2, 1, 1], &[0.0, 1.0, 2.0, 3.0]).unwrap(),
                ),
                (1, Tensor::from_f32([2, 2, 1, 1], &[0.0; 4]).unwrap()),
            ],
            &[Tensor::from_f32([1; 4], &[1.0]).unwrap()],
        )
        .unwrap();
    assert!(matches!(
        graph.graph.evaluate(graph.gradients[0].unwrap()),
        Err(TensorError::Unsupported(_))
    ));
}

#[test]
fn softmax_backward_keeps_the_original_contiguous_input_boundary() {
    let mut graph = Graph::new();
    let gradient = Tensor::from_f32([2, 2, 1, 1], &[1.0; 4])
        .unwrap()
        .permute([1, 0, 2, 3])
        .unwrap();
    let gradient = graph.input(gradient);
    let probabilities = graph.input(Tensor::from_f32([2, 2, 1, 1], &[0.5; 4]).unwrap());
    for op in [
        Op::SoftmaxBack { scale: 1.0 },
        Op::SoftmaxBackExt {
            scale: 1.0,
            max_bias: -0.0,
        },
    ] {
        let output = graph.op(op, &[gradient, probabilities]).unwrap();
        assert!(matches!(
            graph.evaluate(output),
            Err(TensorError::Layout(_))
        ));
    }
}

#[test]
fn binary_runtime_layout_boundary_keeps_strided_right_operands() {
    let mut graph = Graph::new();
    let transposed = Tensor::from_f32([3, 2, 1, 1], &[1.0; 6])
        .unwrap()
        .permute([1, 0, 2, 3])
        .unwrap();
    let transposed = graph.input(transposed);
    let contiguous = graph.input(Tensor::from_f32([2, 3, 1, 1], &[1.0; 6]).unwrap());
    for op in [Op::Add, Op::Sub, Op::Mul, Op::Div] {
        // Both constructions are valid. Frozen binary-ops.cpp:59 rejects
        // a transposed first operand at evaluation, while its explicit
        // non-contiguous branch accepts the same layout in the second slot.
        let invalid = graph.op(op.clone(), &[transposed, contiguous]).unwrap();
        let valid = graph.op(op, &[contiguous, transposed]).unwrap();
        assert!(matches!(
            graph.evaluate(invalid),
            Err(TensorError::Layout(_))
        ));
        assert!(graph.evaluate(valid).is_ok());
    }
}

#[test]
fn unsupported_unary_is_pruned_only_when_its_inputs_are_constant() {
    let mut forward = vec![
        input([3, 1, 1, 1], true),
        input([3, 1, 1, 1], false),
        operation([3, 1, 1, 1], Op::Unary(UnaryOp::TANH), &[1]),
        operation([3, 1, 1, 1], Op::Add, &[0, 2]),
    ];
    sum_loss(&mut forward, 3);
    let plan = build(&forward, &[]).unwrap();
    assert!(plan.gradients()[2].is_none());
    forward[1].parameter = true;
    assert!(matches!(
        build(&forward, &[]),
        Err(TensorError::Unsupported(_))
    ));
}

#[test]
fn storage_limits_and_snapshot_census_are_checked_without_payload_execution() {
    let mut forward = vec![input([3, 1, 1, 1], true)];
    sum_loss(&mut forward, 0);
    let accumulators = [AccumulatorSpec {
        tensor: 1,
        desc: desc([1; 4]),
    }];
    for limits in [
        BackwardLimits {
            max_plan_nodes: 2,
            max_storage_bytes: usize::MAX,
        },
        BackwardLimits {
            max_plan_nodes: 100,
            max_storage_bytes: 0,
        },
    ] {
        assert!(matches!(
            BackwardPlan::build(&forward, &accumulators, limits),
            Err(TensorError::Parameters(_))
        ));
    }
    let plan = build(&forward, &[]).unwrap();
    assert!(plan.instantiate(&[], &[]).is_err());
    assert!(
        plan.instantiate(
            &[(0, Tensor::from_f32([1; 4], &[1.0]).unwrap())],
            &[Tensor::from_f32([1; 4], &[1.0]).unwrap()]
        )
        .is_err()
    );
}

#[test]
fn overlapping_acc_keeps_out_of_place_and_in_place_read_order_distinct() {
    let base = Tensor::from_f32([4, 1, 1, 1], &[10.0, 20.0, 30.0, 40.0]).unwrap();
    let contributions = Tensor::from_f32([1, 2, 1, 1], &[2.0, 3.0]).unwrap();
    let mut graph = Graph::new();
    let a = graph.input(base.clone());
    let b = graph.input(contributions.clone());
    let fresh = graph
        .op(
            Op::Acc {
                strides: [0; 3],
                offset: 0,
            },
            &[a, b],
        )
        .unwrap();
    let retained = graph
        .op(
            Op::AccInplace {
                strides: [0; 3],
                offset: 0,
            },
            &[a, b],
        )
        .unwrap();
    let values = graph.evaluate_many(&[fresh, retained]).unwrap();
    assert_eq!(values[0].to_f32().unwrap(), [13.0, 20.0, 30.0, 40.0]);
    assert_eq!(values[1].to_f32().unwrap(), [15.0, 20.0, 30.0, 40.0]);
    assert_eq!(base.to_f32().unwrap(), [10.0, 20.0, 30.0, 40.0]);
    assert_eq!(contributions.to_f32().unwrap(), [2.0, 3.0]);
}

#[test]
fn overlapping_view_gradient_accumulates_each_repeated_row() {
    let parameter = Tensor::from_f32([4, 1, 1, 1], &[10.0, 20.0, 30.0, 40.0]).unwrap();
    let accumulator = Tensor::from_f32([4, 1, 1, 1], &[0.0; 4]).unwrap();
    let shape = [1, 2, 1, 1];
    let strides = [4, 0, 0, 0];
    let mut view = operation(
        shape,
        Op::View {
            shape,
            strides,
            offset: 0,
        },
        &[0],
    );
    view.desc = TensorDesc::with_strides(DType::F32, shape, strides).unwrap();
    view.has_view_source = true;
    let mut forward = vec![input([4, 1, 1, 1], true), view];
    sum_loss(&mut forward, 1);
    let plan = build(&forward, &[0]).unwrap();
    let instance = plan
        .instantiate(
            &[(0, parameter.clone())],
            &[
                accumulator.clone(),
                Tensor::from_f32([1; 4], &[1.0]).unwrap(),
            ],
        )
        .unwrap();
    let gradient = instance
        .graph
        .evaluate(instance.gradients[0].unwrap())
        .unwrap();
    assert_eq!(gradient.to_f32().unwrap(), [2.0, 0.0, 0.0, 0.0]);
    assert_eq!(parameter.to_f32().unwrap(), [10.0, 20.0, 30.0, 40.0]);
    assert_eq!(accumulator.to_f32().unwrap(), [0.0; 4]);
}
