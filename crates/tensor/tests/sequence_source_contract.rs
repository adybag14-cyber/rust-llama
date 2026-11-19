//! Literal storage-copy and ARANGE expression cases from frozen C/C++.
//! Native original/candidate qualification remains a separate required gate.

use llama_tensor::{
    DType, Graph, Op, SequenceCopyKind, SequenceCopyPlan, Tensor, TensorDesc, TensorError,
    arange_steps,
};
use std::sync::atomic::AtomicBool;

fn run(op: Op, sources: &[&Tensor]) -> llama_tensor::Result<Tensor> {
    let mut graph = Graph::new();
    let inputs = sources
        .iter()
        .map(|source| graph.input((*source).clone()))
        .collect::<Vec<_>>();
    let output = graph.op(op, &inputs)?;
    graph.evaluate(output)
}

fn words16(tensor: &Tensor) -> Vec<u16> {
    tensor
        .to_bytes()
        .unwrap()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|bytes| u16::from_le_bytes(*bytes))
        .collect()
}

fn words32(tensor: &Tensor) -> Vec<u32> {
    tensor
        .to_bytes()
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| u32::from_le_bytes(*bytes))
        .collect()
}

fn marked(markers: &[u8], width: usize) -> Vec<u8> {
    markers
        .iter()
        .flat_map(|&value| std::iter::repeat_n(value, width))
        .collect()
}

#[test]
fn repeat_copy_order_is_scalar_and_restarts_the_source_after_each_row_repeat() {
    let source = TensorDesc::with_strides(DType::I16, [2, 2, 1, 1], [2, 6, 12, 12]).unwrap();
    let output = TensorDesc::with_strides(DType::I16, [4, 2, 1, 1], [2, 4, 8, 8]).unwrap();
    let plan = SequenceCopyPlan::new(&Op::Repeat { shape: output.ne }, &[source], output).unwrap();
    let mut actual = Vec::new();
    plan.visit(|copy| {
        assert_eq!(copy.kind, SequenceCopyKind::Scalar);
        actual.push((
            copy.source,
            copy.source_offset,
            copy.destination_offset,
            copy.bytes,
        ));
        Ok::<_, ()>(())
    })
    .unwrap();
    // Direct i1/k1/i0/element expansion from the frozen repeat_f16 loops.
    assert_eq!(
        actual,
        [
            (0, 0, 0, 2),
            (0, 2, 2, 2),
            (0, 0, 4, 2),
            (0, 2, 6, 2),
            (0, 6, 4, 2),
            (0, 8, 6, 2),
            (0, 6, 8, 2),
            (0, 8, 10, 2),
        ]
    );
    assert_eq!(plan.logical_bytes(), 16);
}

#[test]
fn concat_copy_plan_keeps_32_row_tiles_and_strided_element_first_order() {
    let a = TensorDesc::with_strides(DType::I32, [2, 2, 1, 1], [8, 4, 16, 16]).unwrap();
    let b = TensorDesc::contiguous(DType::I32, [1, 2, 1, 1]).unwrap();
    let output = TensorDesc::with_strides(DType::I32, [3, 2, 1, 1], [4, 4, 8, 8]).unwrap();
    let plan = SequenceCopyPlan::new(&Op::Concat { axis: 0 }, &[a, b], output).unwrap();
    let mut actual = Vec::new();
    plan.visit(|copy| {
        assert_eq!(copy.kind, SequenceCopyKind::Nonoverlapping);
        actual.push((
            copy.source,
            copy.source_offset,
            copy.destination_offset,
            copy.bytes,
        ));
        Ok::<_, ()>(())
    })
    .unwrap();
    assert_eq!(
        actual,
        [
            (0, 0, 0, 4),
            (0, 4, 4, 4),
            (0, 8, 4, 4),
            (0, 12, 8, 4),
            (1, 0, 8, 4),
            (1, 4, 12, 4),
        ]
    );
    let input = TensorDesc::contiguous(DType::I32, [1, 33, 1, 1]).unwrap();
    let output = TensorDesc::with_strides(DType::I32, [2, 33, 1, 1], [4, 4, 132, 132]).unwrap();
    let plan = SequenceCopyPlan::new(&Op::Concat { axis: 0 }, &[input, input], output).unwrap();
    let mut copies = Vec::new();
    plan.visit(|copy| {
        copies.push(copy);
        Ok::<_, ()>(())
    })
    .unwrap();
    assert_eq!(copies.len(), 66);
    assert!(copies[..32].iter().all(|copy| copy.source == 0));
    assert!(copies[32..64].iter().all(|copy| copy.source == 1));
    assert_eq!(
        (
            copies[64].source,
            copies[64].source_offset,
            copies[64].destination_offset
        ),
        (0, 128, 128)
    );
    assert_eq!(
        (
            copies[65].source,
            copies[65].source_offset,
            copies[65].destination_offset
        ),
        (1, 128, 132)
    );
}

#[test]
fn copy_plan_checks_complete_output_shapes_before_visiting_payload() {
    let input = TensorDesc::contiguous(DType::I32, [2, 1, 1, 1]).unwrap();
    let wrong = TensorDesc::contiguous(DType::I32, [3, 1, 1, 1]).unwrap();
    assert!(SequenceCopyPlan::new(&Op::Concat { axis: 0 }, &[input, input], wrong).is_err());
    assert!(SequenceCopyPlan::new(&Op::Repeat { shape: wrong.ne }, &[input], wrong).is_err());
    assert!(SequenceCopyPlan::new(&Op::Concat { axis: 0 }, &[input], wrong).is_err());
    let output = TensorDesc::contiguous(DType::I32, [4, 1, 1, 1]).unwrap();
    let plan = SequenceCopyPlan::new(&Op::Repeat { shape: output.ne }, &[input], output).unwrap();
    let mut visited = 0;
    let stopped = plan.visit(|_| {
        visited += 1;
        if visited == 2 {
            Err("cancelled by storage owner")
        } else {
            Ok(())
        }
    });
    assert_eq!(stopped, Err("cancelled by storage owner"));
    assert_eq!(visited, 2);
}

#[test]
fn repeat_preserves_padded_sixteen_bit_words_in_all_three_source_types() {
    for dtype in [DType::F16, DType::BF16, DType::I16] {
        let descriptor = TensorDesc::with_strides(dtype, [2, 2, 1, 1], [2, 6, 12, 12]).unwrap();
        let physical = [0x8000_u16, 0x7d01, 0xbeef, 0x3c00, 0xfe01];
        let source = Tensor::from_bytes(
            descriptor,
            physical
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
        )
        .unwrap();
        let before = source.to_bytes().unwrap();
        let output = run(
            Op::Repeat {
                shape: [4, 4, 1, 1],
            },
            &[&source],
        )
        .unwrap();
        assert_eq!(output.dtype(), dtype);
        assert_eq!(
            words16(&output),
            [
                0x8000, 0x7d01, 0x8000, 0x7d01, 0x3c00, 0xfe01, 0x3c00, 0xfe01, 0x8000, 0x7d01,
                0x8000, 0x7d01, 0x3c00, 0xfe01, 0x3c00, 0xfe01,
            ]
        );
        assert_eq!(source.to_bytes().unwrap(), before);
        assert!(!source.shares_storage(&output));
    }
}

#[test]
fn repeat_preserves_signed_zero_nan_and_integer_words_without_conversion() {
    for dtype in [DType::F32, DType::I32] {
        let descriptor = TensorDesc::with_strides(dtype, [2, 2, 1, 1], [4, 12, 24, 24]).unwrap();
        let physical = [
            0x8000_0000_u32,
            0x7f80_0001,
            0xdead_beef,
            0x3f80_0000,
            0xff81_2345,
        ];
        let source = Tensor::from_bytes(
            descriptor,
            physical
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
        )
        .unwrap();
        let output = run(
            Op::Repeat {
                shape: [4, 2, 1, 1],
            },
            &[&source],
        )
        .unwrap();
        assert_eq!(output.dtype(), dtype);
        assert_eq!(
            words32(&output),
            [
                0x8000_0000,
                0x7f80_0001,
                0x8000_0000,
                0x7f80_0001,
                0x3f80_0000,
                0xff81_2345,
                0x3f80_0000,
                0xff81_2345,
            ]
        );
    }
}

#[test]
fn repeat_matches_the_frozen_nonempty_type_and_row_boundaries() {
    let i64_source = Tensor::from_i64([1, 1, 1, 1], &[7]).unwrap();
    assert!(matches!(
        run(
            Op::Repeat {
                shape: [2, 1, 1, 1]
            },
            &[&i64_source]
        ),
        Err(TensorError::Unsupported(_))
    ));
    let short = Tensor::from_bytes(
        TensorDesc::with_strides(DType::F16, [1, 1, 1, 1], [0, 2, 2, 2]).unwrap(),
        vec![0, 0x3c],
    )
    .unwrap();
    assert!(matches!(
        run(
            Op::Repeat {
                shape: [2, 1, 1, 1]
            },
            &[&short]
        ),
        Err(TensorError::Layout(_))
    ));
    let source = Tensor::from_f32([2, 1, 1, 1], &[1.0, 2.0]).unwrap();
    assert!(matches!(
        run(
            Op::Repeat {
                shape: [3, 1, 1, 1]
            },
            &[&source]
        ),
        Err(TensorError::Shape(_))
    ));
}

#[test]
fn repeat_empty_output_bypasses_the_nonempty_dispatcher() {
    let source = Tensor::from_bytes(
        TensorDesc::with_strides(DType::I64, [1, 0, 1, 1], [0, 0, 0, 0]).unwrap(),
        Vec::new(),
    )
    .unwrap();
    let output = run(
        Op::Repeat {
            shape: [0, 3, 1, 1],
        },
        &[&source],
    )
    .unwrap();
    assert_eq!(output.dtype(), DType::I64);
    assert_eq!(output.shape(), [0, 3, 1, 1]);
    assert!(output.to_bytes().unwrap().is_empty());
}

#[test]
fn concat_has_literal_axis_order_for_all_four_axes() {
    let a = Tensor::from_i32([2, 2, 2, 1], &[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
    let b = Tensor::from_i32([2, 2, 2, 1], &[11, 12, 13, 14, 15, 16, 17, 18]).unwrap();
    let cases = [
        (
            0,
            [4, 2, 2, 1],
            [1, 2, 11, 12, 3, 4, 13, 14, 5, 6, 15, 16, 7, 8, 17, 18],
        ),
        (
            1,
            [2, 4, 2, 1],
            [1, 2, 3, 4, 11, 12, 13, 14, 5, 6, 7, 8, 15, 16, 17, 18],
        ),
        (
            2,
            [2, 2, 4, 1],
            [1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18],
        ),
        (
            3,
            [2, 2, 2, 2],
            [1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18],
        ),
    ];
    for (axis, shape, expected) in cases {
        let output = run(Op::Concat { axis }, &[&a, &b]).unwrap();
        assert_eq!(output.dtype(), DType::I32);
        assert_eq!(output.shape(), shape);
        assert_eq!(output.to_i32().unwrap(), expected);
    }
}

#[test]
fn concat_copies_strided_scalar_bytes_for_every_admitted_scalar_width() {
    for dtype in [
        DType::I8,
        DType::I16,
        DType::I32,
        DType::I64,
        DType::F16,
        DType::BF16,
        DType::F32,
        DType::F64,
    ] {
        let width = dtype.type_size();
        let a = Tensor::from_bytes(
            TensorDesc::with_strides(
                dtype,
                [2, 2, 1, 1],
                [2 * width, 5 * width, 10 * width, 10 * width],
            )
            .unwrap(),
            marked(&[1, 0xee, 2, 0xee, 0xee, 3, 0xee, 4], width),
        )
        .unwrap();
        let b = Tensor::from_bytes(
            TensorDesc::contiguous(dtype, [2, 2, 1, 1]).unwrap(),
            marked(&[5, 6, 7, 8], width),
        )
        .unwrap();
        let before = (a.to_bytes().unwrap(), b.to_bytes().unwrap());
        let output = run(Op::Concat { axis: 0 }, &[&a, &b]).unwrap();
        assert_eq!(output.dtype(), dtype);
        assert_eq!(
            output.to_bytes().unwrap(),
            marked(&[1, 2, 5, 6, 3, 4, 7, 8], width)
        );
        assert_eq!((a.to_bytes().unwrap(), b.to_bytes().unwrap()), before);
    }
}

#[test]
fn concat_copies_packed_blocks_and_ignores_row_padding() {
    let a = Tensor::from_bytes(
        TensorDesc::with_strides(DType::Q4_0, [32, 2, 1, 1], [18, 36, 72, 72]).unwrap(),
        marked(&[0x11, 0xee, 0x22], 18),
    )
    .unwrap();
    let b = Tensor::from_bytes(
        TensorDesc::contiguous(DType::Q4_0, [32, 2, 1, 1]).unwrap(),
        marked(&[0x33, 0x44], 18),
    )
    .unwrap();
    let output0 = run(Op::Concat { axis: 0 }, &[&a, &b]).unwrap();
    assert_eq!(output0.shape(), [64, 2, 1, 1]);
    assert_eq!(
        output0.to_bytes().unwrap(),
        marked(&[0x11, 0x33, 0x22, 0x44], 18)
    );
    let output1 = run(Op::Concat { axis: 1 }, &[&a, &b]).unwrap();
    assert_eq!(output1.shape(), [32, 4, 1, 1]);
    assert_eq!(
        output1.to_bytes().unwrap(),
        marked(&[0x11, 0x22, 0x33, 0x44], 18)
    );
    let short = Tensor::from_bytes(
        TensorDesc::with_strides(DType::Q4_0, [32, 1, 1, 1], [0, 18, 18, 18]).unwrap(),
        marked(&[0x55], 18),
    )
    .unwrap();
    assert!(matches!(
        run(Op::Concat { axis: 1 }, &[&short, &short]),
        Err(TensorError::Layout(_))
    ));
}

#[test]
fn concat_keeps_empty_side_and_type_shape_errors_explicit() {
    let empty = Tensor::from_i32([0, 2, 1, 1], &[]).unwrap();
    let filled = Tensor::from_i32([2, 2, 1, 1], &[1, 2, 3, 4]).unwrap();
    assert_eq!(
        run(Op::Concat { axis: 0 }, &[&empty, &filled])
            .unwrap()
            .to_i32()
            .unwrap(),
        [1, 2, 3, 4]
    );
    assert!(matches!(
        run(Op::Concat { axis: 4 }, &[&filled, &filled]),
        Err(TensorError::Parameters(_))
    ));
    let other = Tensor::from_i64([2, 2, 1, 1], &[1, 2, 3, 4]).unwrap();
    assert!(matches!(
        run(Op::Concat { axis: 0 }, &[&filled, &other]),
        Err(TensorError::Type { .. })
    ));
    let wrong = Tensor::from_i32([1, 1, 1, 1], &[5]).unwrap();
    assert!(matches!(
        run(Op::Concat { axis: 0 }, &[&filled, &wrong]),
        Err(TensorError::Shape(_))
    ));
}

#[test]
fn arange_signed_metadata_length_uses_the_exact_float_expression() {
    for (start, stop, step, expected) in [
        (-1.0, 1.0, 0.5, 4),
        (0.0, 1.0, -0.5, -2),
        (0.0, 1.0, -2.0, 0),
        (0.0, 1.0, f32::INFINITY, 0),
        (0.0, 1.0, f32::NEG_INFINITY, 0),
        (0.0, f32::from_bits(1), f32::MAX, 0),
        (0.0, 1.0, f32::from_bits(0xa000_0000), i64::MIN),
        (
            0.0,
            f32::from_bits(0x5eff_ffff),
            1.0,
            9_223_371_487_098_961_920,
        ),
    ] {
        assert_eq!(arange_steps(start, stop, step).unwrap(), expected);
    }
    for (start, stop, step) in [
        (0.0, 0.0, 1.0),
        (1.0, 0.0, -1.0),
        (f32::NAN, 1.0, 1.0),
        (0.0, 1.0, 0.0),
        (0.0, 1.0, -0.0),
        (0.0, 1.0, f32::NAN),
        (0.0, f32::from_bits(0x5f00_0000), 1.0),
        (-f32::MAX, f32::MAX, 1.0),
    ] {
        assert!(arange_steps(start, stop, step).is_err());
    }
}

#[test]
fn arange_numeric_values_use_index_multiplication_and_keep_zero_count_valid() {
    let output = run(
        Op::Arange {
            start: -1.0,
            stop: 1.0,
            step: 0.5,
        },
        &[],
    )
    .unwrap();
    assert_eq!(output.shape(), [4, 1, 1, 1]);
    assert_eq!(words32(&output), [0xbf80_0000, 0xbf00_0000, 0, 0x3f00_0000]);
    let zero = run(
        Op::Arange {
            start: -0.0,
            stop: 1.0,
            step: 1.0,
        },
        &[],
    )
    .unwrap();
    assert_eq!(words32(&zero), [0]);
    // A constructor rejects descending bounds, but the frozen kernel can
    // consume a node whose raw parameters were changed after construction.
    let mut graph = Graph::new();
    assert!(
        graph
            .op(
                Op::Arange {
                    start: 1.0,
                    stop: 0.0,
                    step: -0.25,
                },
                &[],
            )
            .is_err()
    );
    let kernel = graph.arange_kernel(1.0, 0.0, -0.25).unwrap();
    let descending = graph.evaluate(kernel).unwrap();
    assert_eq!(
        words32(&descending),
        [0x3f80_0000, 0x3f40_0000, 0x3f00_0000, 0x3e80_0000]
    );
    for step in [-2.0, f32::INFINITY, f32::NEG_INFINITY] {
        let output = run(
            Op::Arange {
                start: 0.0,
                stop: 1.0,
                step,
            },
            &[],
        )
        .unwrap();
        assert_eq!(output.shape(), [0, 1, 1, 1]);
        assert!(output.to_bytes().unwrap().is_empty());
    }
    assert!(matches!(
        run(
            Op::Arange {
                start: 0.0,
                stop: 1.0,
                step: -0.5
            },
            &[]
        ),
        Err(TensorError::Unsupported(_))
    ));
}

#[test]
fn sequence_cancellation_never_changes_source_storage() {
    let source = Tensor::from_i32([2, 1, 1, 1], &[7, -9]).unwrap();
    let before = source.to_bytes().unwrap();
    let mut graph = Graph::new();
    let input = graph.input(source.clone());
    let output = graph
        .op(
            Op::Repeat {
                shape: [4, 1, 1, 1],
            },
            &[input],
        )
        .unwrap();
    assert!(matches!(
        graph.evaluate_with_cancel(output, &AtomicBool::new(true)),
        Err(TensorError::Cancelled)
    ));
    assert_eq!(source.to_bytes().unwrap(), before);
}
