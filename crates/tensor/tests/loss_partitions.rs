//! Exact original CPU reduction fixtures. See fixtures/llama_loss_partitions/README.md.
use llama_tensor::{
    DType, Graph, Op, Tensor, TensorDesc, TensorError, cross_entropy_loss_with_partitions,
};
use std::sync::atomic::AtomicBool;

fn scalar_bits(tensor: Tensor) -> u32 {
    tensor.to_f32().unwrap()[0].to_bits()
}

fn captured(callback: usize, bytes: &[u8]) -> (Tensor, Tensor) {
    assert_eq!(bytes.len(), 512 * 256 * 4);
    let shape = [512, 256, 1, 1];
    let logits = Tensor::from_bytes(
        TensorDesc::contiguous(DType::F32, shape).unwrap(),
        bytes.to_vec(),
    )
    .unwrap();
    let sequence = [1, 403, 407, 261, 378];
    let mut labels = vec![0.0; 512 * 256];
    for row in 0..256 {
        labels[row * 512 + sequence[(row + callback + 1) % 5]] = 1.0;
    }
    (logits, Tensor::from_f32(shape, &labels).unwrap())
}

#[test]
fn captured_llama_losses_reproduce_one_and_four_partition_bits() {
    let fixtures: [(&[u8], u32, u32); 2] = [
        (
            include_bytes!("fixtures/llama_loss_partitions/callback0-logits.f32le"),
            0x40c8_effd,
            0x40c8_effb,
        ),
        (
            include_bytes!("fixtures/llama_loss_partitions/callback1-logits.f32le"),
            0x40c8_e162,
            0x40c8_e164,
        ),
    ];
    for (callback, (bytes, one, four)) in fixtures.into_iter().enumerate() {
        let (logits, labels) = captured(callback, bytes);
        for (partitions, expected) in [(1, one), (4, four)] {
            assert_eq!(
                scalar_bits(
                    cross_entropy_loss_with_partitions(
                        &logits,
                        &labels,
                        partitions,
                        &AtomicBool::new(false),
                    )
                    .unwrap(),
                ),
                expected,
                "callback {callback}, partitions {partitions}",
            );
        }
        let mut graph = Graph::new();
        let a = graph.input(logits);
        let b = graph.input(labels);
        let loss = graph.op(Op::CrossEntropyLoss, &[a, b]).unwrap();
        assert_eq!(scalar_bits(graph.evaluate(loss).unwrap()), one);
    }
}

fn literal(rows: usize) -> (Tensor, Tensor) {
    let mut logits = vec![0.0; rows * 2];
    let mut labels = vec![0.0; rows * 2];
    for row in 0..rows {
        logits[row * 2 + 1] = if row % 5 == 1 { 33_554_432.0 } else { 20.0 };
        labels[row * 2] = 1.0;
    }
    (
        Tensor::from_f32([2, rows, 1, 1], &logits).unwrap(),
        Tensor::from_f32([2, rows, 1, 1], &labels).unwrap(),
    )
}

#[test]
fn source_partition_edges_include_uneven_rows_and_empty_workers() {
    let expected = [
        (7, [1_259_489_587; 5]),
        (
            8,
            [
                1_258_291_214,
                1_258_291_215,
                1_258_291_215,
                1_258_291_215,
                1_258_291_215,
            ],
        ),
        (
            257,
            [
                1_255_092_443,
                1_255_092_455,
                1_255_092_468,
                1_255_092_458,
                1_255_092_463,
            ],
        ),
    ];
    for (rows, bits) in expected {
        let (logits, labels) = literal(rows);
        for (partitions, expected) in [1, 2, 4, 8, 256].into_iter().zip(bits) {
            assert_eq!(
                scalar_bits(
                    cross_entropy_loss_with_partitions(
                        &logits,
                        &labels,
                        partitions,
                        &AtomicBool::new(false),
                    )
                    .unwrap(),
                ),
                expected,
                "rows {rows}, partitions {partitions}",
            );
        }
    }
}

#[test]
fn invalid_partition_counts_and_cancellation_do_not_change_inputs() {
    let (logits, labels) = literal(8);
    let before_logits = logits.to_f32().unwrap();
    let before_labels = labels.to_f32().unwrap();
    for partitions in [0, 257, usize::MAX] {
        assert!(matches!(
            cross_entropy_loss_with_partitions(
                &logits,
                &labels,
                partitions,
                &AtomicBool::new(false)
            ),
            Err(TensorError::Parameters(_)),
        ));
    }
    assert!(matches!(
        cross_entropy_loss_with_partitions(&logits, &labels, 4, &AtomicBool::new(true)),
        Err(TensorError::Cancelled),
    ));
    assert_eq!(logits.to_f32().unwrap(), before_logits);
    assert_eq!(labels.to_f32().unwrap(), before_labels);
}
