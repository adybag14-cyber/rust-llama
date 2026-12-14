//! Independent scalar MSVC and GNU captures; see docs/COMPUTE_TYPE.md.
use DType::*;
use llama_tensor::{DType, Graph, Op, OpCode, Tensor, TensorDesc, TensorError};
use std::sync::atomic::AtomicBool;

const REFERENCE: &[u8] = include_bytes!("../../../fixtures/tensor/compute-e1d0e16f/rows.bin");

fn tensor(dtype: DType, shape: [usize; 4], salt: usize) -> Tensor {
    let desc = TensorDesc::contiguous(dtype, shape).unwrap();
    let values: Vec<f32> = (0..desc.elements().unwrap())
        .map(|i| ((i * 53 + i / 7 * 17 + salt * 13 + (i * i) % 31) % 251) as f32 - 125.)
        .map(|x| x / 64.)
        .collect();
    let mut bytes = Vec::new();
    for row in values.chunks_exact(shape[0]) {
        bytes.extend(llama_quant::quantize(dtype, row).unwrap());
    }
    Tensor::from_bytes(desc, bytes).unwrap()
}

fn opposite(t: DType) -> DType {
    if t == F32 { BF16 } else { F32 }
}

fn sample(w: DType, rhs: DType, dst: DType, routed: bool, mode: usize) -> Tensor {
    let mut graph = Graph::new();
    assert_eq!(graph.compute_type(), F32);
    let k = if w == Q4_K { 256 } else { 32 };
    let weights = [k, 19, if routed { 3 } else { 2 }, 1];
    let act = if routed { [k, 2, 3, 1] } else { [k, 3, 4, 2] };
    let a = graph.input(tensor(w, weights, 3));
    let b = graph.input(tensor(rhs, act, 5));
    let mut inputs = vec![a, b];
    if routed {
        inputs.push(graph.input(
            Tensor::from_i32([4, 3, 1, 1], &[2, 0, 1, -1, 0, 1, 2, 1, -1, 2, 2, 0]).unwrap(),
        ));
    }
    if mode != 0 {
        let shape = match mode {
            1 => [1; 4],
            2 => [if routed { 3 } else { 19 }, 1, 1, 1],
            3 => [19, 3, 1, 1],
            _ => unreachable!(),
        };
        let factors: Vec<f32> = (0..shape.iter().product::<usize>())
            .map(|i| if i % 3 == 1 { -1. } else { 1. } * (73 + (i * 17 + 3) % 55) as f32 / 128.)
            .collect();
        inputs.push(graph.input(Tensor::from_f32(shape, &factors).unwrap()));
    }
    let op = match (routed, mode != 0) {
        (false, false) => Op::MatMul,
        (false, true) => Op::MatMulScaled,
        (true, false) => Op::MatMulId,
        (true, true) => Op::MatMulIdScaled,
    };
    assert_eq!(
        op.code(),
        if routed {
            OpCode::MUL_MAT_ID
        } else {
            OpCode::MUL_MAT
        }
    );
    let change = !mode.is_multiple_of(2);
    graph
        .set_compute_type(if change { opposite(dst) } else { dst })
        .unwrap();
    let z = graph.op(op, &inputs).unwrap();
    if change {
        graph.set_type(z, dst).unwrap();
    }
    graph.set_compute_type(opposite(dst)).unwrap();
    let result = graph.evaluate(z).unwrap();
    let shape = if routed { [19, 4, 3, 1] } else { [19, 3, 4, 2] };
    assert_eq!(result.desc(), &TensorDesc::contiguous(dst, shape).unwrap());
    result
}

#[test]
fn exact_matrix_products_and_fills_match_both_native_cpu_builds() {
    let mut offset = 0;
    let mut count = 0;
    let mut check = |t: Tensor| {
        let got = t.to_bytes().unwrap();
        let reference = &REFERENCE[offset..offset + got.len()];
        if let Some(i) = got.iter().zip(reference).position(|(a, b)| a != b) {
            panic!(
                "capture {count}, byte {i} (offset {offset}): got {:02x}, expected {:02x}",
                got[i], reference[i]
            );
        }
        count += 1;
        offset += got.len();
    };
    for w in [F32, F16, BF16, Q4_0, Q8_0, Q4_K] {
        for rhs in [F32, BF16] {
            for routed in [false, true] {
                for dst in [F32, BF16] {
                    for mode in 0..if routed { 4 } else { 3 } {
                        check(sample(w, rhs, dst, routed, mode));
                    }
                }
            }
        }
    }
    for dst in [F32, BF16] {
        check(sample(F32, F16, dst, false, 2));
        check(sample(F16, F16, dst, false, 1));
    }
    // Signed zero, both rounding directions at halfway points, and a small value.
    for value in [
        0.,
        -0.,
        257. / 256.,
        -257. / 256.,
        259. / 256.,
        -259. / 256.,
        0.00001234567,
    ] {
        let mut g = Graph::new();
        let input = g.input(tensor(BF16, [5, 3, 2, 2], 8));
        let id = g.op(Op::Fill { value }, &[input]).unwrap();
        check(g.evaluate(id).unwrap());
    }
    assert_eq!(count, 179);
    assert_eq!(offset, REFERENCE.len());
}

#[test]
fn changing_a_type_cannot_reinterpret_a_consumer_or_a_previous_output() {
    let mut g = Graph::new();
    let a = g.input(tensor(F32, [32, 32, 1, 1], 3));
    let b = g.input(tensor(F32, [32, 2, 1, 1], 5));
    assert!(g.set_compute_type(F16).is_err());
    assert_eq!(g.compute_type(), F32);
    assert!(g.set_type(a, BF16).is_err());
    let mut other = Graph::new();
    let foreign = other.input(tensor(F32, [1; 4], 0));
    assert!(matches!(
        g.set_type(foreign, BF16),
        Err(TensorError::InvalidNode(_))
    ));
    let product = g.op(Op::MatMul, &[a, b]).unwrap();
    let initial = g.evaluate(product).unwrap();
    assert!(g.set_type(product, I32).is_err());
    assert_eq!(g.evaluate(product).unwrap().dtype(), F32);
    g.set_type(product, BF16).unwrap();
    let next = g.op(Op::MatMul, &[a, product]).unwrap();
    assert!(g.set_type(product, F32).is_err());
    let results = g.evaluate_many(&[product, next, product]).unwrap();
    assert_eq!(initial.dtype(), F32);
    assert_eq!(results[0].dtype(), BF16);
    assert_eq!(results[1].dtype(), F32);
    assert!(results[0].shares_storage(&results[2]));
    assert!(!results[0].shares_storage(&initial));
    assert_eq!(
        results[0].to_bytes().unwrap(),
        llama_quant::quantize(BF16, &initial.to_f32().unwrap()).unwrap()
    );
    let mut direct = Graph::new();
    let a2 = direct.input(tensor(F32, [32, 32, 1, 1], 3));
    let b2 = direct.input(results[0].clone());
    let target = direct.op(Op::MatMul, &[a2, b2]).unwrap();
    assert_eq!(
        direct.evaluate(target).unwrap().to_bytes().unwrap(),
        results[1].to_bytes().unwrap()
    );
    assert_eq!(
        g.evaluate_with_cancel(next, &AtomicBool::new(true))
            .unwrap_err(),
        TensorError::Cancelled
    );
}

#[test]
fn reject_bad_scales_ids_and_unsupported_routed_half_inputs() {
    let mut g = Graph::new();
    g.set_compute_type(BF16).unwrap();
    let a = g.input(tensor(F32, [32, 4, 3, 1], 3));
    let b = g.input(tensor(F32, [32, 1, 3, 1], 5));
    let half = g.input(tensor(F16, [32, 1, 3, 1], 5));
    let s = g.input(tensor(F32, [2, 2, 1, 1], 1));
    let f = g.input(tensor(F16, [1; 4], 1));
    let ids = g.input(Tensor::from_i32([1, 3, 1, 1], &[0, 2, -1]).unwrap());
    let bad = g.input(Tensor::from_i32([1, 3, 1, 1], &[0, 3, -1]).unwrap());
    assert!(g.op(Op::MatMulScaled, &[a, b]).is_err());
    assert!(g.op(Op::MatMulIdScaled, &[a, b, ids]).is_err());
    for op in [
        g.op(Op::MatMulScaled, &[a, b, s]).unwrap(),
        g.op(Op::MatMulIdScaled, &[a, b, ids, s]).unwrap(),
    ] {
        assert!(matches!(g.evaluate(op), Err(TensorError::Shape(_))));
    }
    let bad_type = g.op(Op::MatMulScaled, &[a, b, f]).unwrap();
    assert_eq!(
        g.evaluate(bad_type).unwrap_err(),
        TensorError::Type {
            expected: F32,
            actual: F16
        }
    );
    let bad_id = g.op(Op::MatMulId, &[a, b, bad]).unwrap();
    assert_eq!(g.evaluate(bad_id).unwrap_err(), TensorError::Bounds);
    let bad_rhs = g.op(Op::MatMulId, &[a, half, ids]).unwrap();
    assert!(matches!(
        g.evaluate(bad_rhs),
        Err(TensorError::Unsupported(_))
    ));
}

#[test]
fn row_views_respect_byte_offsets_padding_and_unselected_experts() {
    let mut g = Graph::new();
    let storage = Tensor::from_f32(
        [18, 1, 1, 1],
        &[
            888., 1., 2., 777., 3., 4., 666., 555., 5., 6., 444., 7., 8., 333., 2., 3., 222., 111.,
        ],
    )
    .unwrap();
    let a = g.input(
        storage
            .view(
                TensorDesc::with_strides(F32, [2, 2, 2, 1], [4, 12, 28, 56]).unwrap(),
                4,
            )
            .unwrap(),
    );
    let b = g.input(
        storage
            .view(TensorDesc::contiguous(F32, [2, 1, 1, 1]).unwrap(), 56)
            .unwrap(),
    );
    let ids = g.input(Tensor::from_i32([3, 1, 1, 1], &[1, -1, 0]).unwrap());
    let scale = g.input(
        storage
            .view(
                TensorDesc::with_strides(F32, [2, 1, 1, 1], [12, 24, 24, 24]).unwrap(),
                4,
            )
            .unwrap(),
    );
    g.set_compute_type(BF16).unwrap();
    let out = g.op(Op::MatMulIdScaled, &[a, b, ids, scale]).unwrap();
    let values = g.evaluate(out).unwrap().to_f32().unwrap();
    assert_eq!(values, [84., 114., 0., 0., 8., 18.]);
    let empty = g.input(Tensor::from_f32([2, 0, 2, 1], &[]).unwrap());
    let no_rows = g.op(Op::MatMul, &[a, empty]).unwrap();
    let result = g.evaluate(no_rows).unwrap();
    assert_eq!(result.dtype(), BF16);
    assert_eq!(result.shape(), [2, 0, 2, 1]);
    assert!(result.to_bytes().unwrap().is_empty());
}
