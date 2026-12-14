//! Wire numbers and CPU kernels checked against the separately built
//! ggml-org/llama.cpp pin documented in docs/UPSTREAM_20261213.md.
use llama_tensor::{DType, Graph, Op, OpCode, OpDialect, Tensor, TensorDesc, TensorError};
use std::{
    sync::atomic::AtomicBool,
    time::{Duration, Instant},
};

#[test]
fn every_ordinal_has_explicit_versioned_meaning() {
    let current = OpDialect::Upstream4a32c88f;
    let frozen = OpDialect::FrozenZip;
    let mut count = 0u32;
    for line in include_str!("../../../ledger/upstream-4a32c88f.tsv").lines() {
        if let Some(row) = line.strip_prefix("operation-order\t") {
            let (index, symbol) = row.split_once('\t').unwrap();
            let id = index.parse::<u32>().unwrap();
            assert_eq!(id, count);
            let op = OpCode::from_wire_id(current, id).unwrap();
            assert_eq!(symbol, format!("GGML_OP_{op:?}"));
            assert_eq!(op.wire_id(current), Some(id));
            count += 1;
        }
    }
    assert_eq!(count, 101);
    for op in OpCode::ALL {
        assert_eq!(op.wire_id(frozen), Some(op.id()));
        assert_eq!(OpCode::from_wire_id(frozen, op.id()), Some(op));
        if let Some(id) = op.wire_id(current) {
            assert_eq!(OpCode::from_wire_id(current, id), Some(op));
        } else {
            assert!(matches!(
                op,
                OpCode::ADD1 | OpCode::DIAG_MASK_INF | OpCode::DIAG_MASK_ZERO
            ));
        }
    }
    for op in [OpCode::SLEEP, OpCode::SIGMOID_BACK] {
        assert_eq!(op.wire_id(frozen), None);
        assert_eq!(OpCode::from_id(op.id()), None);
    }
    assert_eq!(OpCode::from_wire_id(current, 99), Some(OpCode::SLEEP));
    assert_eq!(
        OpCode::from_wire_id(frozen, 99),
        Some(OpCode::OPT_STEP_ADAMW)
    );
    assert_eq!(OpCode::from_wire_id(current, 101), None);
    assert_eq!(OpCode::from_wire_id(current, u32::MAX), None);
}

const X: [f32; 16] = [
    -100., -10., -4., -1.5, -1., -0.5, -0.125, -0., 0., 0.25, 0.75, 1., 2.5, 4., 10., 100.,
];
const DY: [f32; 16] = [
    -1., 2., -3., 0.5, -0.75, 4., 8., -5., 9., 0.25, -0.5, 16., -0.01, 1., 3., -4.,
];
// Captured via ggml_sigmoid_back followed by ggml_sleep(500) in a CPU
// graph (one worker). Both native target profiles returned the same words.
const F32: [u32; 16] = [
    0x8000_0000,
    0x38be_6761,
    0xbd59_0a12,
    0x3d98_b9da,
    0xbe16_ff7c,
    0x3f70_a4d0,
    0x3fff_00a9,
    0xbfa0_0000,
    0x4010_0000,
    0x3d7c_0a92,
    0xbddf_1fdd,
    0x4049_54a3,
    0xba37_c5ce,
    0x3c90_b170,
    0x390e_de56,
    0x8000_0000,
];
const F16: [u16; 16] = [
    0x8000, 0x05f3, 0xaac8, 0x2cc6, 0xb0b8, 0x3b85, 0x3ff8, 0xbd00, 0x4080, 0x2be0, 0xaef9, 0x424b,
    0x91be, 0x2486, 0x0877, 0x8000,
];

fn tensor(values: &[f32; 16], half: bool) -> Tensor {
    if half {
        Tensor::from_bytes(
            TensorDesc::contiguous(DType::F16, [8, 2, 1, 1]).unwrap(),
            values
                .iter()
                .flat_map(|&x| llama_quant::f32_to_f16(x).to_le_bytes())
                .collect(),
        )
        .unwrap()
    } else {
        Tensor::from_f32([8, 2, 1, 1], values).unwrap()
    }
}

#[test]
fn both_pinned_operators_compose_and_preserve_exact_storage_and_sign() {
    for half in [false, true] {
        let mut g = Graph::new();
        let grad = g.input(tensor(&DY, half));
        let x = g.input(tensor(&X, half));
        let back = g.op(Op::SigmoidBack, &[grad, x]).unwrap();
        let sleep = g.op(Op::Sleep { microseconds: 500 }, &[back]).unwrap();
        let start = Instant::now();
        let rows = g.evaluate_many(&[back, sleep]).unwrap();
        assert!(start.elapsed() >= Duration::from_micros(500));
        assert!(rows[0].shares_storage(&rows[1]));
        assert_eq!(rows[0].desc(), rows[1].desc());
        let expected: Vec<u8> = if half {
            F16.into_iter().flat_map(u16::to_le_bytes).collect()
        } else {
            F32.into_iter().flat_map(u32::to_le_bytes).collect()
        };
        assert_eq!(rows[1].to_bytes().unwrap(), expected);
    }
}

#[test]
fn padded_rows_are_valid_but_column_strides_mixed_types_and_broadcast_are_not() {
    let execute = |grad, x| {
        let mut g = Graph::new();
        let a = g.input(grad);
        let b = g.input(x);
        let back = g.op(Op::SigmoidBack, &[a, b]).unwrap();
        g.evaluate(back)
    };
    let grad = tensor(&DY, false);
    let x = tensor(&X, false);
    let padded = TensorDesc::with_strides(DType::F32, [4, 2, 1, 1], [4, 32, 64, 64]).unwrap();
    let out = execute(grad.view(padded, 0).unwrap(), x.view(padded, 0).unwrap()).unwrap();
    let expected: Vec<u8> = F32[..4]
        .iter()
        .chain(&F32[8..12])
        .flat_map(|&w| w.to_le_bytes())
        .collect();
    assert_eq!(out.to_bytes().unwrap(), expected);
    let transpose = TensorDesc::with_strides(DType::F32, [2, 8, 1, 1], [32, 4, 64, 64]).unwrap();
    assert!(matches!(
        execute(
            grad.view(transpose, 0).unwrap(),
            x.view(transpose, 0).unwrap()
        ),
        Err(TensorError::Layout(_))
    ));
    assert!(execute(grad.clone(), tensor(&X, true)).is_err());
    assert!(execute(grad, Tensor::from_f32([1; 4], &[1.]).unwrap()).is_err());
}

#[test]
fn timed_view_of_non_float_input_preserves_offset_and_rejects_invalid_delay() {
    let original = Tensor::from_i32([4, 1, 1, 1], &[3, 5, 7, 11]).unwrap();
    let slice = original
        .view(TensorDesc::contiguous(DType::I32, [2, 1, 1, 1]).unwrap(), 4)
        .unwrap();
    let mut g = Graph::new();
    let id = g.input(slice.clone());
    assert!(g.op(Op::SigmoidBack, &[id]).is_err());
    let timed = g.op(Op::Sleep { microseconds: 0 }, &[id]).unwrap();
    let actual = g.evaluate(timed).unwrap();
    assert_eq!(actual.to_bytes().unwrap(), slice.to_bytes().unwrap());
    assert!(actual.shares_storage(&original));
    let invalid = g.op(Op::Sleep { microseconds: -1 }, &[id]).unwrap();
    assert!(matches!(
        g.evaluate(invalid),
        Err(TensorError::Parameters(_))
    ));
    let long = g
        .op(
            Op::Sleep {
                microseconds: 1_000_000,
            },
            &[id],
        )
        .unwrap();
    assert!(matches!(
        g.evaluate_with_cancel(long, &AtomicBool::new(true)),
        Err(TensorError::Cancelled)
    ));
}
