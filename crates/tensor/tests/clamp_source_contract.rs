//! Literal regressions derived from the frozen C comparison expressions.
//! Independent native original/candidate captures remain required for parity.
use llama_tensor::{DType, Graph, Op, Tensor, TensorDesc, TensorError};
use std::sync::atomic::AtomicBool;

fn f32_tensor(words: &[u32]) -> Tensor {
    let desc = TensorDesc::contiguous(DType::F32, [words.len(), 1, 1, 1]).unwrap();
    let bytes = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    Tensor::from_bytes(desc, bytes).unwrap()
}

fn f16_tensor(words: &[u16]) -> Tensor {
    let desc = TensorDesc::contiguous(DType::F16, [words.len(), 1, 1, 1]).unwrap();
    let bytes = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    Tensor::from_bytes(desc, bytes).unwrap()
}

fn compute(a: &Tensor, min: u32, max: u32) -> llama_tensor::Result<Tensor> {
    let mut graph = Graph::new();
    let source = graph.input(a.clone());
    let result = graph.op(
        Op::Clamp {
            min: f32::from_bits(min),
            max: f32::from_bits(max),
        },
        &[source],
    )?;
    graph.evaluate(result)
}

fn words32(a: &Tensor) -> Vec<u32> {
    assert_eq!(a.dtype(), DType::F32);
    a.to_bytes()
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| u32::from_le_bytes(*bytes))
        .collect()
}

fn words16(a: &Tensor) -> Vec<u16> {
    assert_eq!(a.dtype(), DType::F16);
    a.to_bytes()
        .unwrap()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|bytes| u16::from_le_bytes(*bytes))
        .collect()
}

#[test]
fn f32_uses_the_original_nan_comparison_order() {
    let input = [
        0xc000_0000,
        0xbf80_0000,
        0x8000_0000,
        0,
        0x3f80_0000,
        0x4000_0000,
        0x7fc1_2345,
        0xffc1_2345,
        0x7f80_0000,
        0xff80_0000,
    ];
    let a = f32_tensor(&input);
    let result = compute(&a, 0xbf80_0000, 0x3f80_0000).unwrap();
    assert_eq!(
        words32(&result),
        [
            0xbf80_0000,
            0xbf80_0000,
            0x8000_0000,
            0,
            0x3f80_0000,
            0x3f80_0000,
            0x3f80_0000,
            0x3f80_0000,
            0x3f80_0000,
            0xbf80_0000,
        ]
    );
    assert_eq!(words32(&a), input);
    assert!(!result.shares_storage(&a));
}

#[test]
fn equal_zero_bounds_select_the_lower_bound_bits() {
    let a = f32_tensor(&[0xbf80_0000, 0x8000_0000, 0, 0x3f80_0000, 0x7fc1_2345]);
    assert_eq!(
        words32(&compute(&a, 0x8000_0000, 0).unwrap()),
        [0x8000_0000; 5]
    );
    assert_eq!(words32(&compute(&a, 0, 0x8000_0000).unwrap()), [0; 5]);
}

#[test]
fn original_constructor_accepts_infinite_nan_and_reversed_bounds() {
    let input = [0xbf80_0000, 0, 0x3f80_0000, 0x7fc1_2345];
    let a = f32_tensor(&input);
    assert_eq!(
        words32(&compute(&a, 0xff80_0000, 0x7f80_0000).unwrap()),
        [0xbf80_0000, 0, 0x3f80_0000, 0x7f80_0000]
    );
    assert_eq!(
        words32(&compute(&a, 0x3f80_0000, 0xbf80_0000).unwrap()),
        [0x3f80_0000; 4]
    );
    assert_eq!(
        words32(&compute(&a, 0x7fc5_6789, 0x3f80_0000).unwrap()),
        [0x7fc5_6789; 4]
    );
    assert_eq!(
        words32(&compute(&a, 0xbf80_0000, 0x7fc5_6789).unwrap()),
        [0xbf80_0000; 4]
    );
    assert_eq!(
        words32(&compute(&a, 0x7fc1_2345, 0xffc5_6789).unwrap()),
        [0x7fc1_2345; 4]
    );
    assert_eq!(words32(&a), input);
}

#[test]
fn f16_inputs_preserve_dtype_and_follow_the_same_comparisons() {
    let input = [
        0xc000, 0xbc00, 0x8000, 0, 0x3c00, 0x4000, 0x7e01, 0xfe01, 0x7c00, 0xfc00,
    ];
    let a = f16_tensor(&input);
    let result = compute(&a, 0xbf80_0000, 0x3f80_0000).unwrap();
    assert_eq!(
        words16(&result),
        [
            0xbc00, 0xbc00, 0x8000, 0, 0x3c00, 0x3c00, 0x3c00, 0x3c00, 0x3c00, 0xbc00
        ]
    );
    assert_eq!(words16(&a), input);
    assert!(!result.shares_storage(&a));
    let values = f16_tensor(&[0, 0x4000]);
    // The F32 bounds are selected before the existing nearest-even F16 store.
    assert_eq!(
        words16(&compute(&values, 0x3f80_0001, 0x3fc0_0001).unwrap()),
        [0x3c00, 0x3e00]
    );
}

#[test]
fn row_padding_is_read_logically_without_touching_input_storage() {
    let desc = TensorDesc::with_strides(DType::F32, [2, 2, 1, 1], [4, 12, 24, 24]).unwrap();
    let words = [0xc000_0000_u32, 0x4000_0000, 0x7fc1_2345, 0x8000_0000, 0];
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let a = Tensor::from_bytes(desc, bytes).unwrap();
    assert_eq!(
        words32(&compute(&a, 0xbf80_0000, 0x3f80_0000).unwrap()),
        [0xbf80_0000, 0x3f80_0000, 0x8000_0000, 0]
    );
    assert_eq!(words32(&a), [0xc000_0000, 0x4000_0000, 0x8000_0000, 0]);
    let desc = TensorDesc::with_strides(DType::F16, [2, 2, 1, 1], [2, 6, 12, 12]).unwrap();
    let words = [0xc000_u16, 0x4000, 0x7e01, 0x8000, 0];
    let bytes = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let a = Tensor::from_bytes(desc, bytes).unwrap();
    assert_eq!(
        words16(&compute(&a, 0xbf80_0000, 0x3f80_0000).unwrap()),
        [0xbc00, 0x3c00, 0x8000, 0]
    );
    assert_eq!(words16(&a), [0xc000, 0x4000, 0x8000, 0]);
}

#[test]
fn unsupported_types_and_noncontiguous_rows_keep_checked_errors() {
    for dtype in [DType::BF16, DType::I32] {
        let desc = TensorDesc::contiguous(dtype, [1, 1, 1, 1]).unwrap();
        let a = Tensor::from_bytes(desc, vec![0; dtype.type_size()]).unwrap();
        assert!(matches!(
            compute(&a, 0, 0x3f80_0000),
            Err(TensorError::Unsupported(_))
        ));
    }
    for dtype in [DType::F32, DType::F16] {
        let size = dtype.type_size();
        let desc = TensorDesc::with_strides(
            dtype,
            [2, 1, 1, 1],
            [2 * size, 4 * size, 4 * size, 4 * size],
        )
        .unwrap();
        let a = Tensor::from_bytes(desc, vec![0; 3 * size]).unwrap();
        assert!(matches!(
            compute(&a, 0, 0x3f80_0000),
            Err(TensorError::Layout(_))
        ));
    }
}

#[test]
fn empty_rows_preserve_shape_and_dtype() {
    for a in [f32_tensor(&[]), f16_tensor(&[])] {
        let result = compute(&a, 0x3f80_0000, 0xbf80_0000).unwrap();
        assert_eq!(result.dtype(), a.dtype());
        assert_eq!(result.shape(), [0, 1, 1, 1]);
        assert!(result.to_bytes().unwrap().is_empty());
    }
}

#[test]
fn cancellation_preserves_the_source() {
    let a = f16_tensor(&[0xc000, 0x7e01, 0x4000]);
    let before = a.to_bytes().unwrap();
    let mut graph = Graph::new();
    let input = graph.input(a.clone());
    let result = graph
        .op(
            Op::Clamp {
                min: -1.0,
                max: 1.0,
            },
            &[input],
        )
        .unwrap();
    assert!(matches!(
        graph.evaluate_with_cancel(result, &AtomicBool::new(true)),
        Err(TensorError::Cancelled)
    ));
    assert_eq!(a.to_bytes().unwrap(), before);
}
