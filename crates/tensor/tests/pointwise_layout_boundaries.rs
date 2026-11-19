//! One-block layout metadata may have an unused short stride. Physical storage
//! must still hold the entire scalar or packed block, with unchanged bounds.
use llama_tensor::{DType, Tensor, TensorDesc};

#[test]
fn one_scalar_per_row_ignores_first_stride_without_ignoring_payload() {
    for stride in [0, 1, 3, 4, 64] {
        let desc = TensorDesc::with_strides(DType::F32, [1, 2, 1, 1], [stride, 4, 8, 8])
            .expect("the first stride is unused when each row contains one scalar");
        assert_eq!(desc.byte_span().unwrap(), 8);
        let bytes = [(-2.0_f32).to_le_bytes(), 3.0_f32.to_le_bytes()].concat();
        assert_eq!(
            Tensor::from_bytes(desc, bytes).unwrap().to_f32().unwrap(),
            [-2.0, 3.0]
        );
        assert!(Tensor::from_bytes(desc, vec![0; 7]).is_err());
    }
}

#[test]
fn one_packed_block_still_requires_its_entire_physical_storage() {
    let payload: Vec<u8> = (0..18).collect();
    for stride in [0, 1, 17, 18, 64] {
        let desc = TensorDesc::with_strides(DType::Q4_0, [32, 1, 1, 1], [stride, 18, 18, 18])
            .expect("the stride is unused for the sole packed block");
        assert_eq!(desc.byte_span().unwrap(), 18);
        assert!(Tensor::from_bytes(desc, Vec::new()).is_err());
        assert!(Tensor::from_bytes(desc, vec![0; 17]).is_err());
        assert_eq!(
            Tensor::from_bytes(desc, payload.clone())
                .unwrap()
                .to_bytes()
                .unwrap(),
            payload
        );
    }
}

#[test]
fn multiple_scalar_or_packed_blocks_keep_the_minimum_stride_rule() {
    for stride in [0, 1, 3] {
        assert!(TensorDesc::with_strides(DType::F32, [2, 1, 1, 1], [stride, 8, 8, 8]).is_err());
    }
    for stride in [0, 1, 17] {
        assert!(
            TensorDesc::with_strides(DType::Q4_0, [64, 1, 1, 1], [stride, 36, 36, 36]).is_err()
        );
    }
    assert!(TensorDesc::with_strides(DType::Q4_0, [33, 1, 1, 1], [18, 36, 36, 36]).is_err());
}

#[test]
fn one_block_exception_keeps_higher_axis_overflow_and_view_bounds() {
    assert!(TensorDesc::with_strides(DType::F32, [1, 2, 1, 1], [0, usize::MAX, 0, 0]).is_err());
    let base = Tensor::from_f32([1, 1, 1, 1], &[7.0]).unwrap();
    let desc = TensorDesc::with_strides(DType::F32, [1, 2, 1, 1], [0, 4, 8, 8]).unwrap();
    assert!(base.view(desc, 0).is_err());
}
