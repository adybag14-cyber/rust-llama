//! Cached F16 execution against unchanged original graph output and arithmetic edges.
use llama_model_runtime::{Error, Matrix};
use llama_quant::DType;

struct Reader<'a> {
    bytes: &'a [u8],
    position: usize,
}
impl<'a> Reader<'a> {
    fn take(&mut self, count: usize) -> &'a [u8] {
        let result = &self.bytes[self.position..self.position + count];
        self.position += count;
        result
    }
    fn word(&mut self) -> usize {
        u32::from_le_bytes(self.take(4).try_into().unwrap()) as usize
    }
    fn floats(&mut self, count: usize) -> Vec<f32> {
        self.take(count * 4)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes))
            .collect()
    }
}

#[test]
fn cached_f16_matches_all_original_batched_graphs_without_changing_storage() {
    // This is the original independent 68-record corpus already sealed for the
    // quant crate. No expected output or reference data is regenerated here.
    let mut reader = Reader {
        bytes: include_bytes!("../../quant/tests/fixtures/f16-matmul-reference.bin"),
        position: 0,
    };
    assert_eq!(reader.take(8), b"GGQH0001");
    let records = reader.word();
    assert_eq!(records, 68);
    let mut output_values = 0;
    let mut bert_shapes = 0;
    for record in 0..records {
        let rows = reader.word();
        let cols = reader.word();
        let batch = reader.word();
        let packed_bytes = reader.word();
        assert_eq!(packed_bytes, rows * cols * 2);
        let weights = reader.take(packed_bytes);
        let activations = reader.floats(cols * batch);
        let expected = reader.floats(rows * batch);
        let matrix = Matrix::from_quantized(rows, cols, DType::F16, weights.to_vec()).unwrap();
        let cold = matrix.try_clone().unwrap();
        let packed_size = cold.owned_bytes().unwrap();
        assert!(!matrix.has_decoded_values());
        let payload = rows * cols * size_of::<f32>();
        assert!(matrix.try_values_with_budget(payload - 1).is_err());
        assert!(!matrix.has_decoded_values());
        matrix.try_values_with_budget(payload).unwrap();
        let owned = matrix.owned_bytes().unwrap();
        assert_eq!(owned, packed_size + payload);
        let values_pointer = matrix.values().as_ptr();
        let packed_pointer = matrix.packed_bytes().unwrap().as_ptr();
        for (column, input) in activations.chunks_exact(cols).enumerate() {
            let actual = matrix.multiply(input).unwrap();
            let decoded_at_use = cold.multiply(input).unwrap();
            assert_eq!(actual.len(), rows);
            assert_eq!(decoded_at_use.len(), rows);
            assert!(!cold.has_decoded_values());
            assert_eq!(cold.owned_bytes().unwrap(), packed_size);
            for (&packed, &cached) in decoded_at_use.iter().zip(&actual) {
                assert_eq!(packed.to_bits(), cached.to_bits());
            }
            for (row, (actual, expected)) in actual
                .iter()
                .zip(&expected[column * rows..(column + 1) * rows])
                .enumerate()
            {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "record {record}, {rows} x {cols}, batch {batch}, column {column}, row {row}"
                );
                output_values += 1;
            }
        }
        assert_eq!(matrix.storage_dtype(), DType::F16);
        assert_eq!(matrix.packed_bytes(), Some(weights));
        assert_eq!(matrix.owned_bytes().unwrap(), owned);
        assert_eq!(matrix.values().as_ptr(), values_pointer);
        assert_eq!(matrix.packed_bytes().unwrap().as_ptr(), packed_pointer);
        if rows == 384 && matches!(cols, 384 | 1536) && batch == 7 {
            bert_shapes += 1;
        }
    }
    assert_eq!(bert_shapes, 2);
    assert_eq!(output_values, 6_168);
    assert_eq!(reader.position, reader.bytes.len());
}

fn half_matrix(rows: usize, cols: usize, weights: &[u16]) -> Matrix {
    let matrix = Matrix::from_quantized(
        rows,
        cols,
        DType::F16,
        weights.iter().flat_map(|x| x.to_le_bytes()).collect(),
    )
    .unwrap();
    matrix.try_values().unwrap();
    matrix
}

#[test]
fn f16_scalar_rounding_zero_seed_and_owned_clone_remain_exact() {
    // F64 accumulation retains the middle unit; a running F32 sum loses it.
    let matrix = half_matrix(1, 3, &[0x3c00; 3]);
    assert_eq!(
        matrix
            .multiply(&[16_777_216.0, 1.0, -16_777_216.0])
            .unwrap()[0]
            .to_bits(),
        1.0f32.to_bits()
    );

    // (1+2^-10)*(1+2^-23) rounds off its 2^-33 term in F32 before addition.
    // A F64 product would leave that residue instead of cancelling to zero.
    let matrix = half_matrix(1, 2, &[0x3c01, 0xbc00]);
    assert_eq!(
        matrix
            .multiply(&[f32::from_bits(0x3f80_0001), f32::from_bits(0x3f80_2001)])
            .unwrap()[0]
            .to_bits(),
        0.0f32.to_bits()
    );

    // The scalar source's +0.0 seed remains positive for all-negative-zero products.
    let zeros = half_matrix(1, 2, &[0x8000, 0x8000]);
    assert_eq!(zeros.multiply(&[1.0, 1.0]).unwrap()[0].to_bits(), 0);
    let matrix = half_matrix(1, 1, &[0x3c00]);
    let unrounded = f32::from_bits(0x3f80_0001);
    assert_eq!(
        matrix.multiply(&[unrounded]).unwrap()[0].to_bits(),
        unrounded.to_bits()
    );

    let tiny = half_matrix(2, 1, &[0x0001, 0x8001]);
    assert_eq!(
        tiny.multiply(&[1.0])
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        [0x3380_0000, 0xb380_0000]
    );
    let original = half_matrix(2, 1, &[0x3c00, 0xbc00]);
    let cloned = original.try_clone().unwrap();
    assert_ne!(original.values().as_ptr(), cloned.values().as_ptr());
    assert_ne!(
        original.packed_bytes().unwrap().as_ptr(),
        cloned.packed_bytes().unwrap().as_ptr()
    );
    drop(original);
    assert_eq!(
        cloned.multiply(&[unrounded]).unwrap(),
        [unrounded, -unrounded]
    );
    assert_eq!(cloned.packed_bytes().unwrap(), &[0, 0x3c, 0, 0xbc]);
}

#[test]
fn cache_shortcut_keeps_finite_checks_and_other_dtype_arithmetic() {
    let f16 = half_matrix(1, 1, &[0x3c00]);
    assert!(matches!(f16.multiply(&[]), Err(Error::Shape(_))));
    for input in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(
            f16.multiply(&[input]),
            Err(Error::NonFinite("matrix input".into()))
        );
    }
    let overflowing = half_matrix(1, 1, &[0x7bff]);
    assert_eq!(
        overflowing.multiply(&[f32::MAX]),
        Err(Error::NonFinite("matrix output".into()))
    );
    // BF16 rounds activations; F16 must be the only new cache shortcut.
    let bf16 = Matrix::from_quantized(1, 1, DType::BF16, vec![0x80, 0x3f]).unwrap();
    bf16.try_values().unwrap();
    assert_eq!(
        bf16.multiply(&[1.0 + 1.0 / 512.0]).unwrap()[0].to_bits(),
        1.0f32.to_bits()
    );
    // F8's scalar accumulator is F32, so this cancellation deliberately loses 1.
    let f8 = Matrix::from_quantized(1, 3, DType::F8_E4M3, vec![0x38; 3]).unwrap();
    f8.try_values().unwrap();
    assert_eq!(
        f8.multiply(&[16_777_216.0, 1.0, -16_777_216.0]).unwrap()[0].to_bits(),
        0
    );
}

#[test]
fn all_twenty_nine_matrix_dtypes_keep_their_original_dot_contracts() {
    let mut covered = std::collections::BTreeSet::new();
    for (bytes, magic, expected_count, extended) in [
        (
            &include_bytes!("../../quant/tests/fixtures/matvec-reference.bin")[..],
            &b"GGQM0001"[..],
            162,
            false,
        ),
        (
            &include_bytes!("../../quant/tests/fixtures/matvec-extended-reference.bin")[..],
            &b"GGQX0001"[..],
            480,
            true,
        ),
    ] {
        let mut reader = Reader { bytes, position: 0 };
        assert_eq!(reader.take(8), magic);
        let count = reader.word();
        assert_eq!(count, expected_count);
        for record in 0..count {
            let dtype = DType::from_id(reader.word() as u32).unwrap();
            let rows = reader.word();
            let cols = reader.word();
            let weight_size = reader.word();
            let activation_size = if extended { reader.word() } else { 0 };
            let weights = reader.take(weight_size);
            let input = reader.floats(cols);
            reader.take(activation_size);
            let generic = reader.floats(rows);
            let native = reader.floats(rows);
            let matrix = Matrix::from_quantized(rows, cols, dtype, weights.to_vec()).unwrap();
            let before = matrix.multiply(&input).unwrap();
            matrix.try_values().unwrap();
            let actual = matrix.multiply(&input).unwrap();
            assert_eq!(before.len(), rows);
            for (&packed, &cached) in before.iter().zip(&actual) {
                assert_eq!(packed.to_bits(), cached.to_bits());
            }
            assert_eq!(actual.len(), rows);
            assert_eq!(matrix.storage_dtype(), dtype);
            if dtype == DType::F32 {
                assert_eq!(matrix.packed_bytes(), None);
            } else {
                assert_eq!(matrix.packed_bytes(), Some(weights));
            }
            for row in 0..rows {
                if dtype.block_size() > 1 {
                    assert_eq!(
                        actual[row].to_bits(),
                        generic[row].to_bits(),
                        "{dtype:?} generic case {record}, row {row}"
                    );
                }
                if extended {
                    assert_eq!(
                        actual[row].to_bits(),
                        native[row].to_bits(),
                        "{dtype:?} graph case {record}, row {row}"
                    );
                } else {
                    // Preserve the original corpus's declared graph tolerance;
                    // the dedicated F16 corpus above separately requires bits.
                    let tolerance = 2e-5_f32 * (1.0 + native[row].abs());
                    assert!(
                        (actual[row] - native[row]).abs() <= tolerance,
                        "{dtype:?} graph case {record}, row {row}"
                    );
                }
            }
            covered.insert(dtype.id());
        }
        assert_eq!(reader.position, reader.bytes.len());
    }
    assert_eq!(covered.len(), 29);
    for dtype in DType::ALL {
        assert_eq!(
            covered.contains(&dtype.id()),
            llama_quant::matvec_activation_dtype(dtype).is_ok(),
            "{dtype:?}"
        );
    }
}
