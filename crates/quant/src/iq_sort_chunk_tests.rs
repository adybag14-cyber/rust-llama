use crate::{DType, QuantError, quantize_chunk_row};

const MSVC: &[u8] = include_bytes!("../tests/fixtures/iq1-chunk-sort-msvc.bin");
const GNU: &[u8] = include_bytes!("../tests/fixtures/iq1-chunk-sort-gnu.bin");

fn controls(bytes: &[u8], sort: super::Order) {
    assert_eq!(bytes.len(), 6540);
    assert_eq!(&bytes[..8], b"GGIQSO01");
    let mut position = 8;
    fn word(bytes: &[u8], position: &mut usize) -> u32 {
        let value = u32::from_le_bytes(bytes[*position..*position + 4].try_into().unwrap());
        *position += 4;
        value
    }
    assert_eq!(word(bytes, &mut position), 32);
    let mut seen = std::collections::BTreeSet::new();
    for _ in 0..32 {
        let width = word(bytes, &mut position) as usize;
        let pattern = word(bytes, &mut position);
        let seed = word(bytes, &mut position);
        assert!(matches!(width, 16 | 32) && pattern < 8 && seed < 2);
        assert!(seen.insert((width, pattern, seed)));
        let values: Vec<_> = (0..width)
            .map(|_| f32::from_bits(word(bytes, &mut position)))
            .collect();
        assert!(values.iter().all(|value| value.is_finite()));
        let expected: Vec<_> = (0..width)
            .map(|_| word(bytes, &mut position) as usize)
            .collect();
        let mut actual = vec![0; width];
        sort(&values, &mut actual);
        assert_eq!(
            actual, expected,
            "native sort width={width} pattern={pattern} seed={seed}"
        );
    }
    assert_eq!(seen.len(), 32);
    assert_eq!(position, bytes.len());
}

#[test]
fn captured_native_pair_order_and_legacy_ucrt_policy_both_remain_exact() {
    controls(MSVC, super::order);
    let native = if cfg!(target_env = "msvc") { MSVC } else { GNU };
    controls(native, super::chunk_order().unwrap());
}

#[test]
fn native_iq1_chunk_dispatch_retains_required_and_checked_importance() {
    let values = [0.5_f32; 256];
    assert!(matches!(
        quantize_chunk_row(DType::IQ1_S, &values, None),
        Err(QuantError::ImportanceWeightsRequired(DType::IQ1_S))
    ));
    for dtype in [DType::IQ1_S, DType::IQ1_M] {
        assert!(matches!(
            quantize_chunk_row(dtype, &values, Some(&[1.0; 255])),
            Err(QuantError::InvalidImportanceLength {
                expected: 256,
                actual: 255
            })
        ));
        for invalid in [f32::NAN, f32::INFINITY, -1.0] {
            let mut weights = [1.0; 256];
            weights[255] = invalid;
            assert!(matches!(
                quantize_chunk_row(dtype, &values, Some(&weights)),
                Err(QuantError::InvalidImportanceWeight { index: 255 })
            ));
        }
        assert!(matches!(
            quantize_chunk_row(dtype, &values[..255], Some(&[1.0; 255])),
            Err(QuantError::NonMultiple {
                elements: 255,
                block_size: 256
            })
        ));
        let mut nonfinite = values;
        nonfinite[255] = f32::NAN;
        assert!(matches!(
            quantize_chunk_row(dtype, &nonfinite, Some(&[1.0; 256])),
            Err(QuantError::NonFiniteInput { index: 255 })
        ));
    }
}
