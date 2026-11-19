use super::*;
use llama_quant::{quantize, quantize_with_weights};
use std::ffi::CStr;

fn clear() {
    unsafe { crate::llama_rust_clear_error() };
}

fn error() -> String {
    unsafe { CStr::from_ptr(crate::llama_rust_last_error()) }
        .to_string_lossy()
        .into_owned()
}

struct Destination(Vec<u64>);

impl Destination {
    fn new(bytes: usize) -> Self {
        Self(vec![u64::from_ne_bytes([0xa5; 8]); bytes.div_ceil(8)])
    }

    fn pointer(&mut self) -> *mut c_void {
        self.0.as_mut_ptr().cast()
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: u64 has no uninitialized padding; the owner covers this span.
        unsafe { std::slice::from_raw_parts(self.0.as_ptr().cast(), self.0.len() * 8) }
    }
}

#[test]
fn chunk_has_the_exact_source_type_set_and_raw_importance_query() {
    let admitted: Vec<_> = DType::ALL
        .into_iter()
        .filter(|dtype| chunk_type(dtype.id() as i32).is_ok())
        .collect();
    assert_eq!(admitted.len(), 29);
    for dtype in [
        DType::Q8_1,
        DType::Q8_K,
        DType::I8,
        DType::I16,
        DType::I32,
        DType::I64,
        DType::F64,
    ] {
        assert!(!admitted.contains(&dtype));
    }
    clear();
    for kind in [-1, i32::MIN, i32::MAX].into_iter().chain(0..45) {
        assert_eq!(
            unsafe { ggml_quantize_requires_imatrix(kind) },
            matches!(kind, 16 | 17 | 19)
        );
    }
    for kind in [-1, i32::MIN, i32::MAX, 4, 5, 9, 15, 26, 44] {
        unsafe { ggml_quantize_init(kind) };
    }
    assert!(error().is_empty());
}

#[test]
fn offsets_use_destination_rows_and_reuse_one_complete_importance_row() {
    let width = 64;
    let mut values = vec![f32::NAN; 4 * width];
    for (index, value) in values[width..3 * width].iter_mut().enumerate() {
        *value = ((index * 19 % 67) as f32 - 33.0) / 16.0;
    }
    let weights: Vec<_> = (0..width)
        .map(|index| (index % 11 + 1) as f32 / 16.0)
        .collect();
    let dtype = DType::Q4_0;
    let row_bytes = dtype.row_bytes(width).unwrap();
    let first = quantize_with_weights(dtype, &values[width..2 * width], &weights).unwrap();
    let second = quantize_with_weights(dtype, &values[2 * width..3 * width], &weights).unwrap();
    let mut destination = Destination::new(4 * row_bytes);
    let before = destination.bytes().to_vec();
    clear();
    let size = unsafe {
        ggml_quantize_chunk(
            dtype.id() as i32,
            values.as_ptr(),
            destination.pointer(),
            width as i64,
            2,
            width as i64,
            weights.as_ptr(),
        )
    };
    assert_eq!(size, 2 * row_bytes);
    assert!(error().is_empty());
    let output = destination.bytes();
    assert_eq!(&output[..row_bytes], &before[..row_bytes]);
    assert_eq!(&output[row_bytes..2 * row_bytes], first);
    assert_eq!(&output[2 * row_bytes..3 * row_bytes], second);
    assert_eq!(&output[3 * row_bytes..], &before[3 * row_bytes..]);
}

#[test]
fn ignored_imatrix_contents_never_enter_the_checked_weighted_encoder() {
    for dtype in [
        DType::Q1_0,
        DType::Q2_0,
        DType::Q8_0,
        DType::TQ1_0,
        DType::TQ2_0,
        DType::MXFP4,
        DType::NVFP4,
        DType::F8_E4M3,
        DType::F32,
        DType::F16,
        DType::BF16,
    ] {
        let width = dtype.block_size();
        let values: Vec<_> = (0..width)
            .map(|index| (index % 17) as f32 / 8.0 - 1.0)
            .collect();
        let importance: Vec<_> = (0..width)
            .map(|index| if index % 2 == 0 { f32::NAN } else { -1.0 })
            .collect();
        let expected = quantize(dtype, &values).unwrap();
        let mut destination = Destination::new(expected.len() + 8);
        clear();
        let size = unsafe {
            ggml_quantize_chunk(
                dtype.id() as i32,
                values.as_ptr(),
                destination.pointer(),
                0,
                1,
                width as i64,
                importance.as_ptr(),
            )
        };
        assert_eq!(size, expected.len(), "{dtype:?}: {}", error());
        assert!(error().is_empty(), "{dtype:?}: {}", error());
        assert_eq!(&destination.bytes()[..size], expected);
        assert!(destination.bytes()[size..].iter().all(|byte| *byte == 0xa5));
    }
}

#[test]
fn a_late_row_error_and_invalid_active_weights_leave_all_destination_bytes_unchanged() {
    let mut values = [0.25_f32; 64];
    values[63] = f32::INFINITY;
    let mut destination = Destination::new(80);
    let before = destination.bytes().to_vec();
    clear();
    assert_eq!(
        unsafe {
            ggml_quantize_chunk(
                2,
                values.as_ptr(),
                destination.pointer(),
                0,
                2,
                32,
                ptr::null(),
            )
        },
        0
    );
    assert!(error().contains("non-finite"));
    assert_eq!(destination.bytes(), before);
    values[63] = 0.25;
    let mut weights = [1.0_f32; 32];
    weights[31] = -1.0;
    clear();
    assert_eq!(
        unsafe {
            ggml_quantize_chunk(
                2,
                values.as_ptr(),
                destination.pointer(),
                0,
                2,
                32,
                weights.as_ptr(),
            )
        },
        0
    );
    assert!(error().contains("importance weight 31"));
    assert_eq!(destination.bytes(), before);
}

#[test]
fn required_importance_is_checked_even_for_zero_rows_but_zero_rows_read_no_payload() {
    let weights = [f32::NAN; 256];
    for kind in [16, 17, 19] {
        clear();
        assert_eq!(
            unsafe {
                ggml_quantize_chunk(kind, ptr::null(), ptr::null_mut(), 0, 0, 256, ptr::null())
            },
            0
        );
        assert!(error().contains("requires explicit importance"));
        clear();
        assert_eq!(
            unsafe {
                ggml_quantize_chunk(
                    kind,
                    ptr::null(),
                    ptr::null_mut(),
                    256,
                    0,
                    256,
                    weights.as_ptr(),
                )
            },
            0
        );
        assert!(error().is_empty());
    }
    unsafe {
        ggml_quantize_free();
        ggml_quantize_free();
    }
}

#[test]
fn invalid_geometry_type_and_null_source_fail_before_any_foreign_write() {
    let values = [0.0_f32; 64];
    let mut destination = Destination::new(256);
    let before = destination.bytes().to_vec();
    for (kind, start, rows, columns) in [
        (0, -1, 1, 1),
        (0, 0, -1, 1),
        (0, 0, 1, -1),
        (0, 0, 1, 0),
        (2, 1, 1, 32),
        (2, 32, 1, 64),
        (2, 0, 1, 31),
        (0, i64::MAX, 1, 1),
        (0, 0, 0, MAX_FOREIGN_ELEMENTS as i64 + 1),
        (0, 0, MAX_FOREIGN_ELEMENTS as i64 + 1, 1),
        (9, 0, 1, 32),
        (15, 0, 1, 256),
        (26, 0, 1, 1),
        (28, 0, 1, 1),
        (-1, 0, 1, 1),
        (44, 0, 1, 1),
    ] {
        clear();
        assert_eq!(
            unsafe {
                ggml_quantize_chunk(
                    kind,
                    values.as_ptr(),
                    destination.pointer(),
                    start,
                    rows,
                    columns,
                    ptr::null(),
                )
            },
            0
        );
        assert!(!error().is_empty(), "{kind} {start} {rows} {columns}");
        assert_eq!(destination.bytes(), before);
    }
    clear();
    assert_eq!(
        unsafe { ggml_quantize_chunk(0, ptr::null(), destination.pointer(), 0, 1, 1, ptr::null()) },
        0
    );
    assert!(error().contains("null"));
    assert_eq!(destination.bytes(), before);
}

#[test]
fn live_source_or_importance_overlap_and_misalignment_are_checked_before_writes() {
    let mut source = [0.25_f32; 64];
    let before = source.map(f32::to_bits);
    let pointer = source.as_mut_ptr();
    clear();
    assert_eq!(
        unsafe { ggml_quantize_chunk(0, pointer, pointer.cast(), 0, 1, 32, ptr::null()) },
        0
    );
    assert!(error().contains("overlap its source"));
    assert_eq!(source.map(f32::to_bits), before);
    let mut weights = [1.0_f32; 32];
    let weights_before = weights.map(f32::to_bits);
    let weight_pointer = weights.as_mut_ptr();
    clear();
    assert_eq!(
        unsafe {
            ggml_quantize_chunk(
                2,
                source.as_ptr(),
                weight_pointer.cast(),
                0,
                1,
                32,
                weight_pointer,
            )
        },
        0
    );
    assert!(error().contains("overlap active importance"));
    assert_eq!(weights.map(f32::to_bits), weights_before);
    let mut destination = Destination::new(64);
    let destination_before = destination.bytes().to_vec();
    let unaligned = unsafe { source.as_ptr().cast::<u8>().add(1).cast::<f32>() };
    clear();
    assert_eq!(
        unsafe { ggml_quantize_chunk(0, unaligned, destination.pointer(), 0, 1, 1, ptr::null()) },
        0
    );
    assert!(error().contains("misaligned"));
    clear();
    let unaligned_weights = unsafe { weights.as_ptr().cast::<u8>().add(1).cast::<f32>() };
    assert_eq!(
        unsafe {
            ggml_quantize_chunk(
                2,
                source.as_ptr(),
                destination.pointer(),
                0,
                1,
                32,
                unaligned_weights,
            )
        },
        0
    );
    assert!(error().contains("misaligned"));
    assert_eq!(destination.bytes(), destination_before);
}

#[test]
fn public_free_and_reinitialization_preserve_encoded_bytes() {
    let values: Vec<_> = (0..256)
        .map(|index| (index % 31) as f32 / 16.0 - 0.75)
        .collect();
    let mut first = Destination::new(98);
    let mut second = Destination::new(98);
    clear();
    unsafe {
        ggml_quantize_init(18);
        ggml_quantize_init(18);
    }
    assert!(error().is_empty());
    assert_eq!(
        unsafe {
            ggml_quantize_chunk(18, values.as_ptr(), first.pointer(), 0, 1, 256, ptr::null())
        },
        98
    );
    assert!(error().is_empty());
    unsafe {
        ggml_quantize_free();
        ggml_quantize_free();
    }
    assert_eq!(
        unsafe {
            ggml_quantize_chunk(
                18,
                values.as_ptr(),
                second.pointer(),
                0,
                1,
                256,
                ptr::null(),
            )
        },
        98
    );
    assert!(error().is_empty());
    assert_eq!(first.bytes(), second.bytes());
}
