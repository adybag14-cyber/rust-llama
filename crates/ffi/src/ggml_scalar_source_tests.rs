//! Literal portable-CPU results captured from the frozen C scalar functions.
//!
//! The C observer is outside the product. These byte tables include holes and
//! floating-point payload words; no expected data is computed by Rust kernels.

use crate::ggml::{
    ggml_free, ggml_get_first_tensor, ggml_get_next_tensor, ggml_init, ggml_used_mem,
};
use crate::ggml_context_views::ggml_get_max_tensor_size;
use crate::ggml_scalar::*;
use crate::ggml_storage::CpuBuffer;
use crate::{GgmlInitParams, GgmlTensor};
use std::ffi::CStr;
use std::ptr;

include!("ggml_scalar_source_cases.rs");

fn clear() {
    unsafe { crate::llama_rust_clear_error() }
}
fn no_error() {
    assert!(unsafe { CStr::from_ptr(crate::llama_rust_last_error()) }.is_empty());
}
fn bytes(words: &[u32]) -> &[u8] {
    // The initialized backing is viewed only between foreign mutation calls.
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), std::mem::size_of_val(words)) }
}

#[test]
fn frozen_new_scalars_keep_value_bits_and_context_object_accounting() {
    clear();
    unsafe {
        let context = ggml_init(GgmlInitParams {
            mem_size: 32768,
            mem_buffer: ptr::null_mut(),
            no_alloc: 0,
        });
        assert!(!context.is_null());
        let integer = ggml_new_i32(context, -123456789);
        let real = ggml_new_f32(context, f32::from_bits(0x8000_0000));
        assert!(!integer.is_null() && !real.is_null());
        assert_eq!(ggml_get_i32_1d(integer, 0), -123456789);
        assert_eq!(ggml_get_f32_1d(real, 0).to_bits(), 0x8000_0000);
        assert_eq!((*integer).type_, 26);
        assert_eq!((*real).type_, 0);
        assert_eq!((*integer).ne, [1; 4]);
        assert_eq!((*real).nb, [4; 4]);
        assert_eq!(ggml_used_mem(context), 768);
        assert_eq!(ggml_get_max_tensor_size(context), 4);
        assert_eq!(ggml_get_first_tensor(context), integer);
        assert_eq!(ggml_get_next_tensor(context, integer), real);
        assert!(ggml_get_next_tensor(context, real).is_null());
        no_error();
        ggml_free(context);
    }
}

#[test]
fn frozen_scalar_fills_use_flat_rows_and_preserve_every_hole() {
    for &(kind, width, integer_expected, real_expected) in FILL_CASES {
        clear();
        let mut payload = [0xa5a5_a5a5u32; 32];
        let mut tensor = GgmlTensor {
            type_: kind,
            ne: [2, 2, 2, 1],
            nb: [width, 4 * width, 40 * width, 80 * width],
            data: payload.as_mut_ptr().cast(),
            ..GgmlTensor::default()
        };
        unsafe {
            let pointer = ptr::from_mut(&mut tensor);
            assert_eq!(ggml_set_i32(pointer, 257), pointer);
            assert_eq!(
                &bytes(&payload)[..integer_expected.len()],
                integer_expected,
                "kind {kind}"
            );
            assert!(
                bytes(&payload)[integer_expected.len()..]
                    .iter()
                    .all(|&byte| byte == 0xa5)
            );
            payload.fill(0xa5a5_a5a5);
            assert_eq!(ggml_set_f32(pointer, -3.75), pointer);
            assert_eq!(
                &bytes(&payload)[..real_expected.len()],
                real_expected,
                "kind {kind}"
            );
            assert!(
                bytes(&payload)[real_expected.len()..]
                    .iter()
                    .all(|&byte| byte == 0xa5)
            );
        }
        assert_eq!(tensor.ne, [2, 2, 2, 1]);
        assert_eq!(tensor.nb, [width, 4 * width, 40 * width, 80 * width]);
        no_error();
    }
}

#[test]
fn frozen_integer_and_float_flat_and_nd_accessors_cover_all_six_types() {
    for &(kind, width, expected_results, expected_payload) in INDEX_CASES {
        clear();
        let mut payload = [0u32; 32];
        let tensor = GgmlTensor {
            type_: kind,
            ne: [2, 2, 1, 1],
            nb: [width, 4 * width, 8 * width, 8 * width],
            data: payload.as_mut_ptr().cast(),
            ..GgmlTensor::default()
        };
        unsafe {
            ggml_set_i32_nd(&tensor, 1, 1, 0, 0, -77);
            ggml_set_f32_1d(&tensor, 2, 6.75);
            let results = [
                ggml_get_i32_1d(&tensor, 3) as u32,
                ggml_get_f32_nd(&tensor, 1, 1, 0, 0).to_bits(),
                ggml_get_i32_nd(&tensor, 0, 1, 0, 0) as u32,
                ggml_get_f32_1d(&tensor, 2).to_bits(),
            ];
            assert_eq!(results, expected_results, "kind {kind}");
            ggml_set_i32_1d(&tensor, 0, 19);
            ggml_set_f32_nd(&tensor, 1, 0, 0, 0, -2.25);
            assert_eq!(
                &bytes(&payload)[..expected_payload.len()],
                expected_payload,
                "kind {kind}"
            );
        }
        no_error();
    }
}

#[test]
fn frozen_half_and_bfloat_stores_preserve_rounding_and_special_value_rules() {
    let inputs = [
        0x3f80_1000,
        0x3f80_3000,
        0x0000_0001,
        0x8000_0000,
        0x7f80_0000,
        0xff80_0000,
        0x7fc1_2345,
        0x7fa1_2345,
        0xffc1_2345,
        0x3f80_8000,
        0x3f81_8000,
    ];
    for &(kind, expected_payload, expected_reads) in ROUNDING_CASES {
        clear();
        let mut payload = [0u32; 8];
        let tensor = GgmlTensor {
            type_: kind,
            ne: [11, 1, 1, 1],
            nb: [2, 22, 22, 22],
            data: payload.as_mut_ptr().cast(),
            ..GgmlTensor::default()
        };
        let mut reads = [0; 11];
        for (index, &input) in inputs.iter().enumerate() {
            unsafe {
                ggml_set_f32_1d(&tensor, index as i32, f32::from_bits(input));
                reads[index] = ggml_get_f32_1d(&tensor, index as i32).to_bits();
            }
        }
        assert_eq!(&bytes(&payload)[..22], expected_payload, "kind {kind}");
        assert_eq!(reads.as_slice(), expected_reads, "kind {kind}");
        no_error();
    }
}

#[test]
fn frozen_half_lookup_quiets_signaling_nan_while_bfloat_load_retains_raw_bits() {
    for &(kind, input, expected) in RAW_WORD_CASES {
        clear();
        let tensor = GgmlTensor {
            type_: kind,
            ne: [6, 1, 1, 1],
            nb: [2, 12, 12, 12],
            data: input.as_ptr().cast_mut().cast(),
            ..GgmlTensor::default()
        };
        let reads: [u32; 6] = std::array::from_fn(|index| unsafe {
            ggml_get_f32_1d(&tensor, index as i32).to_bits()
        });
        assert_eq!(reads, expected, "kind {kind}");
        no_error();
    }
}

#[test]
fn frozen_float_to_integer_boundary_values_truncate_toward_zero() {
    for &(kind, width, input, expected_values, expected_payload) in INTEGER_CASES {
        clear();
        let mut payload = [0u32; 2];
        let tensor = GgmlTensor {
            type_: kind,
            ne: [2, 1, 1, 1],
            nb: [width, 2 * width, 2 * width, 2 * width],
            data: payload.as_mut_ptr().cast(),
            ..GgmlTensor::default()
        };
        unsafe {
            ggml_set_f32_1d(&tensor, 0, input[0]);
            ggml_set_f32_nd(&tensor, 1, 0, 0, 0, input[1]);
            assert_eq!(
                [
                    ggml_get_i32_1d(&tensor, 0),
                    ggml_get_i32_nd(&tensor, 1, 0, 0, 0)
                ],
                expected_values,
            );
        }
        assert_eq!(&bytes(&payload)[..expected_payload.len()], expected_payload);
        no_error();
    }
}

#[test]
fn scalar_calls_on_overlapping_cpu_views_observe_prior_writes() {
    clear();
    let initial = [1.0f32, 2.0, 3.0, 4.0];
    let initial_bytes = unsafe { std::slice::from_raw_parts(initial.as_ptr().cast(), 16) };
    let owner = CpuBuffer::from_bytes(initial_bytes, 16).unwrap();
    let mut base = GgmlTensor {
        type_: 0,
        ne: [3, 1, 1, 1],
        nb: [4, 12, 12, 12],
        ..GgmlTensor::default()
    };
    CpuBuffer::bind_tensor(&owner, &mut base, 0).unwrap();
    let alias = GgmlTensor {
        ne: [2, 1, 1, 1],
        data: unsafe { base.data.cast::<u8>().add(4).cast() },
        buffer: ptr::null_mut(),
        view_src: ptr::from_mut(&mut base),
        view_offs: 4,
        ..base
    };
    unsafe {
        ggml_set_f32_1d(&base, 1, 9.5);
        assert_eq!(ggml_get_f32_1d(&alias, 0).to_bits(), 1092091904);
        ggml_set_i32_nd(&alias, 1, 0, 0, 0, -17);
    }
    assert_eq!(
        unsafe { owner.snapshot().unwrap() },
        [0, 0, 128, 63, 0, 0, 24, 65, 0, 0, 136, 193, 0, 0, 128, 64],
    );
    no_error();
}

#[test]
fn flattened_fill_checks_the_complete_cpu_owner_span_before_first_store() {
    clear();
    let owner = CpuBuffer::from_bytes(&[0xa5; 24], 24).unwrap();
    let mut tensor = GgmlTensor {
        type_: 0,
        ne: [2, 2, 2, 1],
        nb: [4, 8, 0, 0],
        ..GgmlTensor::default()
    };
    // The declared logical ND span is 16 bytes, while the scalar fill's four
    // flattened rows would touch 32. No byte of this 24-byte owner may change.
    CpuBuffer::bind_tensor(&owner, &mut tensor, 0).unwrap();
    unsafe { assert!(ggml_set_f32(&mut tensor, 7.0).is_null()) };
    assert_eq!(unsafe { owner.snapshot().unwrap() }, [0xa5; 24]);
    assert!(!unsafe { CStr::from_ptr(crate::llama_rust_last_error()) }.is_empty());
}
