//! Exact frozen source literals exercise metadata and the real graph adapter.
#![cfg(target_pointer_width = "64")]

use super::*;
use crate::GgmlInitParams;
use crate::ggml::*;
use std::ffi::CStr;

include!("ggml_window_source_cases.rs");

fn error() -> String {
    unsafe { CStr::from_ptr(crate::llama_rust_last_error()) }
        .to_string_lossy()
        .into_owned()
}

struct Context(*mut GgmlContext);
impl Context {
    fn new(no_alloc: bool) -> Self {
        let pointer = unsafe {
            crate::llama_rust_clear_error();
            ggml_init(GgmlInitParams {
                mem_size: 262_144,
                mem_buffer: ptr::null_mut(),
                no_alloc: u8::from(no_alloc),
            })
        };
        assert!(!pointer.is_null(), "{}", error());
        Self(pointer)
    }
    fn tensor(&self, kind: i32, shape: [i64; 4]) -> *mut GgmlTensor {
        let value = unsafe { ggml_new_tensor(self.0, kind, 4, shape.as_ptr()) };
        assert!(!value.is_null(), "{}", error());
        value
    }
    fn counting(&self, shape: [i64; 4]) -> *mut GgmlTensor {
        let tensor = self.tensor(0, shape);
        for i in 0..shape.iter().product::<i64>() as usize {
            unsafe {
                *(*tensor).data.cast::<f32>().add(i) = (i + 1) as f32;
            }
        }
        tensor
    }
    fn compute(&self, tensor: *mut GgmlTensor) -> i32 {
        assert!(!tensor.is_null(), "{}", error());
        unsafe {
            crate::llama_rust_clear_error();
            let graph = ggml_new_graph_custom(self.0, 32, 0);
            assert!(!graph.is_null(), "{}", error());
            ggml_build_forward_expand(graph, tensor);
            assert!(error().is_empty(), "{}", error());
            ggml_graph_compute_with_ctx(self.0, graph, 1)
        }
    }
    fn rejects(&self, call: impl FnOnce() -> *mut GgmlTensor) {
        let used = unsafe { ggml_used_mem(self.0) };
        unsafe { crate::llama_rust_clear_error() };
        assert!(call().is_null());
        assert!(!error().is_empty());
        assert_eq!(unsafe { ggml_used_mem(self.0) }, used);
    }
}
impl Drop for Context {
    fn drop(&mut self) {
        unsafe { ggml_free(self.0) }
    }
}

unsafe fn words(tensor: *mut GgmlTensor, count: usize, bytes: usize) -> Vec<u32> {
    (0..count)
        .map(|i| {
            let mut word = [0u8; 4];
            unsafe {
                ptr::copy_nonoverlapping(
                    (*tensor).data.cast::<u8>().add(i * bytes),
                    word.as_mut_ptr(),
                    bytes,
                );
            }
            u32::from_ne_bytes(word)
        })
        .collect()
}

unsafe fn check_header(tensor: *mut GgmlTensor, source: *mut GgmlTensor, name: &str) {
    assert!(!tensor.is_null(), "{name}: {}", error());
    let expected = source_case(name);
    let value = unsafe { &*tensor };
    assert_eq!(value.type_, expected.kind, "{name}");
    assert_eq!(value.op, expected.op, "{name}");
    assert_eq!(value.ne, expected.ne, "{name}");
    assert_eq!(value.nb, expected.nb, "{name}");
    assert_eq!(&value.op_params[..3], &expected.params, "{name}");
    assert!(value.op_params[3..].iter().all(|&word| word == 0));
    assert_eq!(value.src[0], source);
    assert!(value.src[1..].iter().all(|p| p.is_null()));
    assert_eq!(value.flags, 0);
    assert_eq!(value.name, [0; 64]);
    assert!(value.view_src.is_null() && value.buffer.is_null() && value.extra.is_null());
    assert_eq!(value.view_offs, 0);
    assert_eq!(value.data.is_null(), expected.data_null, "{name}");
}

unsafe fn check_output(
    context: &Context,
    tensor: *mut GgmlTensor,
    source: *mut GgmlTensor,
    name: &str,
) {
    unsafe { check_header(tensor, source, name) };
    assert_eq!(context.compute(tensor), 0, "{name}: {}", error());
    let expected = source_case(name);
    assert_eq!(
        unsafe { words(tensor, expected.words.len(), expected.word_bytes) },
        expected.words,
        "{name}"
    );
}

#[test]
fn partition_padding_and_assembly_match_exact_source_words() {
    let context = Context::new(false);
    let a = context.counting([2, 3, 2, 1]);
    unsafe {
        let part = ggml_win_part(context.0, a, 2);
        check_output(&context, part, a, "part_channels2_padding");
        let unpart = ggml_win_unpart(context.0, part, 3, 2, 2);
        check_output(&context, unpart, part, "unpart_roundtrip");
    }
}

#[test]
fn unit_and_oversize_windows_preserve_c_order() {
    for (shape, window, name) in [
        ([1, 3, 2, 1], 1, "part_window1"),
        ([1, 2, 1, 1], 4, "part_large_window4"),
    ] {
        let context = Context::new(false);
        let a = context.counting(shape);
        unsafe { check_output(&context, ggml_win_part(context.0, a, window), a, name) };
    }
}

#[test]
fn assembly_uses_source_flat_shape_without_requiring_square_windows() {
    let context = Context::new(false);
    let a = context.counting([1, 3, 1, 2]);
    unsafe {
        check_output(
            &context,
            ggml_win_unpart(context.0, a, 2, 2, 2),
            a,
            "unpart_nonstandard_source_shape",
        )
    };
}

#[test]
fn negative_window_has_a_defined_small_output_domain() {
    let context = Context::new(false);
    let a = context.counting([1, 2, 2, 1]);
    unsafe {
        check_output(
            &context,
            ggml_win_unpart(context.0, a, 2, 2, -2),
            a,
            "unpart_negative_window_defined",
        )
    };
}

#[test]
fn empty_dispatch_precedes_dtype_and_window_division() {
    let context = Context::new(false);
    let a = context.counting([0, 3, 2, 1]);
    unsafe {
        check_output(
            &context,
            ggml_win_part(context.0, a, 2),
            a,
            "part_empty_channels",
        )
    };
    let context = Context::new(false);
    let a = context.counting([1, 2, 2, 1]);
    unsafe {
        check_output(
            &context,
            ggml_win_unpart(context.0, a, 0, 4, 0),
            a,
            "unpart_empty_zero_window",
        )
    };
    let context = Context::new(false);
    let a = context.tensor(0, [0, 3, 1, 1]);
    unsafe {
        check_output(
            &context,
            ggml_get_rel_pos(context.0, a, 2, 2),
            a,
            "relative_empty_f32_skips_dtype",
        )
    };
}

#[test]
fn partition_constructor_preserves_signed_geometry_and_i32_narrowing() {
    let context = Context::new(true);
    let mut source = GgmlTensor {
        type_: 0,
        ne: [2, 3, 2, 1],
        nb: [usize::MAX; 4],
        name: [b'x' as _; 64],
        flags: 15,
        ..GgmlTensor::default()
    };
    unsafe {
        let out = ggml_win_part(context.0, &mut source, 2);
        check_header(out, &mut source, "part_ignores_strides_and_payload");
        source.ne = [1, 3, 3, 1];
        let out = ggml_win_part(context.0, &mut source, -2);
        check_header(out, &mut source, "part_negative_window_metadata");
        source.ne = [0, 8_589_934_594, 2, 1];
        let out = ggml_win_part(context.0, &mut source, 2);
        check_header(out, &mut source, "part_grid_i32_narrowing");
    }
    assert_eq!(source.nb, [usize::MAX; 4]);
    assert_eq!(source.name, [b'x' as _; 64]);
    assert_eq!(source.flags, 15);
}

#[test]
fn assembly_constructor_retains_unchecked_window_and_signed_extents() {
    let context = Context::new(true);
    let mut source = GgmlTensor {
        type_: 0,
        ne: [1, 123, 456, 789],
        nb: [usize::MAX; 4],
        ..GgmlTensor::default()
    };
    unsafe {
        let out = ggml_win_unpart(context.0, &mut source, -2, 3, 0);
        check_header(out, &mut source, "unpart_negative_extent_metadata");
    }
}

#[test]
fn relative_constructor_checks_only_query_key_and_source_row_count() {
    let context = Context::new(true);
    let mut source = GgmlTensor {
        type_: 0,
        ne: [2, 3, 17, 19],
        nb: [usize::MAX; 4],
        ..GgmlTensor::default()
    };
    unsafe {
        let out = ggml_get_rel_pos(context.0, &mut source, 2, 2);
        check_header(out, &mut source, "relative_f32_constructor_metadata");
        source.ne = [1, -3, 17, 19];
        let out = ggml_get_rel_pos(context.0, &mut source, -1, -1);
        check_header(out, &mut source, "relative_negative_query_metadata");
    }
}

#[test]
fn relative_positions_copy_f16_and_bf16_raw_words_without_conversion() {
    for (kind, values, name) in [
        (
            1,
            [0x3c00u16, 0x8000, 0x7d55, 0x0001, 0xfc00, 0x7fff],
            "relative_f16_raw_words",
        ),
        (
            30,
            [0x3f80u16, 0x8000, 0x7fc5, 0x0001, 0xff80, 0x7fff],
            "relative_bf16_words_stay_unconverted",
        ),
    ] {
        let context = Context::new(false);
        let a = context.tensor(kind, [2, 3, 1, 1]);
        unsafe {
            ptr::copy_nonoverlapping(values.as_ptr(), (*a).data.cast::<u16>(), values.len());
            check_output(&context, ggml_get_rel_pos(context.0, a, 2, 2), a, name);
        }
    }
}

#[test]
fn partition_aliases_observe_previous_copies_and_padding_clears() {
    for (offset, name) in [
        (0, "part_same_payload_live_padding"),
        (1, "part_shifted_payload_live_reads"),
    ] {
        let context = Context::new(false);
        let a = context.counting([1, 3, 2, 1]);
        let mut shared: [f32; 32] = std::array::from_fn(|i| (i + 1) as f32);
        unsafe {
            let out = ggml_win_part(context.0, a, 2);
            (*a).data = shared.as_mut_ptr().cast();
            (*out).data = shared.as_mut_ptr().add(offset).cast();
            check_output(&context, out, a, name);
        }
    }
}

#[test]
fn assembly_aliases_observe_prior_destination_words() {
    let context = Context::new(false);
    let a = context.tensor(0, [1, 2, 2, 2]);
    let mut shared = [1.0f32, 2.0, 4.0, 5.0, 3.0, 0.0, 6.0, 0.0];
    unsafe {
        (*a).data = shared.as_mut_ptr().cast();
        let out = ggml_win_unpart(context.0, a, 3, 2, 2);
        (*out).data = shared.as_mut_ptr().cast();
        check_output(&context, out, a, "unpart_same_payload_live_reads");
    }
}

#[test]
fn relative_aliases_use_live_raw_sixteen_bit_words() {
    let context = Context::new(false);
    let a = context.tensor(1, [1, 3, 1, 1]);
    let mut shared = [0x3c00u16, 0x4000, 0x4200, 0x7fff, 0, 0, 0, 0];
    unsafe {
        (*a).data = shared.as_mut_ptr().cast();
        let out = ggml_get_rel_pos(context.0, a, 2, 2);
        (*out).data = shared.as_mut_ptr().cast();
        check_output(&context, out, a, "relative_same_payload_live_reads");
    }
}

#[test]
fn partition_reads_and_writes_flat_arrays_despite_public_padding() {
    let context = Context::new(false);
    let a = context.counting([1, 3, 2, 1]);
    let mut input: [f32; 64] = std::array::from_fn(|i| (i + 1) as f32);
    let mut output = [-9.0f32; 64];
    unsafe {
        let out = ggml_win_part(context.0, a, 2);
        (*a).data = input.as_mut_ptr().cast();
        (*out).data = output.as_mut_ptr().cast();
        (*a).nb = [8, 20, 60, 120];
        (*out).nb = [8, 20, 60, 120];
        check_output(&context, out, a, "part_flat_copy_ignores_all_strides");
    }
    assert!(output[8..].iter().all(|&value| value == -9.0));
}

#[test]
fn relative_copy_ignores_source_higher_shape_and_all_strides() {
    let context = Context::new(false);
    let a = context.tensor(1, [1, 3, 2, 2]);
    let mut input: [u16; 64] = std::array::from_fn(|i| 0x3c00 + i as u16);
    let mut output = [0x7fffu16; 64];
    unsafe {
        (*a).data = input.as_mut_ptr().cast();
        (*a).nb = [4, 6, 20, 40];
        let out = ggml_get_rel_pos(context.0, a, 2, 2);
        (*out).data = output.as_mut_ptr().cast();
        (*out).nb = [4, 8, 20, 40];
        check_output(
            &context,
            out,
            a,
            "relative_flat_copy_ignores_higher_shape_and_strides",
        );
    }
    assert_eq!(&output[4..], &[0x7fffu16; 60]);
}

#[repr(align(16))]
struct Aligned<T>(T);

#[test]
fn window_raw_stores_preserve_the_tail_of_retagged_i64_destinations() {
    for (partition, value, tail, name) in [
        (
            true,
            1.5f32,
            0xdead_beefu32,
            "part_retagged_i64_preserves_tail",
        ),
        (
            false,
            -2.5f32,
            0xa5a5_5a5au32,
            "unpart_retagged_i64_preserves_tail",
        ),
    ] {
        let context = Context::new(false);
        let source = context.tensor(0, [1; 4]);
        let mut output = Aligned([
            if partition {
                0xaaaa_aaaau32
            } else {
                0x1111_1111u32
            },
            tail,
        ]);
        unsafe {
            *(*source).data.cast::<f32>() = value;
            let tensor = if partition {
                ggml_win_part(context.0, source, 1)
            } else {
                ggml_win_unpart(context.0, source, 1, 1, 1)
            };
            assert!(!tensor.is_null(), "{}", error());
            (*tensor).type_ = 27;
            (*tensor).nb = [8; 4];
            (*tensor).data = output.0.as_mut_ptr().cast();
            check_output(&context, tensor, source, name);
        }
    }
}

#[test]
fn relative_raw_store_preserves_six_tail_bytes_of_a_retagged_i64_destination() {
    let context = Context::new(false);
    let source = context.tensor(1, [1; 4]);
    let mut output = Aligned([0xaaaau16, 0x1234, 0x5678, 0x9abc]);
    unsafe {
        *(*source).data.cast::<u16>() = 0x7d55;
        let tensor = ggml_get_rel_pos(context.0, source, 1, 1);
        assert!(!tensor.is_null(), "{}", error());
        (*tensor).type_ = 27;
        (*tensor).nb = [8; 4];
        (*tensor).data = output.0.as_mut_ptr().cast();
        check_output(
            &context,
            tensor,
            source,
            "relative_retagged_i64_preserves_tail",
        );
    }
}

#[test]
fn constructor_failures_leave_the_context_pool_unchanged() {
    let context = Context::new(true);
    let mut a = GgmlTensor {
        type_: 1,
        ne: [1, 3, 2, 1],
        ..GgmlTensor::default()
    };
    context.rejects(|| unsafe { ggml_win_part(context.0, &mut a, 2) });
    context.rejects(|| unsafe { ggml_win_unpart(context.0, &mut a, 3, 2, 2) });
    a.type_ = 0;
    a.ne[3] = 2;
    context.rejects(|| unsafe { ggml_win_part(context.0, &mut a, 2) });
    a.ne[3] = 1;
    context.rejects(|| unsafe { ggml_win_part(context.0, &mut a, 0) });
    context.rejects(|| unsafe { ggml_get_rel_pos(context.0, &mut a, 2, 3) });
    a.ne[1] = 4;
    context.rejects(|| unsafe { ggml_get_rel_pos(context.0, &mut a, 2, 2) });
    context.rejects(|| unsafe { ggml_get_rel_pos(context.0, &mut a, i32::MAX, i32::MAX) });
    a.ne = [0, 131_072, 131_072, 1];
    context.rejects(|| unsafe { ggml_win_part(context.0, &mut a, 2) });
    a.ne = [0, i64::MIN, 1, 1];
    context.rejects(|| unsafe { ggml_win_part(context.0, &mut a, -1) });
}

#[test]
fn late_flat_range_failure_does_not_publish_earlier_alias_writes() {
    let context = Context::new(false);
    let a = context.counting([1, 3, 2, 1]);
    let mut shared = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
    let before = shared;
    unsafe {
        let out = ggml_win_part(context.0, a, 2);
        (*a).data = shared.as_mut_ptr().cast();
        (*out).data = shared.as_mut_ptr().add(1).cast();
        (*out).nb = [4, 0, 0, 0];
        assert_ne!(context.compute(out), 0);
        assert!(
            error().contains("exceeds its tensor storage"),
            "{}",
            error()
        );
    }
    assert_eq!(shared, before);
}

#[test]
fn nonempty_zero_window_and_wrong_relative_dtype_fail_without_payload_changes() {
    let context = Context::new(false);
    let a = context.counting([1, 3, 1, 1]);
    unsafe {
        let out = ggml_win_unpart(context.0, a, 1, 1, 0);
        *(*out).data.cast::<u32>() = 0x4242_4242;
        assert_ne!(context.compute(out), 0);
        assert_eq!(*(*out).data.cast::<u32>(), 0x4242_4242);
        let relative = ggml_get_rel_pos(context.0, a, 2, 2);
        ptr::write_bytes((*relative).data.cast::<u8>(), 0x55, 8);
        assert_ne!(context.compute(relative), 0);
        assert_eq!(words(relative, 4, 2), vec![0x5555; 4]);
        assert!(error().contains("F16/BF16"), "{}", error());
    }
}

#[test]
fn unallocated_intermediate_windows_feed_a_later_assembly_without_public_allocation() {
    let context = Context::new(true);
    let mut input = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut source = GgmlTensor {
        type_: 0,
        ne: [1, 3, 2, 1],
        nb: [4, 4, 12, 24],
        data: input.as_mut_ptr().cast(),
        ..GgmlTensor::default()
    };
    let mut output = [-9.0f32; 6];
    unsafe {
        let part = ggml_win_part(context.0, &mut source, 2);
        assert!(!part.is_null(), "{}", error());
        assert!((*part).data.is_null());
        let unpart = ggml_win_unpart(context.0, part, 3, 2, 2);
        assert!(!unpart.is_null(), "{}", error());
        (*unpart).data = output.as_mut_ptr().cast();
        assert_eq!(context.compute(unpart), 0, "{}", error());
        assert!((*part).data.is_null());
    }
    assert_eq!(output, input);
}
