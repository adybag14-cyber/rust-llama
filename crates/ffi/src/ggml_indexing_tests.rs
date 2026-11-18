//! Exact source-observer literals, metadata contracts and checked-domain edges.
//! The local observer is GNU libstdc++14; native GNU/MSVC qualification remains
//! a separate required step. Platform-specific full-sort ties are marked below.
#![cfg(target_pointer_width = "64")]

use super::*;
use crate::GgmlInitParams;
use crate::ggml::*;
use std::ffi::CStr;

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
    fn tensor(&self, kind: i32, ne: [i64; 4]) -> *mut GgmlTensor {
        let pointer = unsafe { ggml_new_tensor(self.0, kind, 4, ne.as_ptr()) };
        assert!(!pointer.is_null(), "{}", error());
        pointer
    }
    fn f32(&self, ne: [i64; 4], values: &[f32]) -> *mut GgmlTensor {
        let pointer = self.tensor(0, ne);
        assert_eq!(ne.iter().product::<i64>() as usize, values.len());
        if !values.is_empty() {
            unsafe {
                ptr::copy_nonoverlapping(
                    values.as_ptr(),
                    (*pointer).data.cast::<f32>(),
                    values.len(),
                );
            }
        }
        pointer
    }
    fn i32(&self, ne: [i64; 4], values: &[i32]) -> *mut GgmlTensor {
        let pointer = self.tensor(26, ne);
        assert_eq!(ne.iter().product::<i64>() as usize, values.len());
        if !values.is_empty() {
            unsafe {
                ptr::copy_nonoverlapping(
                    values.as_ptr(),
                    (*pointer).data.cast::<i32>(),
                    values.len(),
                );
            }
        }
        pointer
    }
    fn compute(&self, pointer: *mut GgmlTensor) -> i32 {
        assert!(!pointer.is_null(), "{}", error());
        unsafe {
            crate::llama_rust_clear_error();
            let graph = ggml_new_graph_custom(self.0, 32, 0);
            assert!(!graph.is_null(), "{}", error());
            ggml_build_forward_expand(graph, pointer);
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
unsafe fn words(pointer: *mut GgmlTensor, count: usize) -> Vec<u32> {
    if count == 0 {
        return Vec::new();
    }
    unsafe { std::slice::from_raw_parts((*pointer).data.cast::<u32>(), count) }.to_vec()
}
fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}
fn sort_platform() -> bool {
    cfg!(target_env = "msvc") || cfg!(all(target_os = "linux", target_env = "gnu"))
}

#[test]
fn sort_constructors_read_only_type_dimensions_and_preserve_raw_enum_words() {
    let context = Context::new(true);
    let mut source = GgmlTensor {
        type_: 24,
        ne: [5, 1, 1, 1],
        nb: [usize::MAX; 4],
        name: [b'x' as _; 64],
        flags: 15,
        ..GgmlTensor::default()
    };
    unsafe {
        let sorted = ggml_argsort(context.0, &mut source, -7);
        assert!(!sorted.is_null(), "{}", error());
        assert_eq!((*sorted).type_, 26);
        assert_eq!((*sorted).ne, [5, 1, 1, 1]);
        assert_eq!((*sorted).nb, [4, 20, 20, 20]);
        assert_eq!((*sorted).op_params[0], -7);
        assert_eq!((*sorted).op, OpCode::ARGSORT.id() as i32);
        assert_eq!((*sorted).src[0], ptr::addr_of_mut!(source));
        assert_eq!((*sorted).flags, 0);
        assert_eq!((*sorted).name, [0; 64]);
        assert!((*sorted).data.is_null());
        assert!((*sorted).view_src.is_null());
        assert!((&(*sorted).src)[1..].iter().all(|p| p.is_null()));
        let negative = ggml_top_k(context.0, &mut source, -2);
        assert!(!negative.is_null(), "{}", error());
        assert_eq!((*negative).ne, [-2, 1, 1, 1]);
        assert_eq!(
            (*negative).nb,
            [4, usize::MAX - 7, usize::MAX - 7, usize::MAX - 7]
        );
        source.ne[0] = i64::from(i32::MAX) + 1;
        let zero = ggml_top_k(context.0, &mut source, 0);
        assert!(!zero.is_null(), "{}", error());
        assert_eq!((*zero).ne, [0, 1, 1, 1]);
        context.rejects(|| ggml_argsort(context.0, &mut source, 0));
    }
    assert_eq!(source.nb, [usize::MAX; 4]);
    assert_eq!(source.flags, 15);
}

#[test]
fn argsort_top_k_allocates_a_full_sort_then_a_strided_alias() {
    if !sort_platform() {
        return;
    }
    let context = Context::new(false);
    let source = context.f32([5, 2, 1, 1], &[1., 5., 3., 4., 2., -2., 0., 8., 7., 6.]);
    unsafe {
        let before = ggml_used_mem(context.0);
        let view = ggml_argsort_top_k(context.0, source, 3);
        assert!(!view.is_null(), "{}", error());
        assert_eq!(ggml_used_mem(context.0) - before, 784);
        let sorted = (*view).src[0];
        assert!(!sorted.is_null());
        assert_eq!((*sorted).op, OpCode::ARGSORT.id() as i32);
        assert_eq!((*sorted).op_params[0], 1);
        assert_eq!((*sorted).src[0], source);
        assert_eq!((*sorted).ne, [5, 2, 1, 1]);
        assert_eq!((*view).view_src, sorted);
        assert_eq!((*view).view_offs, 0);
        assert_eq!((*view).data, (*sorted).data);
        assert_eq!((*view).op, OpCode::VIEW.id() as i32);
        assert_eq!((*view).ne, [3, 2, 1, 1]);
        assert_eq!((*view).nb, [4, 20, 40, 40]);
        assert_eq!(CStr::from_ptr((*view).name.as_ptr()).to_bytes(), b" (view)");
        assert_eq!(context.compute(view), 0, "{}", error());
        assert_eq!(words(sorted, 10), [1, 3, 2, 4, 0, 2, 3, 4, 1, 0]);
        let data = (*view).data.cast::<i32>();
        assert_eq!(
            [
                *data,
                *data.add(1),
                *data.add(2),
                *data.add(5),
                *data.add(6),
                *data.add(7)
            ],
            [1, 3, 2, 2, 3, 4]
        );
    }
}

#[test]
fn full_sort_orders_and_partial_top_k_swap_match_source_literals() {
    if !sort_platform() {
        return;
    }
    let context = Context::new(false);
    let source = context.f32([5, 2, 1, 1], &[1., 5., 3., 4., 2., -2., 0., 8., 7., 6.]);
    unsafe {
        let ascending = ggml_argsort(context.0, source, 0);
        assert_eq!(context.compute(ascending), 0, "{}", error());
        assert_eq!(words(ascending, 10), [0, 4, 2, 3, 1, 0, 1, 4, 3, 2]);
        let descending = ggml_argsort(context.0, source, 1);
        assert_eq!(context.compute(descending), 0, "{}", error());
        assert_eq!(words(descending, 10), [1, 3, 2, 4, 0, 2, 3, 4, 1, 0]);
        let top = ggml_top_k(context.0, source, 3);
        assert_eq!((*top).nb, [4, 12, 24, 24]);
        assert_eq!(context.compute(top), 0, "{}", error());
        assert_eq!(words(top, 6), [3, 1, 2, 3, 2, 4]);
    }
}

#[test]
fn ordering_includes_signed_zero_and_infinities() {
    if !sort_platform() {
        return;
    }
    let context = Context::new(false);
    let source = context.f32(
        [6, 1, 1, 1],
        &[0., -0., f32::INFINITY, f32::NEG_INFINITY, 3., 3.],
    );
    unsafe {
        let sorted = ggml_argsort(context.0, source, 1);
        assert_eq!(context.compute(sorted), 0, "{}", error());
        assert_eq!(words(sorted, 6), [2, 4, 5, 0, 1, 3]);
    }
}

#[test]
#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn full_sort_gnu_partition_ties_are_not_replaced_by_stable_order() {
    let context = Context::new(false);
    let keys: Vec<f32> = (0..40).map(|i| ((i * 7) % 5) as f32).collect();
    let source = context.f32([40, 1, 1, 1], &keys);
    unsafe {
        let sorted = ggml_argsort(context.0, source, 1);
        assert_eq!(context.compute(sorted), 0, "{}", error());
        assert_eq!(
            words(sorted, 40),
            [
                17, 2, 37, 22, 7, 32, 27, 12, 9, 24, 14, 29, 19, 34, 4, 39, 21, 1, 26, 31, 36, 16,
                11, 6, 18, 23, 38, 13, 28, 3, 8, 33, 0, 20, 5, 35, 10, 30, 15, 25
            ]
        );
    }
}

#[test]
fn partial_sort_keeps_native_heap_ties_and_first_pair_swap() {
    if !sort_platform() {
        return;
    }
    let context = Context::new(false);
    let keys: Vec<f32> = (0..40).map(|i| ((i * 7) % 5) as f32).collect();
    let source = context.f32([40, 1, 1, 1], &keys);
    unsafe {
        let top = ggml_top_k(context.0, source, 9);
        assert_eq!(context.compute(top), 0, "{}", error());
        assert_eq!(words(top, 9), [32, 12, 37, 7, 2, 17, 27, 22, 19]);
    }
}

#[test]
fn sort_flattened_rows_ignore_source_nb0_and_both_higher_strides() {
    if !sort_platform() {
        return;
    }
    let context = Context::new(false);
    let source = context.tensor(0, [3, 2, 2, 1]);
    let mut input: [f32; 24] = [
        9., 1., 5., 77., 2., 7., 3., 77., 4., 6., 0., 77., 8., -1., 10., 77., 42., 42., 42., 42.,
        42., 42., 42., 42.,
    ];
    let mut destination = [-9i32; 24];
    unsafe {
        (*source).data = input.as_mut_ptr().cast();
        (*source).nb = [8, 16, 48, 96];
        let sorted = ggml_argsort(context.0, source, 0);
        (*sorted).data = destination.as_mut_ptr().cast();
        (*sorted).nb = [4, 16, 56, 112];
        assert_eq!(context.compute(sorted), 0, "{}", error());
    }
    assert_eq!(
        &destination[..21],
        &[
            1, 2, 0, -9, 0, 2, 1, -9, 2, 0, 1, -9, 1, 0, 2, -9, -9, -9, -9, -9, -9
        ]
    );
}

#[test]
fn empty_sort_skips_dtype_and_order_but_zero_view_keeps_its_full_sort_dependency() {
    let context = Context::new(false);
    unsafe {
        let empty = context.tensor(24, [0, 1, 1, 1]);
        let sorted = ggml_argsort(context.0, empty, -7);
        assert_eq!(context.compute(sorted), 0, "{}", error());
        if sort_platform() {
            let source = context.f32([5, 1, 1, 1], &[1., 5., 3., 4., 2.]);
            let view = ggml_argsort_top_k(context.0, source, 0);
            assert_eq!((*view).ne, [0, 1, 1, 1]);
            assert_eq!(context.compute(view), 0, "{}", error());
            assert_eq!(words((*view).src[0], 5), [1, 3, 2, 4, 0]);
            assert_eq!(
                context.compute(ggml_top_k(context.0, source, 0)),
                0,
                "{}",
                error()
            );
        }
    }
}

#[test]
fn sort_nan_and_overlap_fail_without_publishing_partial_results() {
    let context = Context::new(false);
    unsafe {
        let source = context.f32([3, 1, 1, 1], &[3., f32::NAN, 1.]);
        let sorted = ggml_argsort(context.0, source, 0);
        let mut sentinel = [44i32; 3];
        (*sorted).data = sentinel.as_mut_ptr().cast();
        assert_ne!(context.compute(sorted), 0);
        assert_eq!(sentinel, [44; 3]);
        let source = context.f32([3, 1, 1, 1], &[3., 2., 1.]);
        let top = ggml_top_k(context.0, source, 2);
        (*top).data = (*source).data;
        let original = words(source, 3);
        assert_ne!(context.compute(top), 0);
        assert!(error().contains("sort input/output overlap"));
        assert_eq!(words(source, 3), original);
    }
}

#[test]
fn sort_flattened_bounds_and_typed_row_alignment_are_checked() {
    let context = Context::new(false);
    unsafe {
        let source = context.f32([2, 1, 2, 1], &[4., 3., 2., 1.]);
        (*source).nb = [4, 16, 4, 8];
        let out = ggml_argsort(context.0, source, 0);
        assert_ne!(context.compute(out), 0);
        assert!(error().contains("flattened rows"));
        let source = context.tensor(0, [2, 2, 1, 1]);
        let mut backing = [0u32; 6];
        (*source).data = backing.as_mut_ptr().cast();
        (*source).nb = [4, 9, 18, 18];
        let out = ggml_argsort(context.0, source, 0);
        assert_ne!(context.compute(out), 0);
        assert!(error().contains("unaligned"));
    }
}

#[test]
fn mask_constructor_keeps_optional_slots_and_source_metadata_predicates() {
    let context = Context::new(true);
    let mut mask = GgmlTensor {
        type_: 1,
        ne: [4, 1, 1, 1],
        nb: [2, 8, 8, 8],
        ..GgmlTensor::default()
    };
    let mut top = GgmlTensor {
        type_: 26,
        ne: [1, 2, 1, 1],
        nb: [4, 4, 8, 8],
        ..GgmlTensor::default()
    };
    let mut extra = GgmlTensor {
        type_: 26,
        ne: [2, 2, 1, 1],
        nb: [4, 8, 16, 16],
        ..GgmlTensor::default()
    };
    unsafe {
        let output = ggml_top_k_mask(
            context.0,
            &mut mask,
            &mut top,
            ptr::null_mut(),
            ptr::null_mut(),
            &mut extra,
        );
        assert!(!output.is_null(), "{}", error());
        assert_eq!((*output).ne, [4, 2, 1, 1]);
        assert_eq!((*output).nb, [2, 8, 16, 16]);
        assert_eq!((*output).type_, 1);
        assert_eq!((*output).op, OpCode::TOP_K_MASK.id() as i32);
        assert_eq!(
            (&(*output).src)[..5],
            [
                ptr::addr_of_mut!(mask),
                ptr::addr_of_mut!(top),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::addr_of_mut!(extra)
            ]
        );
        let lowered = crate::ggml_ops::lower(&*output).unwrap();
        assert_eq!(
            lowered.sources,
            [
                ptr::addr_of_mut!(mask),
                ptr::addr_of_mut!(top),
                ptr::addr_of_mut!(extra)
            ]
        );
        mask.ne[1] = 0;
        context.rejects(|| {
            ggml_top_k_mask(
                context.0,
                &mut mask,
                &mut top,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            )
        });
        mask.ne[1] = -1;
        top.ne[1] = i64::MIN;
        context.rejects(|| {
            ggml_top_k_mask(
                context.0,
                &mut mask,
                &mut top,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            )
        });
        mask.ne[1] = 1;
        top.ne[1] = 1;
        mask.nb[0] = 4;
        context.rejects(|| {
            ggml_top_k_mask(
                context.0,
                &mut mask,
                &mut top,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            )
        });
    }
}

#[test]
fn mask_basic_invalid_ids_duplicates_and_no_indices_match_source() {
    let context = Context::new(false);
    let mask = context.f32([5, 1, 1, 1], &[10., 20., 30., 40., 50.]);
    let top = context.i32([5, 1, 1, 1], &[4, 1, -1, 9, 1]);
    unsafe {
        let out = ggml_top_k_mask(
            context.0,
            mask,
            top,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
        );
        assert_eq!(context.compute(out), 0, "{}", error());
        assert_eq!(
            words(out, 5),
            bits(&[
                f32::NEG_INFINITY,
                20.,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
                50.
            ])
        );
        let empty = context.i32([0, 1, 1, 1], &[]);
        let out = ggml_top_k_mask(
            context.0,
            mask,
            empty,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
        );
        assert_eq!(context.compute(out), 0, "{}", error());
        assert_eq!(words(out, 5), [f32::NEG_INFINITY.to_bits(); 5]);
    }
}

#[test]
fn mask_score_blocks_extra_preserve_skip_rules_and_optional_roles() {
    let context = Context::new(false);
    let mask = context.f32([6, 1, 1, 1], &[10., 20., 30., 40., 50., 60.]);
    let top = context.i32([5, 1, 1, 1], &[0, 1, 2, -1, 3]);
    let score = context.f32(
        [4, 1, 1, 1],
        &[1., f32::NEG_INFINITY, f32::NAN, f32::INFINITY],
    );
    let blocks = context.i32([2, 4, 1, 1], &[1, 4, 0, 5, 2, 3, 0, 99]);
    let extra = context.i32([3, 1, 1, 1], &[-1, 5, 2]);
    unsafe {
        let out = ggml_top_k_mask(context.0, mask, top, score, blocks, extra);
        assert_eq!(context.compute(out), 0, "{}", error());
        assert_eq!(
            words(out, 6),
            bits(&[10., 20., 30., f32::NEG_INFINITY, 50., 60.])
        );
    }
}

#[test]
fn mask_broadcasts_each_batch_dimension_using_all_row_strides() {
    let context = Context::new(false);
    let mask = context.f32([3, 1, 2, 1], &[1., 2., 3., 4., 5., 6.]);
    let top = context.i32([2, 2, 2, 1], &[0, 2, 1, 2, 0, 1, 1, 2]);
    unsafe {
        let out = ggml_top_k_mask(
            context.0,
            mask,
            top,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
        );
        assert_eq!(context.compute(out), 0, "{}", error());
        let n = f32::NEG_INFINITY;
        assert_eq!(
            words(out, 12),
            bits(&[1., n, 3., n, 2., 3., 4., 5., n, n, 5., 6.])
        );
    }
}

#[test]
fn mask_f16_copies_raw_half_words_without_nan_or_signed_zero_conversion() {
    let context = Context::new(false);
    let mask = context.tensor(1, [4, 1, 1, 1]);
    let top = context.i32([1, 1, 1, 1], &[2]);
    let extra = context.i32([2, 1, 1, 1], &[1, 3]);
    unsafe {
        ptr::copy_nonoverlapping(
            [0x3c00u16, 0x8000, 0x7e55, 1].as_ptr(),
            (*mask).data.cast(),
            4,
        );
        let out = ggml_top_k_mask(
            context.0,
            mask,
            top,
            ptr::null_mut(),
            ptr::null_mut(),
            extra,
        );
        assert_eq!(context.compute(out), 0, "{}", error());
        assert_eq!(
            std::slice::from_raw_parts((*out).data.cast::<u16>(), 4),
            &[0xfc00, 0x8000, 0x7e55, 1]
        );
    }
}

#[test]
fn shifted_mask_alias_observes_each_prior_fill_and_copy() {
    let context = Context::new(false);
    let mask = context.tensor(0, [3, 1, 1, 1]);
    let top = context.i32([3, 1, 1, 1], &[0, 1, 2]);
    let mut shared = [1.0f32, 2., 3., 99.];
    unsafe {
        let out = ggml_top_k_mask(
            context.0,
            mask,
            top,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
        );
        (*mask).data = shared.as_mut_ptr().cast();
        (*out).data = shared.as_mut_ptr().add(1).cast();
        assert_eq!(context.compute(out), 0, "{}", error());
    }
    assert_eq!(shared, [1., 1., 1., 1.]);
}

#[test]
fn mask_reads_current_aliased_score_words_after_clearing_its_output() {
    let context = Context::new(false);
    let mask = context.f32([3, 1, 1, 1], &[1., 2., 3.]);
    let top = context.i32([3, 1, 1, 1], &[0, 1, 2]);
    let score = context.f32([3, 1, 1, 1], &[1., 1., 1.]);
    unsafe {
        let out = ggml_top_k_mask(
            context.0,
            mask,
            top,
            score,
            ptr::null_mut(),
            ptr::null_mut(),
        );
        (*out).data = (*score).data;
        assert_eq!(context.compute(out), 0, "{}", error());
        assert_eq!(words(out, 3), [f32::NEG_INFINITY.to_bits(); 3]);
    }
}

#[test]
fn individual_mask_memcpy_overlap_rejects_and_rolls_back_the_row_fill() {
    let context = Context::new(false);
    let mask = context.f32([3, 1, 1, 1], &[1., 2., 3.]);
    let top = context.i32([1, 1, 1, 1], &[0]);
    unsafe {
        let out = ggml_top_k_mask(
            context.0,
            mask,
            top,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
        );
        (*out).data = (*mask).data;
        assert_ne!(context.compute(out), 0);
        assert!(error().contains("individual memcpy"));
        assert_eq!(words(mask, 3), bits(&[1., 2., 3.]));
    }
}

#[test]
fn mask_byte_copies_allow_odd_source_row_strides() {
    let context = Context::new(false);
    let mask = context.tensor(0, [2, 2, 1, 1]);
    let top = context.i32([2, 2, 1, 1], &[0, 1, 0, 1]);
    let mut source = [0u8; 18];
    for (offset, value) in [(0, 1.0f32), (4, 2.), (9, 3.), (13, 4.)] {
        source[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    unsafe {
        (*mask).data = source.as_mut_ptr().cast();
        (*mask).nb = [4, 9, 18, 18];
        let out = ggml_top_k_mask(
            context.0,
            mask,
            top,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
        );
        assert_eq!(context.compute(out), 0, "{}", error());
        assert_eq!(words(out, 4), bits(&[1., 2., 3., 4.]));
    }
}

#[test]
fn mask_uses_padded_index_score_extra_and_destination_strides() {
    let context = Context::new(false);
    let mask = context.f32([4, 2, 1, 1], &[1., 2., 3., 4., 5., 6., 7., 8.]);
    let top = context.tensor(26, [2, 2, 1, 1]);
    let score = context.tensor(0, [4, 2, 1, 1]);
    let extra = context.tensor(26, [1, 2, 1, 1]);
    let mut top_data = [0i32, -99, 2, -99, -99, 1, -99, 3, -99, -99];
    let mut scores: [f32; 20] = [
        1.,
        99.,
        f32::NEG_INFINITY,
        99.,
        1.,
        99.,
        1.,
        99.,
        99.,
        99.,
        1.,
        99.,
        1.,
        99.,
        1.,
        99.,
        f32::NEG_INFINITY,
        99.,
        99.,
        99.,
    ];
    let mut extras = [3i32, -99, -99, 0];
    let mut destination = [99.0f32; 12];
    unsafe {
        (*top).data = top_data.as_mut_ptr().cast();
        (*top).nb = [8, 20, 40, 40];
        (*score).data = scores.as_mut_ptr().cast();
        (*score).nb = [8, 40, 80, 80];
        (*extra).data = extras.as_mut_ptr().cast();
        (*extra).nb = [4, 12, 24, 24];
        let out = ggml_top_k_mask(context.0, mask, top, score, ptr::null_mut(), extra);
        (*out).data = destination.as_mut_ptr().cast();
        (*out).nb = [4, 24, 48, 48];
        assert_eq!(context.compute(out), 0, "{}", error());
    }
    assert_eq!(
        &destination[..10],
        &[
            1.,
            f32::NEG_INFINITY,
            3.,
            4.,
            99.,
            99.,
            5.,
            6.,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY
        ]
    );
}
