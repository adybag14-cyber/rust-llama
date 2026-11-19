//! Literal graph/alias regressions for the frozen pointwise constructors.
//!
//! The independent original-library observer is the cross-provider oracle.
//! These examples exercise storage aliases, constructor preconditions and real
//! graph commits using fixed inputs and literal expected results.

use crate::ggml::*;
use crate::ggml_pointwise::*;
use crate::{GgmlContext, GgmlInitParams, GgmlTensor};
use std::ffi::CStr;
use std::ptr;

fn error() -> String {
    // SAFETY: the diagnostic is copied on its owning thread before another call.
    unsafe { CStr::from_ptr(crate::llama_rust_last_error()) }
        .to_str()
        .unwrap()
        .to_owned()
}

fn clear() {
    // SAFETY: this function takes no foreign pointer.
    unsafe { crate::llama_rust_clear_error() }
}

struct Context(*mut GgmlContext);

impl Context {
    fn new(no_alloc: bool) -> Self {
        clear();
        // SAFETY: the null pool requests bounded library-owned storage.
        let p = unsafe {
            ggml_init(GgmlInitParams {
                mem_size: 262_144,
                mem_buffer: ptr::null_mut(),
                no_alloc: u8::from(no_alloc),
            })
        };
        assert!(!p.is_null(), "{}", error());
        Self(p)
    }

    fn tensor(&self, shape: [i64; 4]) -> *mut GgmlTensor {
        // SAFETY: the complete dimensions and owned context are live.
        let p = unsafe { ggml_new_tensor(self.0, 0, 4, shape.as_ptr()) };
        assert!(!p.is_null(), "{}", error());
        p
    }

    fn used(&self) -> usize {
        // SAFETY: this test exclusively owns the live context.
        unsafe { ggml_used_mem(self.0) }
    }

    fn compute(&self, p: *mut GgmlTensor) {
        clear();
        // SAFETY: all descriptors, graph nodes and payloads remain live for the
        // call. Only this test accesses the context and its storage.
        unsafe {
            let graph = ggml_new_graph_custom(self.0, 32, 0);
            assert!(!graph.is_null(), "{}", error());
            ggml_build_forward_expand(graph, p);
            assert_eq!(error(), "");
            assert_eq!(
                ggml_graph_compute_with_ctx(self.0, graph, 1),
                0,
                "{}",
                error()
            );
        }
        assert_eq!(error(), "");
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: release the one owned context after all its borrows end.
        unsafe { ggml_free(self.0) }
    }
}

unsafe fn write_f32(p: *mut GgmlTensor, values: &[f32]) {
    // SAFETY: callers promise a live F32 contiguous tensor of this length.
    unsafe { ptr::copy_nonoverlapping(values.as_ptr(), (*p).data.cast(), values.len()) }
}

unsafe fn read_f32(p: *const GgmlTensor, len: usize) -> Vec<f32> {
    // SAFETY: callers promise a live F32 contiguous tensor of this length.
    unsafe { std::slice::from_raw_parts((*p).data.cast::<f32>(), len) }.to_vec()
}

#[test]
fn inplace_views_flatten_storage_and_retain_immediate_graph_source() {
    let ctx = Context::new(false);
    let base = ctx.tensor([16, 1, 1, 1]);
    // SAFETY: all created descriptors and bytes are owned by this context.
    unsafe {
        write_f32(
            base,
            &[
                91.0, 92.0, -1.0, 2.0, -3.0, 93.0, 94.0, -4.0, 5.0, -6.0, 95.0, 96.0, 97.0, 98.0,
                99.0, 100.0,
            ],
        );
        let view = ggml_view_2d(ctx.0, base, 3, 2, 20, 8);
        assert!(!view.is_null(), "{}", error());
        ggml_set_name(view, c"padded".as_ptr());
        (*view).flags = 3;
        let before = *view;
        let used = ctx.used();
        let out = ggml_abs_inplace(ctx.0, view);
        assert!(!out.is_null(), "{}", error());
        assert_ne!(out, view);
        assert_eq!(ctx.used() - used, 368);
        assert_eq!((*out).view_src, base);
        assert_eq!((*out).view_offs, 8);
        assert_eq!((*out).data, (*view).data);
        assert_eq!((*out).ne, [3, 2, 1, 1]);
        assert_eq!((*out).nb, [4, 20, 40, 40]);
        assert_eq!((*out).op, 92);
        assert_eq!((*out).op_params, [0; 16]);
        assert_eq!((*out).src[0], view);
        assert!((&(*out).src)[1..].iter().all(|p| p.is_null()));
        assert_eq!((*out).flags, 0);
        assert_eq!(
            CStr::from_ptr((*out).name.as_ptr()).to_bytes(),
            b"padded (view)"
        );
        assert_eq!(*view, before);
        assert_eq!(
            read_f32(base, 16),
            [
                91.0, 92.0, -1.0, 2.0, -3.0, 93.0, 94.0, -4.0, 5.0, -6.0, 95.0, 96.0, 97.0, 98.0,
                99.0, 100.0
            ]
        );
        ctx.compute(out);
        assert_eq!(
            read_f32(base, 16),
            [
                91.0, 92.0, 1.0, 2.0, 3.0, 93.0, 94.0, 4.0, 5.0, 6.0, 95.0, 96.0, 97.0, 98.0, 99.0,
                100.0
            ]
        );
    }
}

#[test]
fn inplace_arithmetic_broadcasts_each_row_and_commits_only_when_computed() {
    type Constructor =
        unsafe extern "C" fn(*mut GgmlContext, *mut GgmlTensor, *mut GgmlTensor) -> *mut GgmlTensor;
    let cases: [(Constructor, i32, [f32; 4]); 4] = [
        (ggml_add_inplace, 2, [10.0, 14.0, 20.0, 24.0]),
        (ggml_sub_inplace, 6, [6.0, 10.0, 12.0, 16.0]),
        (ggml_mul_inplace, 7, [16.0, 24.0, 64.0, 80.0]),
        (ggml_div_inplace, 8, [4.0, 6.0, 4.0, 5.0]),
    ];
    for (make, code, expected) in cases {
        let ctx = Context::new(false);
        let a = ctx.tensor([2, 2, 1, 1]);
        let b = ctx.tensor([1, 2, 1, 1]);
        // SAFETY: both tensors have live exclusive contiguous F32 payloads.
        unsafe {
            write_f32(a, &[8.0, 12.0, 16.0, 20.0]);
            write_f32(b, &[2.0, 4.0]);
            let out = make(ctx.0, a, b);
            assert!(!out.is_null(), "{}", error());
            assert_eq!((*out).op, code);
            assert_eq!((&(*out).src)[..2], [a, b]);
            assert_eq!(read_f32(a, 4), [8.0, 12.0, 16.0, 20.0]);
            ctx.compute(out);
            assert_eq!(read_f32(a, 4), expected);
            assert_eq!(read_f32(b, 2), [2.0, 4.0]);
        }
    }
}

#[test]
fn ordinary_and_inplace_rounding_share_results_but_have_distinct_storage() {
    type Constructor = unsafe extern "C" fn(*mut GgmlContext, *mut GgmlTensor) -> *mut GgmlTensor;
    let cases: [(Constructor, Constructor, [f32; 6]); 4] = [
        (
            ggml_floor,
            ggml_floor_inplace,
            [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0],
        ),
        (
            ggml_ceil,
            ggml_ceil_inplace,
            [-2.0, -1.0, -0.0, 1.0, 2.0, 3.0],
        ),
        (
            ggml_round,
            ggml_round_inplace,
            [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0],
        ),
        (
            ggml_trunc,
            ggml_trunc_inplace,
            [-2.0, -1.0, -0.0, 0.0, 1.0, 2.0],
        ),
    ];
    for (plain, inplace, expected) in cases {
        for (make, aliases) in [(plain, false), (inplace, true)] {
            let ctx = Context::new(false);
            let a = ctx.tensor([6, 1, 1, 1]);
            // SAFETY: the context owns both input and result until evaluation ends.
            unsafe {
                write_f32(a, &[-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]);
                let out = make(ctx.0, a);
                assert!(!out.is_null(), "{}", error());
                assert_eq!((*out).data == (*a).data, aliases);
                assert_eq!((*out).view_src.is_null(), !aliases);
                ctx.compute(out);
                let actual = read_f32(out, 6);
                assert_eq!(
                    actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                    expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                );
                if !aliases {
                    assert_eq!(read_f32(a, 6), [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]);
                }
            }
        }
    }
}

#[test]
fn scale_bias_inplace_preserves_both_float_parameter_bits_and_executes() {
    let ctx = Context::new(false);
    let a = ctx.tensor([4, 1, 1, 1]);
    // SAFETY: the test owns a live contiguous F32 payload and graph.
    unsafe {
        write_f32(a, &[-2.0, -1.0, 1.0, 3.0]);
        let out = ggml_scale_bias_inplace(ctx.0, a, -2.0, 0.5);
        assert!(!out.is_null(), "{}", error());
        assert_eq!((*out).op, 32);
        assert_eq!((*out).op_params[0] as u32, 0xc000_0000);
        assert_eq!((*out).op_params[1] as u32, 0x3f00_0000);
        assert_eq!((*out).data, (*a).data);
        ctx.compute(out);
        assert_eq!(read_f32(a, 4), [4.5, 2.5, -1.5, -5.5]);
    }
}

#[test]
fn generic_unary_preserves_raw_parameter_words_without_executing_them() {
    let ctx = Context::new(true);
    let a = ctx.tensor([3, 2, 1, 1]);
    // SAFETY: construction reads descriptors only, including in no-alloc mode.
    unsafe {
        for op in (0..22).chain([22, 31, -1, i32::MIN, i32::MAX]) {
            let ordinary = ggml_unary(ctx.0, a, op);
            let inplace = ggml_unary_inplace(ctx.0, a, op);
            assert!(!ordinary.is_null() && !inplace.is_null(), "{}", error());
            for node in [ordinary, inplace] {
                assert_eq!((*node).op, 92);
                assert_eq!((*node).op_params[0], op);
                assert_eq!((&(*node).op_params)[1..], [0; 15]);
                assert!((*node).data.is_null());
            }
            assert!((*ordinary).view_src.is_null());
            assert_eq!((*inplace).view_src, a);
        }
    }
}

#[test]
fn noncontiguous_rows_fail_before_allocation_for_new_and_existing_unary_scale() {
    let ctx = Context::new(true);
    let base = ctx.tensor([12, 1, 1, 1]);
    // SAFETY: transpose constructs valid metadata with noncontiguous rows.
    unsafe {
        let matrix = ggml_reshape_2d(ctx.0, base, 3, 4);
        let a = ggml_transpose(ctx.0, matrix);
        assert!(!a.is_null(), "{}", error());
        let before = *a;
        let used = ctx.used();
        for make in [ggml_abs, ggml_abs_inplace, ggml_sigmoid, ggml_floor_inplace] {
            clear();
            assert!(make(ctx.0, a).is_null());
            assert!(error().contains("contiguous rows"));
            assert_eq!(ctx.used(), used);
            assert_eq!(*a, before);
        }
        clear();
        assert!(ggml_scale(ctx.0, a, 2.0).is_null());
        assert!(error().contains("contiguous rows"));
        clear();
        assert!(ggml_scale_bias_inplace(ctx.0, a, 2.0, 1.0).is_null());
        assert!(error().contains("contiguous rows"));
        assert_eq!(ctx.used(), used);
        assert_eq!(*a, before);
    }
}

#[test]
fn singleton_row_exception_preserves_unusual_first_stride_for_inplace() {
    let ctx = Context::new(true);
    let base = ctx.tensor([16, 1, 1, 1]);
    // SAFETY: the complete raw metadata has no payload and fits the live base.
    unsafe {
        for stride in [0, 1, 3, 4, 64] {
            let mut a = GgmlTensor {
                type_: 0,
                ne: [1, 2, 1, 1],
                nb: [stride, 4, 8, 8],
                view_src: base,
                ..GgmlTensor::default()
            };
            let out = ggml_abs_inplace(ctx.0, &mut a);
            assert!(!out.is_null(), "{}", error());
            assert_eq!((*out).nb, [stride, 4, 8, 8]);
            assert_eq!((*out).src[0], &mut a as *mut GgmlTensor);
            assert_eq!((*out).view_src, base);
        }
    }
}

#[test]
fn add1_accepts_row_padding_but_rejects_higher_padding_and_nonscalars() {
    let ctx = Context::new(true);
    let base = ctx.tensor([64, 1, 1, 1]);
    let scalar = ctx.tensor([1, 1, 1, 1]);
    let nonscalar = ctx.tensor([2, 1, 1, 1]);
    // SAFETY: every view is a complete descriptor within the owned base span.
    unsafe {
        let padded = ggml_view_2d(ctx.0, base, 3, 2, 20, 0);
        let out = ggml_add1_inplace(ctx.0, padded, scalar);
        assert!(!out.is_null(), "{}", error());
        assert_eq!((*out).op, 4);
        assert_eq!((*out).nb, [4, 20, 40, 40]);
        let higher = ggml_view_3d(ctx.0, base, 3, 2, 2, 20, 64, 0);
        assert!(!higher.is_null(), "{}", error());
        for (a, b) in [(higher, scalar), (padded, nonscalar)] {
            for make in [ggml_add1, ggml_add1_inplace] {
                clear();
                let used = ctx.used();
                assert!(make(ctx.0, a, b).is_null());
                assert!(!error().is_empty());
                assert_eq!(ctx.used(), used);
            }
        }
    }
}

#[test]
fn repeated_inplace_chain_observes_source_order_and_retains_one_storage_owner() {
    let ctx = Context::new(false);
    let a = ctx.tensor([4, 1, 1, 1]);
    // SAFETY: all nodes and their one shared payload remain live and exclusive.
    unsafe {
        write_f32(a, &[-2.0, -1.0, 0.0, 3.0]);
        let square = ggml_sqr_inplace(ctx.0, a);
        let shifted = ggml_scale_bias_inplace(ctx.0, square, 2.0, 1.0);
        let out = ggml_neg_inplace(ctx.0, shifted);
        assert!(!out.is_null(), "{}", error());
        assert_eq!((*out).view_src, a);
        assert_eq!((*out).src[0], shifted);
        assert_eq!(read_f32(a, 4), [-2.0, -1.0, 0.0, 3.0]);
        ctx.compute(out);
        assert_eq!(read_f32(a, 4), [-9.0, -3.0, -1.0, -19.0]);
    }
}

#[test]
fn binary_bad_repeat_and_null_inputs_do_not_allocate_or_mutate() {
    let ctx = Context::new(true);
    let a = ctx.tensor([3, 2, 1, 1]);
    let bad = ctx.tensor([2, 2, 1, 1]);
    // SAFETY: null pointers are intentional checked-boundary probes; nonnull
    // operands are complete live descriptors and remain untouched on failure.
    unsafe {
        let before = *a;
        let used = ctx.used();
        assert!(ggml_add_inplace(ctx.0, a, bad).is_null());
        assert!(!error().is_empty());
        clear();
        assert!(ggml_add_inplace(ctx.0, a, ptr::null_mut()).is_null());
        assert!(!error().is_empty());
        clear();
        assert!(ggml_dup_inplace(ctx.0, ptr::null_mut()).is_null());
        assert!(!error().is_empty());
        clear();
        assert!(ggml_dup_inplace(ptr::null_mut(), a).is_null());
        assert!(!error().is_empty());
        assert_eq!(ctx.used(), used);
        assert_eq!(*a, before);
    }
}

#[test]
fn empty_binary_inputs_follow_the_source_empty_first_repeat_rule() {
    let ctx = Context::new(true);
    let a = ctx.tensor([0, 2, 1, 1]);
    let b = ctx.tensor([7, 0, 3, 1]);
    let nonempty = ctx.tensor([3, 2, 1, 1]);
    // SAFETY: all tensors are complete live descriptors with no payloads.
    unsafe {
        for make in [
            ggml_add_inplace,
            ggml_sub_inplace,
            ggml_mul_inplace,
            ggml_div_inplace,
        ] {
            clear();
            let out = make(ctx.0, a, b);
            assert!(!out.is_null(), "{}", error());
            assert_eq!((*out).ne, [0, 2, 1, 1]);
            assert_eq!((*out).nb, (*a).nb);
            assert_eq!((*out).view_src, a);
            assert_eq!((&(*out).src)[..2], [a, b]);
            assert_eq!(error(), "");
            let used = ctx.used();
            assert!(make(ctx.0, nonempty, b).is_null());
            assert!(!error().is_empty());
            assert_eq!(ctx.used(), used);
        }
    }
}

#[test]
fn unknown_unary_metadata_is_rejected_before_execution_can_commit() {
    for word in [22, 31, -1, i32::MIN, i32::MAX] {
        let ctx = Context::new(false);
        let a = ctx.tensor([1, 1, 1, 1]);
        // SAFETY: all allocated metadata and payloads stay live, and the
        // unrecognized operation is exercised only against the checked port.
        unsafe {
            write_f32(a, &[7.0]);
            let out = ggml_unary_inplace(ctx.0, a, word);
            assert!(!out.is_null(), "{}", error());
            assert_eq!((*out).op_params[0], word);
            let graph = ggml_new_graph_custom(ctx.0, 8, 0);
            assert!(!graph.is_null(), "{}", error());
            ggml_build_forward_expand(graph, out);
            clear();
            assert_ne!(ggml_graph_compute_with_ctx(ctx.0, graph, 1), 0);
            assert!(error().contains("unary operation"));
            assert_eq!(read_f32(a, 1), [7.0]);
        }
    }
}
