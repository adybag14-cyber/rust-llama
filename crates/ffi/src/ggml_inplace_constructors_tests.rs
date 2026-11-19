//! Literal constructor contracts and scalar, single-worker alias regressions.
//! These expectations are derived from frozen source, not native observations.
//! The separate original-provider matrix remains required for qualification.

use super::*;
use crate::GgmlInitParams;
use crate::ggml::*;
use std::ffi::CStr;

fn error() -> String {
    // SAFETY: copy this thread's diagnostic before another ABI call changes it.
    unsafe { CStr::from_ptr(crate::llama_rust_last_error()) }
        .to_string_lossy()
        .into_owned()
}

struct Context(*mut GgmlContext);

impl Context {
    fn new(no_alloc: bool) -> Self {
        // SAFETY: null caller storage requests a bounded, owned context pool.
        let p = unsafe {
            crate::llama_rust_clear_error();
            ggml_init(GgmlInitParams {
                mem_size: 131_072,
                mem_buffer: ptr::null_mut(),
                no_alloc: u8::from(no_alloc),
            })
        };
        assert!(!p.is_null(), "{}", error());
        Self(p)
    }

    fn tensor(&self, kind: i32, shape: [i64; 4]) -> *mut GgmlTensor {
        // SAFETY: the context and all four dimensions are live during the call.
        let p = unsafe { ggml_new_tensor(self.0, kind, 4, shape.as_ptr()) };
        assert!(!p.is_null(), "{}", error());
        p
    }

    fn used(&self) -> usize {
        // SAFETY: this test exclusively owns the live context.
        unsafe { ggml_used_mem(self.0) }
    }

    fn compute(&self, root: *mut GgmlTensor) {
        // SAFETY: every descriptor and backing allocation remains live, and
        // the test grants graph execution exclusive access to all payloads.
        unsafe {
            let graph = ggml_new_graph_custom(self.0, 32, 0);
            assert!(!graph.is_null(), "{}", error());
            ggml_build_forward_expand(graph, root);
            assert!(error().is_empty(), "{}", error());
            assert_eq!(
                ggml_graph_compute_with_ctx(self.0, graph, 1),
                0,
                "{}",
                error()
            );
        }
    }

    fn compute_status(&self, root: *mut GgmlTensor) -> i32 {
        // SAFETY: every supplied descriptor and payload stays live and
        // exclusively available until this test destroys the graph context.
        unsafe {
            crate::llama_rust_clear_error();
            let graph = ggml_new_graph_custom(self.0, 32, 0);
            assert!(!graph.is_null(), "{}", error());
            ggml_build_forward_expand(graph, root);
            assert!(error().is_empty(), "{}", error());
            ggml_graph_compute_with_ctx(self.0, graph, 1)
        }
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: no descriptor or payload is used after its owner is freed.
        unsafe { ggml_free(self.0) }
    }
}

unsafe fn put_f32(p: *mut GgmlTensor, values: &[f32]) {
    // SAFETY: each caller supplies a live, aligned context allocation large
    // enough for these disjoint source words.
    unsafe { ptr::copy_nonoverlapping(values.as_ptr(), (*p).data.cast::<f32>(), values.len()) };
}

unsafe fn get_f32(p: *mut GgmlTensor, count: usize) -> Vec<f32> {
    // SAFETY: callers bound this read to the live allocation's actual length.
    unsafe { std::slice::from_raw_parts((*p).data.cast::<f32>(), count).to_vec() }
}

unsafe fn view(
    base: *mut GgmlTensor,
    shape: [i64; 4],
    strides: [usize; 4],
    offset: usize,
) -> Box<GgmlTensor> {
    // SAFETY: each nonempty view's offset/span is inside the caller's actual
    // allocation; no payload is accessed while constructing the descriptor.
    let a = unsafe { &*base };
    Box::new(GgmlTensor {
        type_: a.type_,
        ne: shape,
        nb: strides,
        op: OpCode::VIEW.id() as i32,
        op_params: {
            let mut words = [0; 16];
            let bytes = offset.to_le_bytes();
            for (word, part) in words.iter_mut().zip(bytes.as_chunks::<4>().0) {
                *word = i32::from_le_bytes(*part);
            }
            words
        },
        src: {
            let mut sources = [ptr::null_mut(); 10];
            sources[0] = base;
            sources
        },
        view_src: base,
        view_offs: offset,
        data: a.data.cast::<u8>().wrapping_add(offset).cast(),
        ..GgmlTensor::default()
    })
}

unsafe fn constructor(
    ctx: &Context,
    a: *mut GgmlTensor,
    b: *mut GgmlTensor,
    strides: [usize; 3],
    offset: usize,
    accumulate: bool,
) -> *mut GgmlTensor {
    // SAFETY: forwarded descriptors and context have the helper's live-owner
    // contract; the chosen constructor reads no payload.
    let result = unsafe {
        if accumulate {
            ggml_acc_inplace(ctx.0, a, b, strides[0], strides[1], strides[2], offset)
        } else {
            ggml_set_inplace(ctx.0, a, b, strides[0], strides[1], strides[2], offset)
        }
    };
    assert!(!result.is_null(), "{}", error());
    result
}

#[test]
fn constructors_preserve_raw_words_aliases_and_source_order_without_payload_access() {
    for no_alloc in [false, true] {
        let ctx = Context::new(no_alloc);
        let a = ctx.tensor(0, [4, 2, 1, 1]);
        let b = ctx.tensor(0, [2, 1, 1, 1]);
        // SAFETY: metadata and optional payloads belong to this context.
        unsafe {
            (*a).flags = 15;
            (*a).op_params = [-1; 16];
            (&mut *a).name[..5].copy_from_slice(&[b'b' as _, b'a' as _, b's' as _, b'e' as _, 0]);
            (*b).nb = [13, 0, usize::MAX, 1];
            (*b).name = [b'x' as _; 64];
            let before_a = *a;
            let before_b = *b;
            for accumulate in [false, true] {
                let used = ctx.used();
                let r = constructor(
                    &ctx,
                    a,
                    b,
                    [usize::MAX, 1usize << 31, 7],
                    (1 << 30) - 1,
                    accumulate,
                );
                let result = &*r;
                assert_eq!(result.type_, 0);
                assert_eq!(result.ne, before_a.ne);
                assert_eq!(result.nb, before_a.nb);
                assert_eq!(result.op, if accumulate { 5 } else { 33 });
                assert_eq!(&result.op_params[..5], &[-1, i32::MIN, 7, (1 << 30) - 1, 1]);
                assert!(result.op_params[5..].iter().all(|&word| word == 0));
                assert_eq!(&result.src[..2], &[a, b]);
                assert!(result.src[2..].iter().all(|p| p.is_null()));
                assert_eq!(result.flags, 0);
                assert_eq!(result.view_src, a);
                assert_eq!(result.view_offs, 0);
                assert_eq!(result.data, before_a.data);
                assert_eq!(
                    CStr::from_ptr(result.name.as_ptr()).to_bytes(),
                    b"base (view)"
                );
                assert_eq!(ctx.used() - used, 368);
                assert_eq!(*a, before_a);
                assert_eq!(*b, before_b);
            }
        }
    }
}

#[test]
fn set_metadata_accepts_original_types_strides_and_opaque_contribution_type() {
    for no_alloc in [false, true] {
        let ctx = Context::new(no_alloc);
        let mut b = GgmlTensor {
            type_: i32::MAX,
            ne: [1; 4],
            nb: [usize::MAX; 4],
            name: [b'x' as _; 64],
            ..GgmlTensor::default()
        };
        let mut sources: Vec<Box<GgmlTensor>> = [
            (0, [2, 2, 1, 1], [4, 16, 32, 32]),
            (1, [4, 1, 1, 1], [2, 8, 8, 8]),
            (2, [32, 1, 1, 1], [18, 18, 18, 18]),
            (26, [4, 1, 1, 1], [4, 16, 16, 16]),
        ]
        .into_iter()
        .map(|(type_, ne, nb)| {
            Box::new(GgmlTensor {
                type_,
                ne,
                nb,
                ..GgmlTensor::default()
            })
        })
        .collect();
        for a in &mut sources {
            let before = **a;
            // SAFETY: live metadata with null payloads is not executed.
            unsafe {
                let r = ggml_set_inplace(ctx.0, &mut **a, &mut b, 1, usize::MAX, 3, 0);
                assert!(!r.is_null(), "{}", error());
                let result = &*r;
                assert_eq!(result.type_, before.type_);
                assert_eq!(result.ne, before.ne);
                assert_eq!(result.nb, before.nb);
                assert_eq!(&result.op_params[..5], &[1, -1, 3, 0, 1]);
                assert!(result.data.is_null());
                assert_eq!(result.view_src, ptr::from_mut(&mut **a));
            }
            assert_eq!(**a, before);
        }
        drop(ctx);
    }
}

#[test]
fn source_defined_negative_counts_remain_constructor_metadata() {
    let ctx = Context::new(true);
    let mut a = GgmlTensor {
        type_: 0,
        ne: [-2, 1, 1, 1],
        nb: [4, usize::MAX - 7, usize::MAX - 7, usize::MAX - 7],
        ..GgmlTensor::default()
    };
    let mut b = GgmlTensor {
        type_: 0,
        ne: [-3, 1, 1, 1],
        ..GgmlTensor::default()
    };
    // SAFETY: source-defined metadata only; no negative geometry is executed.
    unsafe {
        for accumulate in [false, true] {
            let r = constructor(&ctx, &mut a, &mut b, [0; 3], 0, accumulate);
            assert_eq!((*r).ne, [-2, 1, 1, 1]);
            assert_eq!((*r).nb, a.nb);
            assert!((*r).data.is_null());
        }
        let r = ggml_soft_max_inplace(ctx.0, &mut a);
        assert!(!r.is_null(), "{}", error());
        assert_eq!((*r).ne, [-2, 1, 1, 1]);
        assert!((*r).data.is_null());
    }
    drop(ctx);
}

#[test]
fn softmax_metadata_retains_types_singleton_strides_and_literal_parameters() {
    let ctx = Context::new(true);
    let mut sources: Vec<Box<GgmlTensor>> =
        [(0, 4, 4, 16), (1, 4, 2, 8), (2, 32, 18, 18), (26, 4, 4, 16)]
            .into_iter()
            .map(|(kind, width, scalar, row)| {
                Box::new(GgmlTensor {
                    type_: kind,
                    ne: [width, 1, 1, 1],
                    nb: [scalar, row, usize::MAX, 0],
                    flags: 15,
                    ..GgmlTensor::default()
                })
            })
            .collect();
    for a in &mut sources {
        let before = **a;
        // SAFETY: only live descriptor metadata is read; payload stays null.
        unsafe {
            let r = ggml_soft_max_inplace(ctx.0, &mut **a);
            assert!(!r.is_null(), "{}", error());
            let result = &*r;
            assert_eq!(result.op, 46);
            assert_eq!(result.type_, before.type_);
            assert_eq!(result.ne, before.ne);
            assert_eq!(result.nb, before.nb);
            assert_eq!(&result.op_params[..2], &[0x3f80_0000, 0]);
            assert!(result.op_params[2..].iter().all(|&v| v == 0));
            assert_eq!(result.src[0], ptr::from_mut(&mut **a));
            assert!(result.src[1..].iter().all(|p| p.is_null()));
            assert_eq!(result.flags, 0);
            assert!(result.data.is_null());
        }
        assert_eq!(**a, before);
    }
    drop(ctx);
}

#[test]
fn constructor_errors_leave_source_descriptors_and_pool_unchanged() {
    let ctx = Context::new(true);
    let a = ctx.tensor(0, [2, 1, 1, 1]);
    let b = ctx.tensor(0, [3, 1, 1, 1]);
    // SAFETY: error cases mutate only these live test-owned descriptors.
    unsafe {
        let before_a = *a;
        let before_b = *b;
        let used = ctx.used();
        assert!(ggml_set_inplace(ctx.0, a, b, 4, 4, 4, 0).is_null());
        assert_eq!(*a, before_a);
        assert_eq!(*b, before_b);
        assert_eq!(ctx.used(), used);
        (*b).ne = [1; 4];
        assert!(ggml_acc_inplace(ctx.0, a, b, 4, 4, 4, 1 << 30).is_null());
        assert_eq!(ctx.used(), used);
        (*b).type_ = 26;
        assert!(ggml_acc_inplace(ctx.0, a, b, 4, 4, 4, 0).is_null());
        assert_eq!(ctx.used(), used);
        (*a).nb[0] = 8;
        assert!(ggml_soft_max_inplace(ctx.0, a).is_null());
        assert_eq!(ctx.used(), used);
        (*a).nb[0] = 4;
        (*a).ne = [i64::MAX, 2, 1, 1];
        assert!(ggml_set_inplace(ctx.0, a, b, 4, 4, 4, 0).is_null());
        assert_eq!(ctx.used(), used);
    }
}

#[test]
fn view_construction_flattens_exactly_one_level_and_retains_immediate_source() {
    let ctx = Context::new(false);
    let base = ctx.tensor(0, [12, 1, 1, 1]);
    // SAFETY: all view spans are contained in the same live allocation.
    let mut middle = unsafe { view(base, [8, 1, 1, 1], [4, 32, 32, 32], 16) };
    let mut source = unsafe { view(&mut *middle, [4, 1, 1, 1], [4, 16, 16, 16], 8) };
    let b = ctx.tensor(0, [1; 4]);
    // SAFETY: all descriptors and the base allocation remain live together.
    unsafe {
        for which in 0..3 {
            let r = if which == 2 {
                ggml_soft_max_inplace(ctx.0, &mut *source)
            } else {
                constructor(&ctx, &mut *source, b, [4, 4, 4], 0, which == 0)
            };
            assert!(!r.is_null(), "{}", error());
            let result = &*r;
            assert_eq!(result.src[0], ptr::from_mut(&mut *source));
            assert_eq!(result.view_src, ptr::from_mut(&mut *middle));
            assert_eq!(result.view_offs, 8);
            assert_eq!(
                result.data,
                (*base).data.cast::<u8>().wrapping_add(24).cast()
            );
        }
    }
    drop(ctx);
}

#[test]
fn canonical_forward_source_alias_reads_prior_row_writes_for_acc_and_set() {
    for (accumulate, expected) in [(false, [1.0, 1.0, 1.0, 4.0]), (true, [1.0, 3.0, 6.0, 4.0])] {
        let ctx = Context::new(false);
        let a = ctx.tensor(0, [4, 1, 1, 1]);
        // SAFETY: this view and its update each stay within four allocated F32s.
        unsafe {
            put_f32(a, &[1.0, 2.0, 3.0, 4.0]);
            let mut b = view(a, [1, 2, 1, 1], [4, 4, 8, 8], 0);
            let r = constructor(&ctx, a, &mut *b, [4, 8, 8], 4, accumulate);
            ctx.compute(r);
            assert_eq!(get_f32(a, 4), expected);
            assert_eq!(get_f32(r, 4), expected);
            drop(ctx);
        }
    }
}

#[test]
fn physically_overlapping_foreign_descriptors_share_ordered_storage() {
    for (accumulate, expected) in [(false, [1.0, 1.0, 1.0, 4.0]), (true, [1.0, 3.0, 6.0, 4.0])] {
        let ctx = Context::new(false);
        let a = ctx.tensor(0, [4, 1, 1, 1]);
        // SAFETY: the independent descriptor names the same actual allocation;
        // it is live until the context and graph are destroyed.
        unsafe {
            put_f32(a, &[1.0, 2.0, 3.0, 4.0]);
            let mut b = GgmlTensor {
                type_: 0,
                ne: [1, 2, 1, 1],
                nb: [4, 4, 8, 8],
                data: (*a).data,
                ..GgmlTensor::default()
            };
            let r = constructor(&ctx, a, &mut b, [4, 8, 8], 4, accumulate);
            ctx.compute(r);
            assert_eq!(get_f32(a, 4), expected);
            drop(ctx);
        }
    }
}

#[test]
fn repeated_destination_and_contribution_read_the_evolving_acc_value() {
    let ctx = Context::new(false);
    let a = ctx.tensor(0, [4, 1, 1, 1]);
    // SAFETY: both one-element rows reference the same in-bounds F32 word.
    unsafe {
        put_f32(a, &[10.0, 20.0, 30.0, 40.0]);
        let mut b = view(a, [1, 2, 1, 1], [4, 0, 0, 0], 0);
        let r = constructor(&ctx, a, &mut *b, [0; 3], 0, true);
        ctx.compute(r);
        assert_eq!(get_f32(a, 4), [40.0, 20.0, 30.0, 40.0]);
        drop(ctx);
    }
}

#[test]
fn independent_contributions_keep_repeated_destination_semantics() {
    for (accumulate, expected) in [
        (false, [3.0, 20.0, 30.0, 40.0]),
        (true, [15.0, 20.0, 30.0, 40.0]),
    ] {
        let ctx = Context::new(false);
        let a = ctx.tensor(0, [4, 1, 1, 1]);
        let b = ctx.tensor(0, [1, 2, 1, 1]);
        // SAFETY: the two context allocations are independent and live.
        unsafe {
            put_f32(a, &[10.0, 20.0, 30.0, 40.0]);
            put_f32(b, &[2.0, 3.0]);
            let r = constructor(&ctx, a, b, [0; 3], 0, accumulate);
            ctx.compute(r);
            assert_eq!(get_f32(a, 4), expected);
            assert_eq!(get_f32(b, 2), [2.0, 3.0]);
        }
    }
}

#[test]
fn positive_contribution_offset_preserves_forward_dependencies() {
    for (accumulate, expected) in [
        (false, [1.0, 2.0, 2.0, 2.0, 2.0]),
        (true, [1.0, 2.0, 5.0, 9.0, 14.0]),
    ] {
        let ctx = Context::new(false);
        let a = ctx.tensor(0, [5, 1, 1, 1]);
        // SAFETY: contribution and destination spans fit the five-word base.
        unsafe {
            put_f32(a, &[1.0, 2.0, 3.0, 4.0, 5.0]);
            let mut b = view(a, [1, 3, 1, 1], [4, 4, 12, 12], 4);
            let r = constructor(&ctx, a, &mut *b, [4, 12, 12], 8, accumulate);
            ctx.compute(r);
            assert_eq!(get_f32(a, 5), expected);
            drop(ctx);
        }
    }
}

#[test]
fn negative_contribution_offset_keeps_outside_bytes_and_rereads_inside_bytes() {
    for (accumulate, expected) in [
        (false, [1.0, 2.0, 1.0, 2.0, 1.0, 6.0]),
        (true, [1.0, 2.0, 4.0, 6.0, 9.0, 6.0]),
    ] {
        let ctx = Context::new(false);
        let leaf = ctx.tensor(0, [6, 1, 1, 1]);
        // SAFETY: both views and every update are inside the six-word leaf.
        unsafe {
            put_f32(leaf, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
            let mut a = view(leaf, [4, 1, 1, 1], [4, 16, 16, 16], 4);
            let mut b = view(leaf, [1, 3, 1, 1], [4, 4, 12, 12], 0);
            let r = constructor(&ctx, &mut *a, &mut *b, [4, 12, 12], 4, accumulate);
            ctx.compute(r);
            assert_eq!(get_f32(leaf, 6), expected);
            drop(ctx);
        }
    }
}

#[test]
fn contribution_tail_outside_destination_uses_its_preserved_snapshot() {
    for (accumulate, expected) in [
        (false, [3.0, 4.0, 5.0, 6.0, 5.0, 6.0]),
        (true, [4.0, 6.0, 8.0, 10.0, 5.0, 6.0]),
    ] {
        let ctx = Context::new(false);
        let leaf = ctx.tensor(0, [6, 1, 1, 1]);
        // SAFETY: contribution extends past a but stays inside the live leaf.
        unsafe {
            put_f32(leaf, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
            let mut a = view(leaf, [4, 1, 1, 1], [4, 16, 16, 16], 0);
            let mut b = view(leaf, [1, 4, 1, 1], [4, 4, 16, 16], 8);
            let r = constructor(&ctx, &mut *a, &mut *b, [4, 16, 16], 0, accumulate);
            ctx.compute(r);
            assert_eq!(get_f32(leaf, 6), expected);
            drop(ctx);
        }
    }
}

#[test]
fn within_row_scalar_overlap_is_ordered_for_f32_acc_and_set() {
    for (accumulate, expected) in [
        (false, [1.0, 1.0, 1.0, 1.0, 1.0, 6.0]),
        (true, [1.0, 3.0, 6.0, 10.0, 15.0, 6.0]),
    ] {
        let ctx = Context::new(false);
        let a = ctx.tensor(0, [6, 1, 1, 1]);
        // SAFETY: width four uses the frozen ACC scalar remainder even with
        // AVX2 enabled, and all source/destination words are in bounds.
        unsafe {
            put_f32(a, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
            let mut b = view(a, [4, 1, 1, 1], [4, 16, 16, 16], 0);
            let r = constructor(&ctx, a, &mut *b, [16, 16, 16], 4, accumulate);
            ctx.compute(r);
            assert_eq!(get_f32(a, 6), expected);
            drop(ctx);
        }
    }
}

#[test]
fn padded_contribution_rows_use_physical_offsets_for_alias_reads() {
    for (accumulate, expected) in [
        (false, [1.0, 2.0, 1.0, 1.0, 5.0, 6.0]),
        (true, [1.0, 2.0, 4.0, 8.0, 10.0, 6.0]),
    ] {
        let ctx = Context::new(false);
        let a = ctx.tensor(0, [6, 1, 1, 1]);
        // SAFETY: the contribution's padded five-word physical span and the
        // three destination words stay inside a's initialized six-word span.
        unsafe {
            put_f32(a, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
            let mut b = view(a, [1, 3, 1, 1], [4, 8, 24, 24], 0);
            let r = constructor(&ctx, a, &mut *b, [4, 12, 12], 8, accumulate);
            ctx.compute(r);
            assert_eq!(get_f32(a, 6), expected);
            drop(ctx);
        }
    }
}

#[test]
fn i32_set_preserves_raw_words_and_forward_alias_order() {
    let ctx = Context::new(false);
    let a = ctx.tensor(26, [6, 1, 1, 1]);
    let words = [i32::MIN, i32::MAX, -1, 0, 17, -23];
    // SAFETY: six aligned I32 words fit a; no floating interpretation occurs.
    unsafe {
        ptr::copy_nonoverlapping(words.as_ptr(), (*a).data.cast::<i32>(), words.len());
        let mut b = view(a, [4, 1, 1, 1], [4, 16, 16, 16], 0);
        let r = constructor(&ctx, a, &mut *b, [16, 16, 16], 4, false);
        ctx.compute(r);
        let result = std::slice::from_raw_parts((*a).data.cast::<i32>(), 6);
        assert_eq!(
            result,
            &[i32::MIN, i32::MIN, i32::MIN, i32::MIN, i32::MIN, -23]
        );
        drop(ctx);
    }
}

#[test]
fn softmax_inplace_writes_only_its_contiguous_view_and_is_visible_to_later_nodes() {
    let ctx = Context::new(false);
    let leaf = ctx.tensor(0, [6, 1, 1, 1]);
    // SAFETY: both two-element rows and guard words are in the live leaf.
    unsafe {
        put_f32(leaf, &[99.0, 0.0, 0.0, 2.0, 2.0, 88.0]);
        let mut a = view(leaf, [2, 2, 1, 1], [4, 8, 16, 16], 4);
        let r = ggml_soft_max_inplace(ctx.0, &mut *a);
        assert!(!r.is_null(), "{}", error());
        let sum = ggml_sum(ctx.0, r);
        assert!(!sum.is_null(), "{}", error());
        ctx.compute(sum);
        assert_eq!(get_f32(leaf, 6), [99.0, 0.5, 0.5, 0.5, 0.5, 88.0]);
        assert_eq!(get_f32(sum, 1), [2.0]);
        drop(ctx);
    }
}

#[test]
fn softmax_inplace_keeps_the_existing_defined_negative_infinity_case() {
    let ctx = Context::new(false);
    let a = ctx.tensor(0, [2, 1, 1, 1]);
    // SAFETY: the finite-normalized row occupies its live two-word allocation.
    unsafe {
        put_f32(a, &[0.0, f32::NEG_INFINITY]);
        let r = ggml_soft_max_inplace(ctx.0, a);
        assert!(!r.is_null(), "{}", error());
        ctx.compute(r);
        assert_eq!(get_f32(a, 2), [1.0, 0.0]);
    }
}

#[test]
fn empty_acc_output_skips_unused_raw_update_words() {
    for no_alloc in [false, true] {
        let ctx = Context::new(no_alloc);
        let a = ctx.tensor(0, [0, 1, 1, 1]);
        let b = ctx.tensor(0, [0, 1, 1, 1]);
        // SAFETY: the empty graph has no payload accesses. These constructor
        // words would be rejected by lowering if the output were nonempty.
        unsafe {
            // Name leaves before taking complete descriptor snapshots.
            ggml_set_name(a, c"base".as_ptr());
            ggml_set_name(b, c"contribution".as_ptr());
            let before_a = *a;
            let before_b = *b;
            let r = constructor(&ctx, a, b, [usize::MAX; 3], (1 << 30) - 1, true);
            assert_eq!(ctx.compute_status(r), 0, "{}", error());
            assert_eq!(*a, before_a);
            assert_eq!(*b, before_b);
        }
    }
}

#[test]
fn empty_set_and_softmax_outputs_skip_execution_only_type_and_parameter_checks() {
    for kind in [1, 2, 26, 30] {
        let ctx = Context::new(false);
        let a = ctx.tensor(kind, [0, 1, 1, 1]);
        let b = ctx.tensor(0, [0, 1, 1, 1]);
        // SAFETY: frozen dispatch skips empty results before CPU type dispatch;
        // all descriptors remain valid to the existing memory-plan admission.
        unsafe {
            // Name leaves before taking the complete descriptor snapshot.
            ggml_set_name(a, c"base".as_ptr());
            ggml_set_name(b, c"contribution".as_ptr());
            let before_a = *a;
            let r = constructor(&ctx, a, b, [usize::MAX; 3], (1 << 30) - 1, false);
            assert_eq!(ctx.compute_status(r), 0, "{}", error());
            let r = ggml_soft_max_inplace(ctx.0, a);
            assert!(!r.is_null(), "{}", error());
            assert_eq!(ctx.compute_status(r), 0, "{}", error());
            assert_eq!(*a, before_a);
        }
    }
}

#[test]
fn empty_acc_contribution_requires_its_final_index_strictly_inside_nonempty_base() {
    for (offset, success) in [(12, true), (16, false)] {
        let ctx = Context::new(false);
        let a = ctx.tensor(0, [4, 1, 1, 1]);
        let b = ctx.tensor(0, [0, 1, 1, 1]);
        // SAFETY: source words are initialized; the empty contribution reads
        // nothing. The equal-endpoint error occurs before any publication.
        unsafe {
            put_f32(a, &[1.0, 2.0, 3.0, 4.0]);
            let r = constructor(&ctx, a, b, [0; 3], offset, true);
            assert_eq!(ctx.compute_status(r) == 0, success, "{}", error());
            assert_eq!(get_f32(a, 4), [1.0, 2.0, 3.0, 4.0]);
        }
    }
}

#[test]
fn empty_contribution_still_uses_other_axes_and_set_accepts_the_equal_endpoint() {
    for (accumulate, stride, success) in [
        (true, 4, true),
        (true, 8, false),
        (false, 8, true),
        (false, 12, false),
    ] {
        let ctx = Context::new(false);
        let a = ctx.tensor(0, [4, 1, 1, 1]);
        let b = ctx.tensor(0, [0, 3, 1, 1]);
        // SAFETY: there are no scalar reads or writes, but the frozen kernels
        // check 2*target_row_stride even when the first extent is zero.
        unsafe {
            put_f32(a, &[1.0, 2.0, 3.0, 4.0]);
            let r = constructor(&ctx, a, b, [stride, 0, 0], 0, accumulate);
            assert_eq!(ctx.compute_status(r) == 0, success, "{}", error());
            assert_eq!(get_f32(a, 4), [1.0, 2.0, 3.0, 4.0]);
        }
    }
}

#[test]
fn empty_row_count_still_checks_the_first_axis_maximum() {
    for (accumulate, success) in [(false, true), (true, false)] {
        let ctx = Context::new(false);
        let a = ctx.tensor(0, [4, 1, 1, 1]);
        let b = ctx.tensor(0, [2, 0, 1, 1]);
        // SAFETY: zero rows means no pointer arithmetic in the original row
        // loop; its earlier last-index check remains offset12 + scalar4.
        unsafe {
            put_f32(a, &[1.0, 2.0, 3.0, 4.0]);
            let r = constructor(&ctx, a, b, [8, 0, 0], 12, accumulate);
            assert_eq!(ctx.compute_status(r) == 0, success, "{}", error());
            assert_eq!(get_f32(a, 4), [1.0, 2.0, 3.0, 4.0]);
        }
    }
}

#[cfg(target_pointer_width = "64")]
#[test]
fn empty_contribution_bound_preserves_defined_size_t_wrap_without_payload_access() {
    for (extent, offset) in [(1_i64 << 62, 4), ((1_i64 << 62) - 6, 28)] {
        for accumulate in [false, true] {
            let ctx = Context::new(false);
            let a = ctx.tensor(0, [4, 1, 1, 1]);
            let mut guard = 123.0_f32;
            let mut b = GgmlTensor {
                type_: 0,
                ne: [0, extent, 1, 1],
                nb: [4, 0, 0, 0],
                data: ptr::from_mut(&mut guard).cast(),
                ..GgmlTensor::default()
            };
            // SAFETY: the original I32 row count is respectively0 or-6, so
            // no row pointer is formed; (extent-1)*4+offset wraps to0. The
            // second offset exceeds the base span but accesses no payload.
            unsafe {
                put_f32(a, &[1.0, 2.0, 3.0, 4.0]);
                let r = constructor(&ctx, a, &mut b, [4, 0, 0], offset, accumulate);
                assert_eq!(ctx.compute_status(r), 0, "{}", error());
                assert_eq!(get_f32(a, 4), [1.0, 2.0, 3.0, 4.0]);
                assert_eq!(guard, 123.0);
            }
            drop(ctx);
        }
    }
}

#[cfg(target_pointer_width = "64")]
#[test]
fn set_narrows_empty_maximum_to_i32_before_unsigned_comparison() {
    for (accumulate, success) in [(false, true), (true, false)] {
        let ctx = Context::new(false);
        let a = ctx.tensor(0, [4, 1, 1, 1]);
        let mut guard = 123.0_f32;
        let mut b = GgmlTensor {
            type_: 0,
            ne: [0, (1_i64 << 32) + 2, 1, 1],
            nb: [4, 0, 0, 0],
            data: ptr::from_mut(&mut guard).cast(),
            ..GgmlTensor::default()
        };
        // SAFETY: the original row count narrows to2 and each row has width0;
        // the live contribution guard and target pointers remain in bounds.
        // SET's maximum narrows to1 (last byte4); ACC retains I64 (17179869188).
        unsafe {
            put_f32(a, &[1.0, 2.0, 3.0, 4.0]);
            let r = constructor(&ctx, a, &mut b, [4, 0, 0], 0, accumulate);
            assert_eq!(ctx.compute_status(r) == 0, success, "{}", error());
            assert_eq!(get_f32(a, 4), [1.0, 2.0, 3.0, 4.0]);
            assert_eq!(guard, 123.0);
        }
        drop(ctx);
    }
}

#[test]
fn zero_row_contributions_preserve_raw_bound_arithmetic_without_forming_addresses() {
    // Every case has ne[1] == 0. The frozen signed row-count product is zero,
    // so none can reach row pointer arithmetic or a scalar load/store.
    // Expected statuses are literal evaluations of ops.cpp's two assertions.
    let cases = [
        ([1, 0, 1, 1], [0, 0, 0], 16, false, true),
        ([1, 0, 1, 1], [0, 0, 0], 12, true, true),
        ([1, 0, 2, 1], [0, 32, 0], 0, false, false),
        // Raw -4 is size_t(-4). ACC32 promotes the product to I64 and
        // obtains 4294967296; ACC64 and SET wrap the sum 4 + size_t(-4).
        (
            [2, 0, 2, 1],
            [0, 0xffff_fffc, 0],
            0,
            usize::BITS == 64,
            true,
        ),
        ([1, 0, 1, 1], [usize::MAX, 0, 0], 0, true, true),
        ([2, 0, 2, 1], [0, 1, 0], 0, true, true),
        ([1, 0, 1, 1], [0, 0, 0], 1, true, true),
    ];
    for (shape, strides, offset, acc_success, set_success) in cases {
        for (kind, accumulate, success) in [
            (0, true, acc_success),
            (0, false, set_success),
            (26, false, set_success),
        ] {
            let ctx = Context::new(false);
            let a = ctx.tensor(kind, [4, 1, 1, 1]);
            let mut b = GgmlTensor {
                type_: kind,
                ne: shape,
                nb: [4, 0, 0, 0],
                ..GgmlTensor::default()
            };
            let words = [0x3f80_0000_u32, 0x4000_0000, 0x4040_0000, 0x4080_0000];
            // SAFETY: the four output words are allocated and initialized.
            // b has no rows and needs no payload, even in the original kernel.
            unsafe {
                // Name leaves before taking the complete descriptor snapshot.
                ggml_set_name(a, c"base".as_ptr());
                ggml_set_name(&mut b, c"contribution".as_ptr());
                let before_b = b;
                ptr::copy_nonoverlapping(words.as_ptr(), (*a).data.cast::<u32>(), words.len());
                let r = constructor(&ctx, a, &mut b, strides, offset, accumulate);
                assert_eq!(
                    &(&(*r).op_params)[..3],
                    &strides.map(|stride| stride as i32)
                );
                assert_eq!(
                    ctx.compute_status(r) == 0,
                    success,
                    "kind={kind} accumulate={accumulate} shape={shape:?} strides={strides:?} offset={offset}: {}",
                    error()
                );
                assert_eq!(
                    std::slice::from_raw_parts((*a).data.cast::<u32>(), 4),
                    &words
                );
                assert_eq!(b, before_b);
            }
        }
    }
}

#[cfg(target_pointer_width = "64")]
#[test]
fn empty_contributions_keep_set_index_narrowing_and_reject_original_signed_row_overflow() {
    let cases = [
        // ACC sees 2^32 * 4; SET's I32 maximum is zero. The row count is
        // zero before the large dimension is multiplied, so both are defined.
        ([1, 0, (1_i64 << 32) + 1, 1], [0, 4, 0], false, true),
        // A zero scalar width does not protect ggml_nrows's signed product.
        // Its I64_MAX * 2 overflows before either final-index assertion.
        ([0, i64::MAX, 2, 1], [0, 0, 0], false, false),
        // At one worker the later signed (nr + 1 - 1) expression still
        // overflows at its first addition, despite the zero scalar width.
        ([0, i64::from(i32::MAX), 1, 1], [0, 0, 0], false, false),
    ];
    for (shape, strides, acc_success, set_success) in cases {
        for (accumulate, success) in [(true, acc_success), (false, set_success)] {
            let ctx = Context::new(false);
            let a = ctx.tensor(0, [4, 1, 1, 1]);
            let mut b = GgmlTensor {
                type_: 0,
                ne: shape,
                nb: [4, 0, 0, 0],
                ..GgmlTensor::default()
            };
            // SAFETY: the empty contribution is not read. The undefined
            // original row-product case is explicitly rejected in Rust.
            unsafe {
                put_f32(a, &[1.0, 2.0, 3.0, 4.0]);
                let r = constructor(&ctx, a, &mut b, strides, 0, accumulate);
                assert_eq!(ctx.compute_status(r) == 0, success, "{}", error());
                if shape[0] == 0 {
                    assert!(error().contains("overflow"), "{}", error());
                }
                assert_eq!(get_f32(a, 4), [1.0, 2.0, 3.0, 4.0]);
            }
        }
    }
}

#[test]
fn empty_bound_admission_does_not_loosen_actual_write_alignment_and_strides() {
    for (strides, offset) in [([usize::MAX - 3, 0, 0], 4), ([1, 0, 0], 0), ([4, 0, 0], 1)] {
        for accumulate in [false, true] {
            let ctx = Context::new(false);
            let a = ctx.tensor(0, [4, 1, 1, 1]);
            let b = ctx.tensor(0, [1, 2, 1, 1]);
            // SAFETY: both allocations are initialized. These malformed
            // executable byte parameters must fail before foreign publication.
            unsafe {
                put_f32(a, &[1.0, 2.0, 3.0, 4.0]);
                put_f32(b, &[7.0, 8.0]);
                let r = constructor(&ctx, a, b, strides, offset, accumulate);
                assert_ne!(ctx.compute_status(r), 0);
                assert_eq!(get_f32(a, 4), [1.0, 2.0, 3.0, 4.0]);
                assert_eq!(get_f32(b, 2), [7.0, 8.0]);
            }
        }
    }
}

#[test]
fn arange_then_aliased_acc_then_sum_observes_the_same_unpublished_storage() {
    let ctx = Context::new(false);
    // SAFETY: ARANGE owns its complete four-float output; the contribution
    // view stays live through the final sum and before context destruction.
    unsafe {
        let a = crate::ggml_sequence::ggml_arange(ctx.0, 1.0, 5.0, 1.0);
        assert!(!a.is_null(), "{}", error());
        let mut b = view(a, [1, 2, 1, 1], [4, 4, 8, 8], 0);
        let update = constructor(&ctx, a, &mut *b, [4, 0, 0], 4, true);
        let sum = ggml_sum(ctx.0, update);
        assert!(!sum.is_null(), "{}", error());
        ctx.compute(sum);
        assert_eq!(get_f32(a, 4), [1.0, 3.0, 6.0, 4.0]);
        assert_eq!(get_f32(sum, 1), [14.0]);
        drop(ctx);
    }
}

#[test]
fn late_empty_bound_failure_rolls_back_an_earlier_aliased_update() {
    for bad_accumulate in [false, true] {
        let ctx = Context::new(false);
        let a = ctx.tensor(0, [4, 1, 1, 1]);
        let empty = ctx.tensor(0, [0, 2, 1, 1]);
        // SAFETY: descriptors and the full four-word base stay live. The
        // valid first node changes only its shadow; the second node's bound
        // fails despite its empty contribution and must prevent publication.
        unsafe {
            put_f32(a, &[1.0, 2.0, 3.0, 4.0]);
            let mut contribution = view(a, [1, 2, 1, 1], [4, 4, 8, 8], 0);
            let good = constructor(&ctx, a, &mut *contribution, [4, 0, 0], 4, true);
            let bad = constructor(&ctx, good, empty, [32, 0, 0], 0, bad_accumulate);
            assert_ne!(ctx.compute_status(bad), 0);
            assert_eq!(get_f32(a, 4), [1.0, 2.0, 3.0, 4.0]);
            drop(ctx);
        }
    }
}
