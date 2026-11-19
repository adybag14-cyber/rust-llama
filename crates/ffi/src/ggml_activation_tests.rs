//! Literal ABI construction and graph-commit regressions.
//! Independent original-provider captures remain the parity oracle.

use super::*;
use crate::GgmlInitParams;
use crate::ggml::*;
use std::ffi::CStr;

fn error() -> String {
    // SAFETY: copy the current thread's live diagnostic before another call.
    unsafe { CStr::from_ptr(crate::llama_rust_last_error()) }
        .to_str()
        .unwrap()
        .to_owned()
}

struct Context(*mut GgmlContext);

impl Context {
    fn new(no_alloc: bool) -> Self {
        // SAFETY: a null caller pool requests bounded context-owned storage.
        let context = unsafe {
            ggml_init(GgmlInitParams {
                mem_size: 262_144,
                mem_buffer: ptr::null_mut(),
                no_alloc: u8::from(no_alloc),
            })
        };
        assert!(!context.is_null(), "{}", error());
        Self(context)
    }

    fn tensor(&self, dtype: i32, shape: [i64; 4]) -> *mut GgmlTensor {
        // SAFETY: dimensions and context live through the call.
        let tensor = unsafe { ggml_new_tensor(self.0, dtype, 4, shape.as_ptr()) };
        assert!(!tensor.is_null(), "{}", error());
        tensor
    }

    fn used(&self) -> usize {
        // SAFETY: this test owns the live context exclusively.
        unsafe { ggml_used_mem(self.0) }
    }

    fn compute(&self, tensor: *mut GgmlTensor) -> i32 {
        // SAFETY: the owned graph, descriptors and payloads remain live.
        unsafe {
            crate::llama_rust_clear_error();
            let graph = ggml_new_graph_custom(self.0, 32, 0);
            assert!(!graph.is_null(), "{}", error());
            ggml_build_forward_expand(graph, tensor);
            assert_eq!(error(), "");
            ggml_graph_compute_with_ctx(self.0, graph, 1)
        }
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: all temporary borrows have ended before the owned context.
        unsafe { ggml_free(self.0) }
    }
}

unsafe fn write(tensor: *mut GgmlTensor, values: &[f32]) {
    // SAFETY: callers supply a live contiguous F32 tensor of this length.
    unsafe { ptr::copy_nonoverlapping(values.as_ptr(), (*tensor).data.cast(), values.len()) }
}

unsafe fn read(tensor: *const GgmlTensor, count: usize) -> Vec<f32> {
    // SAFETY: callers supply a live contiguous F32 tensor of this length.
    unsafe { std::slice::from_raw_parts((*tensor).data.cast::<f32>(), count) }.to_vec()
}

#[test]
fn all_named_glu_constructors_preserve_literal_shapes_and_parameters() {
    type Packed = unsafe extern "C" fn(*mut GgmlContext, *mut GgmlTensor) -> *mut GgmlTensor;
    type Split =
        unsafe extern "C" fn(*mut GgmlContext, *mut GgmlTensor, *mut GgmlTensor) -> *mut GgmlTensor;
    let packed: [(Packed, i32, i32); 10] = [
        (ggml_reglu, 0, 0),
        (ggml_reglu_swapped, 0, 1),
        (ggml_geglu, 1, 0),
        (ggml_geglu_swapped, 1, 1),
        (ggml_swiglu, 2, 0),
        (ggml_swiglu_swapped, 2, 1),
        (ggml_geglu_erf, 4, 0),
        (ggml_geglu_erf_swapped, 4, 1),
        (ggml_geglu_quick, 5, 0),
        (ggml_geglu_quick_swapped, 5, 1),
    ];
    let split: [(Split, i32); 5] = [
        (ggml_reglu_split, 0),
        (ggml_geglu_split, 1),
        (ggml_swiglu_split, 2),
        (ggml_geglu_erf_split, 4),
        (ggml_geglu_quick_split, 5),
    ];
    for no_alloc in [false, true] {
        let context = Context::new(no_alloc);
        let a = context.tensor(0, [5, 2, 1, 1]);
        let b = context.tensor(0, [5, 2, 1, 1]);
        // SAFETY: every descriptor is owned by this context and stays live.
        unsafe {
            (*a).flags = 15;
            ggml_set_name(a, c"gate".as_ptr());
            let before = *a;
            for (constructor, kind, swapped) in packed {
                let result = constructor(context.0, a);
                assert!(!result.is_null(), "{}", error());
                assert_eq!((*result).ne, [2, 2, 1, 1]);
                assert_eq!((*result).nb, [4, 8, 16, 16]);
                assert_eq!((*result).op, 101);
                assert_eq!((*result).op_params[0], kind);
                assert_eq!((*result).op_params[1], swapped);
                assert!((&(*result).op_params)[2..].iter().all(|&x| x == 0));
                assert_eq!((*result).src[0], a);
                assert!((&(*result).src)[1..].iter().all(|p| p.is_null()));
                assert_eq!((*result).flags, 0);
                assert_eq!((*result).name[0], 0);
                assert!((*result).view_src.is_null());
                assert_eq!((*result).data.is_null(), no_alloc);
                assert_eq!(*a, before);
            }
            for (constructor, kind) in split {
                let result = constructor(context.0, a, b);
                assert!(!result.is_null(), "{}", error());
                assert_eq!((*result).ne, [5, 2, 1, 1]);
                assert_eq!((*result).op, 101);
                assert_eq!((*result).op_params[0], kind);
                assert!((&(*result).op_params)[1..].iter().all(|&x| x == 0));
                assert_eq!((&(*result).src)[..2], [a, b]);
                assert!((&(*result).src)[2..].iter().all(|p| p.is_null()));
                assert!((*result).view_src.is_null());
            }
        }
    }
}

#[test]
fn generic_glu_preserves_raw_operation_words_and_null_split_means_packed() {
    let context = Context::new(true);
    let a = context.tensor(0, [3, 2, 1, 1]);
    // SAFETY: construction reads metadata from the live owned descriptor.
    unsafe {
        for word in [0, 1, 2, 3, 4, 5, 6, 7, -1, i32::MIN, i32::MAX] {
            let result = ggml_glu(context.0, a, word, true);
            assert!(!result.is_null(), "{}", error());
            assert_eq!((*result).ne, [1, 2, 1, 1]);
            assert_eq!((*result).op_params[0], word);
            assert_eq!((*result).op_params[1], 1);
            let result = ggml_glu_split(context.0, a, ptr::null_mut(), word);
            assert!(!result.is_null(), "{}", error());
            assert_eq!((*result).ne, [1, 2, 1, 1]);
            assert_eq!((*result).op_params[0], word);
            assert_eq!((*result).op_params[1], 0);
            assert!((*result).src[1].is_null());
        }
        for width in [0, 1] {
            let empty = context.tensor(0, [width, 2, 1, 1]);
            let result = ggml_swiglu(context.0, empty);
            assert!(!result.is_null(), "{}", error());
            assert_eq!((*result).ne, [0, 2, 1, 1]);
        }
    }
}

#[test]
fn glu_rejects_shape_type_and_stride_mismatches_before_allocating() {
    let context = Context::new(true);
    let a = context.tensor(0, [4, 2, 2, 1]);
    let shape = context.tensor(0, [3, 2, 2, 1]);
    let dtype = context.tensor(1, [4, 2, 2, 1]);
    let bad_stride = context.tensor(0, [4, 2, 2, 1]);
    // SAFETY: no allocation mode permits these bounded metadata-only cases.
    unsafe {
        (*bad_stride).nb[2] = 36;
        for b in [shape, dtype, bad_stride] {
            let used = context.used();
            let before = *b;
            assert!(ggml_swiglu_split(context.0, a, b).is_null());
            assert!(!error().is_empty());
            assert_eq!(context.used(), used);
            assert_eq!(*b, before);
        }
        let used = context.used();
        assert!(ggml_geglu(context.0, bad_stride).is_null());
        assert_eq!(context.used(), used);
        let padded = context.tensor(0, [4, 2, 2, 1]);
        (*padded).nb = [4, 24, 48, 96];
        assert!(
            !ggml_geglu_split(context.0, a, padded).is_null(),
            "{}",
            error()
        );
    }
}

#[test]
fn odd_packed_reglu_discards_only_the_trailing_element_in_each_row() {
    let context = Context::new(false);
    let a = context.tensor(0, [5, 2, 1, 1]);
    // SAFETY: input, output and graph all stay in the owned context.
    unsafe {
        let values = [-2.0, 3.0, 5.0, -7.0, 99.0, 2.0, -3.0, -5.0, 7.0, 98.0];
        write(a, &values);
        let result = ggml_reglu(context.0, a);
        assert!(!result.is_null(), "{}", error());
        assert_eq!(context.compute(result), 0, "{}", error());
        assert_eq!(read(result, 4), [0.0, -21.0, -10.0, 0.0]);
        assert_eq!(read(a, 10), values);
        let swapped = ggml_reglu_swapped(context.0, a);
        assert_eq!(context.compute(swapped), 0, "{}", error());
        assert_eq!(read(swapped, 4), [-10.0, 0.0, 0.0, -21.0]);
        assert_eq!(read(a, 10), values);
    }
}

#[test]
fn oai_glu_executes_split_and_packed_with_source_swap_rules() {
    let context = Context::new(false);
    let a = context.tensor(0, [2, 1, 1, 1]);
    let b = context.tensor(0, [2, 1, 1, 1]);
    let packed = context.tensor(0, [5, 1, 1, 1]);
    // SAFETY: exact fixed-size F32 inputs and all graph objects remain live.
    unsafe {
        write(a, &[4.0, -4.0]);
        write(b, &[-4.0, 4.0]);
        write(packed, &[4.0, -4.0, -4.0, 4.0, 97.0]);
        for (source, second) in [(a, b), (packed, ptr::null_mut())] {
            let result = ggml_swiglu_oai(context.0, source, second, 0.0, 2.0);
            assert!(!result.is_null(), "{}", error());
            assert_eq!(context.compute(result), 0, "{}", error());
            assert_eq!(read(result, 2), [-1.0, -6.0]);
            (*result).op_params[1] = 1;
            assert_eq!(context.compute(result), 0, "{}", error());
            assert_eq!(
                read(result, 2),
                if second.is_null() {
                    [-6.0, -1.0]
                } else {
                    [-1.0, -6.0]
                },
            );
        }
        assert_eq!(read(a, 2), [4.0, -4.0]);
        assert_eq!(read(b, 2), [-4.0, 4.0]);
    }
}

#[test]
fn clamped_glu_copies_raw_float_words_and_preserves_zero_sign_when_executed() {
    let context = Context::new(false);
    let a = context.tensor(0, [2, 1, 1, 1]);
    let b = context.tensor(0, [2, 1, 1, 1]);
    // SAFETY: these parameters and descriptors are live and exclusively owned.
    unsafe {
        write(a, &[4.0, -4.0]);
        write(b, &[-4.0, 4.0]);
        let result = ggml_swiglu_clamp(context.0, a, b, 0.0);
        assert_eq!(context.compute(result), 0, "{}", error());
        assert_eq!(
            read(result, 2)
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            [0x8000_0000, 0x8000_0000]
        );
        let alpha = f32::from_bits(0x7fa1_2345);
        let limit = f32::from_bits(0x8000_0000);
        let result = ggml_swiglu_oai(context.0, a, b, alpha, limit);
        assert!(!result.is_null(), "{}", error());
        assert_eq!((*result).op_params[2] as u32, 0x7fa1_2345);
        assert_eq!((*result).op_params[3] as u32, 0x8000_0000);
        let result = ggml_swiglu_clamp(context.0, a, ptr::null_mut(), f32::INFINITY);
        assert!(!result.is_null(), "{}", error());
        assert_eq!((*result).ne, [1, 1, 1, 1]);
        assert_eq!((*result).op_params[3] as u32, 0x7f80_0000);
    }
}

#[test]
fn normalization_aliases_commit_only_at_graph_execution() {
    type Norm = unsafe extern "C" fn(*mut GgmlContext, *mut GgmlTensor, f32) -> *mut GgmlTensor;
    let cases: [(Norm, [f32; 2], [f32; 2], i32); 3] = [
        (ggml_norm_inplace, [1.0, 3.0], [-1.0, 1.0], 24),
        (ggml_rms_norm_inplace, [2.0, 2.0], [1.0, 1.0], 25),
        (ggml_l2_norm_inplace, [3.0, 4.0], [0.6, 0.8], 28),
    ];
    for (constructor, values, expected, operation) in cases {
        let context = Context::new(false);
        let a = context.tensor(0, [2, 1, 1, 1]);
        // SAFETY: the test owns both aliases through graph completion.
        unsafe {
            write(a, &values);
            ggml_set_name(a, c"row".as_ptr());
            (*a).flags = 3;
            let before = *a;
            let result = constructor(context.0, a, 0.0);
            assert!(!result.is_null(), "{}", error());
            assert_ne!(result, a);
            assert_eq!((*result).op, operation);
            assert_eq!((*result).view_src, a);
            assert_eq!((*result).data, (*a).data);
            assert_eq!((*result).src[0], a);
            assert_eq!((*result).flags, 0);
            assert_eq!(
                CStr::from_ptr((*result).name.as_ptr()).to_bytes(),
                b"row (view)"
            );
            assert_eq!(*a, before);
            assert_eq!(read(a, 2), values);
            assert_eq!(context.compute(result), 0, "{}", error());
            assert_eq!(read(a, 2), expected);
            assert_eq!(read(result, 2), expected);
        }
    }
}

#[test]
fn group_normalization_and_allocated_l2_outputs_use_real_graph_lowering() {
    let context = Context::new(false);
    let a = context.tensor(0, [2, 1, 1, 1]);
    // SAFETY: each input is restored before its independent graph executes.
    unsafe {
        write(a, &[1.0, 3.0]);
        let result = ggml_group_norm(context.0, a, 1, 0.0);
        assert!(!result.is_null(), "{}", error());
        assert!((*result).view_src.is_null());
        assert_eq!(context.compute(result), 0, "{}", error());
        assert_eq!(read(result, 2), [-1.0, 1.0]);
        assert_eq!(read(a, 2), [1.0, 3.0]);
        let result = ggml_group_norm_inplace(context.0, a, 1, 0.0);
        assert_eq!((*result).view_src, a);
        assert_eq!(context.compute(result), 0, "{}", error());
        assert_eq!(read(a, 2), [-1.0, 1.0]);
        write(a, &[3.0, 4.0]);
        let result = ggml_l2_norm(context.0, a, 0.0);
        assert!((*result).view_src.is_null());
        assert_eq!(context.compute(result), 0, "{}", error());
        assert_eq!(read(result, 2), [0.6, 0.8]);
        assert_eq!(read(a, 2), [3.0, 4.0]);
    }
}

#[test]
fn raw_group_counts_and_epsilon_words_are_metadata_before_execution() {
    let context = Context::new(true);
    let a = context.tensor(0, [2, 1, 1, 1]);
    // SAFETY: these cases inspect metadata only and have no payload to execute.
    unsafe {
        for groups in [0, -1, i32::MIN, i32::MAX] {
            for bits in [0_u32, 0x8000_0000, 0x7f80_0000, 0x7fc1_2345] {
                let result = ggml_group_norm(context.0, a, groups, f32::from_bits(bits));
                assert!(!result.is_null(), "{}", error());
                assert_eq!((*result).op, 27);
                assert_eq!((*result).op_params[0], groups);
                assert_eq!((*result).op_params[1] as u32, bits);
                assert!((&(*result).op_params)[2..].iter().all(|&x| x == 0));
            }
        }
    }
}

#[test]
fn unsupported_raw_execution_leaves_owned_inputs_unchanged() {
    let context = Context::new(false);
    let a = context.tensor(0, [4, 1, 1, 1]);
    // SAFETY: invalid operations are constructed as metadata but not executed
    // by the original provider; the checked Rust graph rejects them safely.
    unsafe {
        let values = [1.0, 3.0, 5.0, 7.0];
        write(a, &values);
        let result = ggml_glu(context.0, a, -1, false);
        assert!(!result.is_null());
        assert_ne!(context.compute(result), 0);
        assert!(!error().is_empty());
        assert_eq!(read(a, 4), values);
        let result = ggml_group_norm_inplace(context.0, a, -1, 0.0);
        assert!(!result.is_null());
        assert_ne!(context.compute(result), 0);
        assert!(!error().is_empty());
        assert_eq!(read(a, 4), values);
    }
}

#[test]
fn packed_glu_checks_the_output_row_after_signed_division() {
    for no_alloc in [false, true] {
        let context = Context::new(no_alloc);
        let packed = context.tensor(2, [96, 2, 1, 1]);
        let negative = context.tensor(0, [1, 2, 1, 1]);
        // SAFETY: these metadata-only inputs retain their original backing
        // allocations. Original construction never accesses either payload.
        unsafe {
            (*packed).ne = [65, 2, 1, 1];
            (*packed).nb = [18, 36, 72, 72];
            let before = *packed;
            let result = ggml_reglu(context.0, packed);
            assert!(!result.is_null(), "{}", error());
            assert_eq!((*result).ne, [32, 2, 1, 1]);
            assert_eq!((*result).nb, [18, 18, 36, 36]);
            assert_eq!((*result).src[0], packed);
            assert_eq!((*result).data.is_null(), no_alloc);
            assert_eq!(*packed, before);
            // A complete source row can still halve to an incomplete output.
            (*packed).ne[0] = 96;
            let used = context.used();
            assert!(ggml_reglu(context.0, packed).is_null());
            assert!(!error().is_empty());
            assert_eq!(context.used(), used);

            (*negative).ne[0] = -1;
            let before = *negative;
            let result = ggml_swiglu(context.0, negative);
            assert!(!result.is_null(), "{}", error());
            assert_eq!((*result).ne, [0, 2, 1, 1]);
            assert_eq!((*result).nb, [4, 0, 0, 0]);
            assert!((*result).data.is_null());
            assert_eq!(*negative, before);
            (*negative).ne[0] = -2;
            let used = context.used();
            crate::llama_rust_clear_error();
            let result = ggml_swiglu(context.0, negative);
            if no_alloc {
                assert!(!result.is_null(), "{}", error());
                assert_eq!((*result).ne, [-1, 2, 1, 1]);
                assert_eq!(
                    (*result).nb,
                    [4, usize::MAX - 3, usize::MAX - 7, usize::MAX - 7]
                );
                assert!((*result).data.is_null());
                assert_eq!(context.used() - used, 368);
            } else {
                // The original wrapped allocation cannot fit this finite pool.
                assert!(result.is_null());
                assert!(!error().is_empty());
                assert_eq!(context.used(), used);
            }
        }
    }
}

#[test]
fn allocating_normalization_uses_type_and_shape_without_source_stride_admission() {
    type Norm = unsafe extern "C" fn(*mut GgmlContext, *mut GgmlTensor, f32) -> *mut GgmlTensor;
    let constructors: [(Norm, i32); 3] = [(ggml_norm, 24), (ggml_rms_norm, 25), (ggml_l2_norm, 28)];
    for no_alloc in [false, true] {
        let context = Context::new(no_alloc);
        let a = context.tensor(0, [2, 2, 1, 1]);
        // SAFETY: construction reads this live descriptor, not its payload.
        unsafe {
            (*a).nb = [0, 8, 16, 16];
            (*a).flags = 15;
            ggml_set_name(a, c"overlap".as_ptr());
            let before = *a;
            for (constructor, operation) in constructors {
                let result = constructor(context.0, a, -0.0);
                assert!(!result.is_null(), "{}", error());
                assert_eq!((*result).ne, [2, 2, 1, 1]);
                assert_eq!((*result).nb, [4, 8, 16, 16]);
                assert_eq!((*result).op, operation);
                assert_eq!((*result).op_params[0] as u32, 0x8000_0000);
                assert_eq!((*result).src[0], a);
                assert!((*result).view_src.is_null());
                assert_eq!((*result).flags, 0);
                assert_eq!((*result).name[0], 0);
                assert_eq!((*result).data.is_null(), no_alloc);
            }
            let result = ggml_group_norm(context.0, a, -7, -0.0);
            assert!(!result.is_null(), "{}", error());
            assert_eq!((*result).nb, [4, 8, 16, 16]);
            assert_eq!((&(*result).op_params)[..2], [-7, i32::MIN]);
            assert_eq!(*a, before);
            // The fresh output is still bounded when irrelevant source strides
            // would overflow a span calculation.
            (*a).nb = [usize::MAX; 4];
            assert!(!ggml_l2_norm(context.0, a, 0.0).is_null(), "{}", error());
        }
    }
}

#[test]
fn inplace_normalization_preserves_overlap_as_metadata_and_keeps_execution_checked() {
    for no_alloc in [false, true] {
        let context = Context::new(no_alloc);
        let a = context.tensor(0, [2, 2, 1, 1]);
        // SAFETY: the original allocation contains four F32 words throughout;
        // changing descriptor strides never shrinks that physical allocation.
        unsafe {
            if !no_alloc {
                write(a, &[1.0, 2.0, 3.0, 4.0]);
            }
            (*a).nb = [0, 8, 16, 16];
            (*a).flags = 7;
            ggml_set_name(a, c"overlap".as_ptr());
            let before = *a;
            for kind in 0..4 {
                let used = context.used();
                let result = match kind {
                    0 => ggml_norm_inplace(context.0, a, -0.0),
                    1 => ggml_rms_norm_inplace(context.0, a, -0.0),
                    2 => ggml_l2_norm_inplace(context.0, a, -0.0),
                    _ => ggml_group_norm_inplace(context.0, a, 1, -0.0),
                };
                assert!(!result.is_null(), "{}", error());
                assert_eq!(context.used() - used, 368);
                assert_eq!((*result).ne, [2, 2, 1, 1]);
                assert_eq!((*result).nb, [0, 8, 16, 16]);
                assert_eq!((*result).view_src, a);
                assert_eq!((*result).view_offs, 0);
                assert_eq!((*result).data, (*a).data);
                assert_eq!((*result).src[0], a);
                assert_eq!((*result).flags, 0);
                assert!(CStr::from_ptr((*result).name.as_ptr()).to_bytes() == b"overlap (view)");
                assert_eq!(*a, before);
                if !no_alloc {
                    // Candidate-only checked boundary: the original observer
                    // never executes these overlapping input descriptors.
                    assert_ne!(context.compute(result), 0);
                    assert!(!error().is_empty());
                    assert_eq!(read(a, 4), [1.0, 2.0, 3.0, 4.0]);
                }
            }
        }
    }
}

#[test]
fn inplace_normalization_admits_short_multiblock_stride_without_payload_access() {
    for no_alloc in [false, true] {
        let context = Context::new(no_alloc);
        let a = context.tensor(2, [64, 2, 1, 1]);
        // SAFETY: all allocated quantization storage remains owned and live;
        // this source-defined case only constructs and observes descriptors.
        unsafe {
            (*a).nb = [0, 18, 36, 36];
            let before = *a;
            let used = context.used();
            let result = ggml_group_norm_inplace(context.0, a, 0, 0.0);
            assert!(!result.is_null(), "{}", error());
            assert_eq!(context.used() - used, 368);
            assert_eq!((*result).ne, [64, 2, 1, 1]);
            assert_eq!((*result).nb, [0, 18, 36, 36]);
            assert_eq!((*result).view_src, a);
            assert_eq!((*result).data, (*a).data);
            assert_eq!(*a, before);
        }
    }
}

#[test]
fn normalization_view_flattens_one_level_and_uses_the_immediate_name() {
    for no_alloc in [false, true] {
        let context = Context::new(no_alloc);
        let base = context.tensor(0, [32, 1, 1, 1]);
        let middle = context.tensor(0, [16, 1, 1, 1]);
        let a = context.tensor(0, [2, 2, 1, 1]);
        // SAFETY: each pointer relation stays within the live base allocation;
        // the declared middle span and view offset have bounded literal sizes.
        unsafe {
            (*middle).view_src = base;
            (*middle).view_offs = 4;
            (*a).view_src = middle;
            (*a).view_offs = 8;
            (*a).nb = [0, 8, 16, 16];
            if !no_alloc {
                (*middle).data = (*base).data.cast::<u8>().add(4).cast();
                (*a).data = (*base).data.cast::<u8>().add(12).cast();
            }
            ggml_set_name(a, c"nested".as_ptr());
            let before = (*base, *middle, *a);
            let result = ggml_norm_inplace(context.0, a, 0.0);
            assert!(!result.is_null(), "{}", error());
            assert_eq!((*result).view_src, middle);
            assert_eq!((*result).view_offs, 8);
            assert_eq!((*result).data, (*a).data);
            assert_eq!((*result).src[0], a);
            assert!(CStr::from_ptr((*result).name.as_ptr()).to_bytes() == b"nested (view)");
            assert_eq!((*base, *middle, *a), before);
            ggml_set_name(
                a,
                c"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789?".as_ptr(),
            );
            let result = ggml_l2_norm_inplace(context.0, a, 0.0);
            assert!(!result.is_null(), "{}", error());
            assert_eq!((*result).name, (*a).name);
        }
    }
}

#[test]
fn invalid_metadata_views_and_source_count_assertions_fail_before_reservation() {
    let context = Context::new(false);
    let base = context.tensor(0, [4, 1, 1, 1]);
    let a = context.tensor(0, [2, 2, 1, 1]);
    // SAFETY: every invalid case is a descriptor-only checked boundary. The
    // original constructor is not invoked on its assert/undefined cases.
    unsafe {
        let original = *a;
        for case in 0..5 {
            *a = original;
            match case {
                0 => {
                    (*a).view_src = base;
                    (*a).view_offs = 8;
                }
                1 => {
                    let name = &mut (*a).name;
                    name.fill(b'X' as _);
                }
                2 => (*a).ne = [1, i64::MAX, 1, 1],
                3 => {
                    (*a).view_src = base;
                    (*a).nb = [4, 16, 32, 32];
                }
                _ => {
                    (*a).view_src = base;
                    (*a).view_offs = usize::MAX;
                }
            }
            let before = *a;
            let used = context.used();
            assert!(ggml_norm_inplace(context.0, a, 0.0).is_null());
            assert!(!error().is_empty());
            assert_eq!(context.used(), used);
            assert_eq!(*a, before);
        }
        *a = original;
        (*a).ne[0] = -1;
        let used = context.used();
        // This allocated result needs a huge wrapped byte count, which cannot
        // fit the actual pool. Negative no-allocation metadata is tested below.
        assert!(ggml_l2_norm(context.0, a, 0.0).is_null());
        assert_eq!(context.used(), used);
        *a = original;
        (*a).ne = [i64::MAX, 2, 1, 1];
        let used = context.used();
        assert!(ggml_group_norm(context.0, a, 1, 0.0).is_null());
        assert_eq!(context.used(), used);
    }
}

unsafe fn normalization_metadata_case(
    context: *mut GgmlContext,
    source: *mut GgmlTensor,
    kind: usize,
    inplace: bool,
) -> *mut GgmlTensor {
    unsafe {
        match (kind, inplace) {
            (0, false) => ggml_norm(context, source, -0.0),
            (0, true) => ggml_norm_inplace(context, source, -0.0),
            (1, false) => ggml_rms_norm(context, source, -0.0),
            (1, true) => ggml_rms_norm_inplace(context, source, -0.0),
            (2, false) => ggml_l2_norm(context, source, -0.0),
            (2, true) => ggml_l2_norm_inplace(context, source, -0.0),
            (_, false) => ggml_group_norm(context, source, -3, -0.0),
            (_, true) => ggml_group_norm_inplace(context, source, -3, -0.0),
        }
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn normalization_no_alloc_preserves_signed_dimensions_and_unsigned_stride_words() {
    let cases: [(i32, [i64; 4], [usize; 4]); 3] = [
        (
            0,
            [-1, 2, 1, 1],
            [
                4,
                18_446_744_073_709_551_612,
                18_446_744_073_709_551_608,
                18_446_744_073_709_551_608,
            ],
        ),
        (
            0,
            [2, -1, 3, 1],
            [4, 8, 18_446_744_073_709_551_608, 18_446_744_073_709_551_592],
        ),
        (
            2,
            [-32, 1, 1, 1],
            [
                18,
                18_446_744_073_709_551_598,
                18_446_744_073_709_551_598,
                18_446_744_073_709_551_598,
            ],
        ),
    ];
    for (dtype, shape, dense) in cases {
        let context = Context::new(true);
        let source = context.tensor(dtype, [32, 1, 1, 1]);
        // SAFETY: no payload exists; every call reads a live descriptor only.
        unsafe {
            (*source).ne = shape;
            (*source).nb = [13, 29, 47, 61];
            (*source).flags = 7;
            ggml_set_name(source, c"negative".as_ptr());
            let before = *source;
            for kind in 0..4 {
                for inplace in [false, true] {
                    let used = context.used();
                    let result = normalization_metadata_case(context.0, source, kind, inplace);
                    assert!(!result.is_null(), "{}", error());
                    assert_eq!(context.used() - used, 368);
                    assert_eq!((*result).ne, shape);
                    assert_eq!((*result).nb, if inplace { before.nb } else { dense });
                    assert_eq!(
                        (*result).view_src,
                        if inplace { source } else { ptr::null_mut() }
                    );
                    assert_eq!((*result).src[0], source);
                    assert_eq!((*result).flags, 0);
                    assert!((*result).data.is_null());
                    assert_eq!(ggml_nbytes(result), 0);
                    assert_eq!(*source, before);
                    assert_eq!(
                        (*result).op_params[usize::from(kind == 3)] as u32,
                        0x8000_0000
                    );
                }
            }
        }
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn normalization_allocates_only_the_original_wrapped_dense_byte_count() {
    let cases: [([i64; 4], [usize; 4], usize); 4] = [
        ([-1, -1, 1, 1], [4, 18_446_744_073_709_551_612, 4, 4], 4),
        ([-1, 0, 1, 1], [4, 18_446_744_073_709_551_612, 0, 0], 0),
        ([4_611_686_018_427_387_904, 1, 1, 1], [4, 0, 0, 0], 0),
        ([4_611_686_018_427_387_905, 1, 1, 1], [4, 4, 4, 4], 4),
    ];
    for (shape, dense, embedded) in cases {
        let context = Context::new(false);
        let source = context.tensor(0, [1, 1, 1, 1]);
        // SAFETY: the source's original four bytes remain live. Duplication
        // reads type/dimensions only, including when the name is unterminated.
        unsafe {
            write(source, &[17.0]);
            (*source).ne = shape;
            (*source).nb = [usize::MAX; 4];
            let name = &mut (*source).name;
            name.fill(b'X' as _);
            let before = *source;
            for kind in 0..4 {
                let used = context.used();
                let result = normalization_metadata_case(context.0, source, kind, false);
                assert!(!result.is_null(), "{}", error());
                assert_eq!(context.used() - used, if embedded == 0 { 368 } else { 384 });
                assert_eq!((*result).ne, shape);
                assert_eq!((*result).nb, dense);
                assert_eq!((*result).data.is_null(), embedded == 0);
                assert_eq!((*result).name, [0; 64]);
                assert!((*result).view_src.is_null());
                assert_eq!(*source, before);
                assert_eq!(read(source, 1), [17.0]);
            }
        }
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn normalization_views_preserve_unsigned_wrapped_declared_spans() {
    for no_alloc in [false, true] {
        let context = Context::new(no_alloc);
        let source = context.tensor(0, [2, 2, 1, 1]);
        // SAFETY: offset zero preserves the original live pointer and backing;
        // construction never accesses the nonsensical payload stride pattern.
        unsafe {
            if !no_alloc {
                write(source, &[1.0, 2.0, 3.0, 4.0]);
            }
            (*source).nb = [usize::MAX; 4];
            // Graph traversal assigns names only to unnamed inputs.
            ggml_set_name(source, c"source".as_ptr());
            let before = *source;
            for kind in 0..4 {
                let used = context.used();
                let result = normalization_metadata_case(context.0, source, kind, true);
                assert!(!result.is_null(), "{}", error());
                assert_eq!(context.used() - used, 368);
                assert_eq!((*result).nb, [usize::MAX; 4]);
                assert_eq!(ggml_nbytes(result), 2);
                assert_eq!((*result).view_src, source);
                assert_eq!((*result).data, before.data);
                assert_eq!(*source, before);
                if !no_alloc {
                    assert_ne!(context.compute(result), 0);
                    assert!(!error().is_empty());
                    assert_eq!(read(source, 4), [1.0, 2.0, 3.0, 4.0]);
                }
            }
        }
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn normalization_null_payload_views_use_unsigned_offset_comparison() {
    let context = Context::new(true);
    let base = context.tensor(0, [2, 1, 1, 1]);
    let source = context.tensor(0, [4, 1, 1, 1]);
    // SAFETY: both payloads are null, so the source performs no pointer
    // addition. Only the unsigned sixteen-byte span plus offset is compared.
    unsafe {
        (*source).view_src = base;
        (*source).view_offs = 18_446_744_073_709_551_608;
        let before = (*base, *source);
        let result = ggml_norm_inplace(context.0, source, 0.0);
        assert!(!result.is_null(), "{}", error());
        assert_eq!((*result).view_src, base);
        assert_eq!((*result).view_offs, 18_446_744_073_709_551_608);
        assert!((*result).data.is_null());
        assert_eq!((*base, *source), before);
        (*source).view_offs += 1;
        let used = context.used();
        assert!(ggml_norm_inplace(context.0, source, 0.0).is_null());
        assert!(!error().is_empty());
        assert_eq!(context.used(), used);
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn normalization_retains_exact_source_count_assertions_before_pool_mutation() {
    let context = Context::new(true);
    let source = context.tensor(24, [1, 1, 1, 1]);
    // The first three cases are original assertion failures; the last two
    // would overflow a signed C product. No original provider is called here.
    let cases = [
        [1, i64::MAX, 1, 1],
        [4_611_686_018_427_387_903, 2, 1, 1],
        [i64::MAX, 0, 2, 1],
        [i64::MIN, 2, 1, 1],
        [-4_611_686_018_427_387_905, 2, 1, 1],
    ];
    unsafe {
        for shape in cases {
            (*source).ne = shape;
            let before = *source;
            for inplace in [false, true] {
                let used = context.used();
                assert!(normalization_metadata_case(context.0, source, 0, inplace).is_null());
                assert!(!error().is_empty());
                assert_eq!(context.used(), used);
                assert_eq!(*source, before);
            }
        }
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn glu_no_alloc_preserves_signed_output_shapes_and_unsigned_strides() {
    type Case = (i32, [i64; 4], [usize; 4], bool, [i64; 4], [usize; 4]);
    let cases: [Case; 6] = [
        (
            0,
            [-3, 2, 1, 1],
            [4, 29, 58, 58],
            false,
            [-1, 2, 1, 1],
            [
                4,
                18_446_744_073_709_551_612,
                18_446_744_073_709_551_608,
                18_446_744_073_709_551_608,
            ],
        ),
        (
            0,
            [-3, 2, 1, 1],
            [4, 29, 58, 58],
            true,
            [-3, 2, 1, 1],
            [
                4,
                18_446_744_073_709_551_604,
                18_446_744_073_709_551_592,
                18_446_744_073_709_551_592,
            ],
        ),
        (
            0,
            [4, -1, 3, 1],
            [4, 8, 18_446_744_073_709_551_608, 18_446_744_073_709_551_592],
            false,
            [2, -1, 3, 1],
            [4, 8, 18_446_744_073_709_551_608, 18_446_744_073_709_551_592],
        ),
        (
            0,
            [4, -1, 3, 1],
            [4, 8, 18_446_744_073_709_551_608, 18_446_744_073_709_551_592],
            true,
            [4, -1, 3, 1],
            [
                4,
                16,
                18_446_744_073_709_551_600,
                18_446_744_073_709_551_568,
            ],
        ),
        (
            2,
            [-65, 2, 1, 1],
            [18, 31, 62, 62],
            false,
            [-32, 2, 1, 1],
            [
                18,
                18_446_744_073_709_551_598,
                18_446_744_073_709_551_580,
                18_446_744_073_709_551_580,
            ],
        ),
        (
            2,
            [-32, 1, 1, 1],
            [18, 17, 17, 17],
            true,
            [-32, 1, 1, 1],
            [
                18,
                18_446_744_073_709_551_598,
                18_446_744_073_709_551_598,
                18_446_744_073_709_551_598,
            ],
        ),
    ];
    for (dtype, input_ne, input_nb, split, output_ne, output_nb) in cases {
        let context = Context::new(true);
        let a = context.tensor(dtype, [64, 1, 1, 1]);
        let b = context.tensor(dtype, [64, 1, 1, 1]);
        // SAFETY: only live descriptor metadata is read; no payload exists.
        unsafe {
            for source in [a, b] {
                (*source).ne = input_ne;
                (*source).nb = input_nb;
                (*source).flags = 37;
            }
            let before = (*a, *b);
            for word in [-1, i32::MIN, i32::MAX] {
                crate::llama_rust_clear_error();
                let used = context.used();
                let result = if split {
                    ggml_glu_split(context.0, a, b, word)
                } else {
                    ggml_glu(context.0, a, word, true)
                };
                assert!(!result.is_null(), "{}", error());
                assert_eq!(error(), "");
                assert_eq!(context.used() - used, 368);
                let output = &*result;
                assert_eq!(output.ne, output_ne);
                assert_eq!(output.nb, output_nb);
                assert_eq!(output.type_, dtype);
                assert_eq!(output.op, 101);
                assert_eq!(output.op_params[0], word);
                assert_eq!(output.op_params[1], i32::from(!split));
                assert!(output.op_params[2..].iter().all(|&value| value == 0));
                assert_eq!(output.src[0], a);
                assert_eq!(output.src[1], if split { b } else { ptr::null_mut() });
                assert!(output.src[2..].iter().all(|source| source.is_null()));
                assert!(output.data.is_null() && output.view_src.is_null());
                assert_eq!(output.view_offs, 0);
                assert_eq!(output.name, [0; 64]);
                assert_eq!(output.flags, 0);
                assert_eq!(ggml_nbytes(result), 0);
                assert_eq!((*a, *b), before);
            }
        }
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn glu_allocates_only_the_original_wrapped_output_byte_count() {
    type Case = (
        [i64; 4],
        [usize; 4],
        bool,
        [i64; 4],
        [usize; 4],
        usize,
        usize,
    );
    let cases: [Case; 14] = [
        (
            [-3, -1, 1, 1],
            [
                4,
                17,
                18_446_744_073_709_551_599,
                18_446_744_073_709_551_599,
            ],
            false,
            [-1, -1, 1, 1],
            [4, 18_446_744_073_709_551_612, 4, 4],
            4,
            384,
        ),
        (
            [-3, -1, 1, 1],
            [
                4,
                17,
                18_446_744_073_709_551_599,
                18_446_744_073_709_551_599,
            ],
            true,
            [-3, -1, 1, 1],
            [4, 18_446_744_073_709_551_604, 12, 12],
            12,
            384,
        ),
        (
            [-3, 0, 1, 1],
            [4, 17, 0, 0],
            false,
            [-1, 0, 1, 1],
            [4, 18_446_744_073_709_551_612, 0, 0],
            0,
            368,
        ),
        (
            [-3, 0, 1, 1],
            [4, 17, 0, 0],
            true,
            [-3, 0, 1, 1],
            [4, 18_446_744_073_709_551_604, 0, 0],
            0,
            368,
        ),
        (
            [i64::MIN, 1, 1, 1],
            [4, 17, 17, 17],
            false,
            [-4_611_686_018_427_387_904, 1, 1, 1],
            [4, 0, 0, 0],
            0,
            368,
        ),
        (
            [i64::MIN, 1, 1, 1],
            [4, 17, 17, 17],
            true,
            [i64::MIN, 1, 1, 1],
            [4, 0, 0, 0],
            0,
            368,
        ),
        (
            [i64::MIN + 1, 1, 1, 1],
            [4, 17, 17, 17],
            false,
            [-4_611_686_018_427_387_903, 1, 1, 1],
            [4, 4, 4, 4],
            4,
            384,
        ),
        (
            [i64::MIN + 1, 1, 1, 1],
            [4, 17, 17, 17],
            true,
            [i64::MIN + 1, 1, 1, 1],
            [4, 4, 4, 4],
            4,
            384,
        ),
        (
            [4_611_686_018_427_387_904, 2, 1, 1],
            [4, 13, 26, 26],
            false,
            [2_305_843_009_213_693_952, 2, 1, 1],
            [4, 9_223_372_036_854_775_808, 0, 0],
            0,
            368,
        ),
        (
            [4_611_686_018_427_387_906, 2, 1, 1],
            [4, 13, 26, 26],
            false,
            [2_305_843_009_213_693_953, 2, 1, 1],
            [4, 9_223_372_036_854_775_812, 8, 8],
            8,
            384,
        ),
        (
            [4_611_686_018_427_387_905, 1, 1, 1],
            [4, 17, 17, 17],
            true,
            [4_611_686_018_427_387_905, 1, 1, 1],
            [4, 4, 4, 4],
            4,
            384,
        ),
        (
            [4, 2, -1, -1],
            [4, 13, 26, 18_446_744_073_709_551_590],
            false,
            [2, 2, -1, -1],
            [4, 8, 16, 18_446_744_073_709_551_600],
            16,
            384,
        ),
        (
            [4, 2, -1, -1],
            [4, 13, 26, 18_446_744_073_709_551_590],
            true,
            [4, 2, -1, -1],
            [4, 16, 32, 18_446_744_073_709_551_584],
            32,
            400,
        ),
        (
            [1, -1, 1, 1],
            [
                0,
                17,
                18_446_744_073_709_551_599,
                18_446_744_073_709_551_599,
            ],
            false,
            [0, -1, 1, 1],
            [4, 0, 0, 0],
            0,
            368,
        ),
    ];
    for (input_ne, input_nb, split, output_ne, output_nb, embedded, allocated_delta) in cases {
        for no_alloc in [false, true] {
            let context = Context::new(no_alloc);
            let a = context.tensor(0, [8, 1, 1, 1]);
            let b = context.tensor(0, [8, 1, 1, 1]);
            // SAFETY: the fixed original 32-byte backings remain live. The
            // changed metadata is never used to select a payload read length.
            unsafe {
                let values_a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
                let values_b = [11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0];
                if !no_alloc {
                    write(a, &values_a);
                    write(b, &values_b);
                }
                for source in [a, b] {
                    (*source).ne = input_ne;
                    (*source).nb = input_nb;
                }
                let before = (*a, *b);
                let used = context.used();
                crate::llama_rust_clear_error();
                let result = if split {
                    ggml_reglu_split(context.0, a, b)
                } else {
                    ggml_reglu(context.0, a)
                };
                assert!(!result.is_null(), "{}", error());
                assert_eq!(error(), "");
                assert_eq!(
                    context.used() - used,
                    if no_alloc { 368 } else { allocated_delta }
                );
                assert_eq!((*result).ne, output_ne);
                assert_eq!((*result).nb, output_nb);
                assert_eq!((*result).data.is_null(), no_alloc || embedded == 0);
                if !no_alloc && embedded != 0 {
                    assert_eq!((*result).data, result.add(1).cast::<std::ffi::c_void>());
                    assert_ne!((*result).data, (*a).data);
                    assert_ne!((*result).data, (*b).data);
                }
                assert!((*result).view_src.is_null());
                assert_eq!((*result).src[0], a);
                assert_eq!((*result).src[1], if split { b } else { ptr::null_mut() });
                assert_eq!((*a, *b), before);
                if !no_alloc {
                    assert_eq!(read(a, 8), values_a);
                    assert_eq!(read(b, 8), values_b);
                }
            }
        }
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn glu_construction_ignores_source_names_views_and_other_payload_metadata() {
    let context = Context::new(false);
    let a = context.tensor(0, [8, 1, 1, 1]);
    let b = context.tensor(0, [8, 1, 1, 1]);
    let mut cookie = 37u32;
    // SAFETY: source/base pointers and physical payloads remain live. GLU
    // construction reads no source name, view offset, source graph or payload.
    unsafe {
        write(a, &[3.0; 8]);
        write(b, &[5.0; 8]);
        for source in [a, b] {
            (*source).ne = [-3, -1, 1, 1];
            (*source).nb = [4, 17, usize::MAX - 16, usize::MAX - 16];
            (*source).name = [b'X' as _; 64];
            (*source).view_src = source;
            (*source).view_offs = usize::MAX;
            (*source).flags = 37;
            (*source).extra = (&mut cookie as *mut u32).cast();
            (*source).src[3] = source;
            (*source).op_params = [13; 16];
        }
        let before = (*a, *b);
        for split in [false, true] {
            let used = context.used();
            let result = if split {
                ggml_reglu_split(context.0, a, b)
            } else {
                ggml_reglu(context.0, a)
            };
            assert!(!result.is_null(), "{}", error());
            let output = &*result;
            assert_eq!(context.used() - used, 384);
            assert_eq!(output.flags, 0);
            assert_eq!(output.name, [0; 64]);
            assert_eq!(output.op_params, [0; 16]);
            assert_eq!(output.padding, [0; 8]);
            assert!(output.buffer.is_null() && output.extra.is_null());
            assert!(output.view_src.is_null());
            assert_eq!(output.view_offs, 0);
            assert_eq!(output.src[0], a);
            assert_eq!(output.src[1], if split { b } else { ptr::null_mut() });
            assert!(output.src[2..].iter().all(|source| source.is_null()));
            assert_eq!((*a, *b), before);
            assert_eq!(read(a, 8), [3.0; 8]);
            assert_eq!(read(b, 8), [5.0; 8]);
        }
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn glu_alias_sources_and_clamped_raw_parameters_survive_signed_metadata() {
    for no_alloc in [false, true] {
        let context = Context::new(no_alloc);
        let source = context.tensor(0, [8, 1, 1, 1]);
        // SAFETY: the original bounded payload is unchanged. Aliased source
        // descriptors are only borrowed; every result has distinct storage.
        unsafe {
            if !no_alloc {
                write(source, &[7.0; 8]);
            }
            (*source).ne = [-3, -1, 1, 1];
            (*source).nb = [4, 17, usize::MAX - 16, usize::MAX - 16];
            let before = *source;
            for second in [ptr::null_mut(), source] {
                let oai = ggml_swiglu_oai(
                    context.0,
                    source,
                    second,
                    f32::from_bits(0xffc1_2345),
                    f32::from_bits(0x8000_0000),
                );
                assert!(!oai.is_null(), "{}", error());
                assert_eq!(
                    (*oai).ne,
                    if second.is_null() {
                        [-1, -1, 1, 1]
                    } else {
                        [-3, -1, 1, 1]
                    }
                );
                assert_eq!((*oai).op, 101);
                assert_eq!((&(*oai).src)[..2], [source, second]);
                assert_eq!(
                    (&(*oai).op_params)[..4],
                    [3, 0, 0xffc1_2345u32 as i32, i32::MIN]
                );
                assert!((&(*oai).op_params)[4..].iter().all(|&value| value == 0));
                let clamp = ggml_swiglu_clamp(context.0, source, second, -0.0);
                assert!(!clamp.is_null(), "{}", error());
                assert_eq!((&(*clamp).op_params)[..4], [6, 0, 0, i32::MIN]);
                assert_eq!((&(*clamp).src)[..2], [source, second]);
                assert!((*clamp).view_src.is_null());
                assert_eq!((*clamp).data.is_null(), no_alloc);
            }
            let aliased = ggml_glu_split(context.0, source, source, i32::MIN);
            assert!(!aliased.is_null(), "{}", error());
            assert_eq!((*aliased).op_params[0], i32::MIN);
            assert_eq!((*aliased).op_params[1], 0);
            assert_eq!((&(*aliased).src)[..2], [source, source]);
            assert_ne!(aliased, source);
            assert_eq!(*source, before);
            if !no_alloc {
                assert_eq!(read(source, 8), [7.0; 8]);
            }
        }
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn glu_checks_output_count_assertions_overflow_and_pool_bounds_before_mutation() {
    let context = Context::new(true);
    let a = context.tensor(24, [8, 1, 1, 1]);
    let b = context.tensor(24, [8, 1, 1, 1]);
    let cases = [
        (false, [2, i64::MAX, 1, 1], "source element-count assertion"),
        (
            false,
            [i64::MAX - 1, 2, 1, 1],
            "source element-count assertion",
        ),
        (false, [2, 0, i64::MAX, 1], "source element-count assertion"),
        (
            false,
            [i64::MIN, 3, 1, 1],
            "undefined signed element-count overflow",
        ),
        (true, [1, i64::MAX, 1, 1], "source element-count assertion"),
        (
            true,
            [4_611_686_018_427_387_903, 2, 1, 1],
            "source element-count assertion",
        ),
        (true, [i64::MAX, 0, 2, 1], "source element-count assertion"),
        (
            true,
            [i64::MIN, 2, 1, 1],
            "undefined signed element-count overflow",
        ),
        (
            true,
            [-4_611_686_018_427_387_905, 2, 1, 1],
            "undefined signed element-count overflow",
        ),
    ];
    // SAFETY: these are candidate rejection checks with live metadata only.
    // Original assertions and signed overflow are excluded from success runs.
    unsafe {
        for (split, shape, reason) in cases {
            for source in [a, b] {
                (*source).ne = shape;
                (*source).nb = [1, 0, 0, 0];
            }
            let before = (*a, *b);
            let used = context.used();
            crate::llama_rust_clear_error();
            let result = if split {
                ggml_reglu_split(context.0, a, b)
            } else {
                ggml_reglu(context.0, a)
            };
            assert!(result.is_null());
            assert!(error().contains(reason), "{}", error());
            assert_eq!(context.used(), used);
            assert_eq!((*a, *b), before);
        }
    }
    for (dtype, shape, strides) in [
        (0, [4_611_686_018_427_387_905, 1, 1, 1], [4, 17, 17, 17]),
        (2, [-65, 2, 1, 1], [18, 31, 62, 62]),
    ] {
        let allocated = Context::new(false);
        let source = allocated.tensor(dtype, [64, 1, 1, 1]);
        // SAFETY: construction does not read the existing small backing.
        unsafe {
            (*source).ne = shape;
            (*source).nb = strides;
            let before = *source;
            let used = allocated.used();
            crate::llama_rust_clear_error();
            assert!(ggml_reglu(allocated.0, source).is_null());
            assert!(error().contains("insufficient space"), "{}", error());
            assert_eq!(allocated.used(), used);
            assert_eq!(*source, before);
        }
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn glu_metadata_success_does_not_bypass_checked_payload_execution() {
    for (input_ne, input_nb, output_words) in [
        ([-3, -1, 1, 1], [4, 17, usize::MAX - 16, usize::MAX - 16], 1),
        ([4_611_686_018_427_387_906, 2, 1, 1], [4, 13, 26, 26], 2),
    ] {
        let context = Context::new(false);
        let source = context.tensor(0, [8, 1, 1, 1]);
        // SAFETY: constructor success reserves exactly four/eight output
        // bytes. All checks below use those fixed physical lengths, never
        // the negative or huge logical dimensions. No original CPU is run.
        unsafe {
            let input = [1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0];
            write(source, &input);
            (*source).ne = input_ne;
            (*source).nb = input_nb;
            let result = ggml_reglu(context.0, source);
            assert!(!result.is_null(), "{}", error());
            let sentinel = vec![0x1357_9bdfu32; output_words];
            ptr::copy_nonoverlapping(sentinel.as_ptr(), (*result).data.cast(), output_words);
            assert_ne!(context.compute(result), 0);
            assert!(!error().is_empty());
            assert_eq!(read(source, 8), input);
            assert_eq!(
                std::slice::from_raw_parts((*result).data.cast::<u32>(), output_words),
                sentinel.as_slice()
            );
        }
    }
}
