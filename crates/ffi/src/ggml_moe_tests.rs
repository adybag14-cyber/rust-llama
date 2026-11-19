//! Source-defined constructor metadata and exact small expert graph cases.
//! The separate original-provider probe qualifies these same public C routes.

use super::*;
use crate::GgmlInitParams;
use crate::ggml::*;
use std::ffi::CStr;

fn error() -> String {
    // SAFETY: copy this thread's live diagnostic before another exported call.
    unsafe { CStr::from_ptr(crate::llama_rust_last_error()) }
        .to_string_lossy()
        .into_owned()
}

struct Context(*mut GgmlContext);
impl Context {
    fn new(no_alloc: bool) -> Self {
        // SAFETY: this test owns the newly allocated bounded context pool.
        unsafe {
            crate::llama_rust_clear_error();
            let pointer = ggml_init(GgmlInitParams {
                mem_size: 262_144,
                mem_buffer: ptr::null_mut(),
                no_alloc: u8::from(no_alloc),
            });
            assert!(!pointer.is_null(), "{}", error());
            Self(pointer)
        }
    }

    fn used(&self) -> usize {
        // SAFETY: this test exclusively owns the live context.
        unsafe { ggml_used_mem(self.0) }
    }

    fn tensor(&self, kind: i32, shape: [i64; 4], bytes: &[u8]) -> *mut GgmlTensor {
        // SAFETY: dimensions and payload bytes stay live during construction.
        unsafe {
            let tensor = ggml_new_tensor(self.0, kind, 4, shape.as_ptr());
            assert!(!tensor.is_null(), "{}", error());
            assert_eq!(ggml_nbytes(tensor), bytes.len());
            if !bytes.is_empty() {
                assert!(!(*tensor).data.is_null());
                ptr::copy_nonoverlapping(bytes.as_ptr(), (*tensor).data.cast(), bytes.len());
            }
            tensor
        }
    }

    fn f32(&self, shape: [i64; 4], values: &[f32]) -> *mut GgmlTensor {
        let bytes = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        self.tensor(0, shape, &bytes)
    }

    fn i32(&self, shape: [i64; 4], values: &[i32]) -> *mut GgmlTensor {
        let bytes = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        self.tensor(26, shape, &bytes)
    }

    fn compute(&self, tensor: *mut GgmlTensor) -> i32 {
        // SAFETY: all graph descriptors and payload owners outlive the call.
        unsafe {
            crate::llama_rust_clear_error();
            let graph = ggml_new_graph_custom(self.0, 32, 0);
            assert!(!graph.is_null(), "{}", error());
            ggml_build_forward_expand(graph, tensor);
            assert!(error().is_empty(), "{}", error());
            ggml_graph_compute_with_ctx(self.0, graph, 1)
        }
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: this is the only owning handle and all borrows have ended.
        unsafe { ggml_free(self.0) }
    }
}

unsafe fn header(result: *mut GgmlTensor, op: i32, sources: [*mut GgmlTensor; 3]) {
    assert!(!result.is_null(), "{}", error());
    // SAFETY: callers pass a successful constructor result in a live context.
    let value = unsafe { &*result };
    assert_eq!(value.op, op);
    assert_eq!(value.flags, 0);
    assert_eq!(&value.src[..3], &sources);
    assert!(value.src[3..].iter().all(|source| source.is_null()));
    assert!(value.buffer.is_null());
    assert!(value.view_src.is_null());
    assert_eq!(value.view_offs, 0);
    assert_eq!(value.name, [0; 64]);
    assert_eq!(value.op_params, [0; 16]);
}

unsafe fn words(tensor: *mut GgmlTensor, count: usize) -> Vec<u32> {
    // SAFETY: callers provide a live contiguous F32 tensor of this exact length.
    unsafe { std::slice::from_raw_parts((*tensor).data.cast::<f32>(), count) }
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

#[test]
fn add_id_constructor_uses_only_frozen_metadata_and_source_roles() {
    for no_alloc in [false, true] {
        let context = Context::new(no_alloc);
        for (kind, width, row_bytes) in [
            (0, 4, 128),
            (1, 2, 64),
            (30, 2, 64),
            (26, 4, 128),
            (2, 18, 18),
        ] {
            let mut a = GgmlTensor {
                type_: kind,
                ne: [32, 2, 3, 2],
                nb: [usize::MAX, 1, 0, 7],
                flags: 31,
                name: [b'x' as _; 64],
                ..GgmlTensor::default()
            };
            let mut bias = GgmlTensor {
                type_: i32::MAX,
                ne: [32, -4, 0, 9],
                nb: [usize::MAX; 4],
                ..GgmlTensor::default()
            };
            let mut ids = GgmlTensor {
                type_: 26,
                ne: [2, 3, 5, 7],
                nb: [usize::MAX; 4],
                ..GgmlTensor::default()
            };
            let originals = [a, bias, ids];
            // SAFETY: only the three live descriptors' documented fields are
            // inspected; construction never reads any of their null payloads.
            unsafe {
                let result = ggml_add_id(context.0, &mut a, &mut bias, &mut ids);
                header(result, 3, [&mut a, &mut bias, &mut ids]);
                assert_eq!((*result).type_, kind);
                assert_eq!((*result).ne, [32, 2, 3, 2]);
                assert_eq!(
                    (*result).nb,
                    [width, row_bytes, 2 * row_bytes, 6 * row_bytes]
                );
                assert_eq!((*result).data.is_null(), no_alloc);
            }
            assert_eq!([a, bias, ids], originals);
        }
    }
}

#[test]
fn mul_mat_id_constructor_defers_payload_types_and_builds_f32_output() {
    for no_alloc in [false, true] {
        let context = Context::new(no_alloc);
        let mut a = GgmlTensor {
            type_: i32::MAX,
            ne: [7, 3, 0, 1],
            nb: [5, 5, 1, 0],
            flags: 31,
            name: [b'a' as _; 64],
            ..GgmlTensor::default()
        };
        let mut b = GgmlTensor {
            type_: -1,
            ne: [7, 2, 2, 1],
            nb: [usize::MAX; 4],
            ..GgmlTensor::default()
        };
        let mut ids = GgmlTensor {
            type_: 26,
            ne: [4, 2, 1, 1],
            nb: [usize::MAX; 4],
            ..GgmlTensor::default()
        };
        let originals = [a, b, ids];
        // SAFETY: descriptors remain live; no type-specific input data is read.
        unsafe {
            let result = ggml_mul_mat_id(context.0, &mut a, &mut b, &mut ids);
            header(result, 30, [&mut a, &mut b, &mut ids]);
            assert_eq!((*result).type_, 0);
            assert_eq!((*result).ne, [3, 4, 2, 1]);
            assert_eq!((*result).nb, [4, 12, 48, 96]);
            assert_eq!((*result).data.is_null(), no_alloc);
        }
        assert_eq!([a, b, ids], originals);
    }
}

#[test]
fn constructor_rejection_preserves_context_allocation() {
    let context = Context::new(true);
    let original = [
        GgmlTensor {
            type_: 0,
            ne: [4, 2, 3, 1],
            nb: [4, 16, 32, 96],
            ..GgmlTensor::default()
        },
        GgmlTensor {
            type_: 0,
            ne: [4, 2, 3, 1],
            nb: [4, 16, 32, 96],
            ..GgmlTensor::default()
        },
        GgmlTensor {
            type_: 26,
            ne: [2, 3, 1, 1],
            nb: [4, 8, 24, 24],
            ..GgmlTensor::default()
        },
    ];
    for case in 0..4 {
        let [mut a, mut b, mut ids] = original;
        match case {
            0 => b.ne[0] += 1,
            1 => ids.ne[0] += 1,
            2 => ids.ne[1] += 1,
            3 => ids.type_ = 0,
            _ => unreachable!(),
        }
        let before = context.used();
        // SAFETY: this intentionally invalid metadata still consists of live
        // descriptors; checked construction must reject before pool mutation.
        unsafe {
            crate::llama_rust_clear_error();
            assert!(ggml_add_id(context.0, &mut a, &mut b, &mut ids).is_null());
        }
        assert!(error().contains("ADD_ID"), "{}", error());
        assert_eq!(context.used(), before);
    }
    for case in 0..11 {
        let [mut a, mut b, mut ids] = original;
        match case {
            0 => a.nb[0] = a.nb[1] + 1,
            1 => ids.type_ = 0,
            2 => a.ne[3] = 2,
            3 => b.ne[3] = 2,
            4 => ids.ne[2] = 2,
            5 => ids.ne[3] = 2,
            6 => ids.ne[1] += 1,
            7 => a.ne[0] += 1,
            8 => ids.ne[0] = 3,
            9 => b.ne[1] = 0,
            10 => {
                ids.ne[0] = i64::MIN;
                b.ne[1] = -1;
            }
            _ => unreachable!(),
        }
        let before = context.used();
        // SAFETY: all pointed-to descriptors remain live and exclusively owned.
        unsafe {
            crate::llama_rust_clear_error();
            assert!(ggml_mul_mat_id(context.0, &mut a, &mut b, &mut ids).is_null());
        }
        assert!(error().contains("MUL_MAT_ID"), "{}", error());
        assert_eq!(context.used(), before);
    }
}

#[test]
fn add_id_graph_uses_first_index_and_bias_slabs_and_preserves_skipped_rows() {
    let context = Context::new(false);
    let values = (1..=24).map(|value| value as f32).collect::<Vec<_>>();
    let a = context.f32([3, 2, 2, 2], &values);
    let bias = context.f32(
        [3, 3, 2, 1],
        &[
            10.0, 20.0, 30.0, -1.0, -2.0, -3.0, 100.0, 200.0, 300.0, 999.0, 999.0, 999.0, 999.0,
            999.0, 999.0, 999.0, 999.0, 999.0,
        ],
    );
    let ids = context.i32([2, 2, 2, 1], &[2, -1, 0, 1, 999, 999, 999, 999]);
    // SAFETY: all operands and their data remain exclusively context-owned.
    unsafe {
        let output = ggml_add_id(context.0, a, bias, ids);
        assert!(!output.is_null(), "{}", error());
        assert_eq!(context.compute(output), 0, "{}", error());
        let expected = [
            101.0f32, 202.0, 303.0, 4.0, 5.0, 6.0, 17.0, 28.0, 39.0, 9.0, 9.0, 9.0, 113.0, 214.0,
            315.0, 16.0, 17.0, 18.0, 29.0, 40.0, 51.0, 21.0, 21.0, 21.0,
        ];
        assert_eq!(words(output, expected.len()), expected.map(f32::to_bits));
        assert_eq!(
            words(a, values.len()),
            values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn add_id_graph_respects_padded_rows_and_strided_i32_indices() {
    let context = Context::new(false);
    let mut values = vec![999.0f32; 24];
    for (offset, row) in [
        (0, [1.0, 2.0]),
        (4, [3.0, 4.0]),
        (12, [5.0, 6.0]),
        (16, [7.0, 8.0]),
    ] {
        values[offset..offset + 2].copy_from_slice(&row);
    }
    let mut biases = vec![999.0f32; 12];
    for (offset, row) in [(0, [10.0, 20.0]), (4, [30.0, 40.0]), (8, [50.0, 60.0])] {
        biases[offset..offset + 2].copy_from_slice(&row);
    }
    let mut index_data = vec![i32::MAX; 12];
    for (offset, value) in [(0, 2), (2, -1), (6, 0), (8, 1)] {
        index_data[offset] = value;
    }
    let original_values = values.clone();
    let original_biases = biases.clone();
    let original_indices = index_data.clone();
    let mut a = GgmlTensor {
        type_: 0,
        ne: [2, 2, 2, 1],
        nb: [4, 16, 48, 96],
        data: values.as_mut_ptr().cast(),
        ..GgmlTensor::default()
    };
    let mut bias = GgmlTensor {
        type_: 0,
        ne: [2, 3, 1, 1],
        nb: [4, 16, 48, 48],
        data: biases.as_mut_ptr().cast(),
        ..GgmlTensor::default()
    };
    let mut ids = GgmlTensor {
        type_: 26,
        ne: [2, 2, 1, 1],
        nb: [8, 24, 48, 48],
        data: index_data.as_mut_ptr().cast(),
        ..GgmlTensor::default()
    };
    // SAFETY: these foreign-style descriptors borrow disjoint aligned vectors
    // which contain every byte addressed by their explicit strides.
    unsafe {
        let output = ggml_add_id(context.0, &mut a, &mut bias, &mut ids);
        assert!(!output.is_null(), "{}", error());
        assert_eq!(context.compute(output), 0, "{}", error());
        let expected = [51.0f32, 62.0, 3.0, 4.0, 15.0, 26.0, 37.0, 48.0];
        assert_eq!(words(output, expected.len()), expected.map(f32::to_bits));
    }
    assert_eq!(values, original_values);
    assert_eq!(biases, original_biases);
    assert_eq!(index_data, original_indices);
}

#[test]
fn mul_mat_id_graph_broadcasts_by_slot_skips_minus_one_and_ignores_raw_hints() {
    let weights = [
        1.0f32, 2.0, 3.0, 4.0, -1.0, 1.0, 2.0, -2.0, 5.0, 0.0, 0.0, 5.0,
    ];
    let half = [
        0x3c00u16, 0x4000, 0x4200, 0x4400, 0xbc00, 0x3c00, 0x4000, 0xc000, 0x4500, 0, 0, 0x4500,
    ];
    let bfloat = [
        0x3f80u16, 0x4000, 0x4040, 0x4080, 0xbf80, 0x3f80, 0x4000, 0xc000, 0x40a0, 0, 0, 0x40a0,
    ];
    let expected = [
        5.0f32, 10.0, 11.0, 25.0, 0.0, 0.0, 1.0, -2.0, 3.0, -6.0, 0.0, 15.0, 3.0, 5.0, 0.0, 0.0,
    ];
    for kind in [0, 1, 30] {
        let context = Context::new(false);
        let bytes = match kind {
            0 => weights
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>(),
            1 => half
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>(),
            30 => bfloat
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>(),
            _ => unreachable!(),
        };
        let a = context.tensor(kind, [2, 2, 3, 1], &bytes);
        let b = context.f32([2, 2, 2, 1], &[1.0, 2.0, 3.0, 4.0, -1.0, 2.0, 0.0, 3.0]);
        let ids = context.i32([4, 2, 1, 1], &[2, 0, -1, 1, 1, 2, 0, -1]);
        // SAFETY: the graph owns no inputs; every context payload stays live.
        unsafe {
            let output = ggml_mul_mat_id(context.0, a, b, ids);
            assert!(!output.is_null(), "{}", error());
            assert_eq!(context.compute(output), 0, "{}", error());
            assert_eq!(words(output, expected.len()), expected.map(f32::to_bits));
            let hints = std::array::from_fn(|index| i32::MIN.wrapping_add(index as i32 * 123_457));
            (*output).op_params = hints;
            assert_eq!(context.compute(output), 0, "{}", error());
            assert_eq!(words(output, expected.len()), expected.map(f32::to_bits));
            assert_eq!((*output).op_params, hints);
        }
    }
}

#[test]
fn empty_indexed_outputs_skip_native_kernel_admission() {
    let context = Context::new(false);
    let a = context.i32([0, 1, 1, 1], &[]);
    let b = context.i32([0, 1, 1, 1], &[]);
    let ids = context.i32([1, 1, 1, 1], &[999]);
    // SAFETY: empty tensors require no payload; all descriptors stay live.
    unsafe {
        let output = ggml_add_id(context.0, a, b, ids);
        assert!(!output.is_null(), "{}", error());
        assert_eq!((*output).type_, 26);
        assert_eq!(context.compute(output), 0, "{}", error());
    }
    let experts = context.i32([2, 0, 1, 1], &[]);
    let rhs = context.f32([2, 1, 1, 1], &[1.0, 2.0]);
    // SAFETY: output has zero rows and native dispatch skips the unsupported
    // nonempty integer matrix kernel and out-of-range ID before either is read.
    unsafe {
        let output = ggml_mul_mat_id(context.0, experts, rhs, ids);
        assert!(!output.is_null(), "{}", error());
        assert_eq!((*output).ne, [0, 1, 1, 1]);
        assert_eq!(context.compute(output), 0, "{}", error());
    }
}

#[test]
fn invalid_expert_ids_and_output_layout_fail_without_publishing_payloads() {
    for id in [-2, 2] {
        let context = Context::new(false);
        let a = context.f32([2, 1, 1, 1], &[3.0, 4.0]);
        let bias = context.f32([2, 2, 1, 1], &[1.0, 2.0, 5.0, 6.0]);
        let ids = context.i32([1, 1, 1, 1], &[id]);
        // SAFETY: caller-owned payloads are fully allocated and disjoint.
        unsafe {
            let output = ggml_add_id(context.0, a, bias, ids);
            assert!(!output.is_null(), "{}", error());
            ptr::copy_nonoverlapping([123.0f32, 456.0].as_ptr(), (*output).data.cast(), 2);
            assert_ne!(context.compute(output), 0);
            assert!(!error().is_empty());
            assert_eq!(words(output, 2), [123.0f32.to_bits(), 456.0f32.to_bits()]);
            assert_eq!(words(a, 2), [3.0f32.to_bits(), 4.0f32.to_bits()]);
        }
    }
    let context = Context::new(false);
    let a = context.f32([2, 2, 2, 1], &[1.0; 8]);
    let b = context.f32([2, 1, 1, 1], &[1.0, 2.0]);
    let ids = context.i32([1, 1, 1, 1], &[0]);
    // SAFETY: the destination's scalar stride still addresses the exact two
    // allocated values; this malformed higher stride is metadata-only here.
    unsafe {
        let output = ggml_mul_mat_id(context.0, a, b, ids);
        assert!(!output.is_null(), "{}", error());
        ptr::copy_nonoverlapping([123.0f32, 456.0].as_ptr(), (*output).data.cast(), 2);
        (*output).nb[2] = 4;
        assert_ne!(context.compute(output), 0);
        assert!(error().contains("destination"), "{}", error());
        assert_eq!(words(output, 2), [123.0f32.to_bits(), 456.0f32.to_bits()]);
    }
}

#[test]
fn indexed_output_overlap_with_each_input_is_rejected_without_payload_writes() {
    for multiply in [false, true] {
        for alias in 0..4 {
            let context = Context::new(false);
            let (a, b, ids) = if multiply {
                (
                    context.f32([1, 1, 2, 1], &[2.0, 3.0]),
                    context.f32([1, 1, 2, 1], &[5.0, 7.0]),
                    context.i32([1, 2, 1, 1], &[0, 1]),
                )
            } else {
                (
                    context.f32([1, 2, 1, 1], &[2.0, 3.0]),
                    context.f32([1, 2, 1, 1], &[5.0, 7.0]),
                    context.i32([2, 1, 1, 1], &[1, 0]),
                )
            };
            let inputs = [a, b, ids];
            let mut partial = [2.0f32, 3.0, 99.0, 77.0];
            let original_partial = partial;
            // SAFETY: each source provides eight live aligned bytes. This
            // deliberately aliases the output within those actual allocations
            // to verify checked rejection before any payload can be published.
            unsafe {
                if alias == 3 {
                    (*a).data = partial.as_mut_ptr().cast();
                }
                let original = inputs.map(|input| {
                    std::slice::from_raw_parts((*input).data.cast::<u8>(), 8).to_vec()
                });
                let output = if multiply {
                    ggml_mul_mat_id(context.0, a, b, ids)
                } else {
                    ggml_add_id(context.0, a, b, ids)
                };
                assert!(!output.is_null(), "{}", error());
                (*output).data = if alias == 3 {
                    partial.as_mut_ptr().add(1).cast()
                } else {
                    (*inputs[alias]).data
                };
                assert_ne!(context.compute(output), 0);
                assert!(error().contains("overlap"), "{}", error());
                for (input, before) in inputs.into_iter().zip(original) {
                    assert_eq!(
                        std::slice::from_raw_parts((*input).data.cast::<u8>(), 8),
                        before,
                    );
                }
                assert_eq!(partial, original_partial);
            }
        }
    }
}

#[test]
fn mul_mat_id_self_overlapping_rows_and_planes_reject_before_publication() {
    let weights = [2.0f32, 3.0, 5.0, 7.0];
    let rhs_values = [1.0f32, 2.0];
    for (tokens, index_values, strides) in [
        (1, &[1, 0][..], [4, 4, 8, 8]),
        (2, &[0, 1, 0, 1][..], [4, 8, 8, 16]),
    ] {
        let context = Context::new(false);
        let a = context.f32([1, 2, 2, 1], &weights);
        let b = context.f32([1, 1, tokens, 1], &rhs_values[..tokens as usize]);
        let ids = context.i32([2, tokens, 1, 1], index_values);
        // The first case makes two rows share one scalar: native expert order
        // would leave [5, 7, 3], while logical slot order would leave [5, 2, 3].
        // The second case has disjoint rows within each plane but overlapping
        // adjacent token planes; expert order again differs from token order.
        // Both layouts satisfy the native monotone-stride assertions.
        unsafe {
            let output = ggml_mul_mat_id(context.0, a, b, ids);
            assert!(!output.is_null(), "{}", error());
            let before = (0..4 * tokens)
                .map(|index| 90.0 + index as f32)
                .collect::<Vec<_>>();
            // SAFETY: the constructor allocated all logical elements. Retain
            // that complete allocation while the descriptor's span shrinks.
            ptr::copy_nonoverlapping(before.as_ptr(), (*output).data.cast(), before.len());
            (*output).nb = strides;
            assert_ne!(context.compute(output), 0);
            assert!(error().contains("overlapping destination"), "{}", error());
            assert_eq!(
                words(output, before.len()),
                before
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            );
            assert_eq!(words(a, weights.len()), weights.map(f32::to_bits));
            assert_eq!(
                words(b, tokens as usize),
                rhs_values[..tokens as usize]
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                std::slice::from_raw_parts((*ids).data.cast::<i32>(), index_values.len()),
                index_values
            );
        }
    }
}

#[test]
fn mul_mat_id_disjoint_destination_ignores_unused_singleton_strides() {
    let context = Context::new(false);
    let a = context.f32([1, 2, 1, 1], &[2.0, 3.0]);
    let b = context.f32([1, 1, 2, 1], &[5.0, 7.0]);
    let ids = context.i32([1, 2, 1, 1], &[0, 0]);
    // SAFETY: only unused strides are reduced; the two active token rows stay
    // disjoint and within the original four-element allocation.
    unsafe {
        let output = ggml_mul_mat_id(context.0, a, b, ids);
        assert!(!output.is_null(), "{}", error());
        (*output).nb = [4, 4, 8, 8];
        assert_eq!(context.compute(output), 0, "{}", error());
        assert_eq!(
            words(output, 4),
            [10.0f32, 15.0, 14.0, 21.0].map(f32::to_bits)
        );
    }
}
