//! Literal frozen-source metadata and existing-kernel regressions.
//! Independent original-provider captures remain the parity oracle.

use super::*;
use crate::GgmlInitParams;
use crate::ggml::*;
use std::ffi::CStr;

fn error() -> String {
    // SAFETY: this thread's live diagnostic is copied before the next call.
    unsafe { CStr::from_ptr(crate::llama_rust_last_error()) }
        .to_string_lossy()
        .into_owned()
}

struct Context(*mut GgmlContext);

impl Context {
    fn new(no_alloc: bool) -> Self {
        // SAFETY: a null caller buffer requests context-owned bounded storage.
        let p = unsafe {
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
        // SAFETY: this context and all four dimensions live through the call.
        let p = unsafe { ggml_new_tensor(self.0, kind, 4, shape.as_ptr()) };
        assert!(!p.is_null(), "{}", error());
        p
    }

    fn used(&self) -> usize {
        // SAFETY: this test exclusively owns the live context.
        unsafe { ggml_used_mem(self.0) }
    }

    fn compute(&self, tensor: *mut GgmlTensor) {
        // SAFETY: every graph tensor and backing allocation remains owned.
        unsafe {
            let graph = ggml_new_graph_custom(self.0, 32, 0);
            assert!(!graph.is_null(), "{}", error());
            ggml_build_forward_expand(graph, tensor);
            assert!(error().is_empty(), "{}", error());
            assert_eq!(
                ggml_graph_compute_with_ctx(self.0, graph, 1),
                0,
                "{}",
                error()
            );
        }
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: all temporary borrows end before the owned context is freed.
        unsafe { ggml_free(self.0) }
    }
}

unsafe fn result_header(p: *mut GgmlTensor, source: *mut GgmlTensor, op: i32) {
    assert!(!p.is_null(), "{}", error());
    // SAFETY: callers provide a successful live constructor result.
    let r = unsafe { &*p };
    assert_eq!(r.op, op);
    assert_eq!(r.flags, 0);
    assert_eq!(r.src[0], source);
    assert!(r.src[1..].iter().all(|s| s.is_null()));
    assert!(r.op_params[1..].iter().all(|&word| word == 0));
}

#[test]
fn cumsum_reads_type_and_shape_without_reading_other_source_fields() {
    for no_alloc in [false, true] {
        let ctx = Context::new(no_alloc);
        let mut a = GgmlTensor {
            type_: 0,
            ne: [4, 2, 1, 1],
            nb: [usize::MAX, 3, 2, 1],
            flags: 15,
            name: [b'x' as _; 64],
            ..GgmlTensor::default()
        };
        let before = a;
        let used = ctx.used();
        // SAFETY: this constructor needs only the live descriptor's type/ne.
        unsafe {
            let p = ggml_cumsum(ctx.0, &mut a);
            result_header(p, &mut a, 16);
            assert_eq!((*p).ne, [4, 2, 1, 1]);
            assert_eq!((*p).nb, [4, 16, 32, 32]);
            assert_eq!((*p).op_params[0], 0);
            assert_eq!((*p).name[0], 0);
            assert!((*p).view_src.is_null());
            assert_eq!((*p).data.is_null(), no_alloc);
        }
        assert_eq!(a, before);
        assert_eq!(ctx.used() - used, if no_alloc { 368 } else { 400 });
    }
}

#[test]
fn diag_preserves_quantized_type_and_source_defined_negative_geometry() {
    for no_alloc in [false, true] {
        let ctx = Context::new(no_alloc);
        let mut quant = GgmlTensor {
            type_: 2,
            ne: [32, 1, 2, 1],
            nb: [usize::MAX; 4],
            name: [b'x' as _; 64],
            ..GgmlTensor::default()
        };
        // SAFETY: duplicate construction reads no source storage/name/strides.
        unsafe {
            let p = ggml_diag(ctx.0, &mut quant);
            result_header(p, &mut quant, 43);
            assert_eq!((*p).type_, 2);
            assert_eq!((*p).ne, [32, 32, 2, 1]);
            assert_eq!((*p).nb, [18, 18, 576, 1152]);
            assert_eq!((*p).data.is_null(), no_alloc);
        }
        let mut negative = GgmlTensor {
            type_: 0,
            ne: [-1, 1, 1, 1],
            ..GgmlTensor::default()
        };
        let used = ctx.used();
        // SAFETY: this is metadata construction with a four-byte wrapped size.
        unsafe {
            let p = ggml_diag(ctx.0, &mut negative);
            result_header(p, &mut negative, 43);
            assert_eq!((*p).ne, [-1, -1, 1, 1]);
            assert_eq!((*p).nb, [4, usize::MAX - 3, 4, 4]);
            assert_eq!((*p).data.is_null(), no_alloc);
        }
        assert_eq!(ctx.used() - used, if no_alloc { 368 } else { 384 });
    }
}

#[test]
fn fill_stores_all_parameter_bits_and_constructs_without_payload_writes() {
    for no_alloc in [false, true] {
        for kind in [0, 1] {
            let ctx = Context::new(no_alloc);
            let a = ctx.tensor(kind, [4, 2, 1, 1]);
            let bytes = if kind == 0 { 32 } else { 16 };
            // SAFETY: the tensor owns this exact contiguous allocation.
            unsafe {
                ggml_set_name(a, c"values".as_ptr());
                (*a).flags = 15;
                if !no_alloc {
                    ptr::write_bytes((*a).data.cast::<u8>(), 0x5a, bytes);
                }
                let before = *a;
                for bits in [
                    0x4060_0000,
                    0x8000_0000,
                    0x7f80_0000,
                    0x7fc0_1234,
                    0xff80_0001,
                ] {
                    for inplace in [false, true] {
                        let p = if inplace {
                            ggml_fill_inplace(ctx.0, a, f32::from_bits(bits))
                        } else {
                            ggml_fill(ctx.0, a, f32::from_bits(bits))
                        };
                        result_header(p, a, 73);
                        assert_eq!((*p).op_params[0] as u32, bits);
                        assert_eq!((*p).ne, (*a).ne);
                        assert_eq!((*p).nb, (*a).nb);
                        if inplace {
                            assert_eq!((*p).data, (*a).data);
                            assert_eq!((*p).view_src, a);
                            assert_eq!((*p).view_offs, 0);
                            assert_eq!(
                                CStr::from_ptr((*p).name.as_ptr()).to_bytes(),
                                b"values (view)"
                            );
                        } else {
                            assert!((*p).view_src.is_null());
                            assert_eq!((*p).name[0], 0);
                            assert_eq!((*p).data.is_null(), no_alloc);
                            if !no_alloc {
                                assert_ne!((*p).data, (*a).data);
                            }
                        }
                        assert_eq!(*a, before);
                        if !no_alloc {
                            assert!(
                                std::slice::from_raw_parts((*a).data.cast::<u8>(), bytes)
                                    .iter()
                                    .all(|&b| b == 0x5a)
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn empty_and_wrapped_metadata_do_not_require_a_payload() {
    for no_alloc in [false, true] {
        let ctx = Context::new(no_alloc);
        for (shape, strides, dense_bytes) in [
            ([0, 1, 1, 1], [4, 0, 0, 0], 0),
            ([-1, -1, 1, 1], [4, usize::MAX - 3, 4, 4], 4),
            ([(1_i64 << 62) + 1, 1, 1, 1], [4, 4, 4, 4], 4),
        ] {
            let mut a = GgmlTensor {
                type_: 0,
                ne: shape,
                nb: strides,
                ..GgmlTensor::default()
            };
            // SAFETY: these are source-defined metadata-only constructor calls;
            // the descriptor has null data, so no offset pointer is formed.
            unsafe {
                let c = ggml_cumsum(ctx.0, &mut a);
                result_header(c, &mut a, 16);
                assert_eq!((*c).ne, shape);
                assert_eq!((*c).nb, strides);
                assert_eq!((*c).data.is_null(), no_alloc || dense_bytes == 0);
                let f = ggml_fill(ctx.0, &mut a, -0.0);
                result_header(f, &mut a, 73);
                assert_eq!((*f).data.is_null(), no_alloc || dense_bytes == 0);
                let v = ggml_fill_inplace(ctx.0, &mut a, 2.0);
                result_header(v, &mut a, 73);
                assert!((*v).data.is_null());
                assert_eq!((*v).view_src, &mut a as *mut _);
                assert_eq!((*v).nb, strides);
            }
        }
    }
}

#[test]
fn rejected_constructor_preconditions_leave_the_context_unchanged() {
    let ctx = Context::new(true);
    let mut a = GgmlTensor {
        type_: 1,
        ne: [4, 1, 1, 1],
        nb: [2, 8, 8, 8],
        ..GgmlTensor::default()
    };
    let used = ctx.used();
    // SAFETY: all failures use live metadata or explicitly null arguments.
    unsafe {
        assert!(ggml_cumsum(ctx.0, &mut a).is_null());
        a.type_ = 2;
        assert!(ggml_fill(ctx.0, &mut a, 1.0).is_null());
        a.type_ = 0;
        a.nb = [8, 32, 32, 32];
        assert!(ggml_fill_inplace(ctx.0, &mut a, 1.0).is_null());
        a.ne[1] = 2;
        assert!(ggml_diag(ctx.0, &mut a).is_null());
        assert!(ggml_cumsum(ctx.0, ptr::null_mut()).is_null());
        assert!(ggml_diag(ptr::null_mut(), &mut a).is_null());
    }
    assert_eq!(ctx.used(), used);
}

#[test]
fn cumsum_executes_padded_rows_in_source_order_with_f32_rounding() {
    let ctx = Context::new(false);
    let base = ctx.tensor(0, [24, 1, 1, 1]);
    let values: [f32; 16] = [
        16_777_216.0,
        1.0,
        -16_777_216.0,
        2.0,
        1.0,
        -2.0,
        3.0,
        -4.0,
        -0.0,
        -0.0,
        1.0,
        -1.0,
        2.0,
        4.0,
        8.0,
        16.0,
    ];
    let expected: [f32; 16] = [
        16_777_216.0,
        16_777_216.0,
        0.0,
        2.0,
        1.0,
        -1.0,
        2.0,
        -2.0,
        -0.0,
        -0.0,
        1.0,
        0.0,
        2.0,
        6.0,
        14.0,
        30.0,
    ];
    // SAFETY: all indexed source/destination ranges fit their owned allocations.
    unsafe {
        let storage = std::slice::from_raw_parts_mut((*base).data.cast::<f32>(), 24);
        storage.fill(1000.0);
        for (row, source) in values.as_chunks::<4>().0.iter().enumerate() {
            storage[row * 6..row * 6 + 4].copy_from_slice(source);
        }
        let original = storage.to_vec();
        let a = ggml_view_4d(ctx.0, base, 4, 2, 2, 1, 24, 48, 96, 0);
        assert!(!a.is_null(), "{}", error());
        let p = ggml_cumsum(ctx.0, a);
        assert!(!p.is_null(), "{}", error());
        ctx.compute(p);
        let actual = std::slice::from_raw_parts((*p).data.cast::<f32>(), 16);
        assert_eq!(
            actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.map(f32::to_bits)
        );
        assert_eq!(
            std::slice::from_raw_parts((*base).data.cast::<f32>(), 24),
            original
        );
    }
}

#[test]
fn diag_executes_batched_padded_vectors_and_preserves_diagonal_zero_sign() {
    let ctx = Context::new(false);
    let base = ctx.tensor(0, [10, 1, 1, 1]);
    // SAFETY: padding and source vectors fit ten owned F32 elements.
    unsafe {
        let storage = std::slice::from_raw_parts_mut((*base).data.cast::<f32>(), 10);
        storage.copy_from_slice(&[-0.0, 2.0, -3.0, 99.0, 99.0, 4.0, 0.0, 6.0, 99.0, 99.0]);
        let original = storage.to_vec();
        let a = ggml_view_4d(ctx.0, base, 3, 1, 2, 1, 12, 20, 40, 0);
        assert!(!a.is_null(), "{}", error());
        let p = ggml_diag(ctx.0, a);
        assert!(!p.is_null(), "{}", error());
        ctx.compute(p);
        let expected: [f32; 18] = [
            -0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, -3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            6.0,
        ];
        let actual = std::slice::from_raw_parts((*p).data.cast::<f32>(), 18);
        assert_eq!(
            actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.map(f32::to_bits)
        );
        assert_eq!(
            std::slice::from_raw_parts((*base).data.cast::<f32>(), 10),
            original
        );
    }
}

#[test]
fn fill_executes_f32_and_f16_and_commits_only_the_requested_alias() {
    for kind in [0, 1] {
        for (value, bits32, bits16) in [
            (3.5, 0x4060_0000_u32, 0x4300_u16),
            (-0.0, 0x8000_0000, 0x8000),
        ] {
            for inplace in [false, true] {
                let ctx = Context::new(false);
                let a = ctx.tensor(kind, [4, 2, 1, 1]);
                let bytes = if kind == 0 { 32 } else { 16 };
                // SAFETY: source and result use live, bounded contiguous storage.
                unsafe {
                    ptr::write_bytes((*a).data.cast::<u8>(), 0x5a, bytes);
                    let p = if inplace {
                        ggml_fill_inplace(ctx.0, a, value)
                    } else {
                        ggml_fill(ctx.0, a, value)
                    };
                    assert!(!p.is_null(), "{}", error());
                    assert!(
                        std::slice::from_raw_parts((*a).data.cast::<u8>(), bytes)
                            .iter()
                            .all(|&b| b == 0x5a)
                    );
                    ctx.compute(p);
                    if kind == 0 {
                        assert_eq!(
                            std::slice::from_raw_parts((*p).data.cast::<u32>(), 8),
                            [bits32; 8]
                        );
                    } else {
                        assert_eq!(
                            std::slice::from_raw_parts((*p).data.cast::<u16>(), 8),
                            [bits16; 8]
                        );
                    }
                    if inplace {
                        assert_eq!((*p).data, (*a).data);
                    } else {
                        assert!(
                            std::slice::from_raw_parts((*a).data.cast::<u8>(), bytes)
                                .iter()
                                .all(|&b| b == 0x5a)
                        );
                    }
                }
            }
        }
    }
}
