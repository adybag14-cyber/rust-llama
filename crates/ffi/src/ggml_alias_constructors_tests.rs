//! Literal x64 metadata and existing F32-kernel regression cases.
//! Original/candidate native captures remain the independent parity evidence.
#![cfg(target_pointer_width = "64")]

use super::*;
use crate::GgmlInitParams;
use crate::ggml::*;
use std::ffi::CStr;

type Mask = unsafe extern "C" fn(*mut GgmlContext, *mut GgmlTensor, i32) -> *mut GgmlTensor;
const MASKS: [(Mask, i32); 2] = [
    (ggml_diag_mask_inf_inplace, 44),
    (ggml_diag_mask_zero_inplace, 45),
];

fn error() -> String {
    // SAFETY: copy this thread's diagnostic before another FFI call.
    unsafe { CStr::from_ptr(crate::llama_rust_last_error()) }
        .to_string_lossy()
        .into_owned()
}

struct Context(*mut GgmlContext);

impl Context {
    fn new(no_alloc: bool) -> Self {
        // SAFETY: null caller storage requests a bounded, context-owned pool.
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

    fn tensor(&self, kind: i32, ne: [i64; 4]) -> *mut GgmlTensor {
        // SAFETY: the context and dimension array live through this call.
        let p = unsafe { ggml_new_tensor(self.0, kind, 4, ne.as_ptr()) };
        assert!(!p.is_null(), "{}", error());
        p
    }

    fn used(&self) -> usize {
        // SAFETY: this test exclusively owns the live context.
        unsafe { ggml_used_mem(self.0) }
    }

    fn compute(&self, tensor: *mut GgmlTensor) -> i32 {
        // SAFETY: descriptors and their bounded backing remain live.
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
        // SAFETY: all descriptor borrows end before freeing this owned pool.
        unsafe { ggml_free(self.0) }
    }
}

unsafe fn assert_header(p: *mut GgmlTensor, source: *mut GgmlTensor, expected_op: i32, past: i32) {
    assert!(!p.is_null(), "{}", error());
    // SAFETY: callers supply successful live results and a live descriptor.
    let r = unsafe { &*p };
    let a = unsafe { &*source };
    assert_eq!(r.type_, a.type_);
    assert_eq!(r.ne, a.ne);
    assert_eq!(r.nb, a.nb);
    assert_eq!(r.op, expected_op);
    assert_eq!(r.flags, 0);
    assert!(r.buffer.is_null());
    assert!(r.extra.is_null());
    assert_eq!(r.padding, [0; 8]);
    if expected_op == 0 {
        assert!(r.src.iter().all(|p| p.is_null()));
        assert_eq!(r.op_params, [0; 16]);
    } else {
        assert_eq!(r.src[0], source);
        assert!(r.src[1..].iter().all(|p| p.is_null()));
        assert_eq!(r.op_params[0], past);
        assert!(r.op_params[1..].iter().all(|&v| v == 0));
    }
}

#[test]
fn public_view_copies_layout_and_aliases_without_copying_operation_state() {
    for no_alloc in [false, true] {
        let ctx = Context::new(no_alloc);
        let a = ctx.tensor(0, [4, 2, 1, 1]);
        let mut marker = 0_u8;
        // SAFETY: source/context and the uninterpreted marker pointer stay live.
        unsafe {
            ggml_set_name(a, c"alias".as_ptr());
            {
                let source = &mut *a;
                source.flags = 15;
                source.op = 123;
                source.op_params = [0x1234_5678; 16];
                source.src[0] = a;
                source.buffer = ptr::addr_of_mut!(marker).cast();
                source.extra = ptr::addr_of_mut!(marker).cast();
                if !no_alloc {
                    ptr::write_bytes(source.data.cast::<u8>(), 0xa5, 32);
                }
            }
            let before = *a;
            let used = ctx.used();
            let p = ggml_view_tensor(ctx.0, a);
            assert_header(p, a, 0, 0);
            let r = &*p;
            assert_eq!(r.view_src, a);
            assert_eq!(r.view_offs, 0);
            assert_eq!(r.data, before.data);
            assert_eq!(CStr::from_ptr(r.name.as_ptr()).to_bytes(), b"alias (view)");
            assert_eq!(*a, before);
            assert_eq!(ctx.used() - used, 368);
            if !no_alloc {
                assert_eq!(
                    std::slice::from_raw_parts(r.data.cast::<u8>(), 32),
                    &[0xa5; 32]
                );
            }
        }
    }
}

#[test]
fn masks_accept_source_types_and_all_raw_signed_past_words_without_payload_writes() {
    for no_alloc in [false, true] {
        let ctx = Context::new(no_alloc);
        for (kind, shape, bytes) in [
            (0, [4, 2, 1, 1], 32),
            (1, [4, 2, 1, 1], 16),
            (26, [4, 2, 1, 1], 32),
            (2, [32, 1, 1, 1], 18),
        ] {
            let a = ctx.tensor(kind, shape);
            // SAFETY: every typed source owns this exact bounded payload.
            unsafe {
                ggml_set_name(a, c"mask".as_ptr());
                (*a).flags = 15;
                (*a).op_params = [17; 16];
                if !no_alloc {
                    ptr::write_bytes((*a).data.cast::<u8>(), 0x5a, bytes);
                }
                let before = *a;
                for (constructor, op) in MASKS {
                    for past in [0, 2, -1, i32::MIN, i32::MAX] {
                        let used = ctx.used();
                        let p = constructor(ctx.0, a, past);
                        assert_header(p, a, op, past);
                        let r = &*p;
                        assert_eq!(r.view_src, a);
                        assert_eq!(r.view_offs, 0);
                        assert_eq!(r.data, before.data);
                        assert_eq!(CStr::from_ptr(r.name.as_ptr()).to_bytes(), b"mask (view)");
                        assert_eq!(*a, before);
                        assert_eq!(ctx.used() - used, 368);
                        if !no_alloc {
                            assert!(
                                std::slice::from_raw_parts(r.data.cast::<u8>(), bytes)
                                    .iter()
                                    .all(|&x| x == 0x5a)
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn alias_construction_flattens_exactly_one_view_level() {
    for no_alloc in [false, true] {
        let ctx = Context::new(no_alloc);
        let base = ctx.tensor(0, [16, 1, 1, 1]);
        // SAFETY: every non-null pointer remains inside the 64-byte base.
        unsafe {
            let data = (*base).data.cast::<u8>();
            let mut middle = GgmlTensor {
                type_: 0,
                ne: [4, 2, 1, 1],
                nb: [4, 16, 32, 32],
                view_src: base,
                view_offs: 8,
                data: if data.is_null() {
                    ptr::null_mut()
                } else {
                    data.add(8).cast()
                },
                ..GgmlTensor::default()
            };
            let mut source = GgmlTensor {
                type_: 0,
                ne: [2, 2, 1, 1],
                nb: [4, 8, 16, 16],
                view_src: ptr::addr_of_mut!(middle),
                view_offs: 4,
                data: if data.is_null() {
                    ptr::null_mut()
                } else {
                    data.add(12).cast()
                },
                ..GgmlTensor::default()
            };
            ggml_set_name(&mut source, c"leaf".as_ptr());
            let before_source = source;
            let before_middle = middle;
            let p = ggml_view_tensor(ctx.0, &mut source);
            assert_header(p, &mut source, 0, 0);
            assert_eq!((*p).view_src, ptr::addr_of_mut!(middle));
            assert_ne!((*p).view_src, base);
            assert_eq!((*p).view_offs, 4);
            assert_eq!((*p).data, source.data);
            for (constructor, op) in MASKS {
                let q = constructor(ctx.0, &mut source, 3);
                assert_header(q, &mut source, op, 3);
                assert_eq!((*q).view_src, ptr::addr_of_mut!(middle));
                assert_eq!((*q).view_offs, 4);
                assert_eq!((*q).data, source.data);
            }
            assert_eq!(source, before_source);
            assert_eq!(middle, before_middle);
        }
    }
}

#[test]
fn signed_wrapped_short_and_overlapping_metadata_stays_separate_from_execution() {
    for no_alloc in [false, true] {
        let ctx = Context::new(no_alloc);
        for (kind, ne, nb, span) in [
            (0, [-1, 1, 1, 1], [4, 0, 0, 0], 0),
            (0, [i64::MIN, 1, 0, 1], [4, 0, 0, 0], 0),
            (0, [-1, -1, 1, 1], [4, usize::MAX - 3, 4, 4], 0),
            (0, [1, 1, 1, 1], [1, 4, 4, 4], 4),
            (2, [32, 1, 1, 1], [1, 18, 18, 18], 1),
            (0, [2, 2, 1, 1], [4, 0, 0, 0], 8),
        ] {
            let mut source = GgmlTensor {
                type_: kind,
                ne,
                nb,
                ..GgmlTensor::default()
            };
            let before = source;
            // SAFETY: these are descriptor-only calls with null payloads.
            unsafe {
                let p = ggml_view_tensor(ctx.0, &mut source);
                assert_header(p, &mut source, 0, 0);
                assert_eq!(ggml_nbytes(p), span);
                assert!((*p).data.is_null());
                for (constructor, op) in MASKS {
                    let q = constructor(ctx.0, &mut source, -1);
                    assert_header(q, &mut source, op, -1);
                    assert_eq!(ggml_nbytes(q), span);
                    assert!((*q).data.is_null());
                }
            }
            assert_eq!(source, before);
        }

        let mut base = GgmlTensor {
            type_: 0,
            ne: [1; 4],
            nb: [4; 4],
            ..GgmlTensor::default()
        };
        let mut source = GgmlTensor {
            type_: 0,
            ne: [1; 4],
            nb: [4; 4],
            view_src: ptr::addr_of_mut!(base),
            view_offs: usize::MAX - 1,
            ..GgmlTensor::default()
        };
        // SAFETY: unsigned 4+(SIZE_MAX-1) wraps to2; the base payload is null,
        // so neither C nor this constructor forms a huge real-data pointer.
        unsafe {
            let p = ggml_view_tensor(ctx.0, &mut source);
            assert_header(p, &mut source, 0, 0);
            assert_eq!((*p).view_src, ptr::addr_of_mut!(base));
            assert_eq!((*p).view_offs, usize::MAX - 1);
            assert!((*p).data.is_null());
            for (constructor, op) in MASKS {
                let q = constructor(ctx.0, &mut source, 1);
                assert_header(q, &mut source, op, 1);
                assert_eq!((*q).view_offs, usize::MAX - 1);
                assert!((*q).data.is_null());
            }
        }
    }
}

#[test]
fn checked_constructor_rejections_do_not_consume_pool_or_modify_source() {
    let ctx = Context::new(true);
    let mut base = GgmlTensor {
        type_: 0,
        ne: [1; 4],
        nb: [4; 4],
        ..GgmlTensor::default()
    };
    let mut bad_cases = [
        GgmlTensor {
            type_: i32::MAX,
            ne: [1; 4],
            nb: [4; 4],
            ..GgmlTensor::default()
        },
        GgmlTensor {
            type_: 2,
            ne: [1; 4],
            nb: [18; 4],
            ..GgmlTensor::default()
        },
        GgmlTensor {
            type_: 24,
            ne: [1, i64::MAX, 1, 1],
            nb: [1; 4],
            ..GgmlTensor::default()
        },
        GgmlTensor {
            type_: 0,
            ne: [1; 4],
            nb: [4; 4],
            name: [b'x' as _; 64],
            ..GgmlTensor::default()
        },
        GgmlTensor {
            type_: 0,
            ne: [1; 4],
            nb: [4; 4],
            view_src: ptr::addr_of_mut!(base),
            view_offs: 1,
            ..GgmlTensor::default()
        },
    ];
    for source in &mut bad_cases {
        let before = *source;
        let used = ctx.used();
        // SAFETY: all descriptors are live. These checked failures are not
        // original-success cases: original assertions or undefined inputs.
        unsafe {
            crate::llama_rust_clear_error();
            assert!(ggml_view_tensor(ctx.0, source).is_null());
            assert!(!error().is_empty());
            for (constructor, _) in MASKS {
                crate::llama_rust_clear_error();
                assert!(constructor(ctx.0, source, 0).is_null());
                assert!(!error().is_empty());
            }
        }
        assert_eq!(*source, before);
        assert_eq!(ctx.used(), used);
    }
    // SAFETY: null arguments are rejected before any descriptor mutation.
    unsafe {
        crate::llama_rust_clear_error();
        assert!(ggml_view_tensor(ctx.0, ptr::null_mut()).is_null());
        assert!(ggml_view_tensor(ptr::null_mut(), &mut base).is_null());
    }
}

#[test]
fn negative_past_and_non_f32_graphs_fail_without_changing_alias_payload() {
    for (constructor, _) in MASKS {
        let ctx = Context::new(false);
        let a = ctx.tensor(0, [4, 2, 1, 1]);
        let words = [
            0x8000_0000_u32,
            0x3f80_0000,
            0x4000_0000,
            0x4040_0000,
            0x4080_0000,
            0x40a0_0000,
            0x40c0_0000,
            0x40e0_0000,
        ];
        // SAFETY: both arrays describe the live eight-word F32 allocation.
        unsafe {
            ptr::copy_nonoverlapping(words.as_ptr(), (*a).data.cast(), words.len());
            let p = constructor(ctx.0, a, -1);
            assert!(!p.is_null(), "{}", error());
            assert_ne!(ctx.compute(p), 0);
            assert!(!error().is_empty());
            assert_eq!(
                std::slice::from_raw_parts((*a).data.cast::<u32>(), 8),
                &words
            );
        }

        let ctx = Context::new(false);
        let a = ctx.tensor(1, [4, 2, 1, 1]);
        let words = [
            0x8000_u16, 0x3c00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600, 0x4700,
        ];
        // SAFETY: this constructor accepts F16 metadata. Its CPU execution is
        // separately unsupported, matching the original CPU's type boundary.
        unsafe {
            ptr::copy_nonoverlapping(words.as_ptr(), (*a).data.cast(), words.len());
            let p = constructor(ctx.0, a, 1);
            assert!(!p.is_null(), "{}", error());
            assert_ne!(ctx.compute(p), 0);
            assert!(!error().is_empty());
            assert_eq!(
                std::slice::from_raw_parts((*a).data.cast::<u16>(), 8),
                &words
            );
        }
    }
}

#[test]
fn masks_change_only_literal_cells_in_dense_and_padded_f32_rows() {
    const DENSE: [usize; 24] = [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
    ];
    const PADDED: [usize; 24] = [
        1, 2, 3, 4, 7, 8, 9, 10, 13, 14, 15, 16, 19, 20, 21, 22, 25, 26, 27, 28, 31, 32, 33, 34,
    ];
    const INPUT: [u32; 24] = [
        0x8000_0000,
        0x7fc0_1234,
        0xff80_0000,
        0x3f80_0000,
        0x4000_0000,
        0x4040_0000,
        0x4080_0000,
        0x40a0_0000,
        0x40c0_0000,
        0x40e0_0000,
        0x4100_0000,
        0x4110_0000,
        0x7fc0_5678,
        0x8000_0000,
        0xbf80_0000,
        0xc000_0000,
        0xc040_0000,
        0xc080_0000,
        0xc0a0_0000,
        0xc0c0_0000,
        0xc0e0_0000,
        0xc100_0000,
        0xc110_0000,
        0xc120_0000,
    ];
    // Literal logical cell lists, independently read from i0 > n_past+i1.
    let masked: [(i32, &[usize]); 3] = [
        (0, &[1, 2, 3, 6, 7, 11, 13, 14, 15, 18, 19, 23]),
        (2, &[3, 15]),
        (i32::MAX, &[]),
    ];
    for (positions, strides) in [(&DENSE, [4, 16, 48, 96]), (&PADDED, [4, 24, 72, 144])] {
        for (constructor, op) in MASKS {
            for (past, cells) in masked {
                let ctx = Context::new(false);
                let a = ctx.tensor(0, [36, 1, 1, 1]);
                let mut before = [0x4f7f_ffff_u32; 36];
                for (position, word) in positions.iter().zip(INPUT) {
                    before[*position] = word;
                }
                let mut expected = before;
                for &logical in cells {
                    expected[positions[logical]] = if op == 44 { 0xff80_0000 } else { 0 };
                }
                // SAFETY: a 144-byte original allocation backs all 36 words.
                // The adjusted data pointer starts at word1 and its complete
                // padded span ends before word35. Higher planes are canonical.
                unsafe {
                    let allocation = (*a).data.cast::<u32>();
                    ptr::copy_nonoverlapping(before.as_ptr(), allocation, before.len());
                    (*a).ne = [4, 3, 2, 1];
                    (*a).nb = strides;
                    (*a).data = allocation.add(1).cast();
                    let p = constructor(ctx.0, a, past);
                    assert_header(p, a, op, past);
                    assert_eq!((*p).data, (*a).data);
                    assert_eq!(ctx.compute(p), 0, "{}", error());
                    assert_eq!(std::slice::from_raw_parts(allocation, 36), &expected);
                }
            }
        }
    }
}

#[test]
fn view_names_follow_the_original_63_byte_truncation() {
    let ctx = Context::new(true);
    for (length, suffix) in [
        (0, b" (view)".as_slice()),
        (5, b" (view)".as_slice()),
        (60, b" (v".as_slice()),
        (63, b"".as_slice()),
    ] {
        let mut source = GgmlTensor {
            type_: 0,
            ne: [1; 4],
            nb: [4; 4],
            ..GgmlTensor::default()
        };
        source.name[..length].fill(b'x' as _);
        let mut expected = vec![b'x'; length];
        expected.extend_from_slice(suffix);
        // SAFETY: each source name has a NUL terminator inside its 64-byte array.
        unsafe {
            let p = ggml_view_tensor(ctx.0, &mut source);
            assert_header(p, &mut source, 0, 0);
            assert_eq!(
                CStr::from_ptr((*p).name.as_ptr()).to_bytes(),
                expected.as_slice()
            );
            for (constructor, op) in MASKS {
                let q = constructor(ctx.0, &mut source, 0);
                assert_header(q, &mut source, op, 0);
                assert_eq!(
                    CStr::from_ptr((*q).name.as_ptr()).to_bytes(),
                    expected.as_slice()
                );
            }
        }
    }
}
