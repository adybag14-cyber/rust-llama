//! Literal constructor, raw-word and checked graph regressions.
#![cfg(target_pointer_width = "64")]

use super::*;
use crate::GgmlInitParams;
use crate::ggml::*;
use std::ffi::CStr;

fn error() -> String {
    // SAFETY: copy this thread's live diagnostic before any subsequent call.
    unsafe { CStr::from_ptr(crate::llama_rust_last_error()) }
        .to_string_lossy()
        .into_owned()
}

struct Context(*mut GgmlContext);

impl Context {
    fn new(no_alloc: bool) -> Self {
        // SAFETY: each fixture starts with its own error state and bounded pool.
        let pointer = unsafe {
            crate::llama_rust_clear_error();
            ggml_init(GgmlInitParams {
                mem_size: 131_072,
                mem_buffer: ptr::null_mut(),
                no_alloc: u8::from(no_alloc),
            })
        };
        assert!(!pointer.is_null(), "{}", error());
        Self(pointer)
    }

    fn tensor(&self, kind: i32, shape: [i64; 4]) -> *mut GgmlTensor {
        // SAFETY: the context and complete dimension array are live.
        let pointer = unsafe { ggml_new_tensor(self.0, kind, 4, shape.as_ptr()) };
        assert!(!pointer.is_null(), "{}", error());
        pointer
    }

    fn used(&self) -> usize {
        // SAFETY: exclusively owned live context.
        unsafe { ggml_used_mem(self.0) }
    }

    fn compute(&self, tensor: *mut GgmlTensor) -> i32 {
        // SAFETY: all descriptors/backing bytes remain live and exclusive.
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
        let before = self.used();
        // SAFETY: reset only this thread's diagnostic.
        unsafe { crate::llama_rust_clear_error() };
        assert!(call().is_null());
        assert!(!error().is_empty());
        assert_eq!(self.used(), before);
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: all temporary borrows end before the context is released.
        unsafe { ggml_free(self.0) }
    }
}

unsafe fn fresh_header(pointer: *mut GgmlTensor, kind: i32, op: OpCode) {
    assert!(!pointer.is_null(), "{}", error());
    // SAFETY: successful live constructor result.
    let result = unsafe { &*pointer };
    assert_eq!(result.type_, kind);
    assert_eq!(result.op, op.id() as i32);
    assert_eq!(result.flags, 0);
    assert!(result.buffer.is_null());
    assert!(result.extra.is_null());
    assert!(result.view_src.is_null());
    assert_eq!(result.view_offs, 0);
    assert_eq!(result.name, [0; 64]);
}

#[test]
fn repeat_reads_source_type_and_target_shape_without_touching_other_metadata() {
    for no_alloc in [false, true] {
        let context = Context::new(no_alloc);
        let mut a = GgmlTensor {
            type_: 1,
            ne: [1, 2, 1, 1],
            nb: [usize::MAX, 3, 2, 1],
            flags: 15,
            name: [b'x' as _; 64],
            ..GgmlTensor::default()
        };
        let mut b = GgmlTensor {
            type_: -777,
            ne: [3, 4, 1, 1],
            nb: [0, 1, usize::MAX, 7],
            flags: -1,
            name: [b'y' as _; 64],
            ..GgmlTensor::default()
        };
        let before_a = a;
        let before_b = b;
        // SAFETY: construction reads only the live scalar metadata fields.
        unsafe {
            let pointer = ggml_repeat(context.0, &mut a, &mut b);
            fresh_header(pointer, 1, OpCode::REPEAT);
            let result = &*pointer;
            assert_eq!(result.ne, [3, 4, 1, 1]);
            assert_eq!(result.nb, [2, 6, 24, 24]);
            assert_eq!(result.src[0], &mut a as *mut GgmlTensor);
            assert!(result.src[1..].iter().all(|pointer| pointer.is_null()));
            assert_eq!(result.op_params, [0; 16]);
            assert_eq!(result.data.is_null(), no_alloc);
        }
        assert_eq!(
            (a.type_, a.ne, a.nb, a.flags, a.name),
            (
                before_a.type_,
                before_a.ne,
                before_a.nb,
                before_a.flags,
                before_a.name
            )
        );
        assert_eq!(
            (b.type_, b.ne, b.nb, b.flags, b.name),
            (
                before_b.type_,
                before_b.ne,
                before_b.nb,
                before_b.flags,
                before_b.name
            )
        );
    }
}

#[test]
fn repeat_keeps_empty_first_signed_and_packed_metadata_domains() {
    let context = Context::new(true);
    let mut a = GgmlTensor {
        type_: 0,
        ne: [0, i64::MIN, -1, 1],
        ..GgmlTensor::default()
    };
    let mut b = GgmlTensor {
        type_: i32::MAX,
        ne: [4, 0, 1, 1],
        ..GgmlTensor::default()
    };
    // SAFETY: no tensor payload is involved in these constructors.
    unsafe {
        let empty = ggml_repeat(context.0, &mut a, &mut b);
        fresh_header(empty, 0, OpCode::REPEAT);
        assert_eq!((*empty).ne, [4, 0, 1, 1]);
        assert_eq!((*empty).nb, [4, 16, 0, 0]);
        a.ne = [1, 1, 1, 1];
        b.ne = [-2, 1, 1, 1];
        let negative = ggml_repeat(context.0, &mut a, &mut b);
        fresh_header(negative, 0, OpCode::REPEAT);
        assert_eq!((*negative).ne, [-2, 1, 1, 1]);
        assert_eq!(
            (*negative).nb,
            [4, usize::MAX - 7, usize::MAX - 7, usize::MAX - 7]
        );
        assert!((*negative).data.is_null());
    }
    let context = Context::new(false);
    a.type_ = 2;
    a.ne = [32, 1, 1, 1];
    b.ne = [64, 1, 1, 1];
    // SAFETY: only type/ne are read; packed execution is not claimed by REPEAT.
    unsafe {
        let packed = ggml_repeat(context.0, &mut a, &mut b);
        fresh_header(packed, 2, OpCode::REPEAT);
        assert_eq!((*packed).nb, [18, 36, 36, 36]);
        assert!(!(*packed).data.is_null());
    }
}

#[test]
fn concat_preserves_all_axes_and_only_the_original_source_roles() {
    let context = Context::new(true);
    let mut a = GgmlTensor {
        type_: 24,
        ne: [2, 3, 1, 1],
        nb: [9, 8, 7, 6],
        name: [b'a' as _; 64],
        flags: 15,
        ..GgmlTensor::default()
    };
    let mut b = GgmlTensor {
        type_: 24,
        ne: a.ne,
        nb: [usize::MAX; 4],
        name: [b'b' as _; 64],
        ..GgmlTensor::default()
    };
    let cases = [
        (0, [4, 3, 1, 1], [1, 4, 12, 12]),
        (1, [2, 6, 1, 1], [1, 2, 12, 12]),
        (2, [2, 3, 2, 1], [1, 2, 6, 12]),
        (3, [2, 3, 1, 2], [1, 2, 6, 6]),
    ];
    for (axis, shape, strides) in cases {
        // SAFETY: only live metadata is read; no strings or payload are read.
        unsafe {
            let pointer = ggml_concat(context.0, &mut a, &mut b, axis);
            fresh_header(pointer, 24, OpCode::CONCAT);
            let result = &*pointer;
            assert_eq!(result.ne, shape);
            assert_eq!(result.nb, strides);
            assert_eq!(result.op_params[0], axis);
            assert!(result.op_params[1..].iter().all(|&word| word == 0));
            assert_eq!(
                &result.src[..2],
                &[&mut a as *mut GgmlTensor, &mut b as *mut GgmlTensor]
            );
            assert!(result.src[2..].iter().all(|pointer| pointer.is_null()));
        }
    }
}

#[test]
fn concat_signed_and_unsigned_wrapped_metadata_allocations_remain_distinct() {
    let context = Context::new(true);
    let mut a = GgmlTensor {
        type_: 0,
        ne: [4, -2, 1, 1],
        ..GgmlTensor::default()
    };
    let mut b = GgmlTensor {
        type_: 0,
        ne: [4, 1, 1, 1],
        ..GgmlTensor::default()
    };
    // SAFETY: signed descriptors are metadata-only and have no payload.
    unsafe {
        let pointer = ggml_concat(context.0, &mut a, &mut b, 1);
        fresh_header(pointer, 0, OpCode::CONCAT);
        assert_eq!((*pointer).ne, [4, -1, 1, 1]);
        assert_eq!((*pointer).nb, [4, 16, usize::MAX - 15, usize::MAX - 15]);
        assert!((*pointer).data.is_null());
    }
    let context = Context::new(false);
    a.ne = [1, 1, 1, 1];
    b.ne = [(1_i64 << 62) - 1, 1, 1, 1];
    // SAFETY: the source-defined size_t row product wraps to zero; no payload
    // pointer is formed or read, and only bounded tensor metadata is allocated.
    unsafe {
        let pointer = ggml_concat(context.0, &mut a, &mut b, 0);
        fresh_header(pointer, 0, OpCode::CONCAT);
        assert_eq!((*pointer).ne, [1_i64 << 62, 1, 1, 1]);
        assert_eq!((*pointer).nb, [4, 0, 0, 0]);
        assert!((*pointer).data.is_null());
    }
}

#[test]
fn source_assertions_and_undefined_count_operations_fail_before_pool_mutation() {
    let context = Context::new(true);
    let mut a = GgmlTensor {
        type_: 0,
        ne: [-1, 1, 1, 1],
        ..GgmlTensor::default()
    };
    let mut b = GgmlTensor {
        type_: 0,
        ne: [i64::MIN, 1, 1, 1],
        ..GgmlTensor::default()
    };
    context.rejects(|| unsafe { ggml_repeat(context.0, &mut a, &mut b) });
    a.ne = [2, 1, 1, 1];
    b.ne = [3, 1, 1, 1];
    context.rejects(|| unsafe { ggml_repeat(context.0, &mut a, &mut b) });
    for axis in [-1, 4] {
        context.rejects(|| unsafe { ggml_concat(context.0, &mut a, &mut b, axis) });
    }
    b.type_ = 1;
    context.rejects(|| unsafe { ggml_concat(context.0, &mut a, &mut b, 0) });
    b.type_ = 0;
    b.ne = [2, 2, 1, 1];
    context.rejects(|| unsafe { ggml_concat(context.0, &mut a, &mut b, 0) });
    a.ne = [i64::MAX, 1, 1, 1];
    b.ne = [1, 1, 1, 1];
    context.rejects(|| unsafe { ggml_concat(context.0, &mut a, &mut b, 0) });
    a.type_ = 24;
    b.type_ = 24;
    a.ne = [1, i64::MAX - 1, 1, 1];
    b.ne = [1, 1, 1, 1];
    context.rejects(|| unsafe { ggml_concat(context.0, &mut a, &mut b, 1) });
    for (start, stop, step) in [
        (0.0, 0.0, 1.0),
        (0.0, 1.0, 0.0),
        (0.0, 1.0, f32::NAN),
        (0.0, f32::from_bits(0x5f00_0000), 1.0),
    ] {
        context.rejects(|| unsafe { ggml_arange(context.0, start, stop, step) });
    }
}

#[test]
fn arange_keeps_raw_parameters_signed_lengths_and_tiny_wrapped_geometry() {
    let context = Context::new(true);
    // SAFETY: each call creates metadata without reading any tensor payload.
    unsafe {
        let positive = ggml_arange(context.0, -1.0, 1.0, 0.5);
        fresh_header(positive, 0, OpCode::ARANGE);
        let result = &*positive;
        assert_eq!(result.ne, [4, 1, 1, 1]);
        assert_eq!(result.nb, [4, 16, 16, 16]);
        assert_eq!(
            &result.op_params[..3],
            &[0xbf80_0000_u32 as i32, 0x3f80_0000, 0x3f00_0000]
        );
        assert!(result.op_params[3..].iter().all(|&word| word == 0));
        assert!(result.src.iter().all(|pointer| pointer.is_null()));
        let negative = ggml_arange(context.0, 0.0, 1.0, -0.5);
        fresh_header(negative, 0, OpCode::ARANGE);
        assert_eq!((*negative).ne, [-2, 1, 1, 1]);
        assert_eq!(
            (*negative).nb,
            [4, usize::MAX - 7, usize::MAX - 7, usize::MAX - 7]
        );
        for step in [f32::INFINITY, f32::NEG_INFINITY, -2.0] {
            let empty = ggml_arange(context.0, -0.0, 1.0, step);
            fresh_header(empty, 0, OpCode::ARANGE);
            let result = &*empty;
            assert_eq!(result.ne, [0, 1, 1, 1]);
            assert_eq!(result.nb, [4, 0, 0, 0]);
            assert_eq!(
                &result.op_params[..3],
                &[0x8000_0000_u32 as i32, 0x3f80_0000, step.to_bits() as i32]
            );
        }
    }
    let context = Context::new(false);
    // SAFETY: four times INT64_MIN wraps to zero size_t bytes in the original.
    unsafe {
        let wrapped = ggml_arange(context.0, 0.0, 1.0, f32::from_bits(0xa000_0000));
        fresh_header(wrapped, 0, OpCode::ARANGE);
        assert_eq!((*wrapped).ne, [i64::MIN, 1, 1, 1]);
        assert_eq!((*wrapped).nb, [4, 0, 0, 0]);
        assert!((*wrapped).data.is_null());
        assert_ne!(context.compute(wrapped), 0);
    }
}

#[test]
fn repeat_graph_preserves_padded_raw_words_and_ignores_target_type() {
    for kind in [1, 30, 25] {
        let context = Context::new(false);
        let a = context.tensor(kind, [5, 1, 1, 1]);
        let mut target = GgmlTensor {
            type_: -999,
            ne: [4, 4, 1, 1],
            ..GgmlTensor::default()
        };
        let physical = [0x8000_u16, 0x7d01, 0xbeef, 0x3c00, 0xfe01];
        // SAFETY: five allocated words contain the padded two-row source.
        unsafe {
            ptr::copy_nonoverlapping(physical.as_ptr(), (*a).data.cast::<u16>(), physical.len());
            (*a).ne = [2, 2, 1, 1];
            (*a).nb = [2, 6, 12, 12];
            let output = ggml_repeat(context.0, a, &mut target);
            fresh_header(output, kind, OpCode::REPEAT);
            assert_eq!(context.compute(output), 0, "{}", error());
            assert_eq!(
                std::slice::from_raw_parts((*output).data.cast::<u16>(), 16),
                &[
                    0x8000, 0x7d01, 0x8000, 0x7d01, 0x3c00, 0xfe01, 0x3c00, 0xfe01, 0x8000, 0x7d01,
                    0x8000, 0x7d01, 0x3c00, 0xfe01, 0x3c00, 0xfe01,
                ]
            );
            assert_eq!(
                std::slice::from_raw_parts((*a).data.cast::<u16>(), 5),
                &physical
            );
        }
    }
}

#[test]
fn concat_graph_copies_packed_bytes_without_dequantization() {
    let context = Context::new(false);
    let a = context.tensor(2, [96, 1, 1, 1]);
    let b = context.tensor(2, [32, 2, 1, 1]);
    let left: Vec<u8> = [0x11_u8, 0xee, 0x22]
        .into_iter()
        .flat_map(|x| [x; 18])
        .collect();
    let right: Vec<u8> = [0x33_u8, 0x44].into_iter().flat_map(|x| [x; 18]).collect();
    // SAFETY: exact complete packed blocks fit both bounded allocations.
    unsafe {
        ptr::copy_nonoverlapping(left.as_ptr(), (*a).data.cast::<u8>(), left.len());
        ptr::copy_nonoverlapping(right.as_ptr(), (*b).data.cast::<u8>(), right.len());
        (*a).ne = [32, 2, 1, 1];
        (*a).nb = [18, 36, 72, 72];
        let output = ggml_concat(context.0, a, b, 0);
        fresh_header(output, 2, OpCode::CONCAT);
        assert_eq!(context.compute(output), 0, "{}", error());
        let expected: Vec<u8> = [0x11_u8, 0x33, 0x22, 0x44]
            .into_iter()
            .flat_map(|x| [x; 18])
            .collect();
        assert_eq!(
            std::slice::from_raw_parts((*output).data.cast::<u8>(), 72),
            expected
        );
        assert_eq!(std::slice::from_raw_parts((*a).data.cast::<u8>(), 54), left);
    }
}

#[test]
fn arange_graph_has_zero_sources_and_the_literal_source_values() {
    let context = Context::new(false);
    // SAFETY: no numeric source pointers are required for ARANGE.
    unsafe {
        let output = ggml_arange(context.0, -1.0, 1.0, 0.5);
        fresh_header(output, 0, OpCode::ARANGE);
        let lowered = crate::ggml_ops::lower(&*output).unwrap();
        assert!(lowered.sources.is_empty());
        if let llama_tensor::Op::Arange { start, stop, step } = lowered.op {
            assert_eq!(
                [start.to_bits(), stop.to_bits(), step.to_bits()],
                [0xbf80_0000, 0x3f80_0000, 0x3f00_0000]
            );
        } else {
            panic!("wrong lowered operation");
        }
        assert_eq!(context.compute(output), 0, "{}", error());
        assert_eq!(
            std::slice::from_raw_parts((*output).data.cast::<u32>(), 4),
            &[0xbf80_0000, 0xbf00_0000, 0, 0x3f00_0000]
        );
        (&mut (*output).op_params)[..3].copy_from_slice(&[0x3f80_0000, 0, 0xbe80_0000_u32 as i32]);
        assert_eq!(context.compute(output), 0, "{}", error());
        assert_eq!(
            std::slice::from_raw_parts((*output).data.cast::<u32>(), 4),
            &[0x3f80_0000, 0x3f40_0000, 0x3f00_0000, 0x3e80_0000]
        );
        let empty = ggml_arange(context.0, 0.0, 1.0, f32::INFINITY);
        fresh_header(empty, 0, OpCode::ARANGE);
        // The original dispatcher skips an empty output before reading even
        // subsequently changed operation parameter words.
        (*empty).op_params[2] = 0x7fc1_2345_u32 as i32;
        assert_eq!(context.compute(empty), 0, "{}", error());
        assert!((*empty).data.is_null());
    }
}

#[test]
fn from_core_arange_roundtrips_all_three_raw_parameters() {
    let context = Context::new(false);
    let op = llama_tensor::Op::Arange {
        start: -0.0,
        stop: 1.0,
        step: 0.5,
    };
    let descriptor =
        llama_tensor::TensorDesc::contiguous(llama_tensor::DType::F32, [2, 1, 1, 1]).unwrap();
    // SAFETY: no source descriptors or aliases are involved.
    unsafe {
        let output =
            crate::ggml_ops::from_core(&mut *context.0, &op, descriptor, &[], None).unwrap();
        let result = &*output;
        assert_eq!(
            &result.op_params[..3],
            &[0x8000_0000_u32 as i32, 0x3f80_0000, 0x3f00_0000]
        );
        assert!(result.src.iter().all(|pointer| pointer.is_null()));
        let lowered = crate::ggml_ops::lower(result).unwrap();
        if let llama_tensor::Op::Arange { start, stop, step } = lowered.op {
            assert_eq!(
                [start.to_bits(), stop.to_bits(), step.to_bits()],
                [0x8000_0000, 0x3f80_0000, 0x3f00_0000]
            );
        } else {
            panic!("wrong lowered operation");
        }
    }
}

#[test]
fn output_scalar_stride_failures_publish_no_payload() {
    for operation in 0..3 {
        let context = Context::new(false);
        let a = context.tensor(0, [1, 1, 1, 1]);
        let b = context.tensor(0, [1, 1, 1, 1]);
        // SAFETY: all one-element buffers are complete; only metadata is changed.
        unsafe {
            (*a).data.cast::<u32>().write(0x3f80_0000);
            (*b).data.cast::<u32>().write(0x4000_0000);
            let output = match operation {
                0 => ggml_repeat(context.0, a, b),
                1 => {
                    // Keep a live non-null allocation for the zero-length side.
                    (*a).ne[0] = 0;
                    ggml_concat(context.0, a, b, 0)
                }
                _ => ggml_arange(context.0, 0.0, 1.0, 1.0),
            };
            assert!(!output.is_null(), "{}", error());
            (*output).data.cast::<u32>().write(0x5a5a_5a5a);
            (*output).nb[0] = 0;
            assert_ne!(context.compute(output), 0);
            assert!(
                error().contains("native output element/block stride"),
                "{}",
                error()
            );
            assert_eq!((*output).data.cast::<u32>().read(), 0x5a5a_5a5a);
        }
    }
}

#[test]
fn concat_overlapping_output_rows_keep_the_original_left_then_right_tile_order() {
    let context = Context::new(false);
    let a = context.tensor(0, [1, 2, 1, 1]);
    let b = context.tensor(0, [1, 2, 1, 1]);
    // SAFETY: each source has two allocated floats; output has four. The
    // overlapping destination row span remains inside its original allocation.
    unsafe {
        ptr::copy_nonoverlapping([10.0_f32, 20.0].as_ptr(), (*a).data.cast::<f32>(), 2);
        ptr::copy_nonoverlapping([30.0_f32, 40.0].as_ptr(), (*b).data.cast::<f32>(), 2);
        let output = ggml_concat(context.0, a, b, 0);
        assert!(!output.is_null(), "{}", error());
        ptr::write_bytes((*output).data.cast::<u8>(), 0x5a, 16);
        (*output).nb[1] = 4;
        // The literal follows the original's two left row copies, then its
        // two right row copies. Generic packed publication gives [10,20,40].
        assert_eq!(context.compute(output), 0, "{}", error());
        assert_eq!(
            std::slice::from_raw_parts((*output).data.cast::<u32>(), 4),
            &[
                10.0_f32.to_bits(),
                30.0_f32.to_bits(),
                40.0_f32.to_bits(),
                0x5a5a_5a5a,
            ]
        );
    }
}

#[test]
fn repeat_partial_input_output_alias_observes_each_prior_scalar_write() {
    let context = Context::new(false);
    let source = context.tensor(0, [5, 1, 1, 1]);
    let mut target = GgmlTensor {
        type_: 0,
        ne: [4, 1, 1, 1],
        ..GgmlTensor::default()
    };
    let initial = [10.0_f32, 20.0, 30.0, 40.0, 50.0];
    // SAFETY: the five-element allocation covers both declared spans. The
    // shifted output overlaps source cells but never escapes that allocation.
    unsafe {
        let backing = (*source).data.cast::<f32>();
        ptr::copy_nonoverlapping(initial.as_ptr(), backing, initial.len());
        (*source).ne = [2, 1, 1, 1];
        (*source).nb = [4, 8, 8, 8];
        let output = ggml_repeat(context.0, source, &mut target);
        assert!(!output.is_null(), "{}", error());
        (*output).data = backing.add(1).cast();
        // Four scalar assignments propagate the first value; the two-element
        // source must not be snapshotted before the destination is written.
        assert_eq!(context.compute(output), 0, "{}", error());
        assert_eq!(
            std::slice::from_raw_parts(backing, initial.len()),
            &[10.0; 5]
        );
    }
}

#[test]
fn repeat_live_alias_preserves_all_five_dispatched_scalar_word_types() {
    for (kind, width) in [(0, 4), (26, 4), (1, 2), (30, 2), (25, 2)] {
        let context = Context::new(false);
        let source = context.tensor(kind, [5, 1, 1, 1]);
        let mut target = GgmlTensor {
            ne: [4, 1, 1, 1],
            ..GgmlTensor::default()
        };
        // SAFETY: the five-word backing covers both the input and shifted output.
        unsafe {
            let backing = (*source).data.cast::<u8>();
            for index in 0..5 {
                ptr::write_bytes(backing.add(index * width), (index + 1) as u8, width);
            }
            (*source).ne = [2, 1, 1, 1];
            (*source).nb = [width, width * 2, width * 2, width * 2];
            let output = ggml_repeat(context.0, source, &mut target);
            assert!(!output.is_null(), "{}", error());
            (*output).data = backing.add(width).cast();
            assert_eq!(context.compute(output), 0, "{}", error());
            assert_eq!(
                std::slice::from_raw_parts(backing, 5 * width),
                vec![1; 5 * width]
            );
        }
    }
}

#[test]
fn concat_live_input_alias_reads_an_earlier_disjoint_copy() {
    let context = Context::new(false);
    let owner = context.tensor(0, [4, 1, 1, 1]);
    // SAFETY: all three declared spans are inside this four-float allocation.
    unsafe {
        let backing = (*owner).data.cast::<f32>();
        ptr::copy_nonoverlapping([10.0_f32, 20.0, 30.0, 40.0].as_ptr(), backing, 4);
        let mut left = GgmlTensor {
            type_: 0,
            ne: [1; 4],
            nb: [4; 4],
            data: backing.cast(),
            ..GgmlTensor::default()
        };
        let mut right = GgmlTensor {
            data: backing.add(1).cast(),
            ..left
        };
        let output = ggml_concat(context.0, &mut left, &mut right, 0);
        assert!(!output.is_null(), "{}", error());
        (*output).data = backing.add(1).cast();
        // Copy 0->1 changes the later source; copy 1->2 reads that new value.
        // Each individual memcpy is disjoint and defined in the original.
        assert_eq!(context.compute(output), 0, "{}", error());
        assert_eq!(
            std::slice::from_raw_parts(backing, 4),
            &[10.0, 10.0, 10.0, 40.0]
        );
    }
}

#[test]
fn concat_individually_overlapping_memcpy_is_rejected_without_foreign_writes() {
    let context = Context::new(false);
    let owner = context.tensor(0, [4, 1, 1, 1]);
    let right = context.tensor(0, [1; 4]);
    // SAFETY: every declared span fits its allocation; only the source C
    // memcpy non-overlap precondition is violated by the shifted destination.
    unsafe {
        let backing = (*owner).data.cast::<f32>();
        let initial = [10.0_f32, 20.0, 30.0, 40.0];
        ptr::copy_nonoverlapping(initial.as_ptr(), backing, 4);
        (*right).data.cast::<f32>().write(50.0);
        let mut left = GgmlTensor {
            type_: 0,
            ne: [2, 1, 1, 1],
            nb: [4, 8, 8, 8],
            data: backing.cast(),
            ..GgmlTensor::default()
        };
        let output = ggml_concat(context.0, &mut left, right, 0);
        assert!(!output.is_null(), "{}", error());
        (*output).data = backing.add(1).cast();
        assert_ne!(context.compute(output), 0);
        assert!(error().contains("individual memcpy"), "{}", error());
        assert_eq!(std::slice::from_raw_parts(backing, 4), &initial);
    }
}

#[test]
fn concat_strided_source_is_element_first_then_row() {
    let context = Context::new(false);
    let a = context.tensor(0, [4, 1, 1, 1]);
    let b = context.tensor(0, [1, 2, 1, 1]);
    // SAFETY: transposed left rows and overlapping output rows stay in their
    // complete allocations. Each memcpy reads from a separate input allocation.
    unsafe {
        ptr::copy_nonoverlapping(
            [10.0_f32, 20.0, 30.0, 40.0].as_ptr(),
            (*a).data.cast::<f32>(),
            4,
        );
        ptr::copy_nonoverlapping([50.0_f32, 60.0].as_ptr(), (*b).data.cast::<f32>(), 2);
        (*a).ne = [2, 2, 1, 1];
        (*a).nb = [8, 4, 16, 16];
        let output = ggml_concat(context.0, a, b, 0);
        assert!(!output.is_null(), "{}", error());
        ptr::write_bytes((*output).data.cast::<u8>(), 0x5a, 24);
        (*output).nb[1] = 4;
        assert_eq!(context.compute(output), 0, "{}", error());
        assert_eq!(
            std::slice::from_raw_parts((*output).data.cast::<u32>(), 6),
            &[
                10.0_f32.to_bits(),
                30.0_f32.to_bits(),
                50.0_f32.to_bits(),
                60.0_f32.to_bits(),
                0x5a5a_5a5a,
                0x5a5a_5a5a,
            ]
        );
    }
}

#[test]
fn concat_starts_a_new_left_then_right_tile_at_row_32() {
    let context = Context::new(false);
    let a = context.tensor(0, [1, 33, 1, 1]);
    let b = context.tensor(0, [1, 33, 1, 1]);
    // SAFETY: all source/output allocations are complete and exclusive.
    unsafe {
        for row in 0..33 {
            (*a).data.cast::<f32>().add(row).write(100.0 + row as f32);
            (*b).data.cast::<f32>().add(row).write(1000.0 + row as f32);
        }
        let output = ggml_concat(context.0, a, b, 0);
        assert!(!output.is_null(), "{}", error());
        ptr::write_bytes((*output).data.cast::<u8>(), 0x5a, 66 * 4);
        (*output).nb[1] = 4;
        assert_eq!(context.compute(output), 0, "{}", error());
        let actual = std::slice::from_raw_parts((*output).data.cast::<u32>(), 66);
        assert_eq!(actual[0], 100.0_f32.to_bits());
        for row in 0..31 {
            assert_eq!(actual[row + 1], (1000.0 + row as f32).to_bits());
        }
        assert_eq!(
            &actual[32..34],
            &[132.0_f32.to_bits(), 1032.0_f32.to_bits()]
        );
        assert_eq!(&actual[34..], &[0x5a5a_5a5a; 32]);
    }
}

#[test]
fn arange_reshaped_output_writes_flat_bytes_and_checks_its_complete_span() {
    let context = Context::new(false);
    // SAFETY: the original six-float allocation covers the reshaped span.
    unsafe {
        let output = ggml_arange(context.0, 0.0, 6.0, 1.0);
        assert!(!output.is_null(), "{}", error());
        (*output).ne = [2, 2, 1, 1];
        (*output).nb = [4, 12, 24, 24];
        (*output).op_params[1] = 4.0_f32.to_bits() as i32;
        ptr::write_bytes((*output).data.cast::<u8>(), 0x5a, 24);
        assert_eq!(context.compute(output), 0, "{}", error());
        assert_eq!(
            std::slice::from_raw_parts((*output).data.cast::<u32>(), 6),
            &[
                0.0_f32.to_bits(),
                1.0_f32.to_bits(),
                2.0_f32.to_bits(),
                3.0_f32.to_bits(),
                0x5a5a_5a5a,
                0x5a5a_5a5a,
            ]
        );
        (*output).nb[1] = 0;
        ptr::write_bytes((*output).data.cast::<u8>(), 0x5a, 24);
        assert_ne!(context.compute(output), 0);
        assert!(error().contains("flat graph output exceeds"), "{}", error());
        assert_eq!(
            std::slice::from_raw_parts((*output).data.cast::<u32>(), 6),
            &[0x5a5a_5a5a; 6]
        );
    }
}

#[test]
fn concat_graph_plan_preserves_the_literal_four_axis_orders() {
    let cases = [
        (0, [1, 2, 11, 12, 3, 4, 13, 14, 5, 6, 15, 16, 7, 8, 17, 18]),
        (1, [1, 2, 3, 4, 11, 12, 13, 14, 5, 6, 7, 8, 15, 16, 17, 18]),
        (2, [1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18]),
        (3, [1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18]),
    ];
    for (axis, expected) in cases {
        let context = Context::new(false);
        let a = context.tensor(26, [2, 2, 2, 1]);
        let b = context.tensor(26, [2, 2, 2, 1]);
        // SAFETY: all initialized I32 inputs and the output allocation are complete.
        unsafe {
            ptr::copy_nonoverlapping(
                [1_i32, 2, 3, 4, 5, 6, 7, 8].as_ptr(),
                (*a).data.cast::<i32>(),
                8,
            );
            ptr::copy_nonoverlapping(
                [11_i32, 12, 13, 14, 15, 16, 17, 18].as_ptr(),
                (*b).data.cast::<i32>(),
                8,
            );
            let output = ggml_concat(context.0, a, b, axis);
            assert!(!output.is_null(), "{}", error());
            assert_eq!(context.compute(output), 0, "{}", error());
            assert_eq!(
                std::slice::from_raw_parts((*output).data.cast::<i32>(), 16),
                &expected
            );
        }
    }
}

#[test]
fn failure_after_a_live_alias_copy_rolls_back_the_entire_foreign_graph() {
    let context = Context::new(false);
    let source = context.tensor(0, [5, 1, 1, 1]);
    let mut target = GgmlTensor {
        ne: [4, 1, 1, 1],
        ..GgmlTensor::default()
    };
    // SAFETY: both complete outputs and the aliased source backing stay live.
    unsafe {
        let backing = (*source).data.cast::<f32>();
        let initial = [10.0_f32, 20.0, 30.0, 40.0, 50.0];
        ptr::copy_nonoverlapping(initial.as_ptr(), backing, 5);
        (*source).ne = [2, 1, 1, 1];
        (*source).nb = [4, 8, 8, 8];
        let repeated = ggml_repeat(context.0, source, &mut target);
        assert!(!repeated.is_null(), "{}", error());
        (*repeated).data = backing.add(1).cast();
        let invalid = ggml_arange(context.0, 0.0, 2.0, 1.0);
        assert!(!invalid.is_null(), "{}", error());
        (*invalid).op_params[1] = 3.0_f32.to_bits() as i32;
        let graph = ggml_new_graph_custom(context.0, 32, 0);
        assert!(!graph.is_null(), "{}", error());
        ggml_build_forward_expand(graph, repeated);
        ggml_build_forward_expand(graph, invalid);
        assert!(error().is_empty(), "{}", error());
        assert_ne!(ggml_graph_compute_with_ctx(context.0, graph, 1), 0);
        assert!(
            error().contains("ARANGE output element count differs"),
            "{}",
            error()
        );
        assert_eq!(std::slice::from_raw_parts(backing, 5), &initial);
    }
}
