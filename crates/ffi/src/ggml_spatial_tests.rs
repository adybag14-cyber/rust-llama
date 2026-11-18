//! Literal results from the frozen constructor/kernel observer. The context and
//! graph calls below execute the production Rust path, including publication.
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
fn expected(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}
unsafe fn output_header(
    pointer: *mut GgmlTensor,
    input: *mut GgmlTensor,
    op: OpCode,
    kind: i32,
    ne: [i64; 4],
    nb: [usize; 4],
    parameters: &[i32],
) {
    assert!(!pointer.is_null(), "{}", error());
    let tensor = unsafe { &*pointer };
    assert_eq!(tensor.type_, kind);
    assert_eq!(tensor.op, op.id() as i32);
    assert_eq!(tensor.ne, ne);
    assert_eq!(tensor.nb, nb);
    assert_eq!(&tensor.op_params[..parameters.len()], parameters);
    assert!(tensor.op_params[parameters.len()..].iter().all(|&p| p == 0));
    assert_eq!(tensor.src[0], input);
    assert!(tensor.src[1..].iter().all(|p| p.is_null()));
    assert_eq!(tensor.flags, 0);
    assert_eq!(tensor.name, [0; 64]);
    assert!(tensor.buffer.is_null());
    assert!(tensor.extra.is_null());
    assert!(tensor.view_src.is_null());
    assert_eq!(tensor.view_offs, 0);
}

#[test]
fn padding_metadata_retains_signed_parameters_and_ignores_unread_source_fields() {
    for no_alloc in [false, true] {
        let context = Context::new(no_alloc);
        let mut source = GgmlTensor {
            type_: 1,
            ne: [3, 2, 1, 1],
            nb: [usize::MAX; 4],
            flags: 15,
            name: [b'x' as _; 64],
            ..GgmlTensor::default()
        };
        let original = source;
        unsafe {
            let out = ggml_pad_ext(context.0, &mut source, -1, 2, 1, 0, 0, 0, 0, 0);
            output_header(
                out,
                &mut source,
                OpCode::PAD,
                1,
                [4, 3, 1, 1],
                [2, 8, 24, 24],
                &[-1, 2, 1, 0, 0, 0, 0, 0, 0],
            );
            assert_eq!((*out).data.is_null(), no_alloc);
            let circular = ggml_pad_ext_circular(context.0, &mut source, 1, 1, 0, 0, 0, 0, 0, 0);
            output_header(
                circular,
                &mut source,
                OpCode::PAD,
                1,
                [5, 2, 1, 1],
                [2, 10, 20, 20],
                &[1, 1, 0, 0, 0, 0, 0, 0, 1],
            );
        }
        assert_eq!(
            (
                source.type_,
                source.ne,
                source.nb,
                source.flags,
                source.name
            ),
            (
                original.type_,
                original.ne,
                original.nb,
                original.flags,
                original.name
            )
        );
    }
}

#[test]
fn padding_construction_preserves_negative_output_metadata_in_no_alloc_context() {
    let context = Context::new(true);
    let mut source = GgmlTensor {
        type_: 0,
        ne: [1, 1, 1, 1],
        ..GgmlTensor::default()
    };
    unsafe {
        let out = ggml_pad(context.0, &mut source, -3, 0, 0, 0);
        output_header(
            out,
            &mut source,
            OpCode::PAD,
            0,
            [-2, 1, 1, 1],
            [4, usize::MAX - 7, usize::MAX - 7, usize::MAX - 7],
            &[0, -3, 0, 0, 0, 0, 0, 0, 0],
        );
        assert!((*out).data.is_null());
    }
}

#[test]
fn padding_literal_right_and_extended_outputs_match_frozen_cpu() {
    let context = Context::new(false);
    let source = context.f32([3, 2, 1, 1], &[1., 2., 3., 4., 5., 6.]);
    unsafe {
        let right = ggml_pad(context.0, source, 1, 1, 0, 0);
        output_header(
            right,
            source,
            OpCode::PAD,
            0,
            [4, 3, 1, 1],
            [4, 16, 48, 48],
            &[0, 1, 0, 1, 0, 0, 0, 0, 0],
        );
        assert_eq!(context.compute(right), 0, "{}", error());
        assert_eq!(
            words(right, 12),
            expected(&[1., 2., 3., 0., 4., 5., 6., 0., 0., 0., 0., 0.])
        );
        let extended = ggml_pad_ext(context.0, source, 1, 2, 1, 0, 0, 0, 0, 0);
        assert_eq!(context.compute(extended), 0, "{}", error());
        assert_eq!(
            words(extended, 18),
            expected(&[
                0., 0., 0., 0., 0., 0., 0., 1., 2., 3., 0., 0., 0., 4., 5., 6., 0., 0.
            ])
        );
    }
}

#[test]
fn signed_padding_can_crop_part_or_all_of_the_input() {
    let context = Context::new(false);
    let source = context.f32([3, 2, 1, 1], &[1., 2., 3., 4., 5., 6.]);
    unsafe {
        let crop = ggml_pad_ext(context.0, source, -1, 2, 0, -1, 0, 0, 0, 0);
        assert_eq!(context.compute(crop), 0, "{}", error());
        assert_eq!(words(crop, 4), expected(&[2., 3., 0., 0.]));
        let all = ggml_pad_ext(context.0, source, -4, 5, 0, 0, 0, 0, 0, 0);
        assert_eq!(context.compute(all), 0, "{}", error());
        assert_eq!(words(all, 8), vec![0; 8]);
    }
}

#[test]
fn circular_padding_uses_every_axis_and_retains_the_circular_word() {
    let context = Context::new(false);
    let source = context.f32([3, 2, 1, 1], &[1., 2., 3., 4., 5., 6.]);
    unsafe {
        let right = ggml_pad_circular(context.0, source, 2, 1, 0, 0);
        assert_eq!(context.compute(right), 0, "{}", error());
        assert_eq!(
            words(right, 15),
            expected(&[1., 2., 3., 1., 2., 4., 5., 6., 4., 5., 1., 2., 3., 1., 2.])
        );
        let both = ggml_pad_ext_circular(context.0, source, 2, 1, 1, 1, 0, 0, 0, 0);
        output_header(
            both,
            source,
            OpCode::PAD,
            0,
            [6, 4, 1, 1],
            [4, 24, 96, 96],
            &[2, 1, 1, 1, 0, 0, 0, 0, 1],
        );
        assert_eq!(context.compute(both), 0, "{}", error());
        assert_eq!(
            words(both, 24),
            expected(&[
                5., 6., 4., 5., 6., 4., 2., 3., 1., 2., 3., 1., 5., 6., 4., 5., 6., 4., 2., 3., 1.,
                2., 3., 1.
            ])
        );
    }
}

#[test]
fn reflection_and_roll_match_literal_multidimensional_outputs() {
    let context = Context::new(false);
    let source = context.f32([3, 2, 1, 1], &[1., 2., 3., 4., 5., 6.]);
    unsafe {
        let reflected = ggml_pad_reflect_1d(context.0, source, 2, 1);
        output_header(
            reflected,
            source,
            OpCode::PAD_REFLECT_1D,
            0,
            [6, 2, 1, 1],
            [4, 24, 48, 48],
            &[2, 1],
        );
        assert_eq!(context.compute(reflected), 0, "{}", error());
        assert_eq!(
            words(reflected, 12),
            expected(&[3., 2., 1., 2., 3., 2., 6., 5., 4., 5., 6., 5.])
        );
        let rolled = ggml_roll(context.0, source, 1, -1, 0, 0);
        output_header(
            rolled,
            source,
            OpCode::ROLL,
            0,
            [3, 2, 1, 1],
            [4, 12, 24, 24],
            &[1, -1, 0, 0],
        );
        assert_eq!(context.compute(rolled), 0, "{}", error());
        assert_eq!(words(rolled, 6), expected(&[6., 4., 5., 3., 1., 2.]));
    }
}

#[test]
fn padding_reads_noncontiguous_source_and_writes_flat_destination() {
    let context = Context::new(false);
    let mut input: Vec<f32> = (1..=10).map(|i| i as f32).collect();
    let mut source = GgmlTensor {
        type_: 0,
        ne: [2, 2, 1, 1],
        nb: [8, 20, 40, 40],
        data: input.as_mut_ptr().cast(),
        ..GgmlTensor::default()
    };
    unsafe {
        let out = ggml_pad(context.0, &mut source, 1, 0, 0, 0);
        assert_eq!(context.compute(out), 0, "{}", error());
        assert_eq!(words(out, 6), expected(&[1., 3., 0., 6., 8., 0.]));
    }
    let source = context.f32([3, 2, 1, 1], &[1., 2., 3., 4., 5., 6.]);
    let mut destination = vec![99.0f32; 12];
    unsafe {
        let out = ggml_pad(context.0, source, 1, 0, 0, 0);
        (*out).nb = [4, 24, 48, 48];
        (*out).data = destination.as_mut_ptr().cast();
        assert_eq!(context.compute(out), 0, "{}", error());
    }
    assert_eq!(
        destination,
        [1., 2., 3., 0., 4., 5., 6., 0., 99., 99., 99., 99.]
    );
}

#[test]
fn padding_empty_inputs_produce_zeros_and_empty_outputs_skip_kernels() {
    let context = Context::new(false);
    unsafe {
        let source = context.f32([0, 1, 1, 1], &[]);
        let out = ggml_pad(context.0, source, 3, 0, 0, 0);
        assert_eq!(context.compute(out), 0, "{}", error());
        assert_eq!(words(out, 3), [0; 3]);
        let rows = context.f32([2, 0, 1, 1], &[]);
        let out = ggml_pad_ext(context.0, rows, 0, 0, 1, 1, 0, 0, 0, 0);
        assert_eq!(context.compute(out), 0, "{}", error());
        assert_eq!(words(out, 4), [0; 4]);
        // Source dtype is unsupported for a nonempty PAD, but an empty result
        // returns from the frozen dispatcher before dtype dispatch.
        let half = context.tensor(1, [3, 2, 1, 1]);
        let empty = ggml_pad(context.0, half, -3, 0, 0, 0);
        assert_eq!(context.compute(empty), 0, "{}", error());
        let square = context.tensor(0, [0, 0, 1, 1]);
        let empty = ggml_tri(context.0, square, -7);
        assert_eq!(context.compute(empty), 0, "{}", error());
    }
}

#[test]
fn triangular_masks_preserve_enum_values_and_all_batches() {
    let context = Context::new(false);
    let source = context.f32(
        [3, 3, 2, 1],
        &(1..=18).map(|n| n as f32).collect::<Vec<_>>(),
    );
    let literals: [[f32; 18]; 4] = [
        [
            1., 2., 3., 0., 5., 6., 0., 0., 9., 10., 11., 12., 0., 14., 15., 0., 0., 18.,
        ],
        [
            0., 2., 3., 0., 0., 6., 0., 0., 0., 0., 11., 12., 0., 0., 15., 0., 0., 0.,
        ],
        [
            1., 0., 0., 4., 5., 0., 7., 8., 9., 10., 0., 0., 13., 14., 0., 16., 17., 18.,
        ],
        [
            0., 0., 0., 4., 0., 0., 7., 8., 0., 0., 0., 0., 13., 0., 0., 16., 17., 0.,
        ],
    ];
    for (kind, literal) in literals.iter().enumerate() {
        unsafe {
            let out = ggml_tri(context.0, source, kind as i32);
            output_header(
                out,
                source,
                OpCode::TRI,
                0,
                [3, 3, 2, 1],
                [4, 12, 36, 72],
                &[kind as i32],
            );
            assert_eq!(context.compute(out), 0, "{}", error());
            assert_eq!(words(out, 18), expected(literal));
        }
    }
}

#[test]
fn copying_transforms_preserve_nan_payload_negative_zero_and_subnormal_bits() {
    let context = Context::new(false);
    let source = context.tensor(0, [4, 1, 1, 1]);
    let bits = [0x7fc12345u32, 0x80000000, 0x00000001, 0xff800000];
    unsafe {
        ptr::copy_nonoverlapping(bits.as_ptr(), (*source).data.cast::<u32>(), 4);
        let padded = ggml_pad_ext(context.0, source, 1, 2, 0, 0, 0, 0, 0, 0);
        assert_eq!(context.compute(padded), 0, "{}", error());
        assert_eq!(
            words(padded, 7),
            [0, bits[0], bits[1], bits[2], bits[3], 0, 0]
        );
        let rolled = ggml_roll(context.0, source, 1, 0, 0, 0);
        assert_eq!(context.compute(rolled), 0, "{}", error());
        assert_eq!(words(rolled, 4), [bits[3], bits[0], bits[1], bits[2]]);
    }
}

#[test]
fn constructor_rejections_leave_context_allocation_unchanged() {
    let context = Context::new(true);
    let source = context.tensor(0, [3, 2, 1, 1]);
    context.rejects(|| unsafe { ggml_pad_reflect_1d(context.0, source, -1, 0) });
    context.rejects(|| unsafe { ggml_pad_reflect_1d(context.0, source, 3, 0) });
    context.rejects(|| unsafe { ggml_roll(context.0, source, 3, 0, 0, 0) });
    context.rejects(|| unsafe { ggml_roll(context.0, source, 0, -2, 0, 0) });
    context.rejects(|| unsafe { ggml_tri(context.0, source, 0) });
    unsafe {
        (*source).nb[0] = 8;
    }
    context.rejects(|| unsafe { ggml_roll(context.0, source, 0, 0, 0, 0) });
    context.rejects(|| unsafe { ggml_pad_reflect_1d(context.0, source, 1, 1) });
    let mut overflow = GgmlTensor {
        type_: 0,
        ne: [i64::MAX, 1, 1, 1],
        nb: [4; 4],
        ..GgmlTensor::default()
    };
    context.rejects(|| unsafe { ggml_pad_ext(context.0, &mut overflow, 1, -1, 0, 0, 0, 0, 0, 0) });
    overflow.ne[0] = i64::MIN;
    context.rejects(|| unsafe { ggml_roll(context.0, &mut overflow, 0, 0, 0, 0) });
}

#[test]
fn metadata_acceptance_does_not_pretend_invalid_cpu_execution_is_supported() {
    let context = Context::new(false);
    unsafe {
        let square = context.f32([2, 2, 1, 1], &[1., 2., 3., 4.]);
        let out = ggml_tri(context.0, square, -7);
        assert!(!out.is_null());
        assert_eq!((*out).op_params[0], -7);
        ptr::write_bytes((*out).data.cast::<u8>(), 0x55, 16);
        assert_ne!(context.compute(out), 0);
        assert!(!error().is_empty());
        assert_eq!(words(out, 4), [0x55555555; 4]);
        let half = context.tensor(1, [3, 2, 1, 1]);
        let padded = ggml_pad(context.0, half, 1, 0, 0, 0);
        assert!(!padded.is_null());
        ptr::write_bytes((*padded).data.cast::<u8>(), 0x33, 16);
        assert_ne!(context.compute(padded), 0);
        assert!(!error().is_empty());
        assert_eq!(words(padded, 4), [0x33333333; 4]);
        let rolled = ggml_roll(context.0, half, 1, 0, 0, 0);
        assert!(!rolled.is_null());
        assert_ne!(context.compute(rolled), 0);
        assert!(!error().is_empty());
    }
}

#[test]
fn undefined_circular_access_and_bad_output_stride_fail_before_publication() {
    let context = Context::new(false);
    let source = context.f32([3, 1, 1, 1], &[1., 2., 3.]);
    unsafe {
        let out = ggml_pad_ext_circular(context.0, source, 4, 0, 0, 0, 0, 0, 0, 0);
        assert!(!out.is_null());
        ptr::write_bytes((*out).data.cast::<u8>(), 0x22, 28);
        assert_ne!(context.compute(out), 0);
        assert_eq!(words(out, 7), [0x22222222; 7]);
        let valid = ggml_pad(context.0, source, 1, 0, 0, 0);
        let mut target = vec![42.0f32; 8];
        (*valid).data = target.as_mut_ptr().cast();
        (*valid).nb = [8, 32, 32, 32];
        assert_ne!(context.compute(valid), 0);
        assert_eq!(target, [42.; 8]);
    }
}

#[test]
fn circular_padding_accepts_defined_negative_dividend_multiples() {
    let context = Context::new(false);
    unsafe {
        let a = context.f32([1, 1, 1, 1], &[7.]);
        let out = ggml_pad_ext_circular(context.0, a, 2, -2, 0, 0, 0, 0, 0, 0);
        assert_eq!(context.compute(out), 0, "{}", error());
        assert_eq!(words(out, 1), expected(&[7.]));
        let a = context.f32([2, 1, 1, 1], &[1., 2.]);
        let out = ggml_pad_ext_circular(context.0, a, 4, -5, 0, 0, 0, 0, 0, 0);
        assert_eq!(context.compute(out), 0, "{}", error());
        assert_eq!(words(out, 1), expected(&[1.]));
    }
}

#[test]
fn circular_pad_roll_reflect_and_tri_observe_prior_aliased_scalar_writes() {
    let context = Context::new(false);
    unsafe {
        let mut backing: Vec<f32> = vec![1., 2., 3., 99.];
        let mut source = GgmlTensor {
            ne: [3, 1, 1, 1],
            nb: [4, 12, 12, 12],
            data: backing.as_mut_ptr().cast(),
            ..GgmlTensor::default()
        };
        let out = ggml_pad_ext_circular(context.0, &mut source, 1, 0, 0, 0, 0, 0, 0, 0);
        (*out).data = backing.as_mut_ptr().cast();
        assert_eq!(context.compute(out), 0, "{}", error());
        assert_eq!(backing, [3., 3., 3., 3.]);

        let mut backing: Vec<f32> = vec![1., 2., 3.];
        let mut source = GgmlTensor {
            ne: [3, 1, 1, 1],
            nb: [4, 12, 12, 12],
            data: backing.as_mut_ptr().cast(),
            ..GgmlTensor::default()
        };
        let out = ggml_roll(context.0, &mut source, 1, 0, 0, 0);
        (*out).data = backing.as_mut_ptr().cast();
        assert_eq!(context.compute(out), 0, "{}", error());
        assert_eq!(backing, [3., 3., 3.]);

        let mut backing: Vec<f32> = vec![1., 2., 3., 99.];
        let mut source = GgmlTensor {
            ne: [3, 1, 1, 1],
            nb: [4, 12, 12, 12],
            data: backing.as_mut_ptr().cast(),
            ..GgmlTensor::default()
        };
        let out = ggml_pad_reflect_1d(context.0, &mut source, 1, 0);
        (*out).data = backing.as_mut_ptr().cast();
        assert_eq!(context.compute(out), 0, "{}", error());
        assert_eq!(backing, [1., 1., 1., 1.]);

        let mut backing: Vec<f32> = vec![1., 2., 3., 4., 99.];
        let mut source = GgmlTensor {
            ne: [2, 2, 1, 1],
            nb: [4, 8, 16, 16],
            data: backing.as_mut_ptr().cast(),
            ..GgmlTensor::default()
        };
        let out = ggml_tri(context.0, &mut source, 0);
        (*out).data = backing.as_mut_ptr().add(1).cast();
        assert_eq!(context.compute(out), 0, "{}", error());
        assert_eq!(backing, [1., 1., 1., 0., 0.]);
    }
}

#[test]
fn pad_scalar_and_row_memcpy_paths_preserve_cross_copy_dependencies() {
    let context = Context::new(false);
    unsafe {
        let mut backing: Vec<f32> = vec![1., 2., 3., 99., 99.];
        let mut source = GgmlTensor {
            ne: [3, 1, 1, 1],
            nb: [4, 12, 12, 12],
            data: backing.as_mut_ptr().cast(),
            ..GgmlTensor::default()
        };
        let out = ggml_pad_ext(context.0, &mut source, -1, 1, 0, 0, 0, 0, 0, 0);
        (*out).data = backing.as_mut_ptr().add(2).cast();
        assert_eq!(context.compute(out), 0, "{}", error());
        assert_eq!(backing, [1., 2., 2., 2., 0.]);

        let mut backing: Vec<f32> = vec![1., 99., 2., 99., 99.];
        let mut source = GgmlTensor {
            ne: [1, 2, 1, 1],
            nb: [4, 8, 16, 16],
            data: backing.as_mut_ptr().cast(),
            ..GgmlTensor::default()
        };
        let out = ggml_pad(context.0, &mut source, 1, 0, 0, 0);
        (*out).data = backing.as_mut_ptr().add(1).cast();
        // Individual row memcpys are disjoint. The first trailing zero-fill
        // nevertheless overwrites the second input row before it is read.
        assert_eq!(context.compute(out), 0, "{}", error());
        assert_eq!(backing, [1., 1., 0., 0., 0.]);
    }
}

#[test]
fn pad_individual_memcpy_overlap_is_rejected_without_foreign_writes() {
    let context = Context::new(false);
    let mut backing: Vec<f32> = vec![1., 2., 3., 99.];
    let mut source = GgmlTensor {
        ne: [3, 1, 1, 1],
        nb: [4, 12, 12, 12],
        data: backing.as_mut_ptr().cast(),
        ..GgmlTensor::default()
    };
    unsafe {
        let out = ggml_pad(context.0, &mut source, 1, 0, 0, 0);
        (*out).data = backing.as_mut_ptr().cast();
        assert_ne!(context.compute(out), 0);
        assert!(error().contains("memcpy"));
    }
    assert_eq!(backing, [1., 2., 3., 99.]);
}

#[test]
fn roll_rounds_complete_row_byte_offsets_before_float_addressing() {
    let context = Context::new(false);
    let mut input: Vec<f32> = vec![1., 2., 3., 4.];
    let mut source = GgmlTensor {
        ne: [2, 2, 1, 1],
        nb: [4, 5, 10, 10],
        data: input.as_mut_ptr().cast(),
        ..GgmlTensor::default()
    };
    unsafe {
        let out = ggml_roll(context.0, &mut source, 0, 0, 0, 0);
        assert_eq!(context.compute(out), 0, "{}", error());
        assert_eq!(words(out, 4), expected(&[1., 2., 2., 3.]));
        let source = context.f32([2, 2, 1, 1], &[1., 2., 3., 4.]);
        let out = ggml_roll(context.0, source, 0, 0, 0, 0);
        let mut output = vec![99.0f32; 4];
        (*out).data = output.as_mut_ptr().cast();
        (*out).nb = [4, 5, 10, 10];
        assert_eq!(context.compute(out), 0, "{}", error());
        assert_eq!(output, [1., 3., 4., 99.]);
    }
}
