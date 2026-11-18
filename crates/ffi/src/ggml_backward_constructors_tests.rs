//! Literal frozen constructor contracts and exact public backward graph checks.
//! Independent original-provider replay remains a separate qualification gate.

use super::*;
use crate::GgmlInitParams;
use crate::ggml::*;
use std::ffi::CStr;

fn error() -> String {
    // SAFETY: copy the thread-local diagnostic before the next exported call.
    unsafe { CStr::from_ptr(crate::llama_rust_last_error()) }
        .to_string_lossy()
        .into_owned()
}

struct Context(*mut GgmlContext);

impl Context {
    fn new(no_alloc: bool) -> Self {
        // SAFETY: the context owns the requested bounded pool.
        let context = unsafe {
            ggml_init(GgmlInitParams {
                mem_size: 131_072,
                mem_buffer: ptr::null_mut(),
                no_alloc: u8::from(no_alloc),
            })
        };
        assert!(!context.is_null(), "{}", error());
        Self(context)
    }

    fn used(&self) -> usize {
        // SAFETY: this test exclusively owns the live context.
        unsafe { ggml_used_mem(self.0) }
    }

    fn tensor(&self, kind: i32, shape: [i64; 4]) -> *mut GgmlTensor {
        // SAFETY: the context and all four dimensions live through this call.
        let result = unsafe { ggml_new_tensor(self.0, kind, 4, shape.as_ptr()) };
        assert!(!result.is_null(), "{}", error());
        result
    }

    fn f32(&self, shape: [i64; 4], values: &[f32]) -> *mut GgmlTensor {
        assert_eq!(shape.iter().product::<i64>(), values.len() as i64);
        let result = self.tensor(0, shape);
        // SAFETY: this live contiguous tensor owns exactly values.len() F32 slots.
        unsafe {
            assert!(!(*result).data.is_null());
            ptr::copy_nonoverlapping(values.as_ptr(), (*result).data.cast(), values.len());
        }
        result
    }

    fn compute_status(&self, tensor: *mut GgmlTensor) -> i32 {
        // SAFETY: graph descriptors and every payload remain live and owned.
        unsafe {
            let graph = ggml_new_graph_custom(self.0, 32, 0);
            assert!(!graph.is_null(), "{}", error());
            ggml_build_forward_expand(graph, tensor);
            assert!(error().is_empty(), "{}", error());
            ggml_graph_compute_with_ctx(self.0, graph, 1)
        }
    }

    fn compute(&self, tensor: *mut GgmlTensor) {
        assert_eq!(self.compute_status(tensor), 0, "{}", error());
    }

    fn rejected(&self, before: usize, result: *mut GgmlTensor, reason: &str) {
        assert!(result.is_null());
        assert!(error().contains(reason), "{}", error());
        assert_eq!(self.used(), before);
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: this is the sole owning handle and all temporary borrows ended.
        unsafe { ggml_free(self.0) }
    }
}

unsafe fn header(result: *mut GgmlTensor, op: i32, sources: &[*mut GgmlTensor]) {
    assert!(!result.is_null(), "{}", error());
    // SAFETY: callers pass successful constructor results from a live context.
    let value = unsafe { &*result };
    assert_eq!(value.op, op);
    assert_eq!(value.flags, 0);
    assert_eq!(&value.src[..sources.len()], sources);
    assert!(
        value.src[sources.len()..]
            .iter()
            .all(|source| source.is_null())
    );
    assert!(value.buffer.is_null());
}

unsafe fn words(tensor: *mut GgmlTensor, expected: &[f32]) {
    // SAFETY: callers provide a live contiguous F32 tensor of the expected length.
    let actual =
        unsafe { std::slice::from_raw_parts((*tensor).data.cast::<f32>(), expected.len()) };
    assert_eq!(
        actual
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        expected
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    );
}

#[test]
fn softmax_backward_metadata_preserves_parameter_bits_without_execution_checks() {
    for no_alloc in [false, true] {
        let context = Context::new(no_alloc);
        let mut gradient = GgmlTensor {
            type_: 30,
            ne: [4, 2, 1, 1],
            nb: [usize::MAX; 4],
            flags: 15,
            name: [b'x' as _; 64],
            ..GgmlTensor::default()
        };
        let original = gradient;
        for (scale, bias) in [(0x8000_0000, 0x7fc0_1234), (0x7f80_0000, 0xff80_0001)] {
            // SAFETY: duplicate construction reads only gradient type and shape.
            // The frozen routine stores b without dereferencing it.
            unsafe {
                let result = ggml_soft_max_ext_back(
                    context.0,
                    &mut gradient,
                    ptr::null_mut(),
                    f32::from_bits(scale),
                    f32::from_bits(bias),
                );
                header(result, 47, &[&mut gradient, ptr::null_mut()]);
                let result_value = &*result;
                assert_eq!(result_value.type_, 30);
                assert_eq!(result_value.ne, [4, 2, 1, 1]);
                assert_eq!(result_value.nb, [2, 8, 16, 16]);
                assert_eq!(result_value.data.is_null(), no_alloc);
                assert!(result_value.view_src.is_null());
                assert_eq!(result_value.name, [0; 64]);
                assert_eq!(result_value.op_params[0] as u32, scale);
                assert_eq!(result_value.op_params[1] as u32, bias);
                assert!(result_value.op_params[2..].iter().all(|&word| word == 0));
            }
        }
        assert_eq!(gradient, original);
    }
}

#[test]
fn softmax_backward_inplace_keeps_canonical_alias_without_payload_mutation() {
    for no_alloc in [false, true] {
        let context = Context::new(no_alloc);
        let mut payload = [7.0_f32; 8];
        let mut base = GgmlTensor {
            type_: 0,
            ne: [8, 1, 1, 1],
            nb: [4, 32, 32, 32],
            data: payload.as_mut_ptr().cast(),
            ..GgmlTensor::default()
        };
        let mut gradient = GgmlTensor {
            type_: 0,
            ne: [2, 1, 1, 1],
            nb: [4, 16, 16, 16],
            flags: 15,
            view_src: &mut base,
            view_offs: 4,
            data: payload.as_mut_ptr().wrapping_add(1).cast(),
            ..GgmlTensor::default()
        };
        for (destination, byte) in gradient.name.iter_mut().zip(b"gradient") {
            *destination = *byte as _;
        }
        let original = [base, gradient];
        // SAFETY: descriptors and canonical owner remain live; construction reads no payload.
        unsafe {
            let result = ggml_soft_max_ext_back_inplace(
                context.0,
                &mut gradient,
                ptr::null_mut(),
                -0.0,
                f32::from_bits(0x7fc0_1234),
            );
            header(result, 47, &[&mut gradient, ptr::null_mut()]);
            let result_value = &*result;
            assert_eq!(result_value.type_, gradient.type_);
            assert_eq!(result_value.ne, gradient.ne);
            assert_eq!(result_value.nb, gradient.nb);
            assert_eq!(result_value.data, gradient.data);
            assert_eq!(result_value.view_src, &mut base as *mut _);
            assert_eq!(result_value.view_offs, 4);
            assert_eq!(
                CStr::from_ptr(result_value.name.as_ptr()).to_bytes(),
                b"gradient (view)"
            );
            assert_eq!(result_value.op_params[0] as u32, 0x8000_0000);
            assert_eq!(result_value.op_params[1] as u32, 0x7fc0_1234);
            assert!(result_value.op_params[2..].iter().all(|&word| word == 0));
        }
        assert_eq!([base, gradient], original);
        assert_eq!(payload, [7.0; 8]);
    }
}

#[test]
fn rows_backward_uses_c_only_for_shape_and_does_not_check_index_count() {
    for no_alloc in [false, true] {
        let context = Context::new(no_alloc);
        let mut gradient = GgmlTensor {
            type_: 30,
            ne: [4, 2, 1, 1],
            nb: [usize::MAX; 4],
            name: [b'x' as _; 64],
            ..GgmlTensor::default()
        };
        let mut indices = GgmlTensor {
            type_: 26,
            ne: [99, 1, 1, 1],
            nb: [usize::MAX; 4],
            ..GgmlTensor::default()
        };
        let mut shape = GgmlTensor {
            type_: 1,
            ne: [4, 5, 1, 1],
            nb: [usize::MAX; 4],
            name: [b'x' as _; 64],
            ..GgmlTensor::default()
        };
        let original = [gradient, indices, shape];
        // SAFETY: the source constructor reads only the relevant descriptor fields.
        unsafe {
            let result = ggml_get_rows_back(context.0, &mut gradient, &mut indices, &mut shape);
            header(result, 41, &[&mut gradient, &mut indices]);
            let result_value = &*result;
            assert_eq!(result_value.type_, 0);
            assert_eq!(result_value.ne, [4, 5, 1, 1]);
            assert_eq!(result_value.nb, [4, 16, 80, 80]);
            assert_eq!(result_value.data.is_null(), no_alloc);
            assert!(result_value.view_src.is_null());
            assert_eq!(result_value.name, [0; 64]);
            assert!(result_value.op_params.iter().all(|&word| word == 0));
        }
        assert_eq!([gradient, indices, shape], original);
    }
}

#[test]
fn pooling_backward_uses_forward_shape_and_source_integer_padding_conversion() {
    for no_alloc in [false, true] {
        let context = Context::new(no_alloc);
        let mut forward = GgmlTensor {
            type_: 30,
            ne: [3, 2, 2, 1],
            nb: [usize::MAX; 4],
            flags: 15,
            name: [b'x' as _; 64],
            ..GgmlTensor::default()
        };
        let original = forward;
        for (p0, p1, expected) in [
            (1.9, -1.9, [1, -1]),
            (-0.0, 0.9, [0, 0]),
            (-2147483648.0, 2147483520.0, [i32::MIN, 2147483520]),
        ] {
            // SAFETY: construction reads forward.ne only and stores a without reading it.
            unsafe {
                let result = ggml_pool_2d_back(
                    context.0,
                    ptr::null_mut(),
                    &mut forward,
                    -7,
                    -2,
                    0,
                    -3,
                    i32::MAX,
                    p0,
                    p1,
                );
                header(result, 62, &[ptr::null_mut(), &mut forward]);
                let result_value = &*result;
                assert_eq!(result_value.type_, 0);
                assert_eq!(result_value.ne, forward.ne);
                assert_eq!(result_value.nb, [4, 12, 24, 48]);
                assert_eq!(result_value.data.is_null(), no_alloc);
                assert_eq!(
                    &result_value.op_params[..7],
                    &[-7, -2, 0, -3, i32::MAX, expected[0], expected[1]]
                );
                assert!(result_value.op_params[7..].iter().all(|&word| word == 0));
                assert!(result_value.view_src.is_null());
                assert_eq!(result_value.name, [0; 64]);
            }
        }
        assert_eq!(forward, original);
    }
}

#[test]
fn source_assertion_and_undefined_conversion_boundaries_precede_allocation() {
    let context = Context::new(true);
    let mut gradient = GgmlTensor {
        type_: 0,
        ne: [2, 3, 1, 1],
        ..GgmlTensor::default()
    };
    let mut indices = GgmlTensor {
        type_: 26,
        ne: [3, 1, 1, 1],
        ..GgmlTensor::default()
    };
    let mut shape = GgmlTensor {
        type_: 0,
        ne: [2, 4, 1, 1],
        ..GgmlTensor::default()
    };
    let before = context.used();
    // SAFETY: each malformed input remains a live descriptor; rejection must not allocate.
    unsafe {
        gradient.ne[2] = 2;
        context.rejected(
            before,
            ggml_get_rows_back(context.0, &mut gradient, &mut indices, &mut shape),
            "matrix gradient",
        );
        gradient.ne[2] = 1;
        indices.ne[1] = 2;
        context.rejected(
            before,
            ggml_get_rows_back(context.0, &mut gradient, &mut indices, &mut shape),
            "I32 index vector",
        );
        indices.ne[1] = 1;
        indices.type_ = 0;
        context.rejected(
            before,
            ggml_get_rows_back(context.0, &mut gradient, &mut indices, &mut shape),
            "I32 index vector",
        );
        indices.type_ = 26;
        shape.ne[2] = 2;
        context.rejected(
            before,
            ggml_get_rows_back(context.0, &mut gradient, &mut indices, &mut shape),
            "matrix shape",
        );
        shape.ne[2] = 1;
        shape.ne[0] = 3;
        context.rejected(
            before,
            ggml_get_rows_back(context.0, &mut gradient, &mut indices, &mut shape),
            "matching columns",
        );
        for padding in [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            2147483648.0,
            -2147483904.0,
        ] {
            context.rejected(
                before,
                ggml_pool_2d_back(
                    context.0,
                    ptr::null_mut(),
                    &mut shape,
                    0,
                    2,
                    2,
                    1,
                    1,
                    padding,
                    0.0,
                ),
                "I32 conversion",
            );
            context.rejected(
                before,
                ggml_pool_2d_back(
                    context.0,
                    ptr::null_mut(),
                    &mut shape,
                    0,
                    2,
                    2,
                    1,
                    1,
                    0.0,
                    padding,
                ),
                "I32 conversion",
            );
        }
    }
}

#[test]
fn public_softmax_backward_executes_scaled_derivatives_and_inplace_writes() {
    for inplace in [false, true] {
        let context = Context::new(false);
        let gradient = context.f32([2, 1, 1, 1], &[1.0, 3.0]);
        let forward = context.f32([2, 1, 1, 1], &[0.25, 0.75]);
        // SAFETY: all graph storage remains context-owned and independently initialized.
        unsafe {
            let result = if inplace {
                ggml_soft_max_ext_back_inplace(context.0, gradient, forward, 2.0, 0.0)
            } else {
                ggml_soft_max_ext_back(context.0, gradient, forward, 2.0, 0.0)
            };
            assert!(!result.is_null(), "{}", error());
            context.compute(result);
            words(result, &[-0.75, 0.75]);
            words(gradient, if inplace { &[-0.75, 0.75] } else { &[1.0, 3.0] });
            words(forward, &[0.25, 0.75]);
        }
    }
}

#[test]
fn softmax_alibi_rejection_occurs_at_execution_and_keeps_inplace_payload() {
    let context = Context::new(false);
    let gradient = context.f32([2, 1, 1, 1], &[1.0, 3.0]);
    let forward = context.f32([2, 1, 1, 1], &[0.25, 0.75]);
    // SAFETY: all graph storage remains context-owned and initialized.
    unsafe {
        let result = ggml_soft_max_ext_back_inplace(context.0, gradient, forward, 2.0, 1.0);
        assert!(!result.is_null(), "{}", error());
        assert!(error().is_empty());
        assert_ne!(context.compute_status(result), 0);
        assert!(error().contains("ALiBi"), "{}", error());
        words(gradient, &[1.0, 3.0]);
        words(forward, &[0.25, 0.75]);
    }
}

#[test]
fn public_rows_backward_accumulates_duplicate_rows_without_retaining_c() {
    let context = Context::new(false);
    let gradient = context.f32([2, 3, 1, 1], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let indices = context.tensor(26, [3, 1, 1, 1]);
    // SAFETY: this live index tensor owns three aligned I32 slots.
    unsafe { ptr::copy_nonoverlapping([2_i32, 0, 2].as_ptr(), (*indices).data.cast(), 3) };
    let result = {
        let mut shape = GgmlTensor {
            type_: 1,
            ne: [2, 4, 1, 1],
            ..GgmlTensor::default()
        };
        // SAFETY: c is needed only for this constructor's shape reads.
        let result = unsafe { ggml_get_rows_back(context.0, gradient, indices, &mut shape) };
        // Check before c leaves scope, so a faulty retained dependency fails safely.
        unsafe { header(result, 41, &[gradient, indices]) };
        result
    };
    context.compute(result);
    // SAFETY: the constructor result and gradient still own these F32 payloads.
    unsafe {
        words(result, &[3.0, 4.0, 0.0, 0.0, 6.0, 8.0, 0.0, 0.0]);
        words(gradient, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }
}

#[test]
fn public_pooling_backward_preserves_max_ties_and_overlapping_average_sums() {
    let context = Context::new(false);
    let forward = context.f32([3, 2, 1, 1], &[1.0, 7.0, 7.0, 4.0, 3.0, 2.0]);
    let gradient_max = context.f32([2, 1, 1, 1], &[2.0, 5.0]);
    let gradient_avg = context.f32([2, 1, 1, 1], &[4.0, 8.0]);
    // SAFETY: every graph tensor has independent, context-owned initialized storage.
    unsafe {
        let maximum = ggml_pool_2d_back(context.0, gradient_max, forward, 0, 2, 2, 1, 1, 0.0, 0.0);
        let average = ggml_pool_2d_back(context.0, gradient_avg, forward, 1, 2, 2, 1, 1, 0.0, 0.0);
        assert!(!maximum.is_null() && !average.is_null(), "{}", error());
        context.compute(maximum);
        words(maximum, &[0.0, 7.0, 0.0, 0.0, 0.0, 0.0]);
        context.compute(average);
        words(average, &[1.0, 3.0, 2.0, 1.0, 3.0, 2.0]);
        words(forward, &[1.0, 7.0, 7.0, 4.0, 3.0, 2.0]);
        words(gradient_max, &[2.0, 5.0]);
        words(gradient_avg, &[4.0, 8.0]);
    }
}
