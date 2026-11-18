//! Frozen constructor contracts and exact small public graph executions.
//! Independent original-provider replay remains a separate qualification gate.

use super::*;
use crate::GgmlInitParams;
use crate::ggml::*;
use std::ffi::CStr;

fn error() -> String {
    // SAFETY: copy this thread's live diagnostic before the next exported call.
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
        // SAFETY: the test exclusively owns this live context.
        unsafe { ggml_used_mem(self.0) }
    }

    fn f32(&self, values: &[f32]) -> *mut GgmlTensor {
        // SAFETY: the nonempty payload fits the newly allocated tensor.
        unsafe {
            let tensor = ggml_new_tensor_1d(self.0, 0, values.len() as i64);
            assert!(!tensor.is_null(), "{}", error());
            assert!(!(*tensor).data.is_null());
            ptr::copy_nonoverlapping(values.as_ptr(), (*tensor).data.cast(), values.len());
            tensor
        }
    }

    fn compute(&self, tensor: *mut GgmlTensor) {
        // SAFETY: graph descriptors and every payload remain owned by this context.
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
    assert!(value.op_params[1..].iter().all(|&word| word == 0));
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
fn backward_construction_duplicates_metadata_without_execution_checks() {
    for no_alloc in [false, true] {
        let context = Context::new(no_alloc);
        for (kind, width) in [(0, 4), (1, 2), (26, 4), (30, 2)] {
            let mut gradient = GgmlTensor {
                type_: kind,
                ne: [4, 2, 1, 1],
                nb: [usize::MAX, 3, 2, 1],
                flags: 15,
                name: [b'x' as _; 64],
                ..GgmlTensor::default()
            };
            let original = gradient;
            // The source does not read b at construction, including a null b.
            // It also does not read a's strides, flags, name, alias or payload.
            // SAFETY: a is live; no source storage is read by these constructors.
            unsafe {
                let silu = ggml_silu_back(context.0, &mut gradient, ptr::null_mut());
                header(silu, 23, &[&mut gradient, ptr::null_mut()]);
                let rms = ggml_rms_norm_back(context.0, &mut gradient, ptr::null_mut(), -0.0);
                header(rms, 26, &[&mut gradient, ptr::null_mut()]);
                for result in [silu, rms] {
                    assert_eq!((*result).type_, kind);
                    assert_eq!((*result).ne, [4, 2, 1, 1]);
                    assert_eq!((*result).nb, [width, 4 * width, 8 * width, 8 * width]);
                    assert_eq!((*result).data.is_null(), no_alloc);
                    assert!((*result).view_src.is_null());
                    assert_eq!((*result).view_offs, 0);
                    assert_eq!((*result).name, [0; 64]);
                }
                assert_eq!((*silu).op_params[0], 0);
                assert_eq!((*rms).op_params[0] as u32, 0x8000_0000);
            }
            assert_eq!(gradient, original);
        }
    }
}

#[test]
fn rms_backward_preserves_every_epsilon_word_without_reading_payload() {
    let context = Context::new(true);
    let mut gradient = GgmlTensor {
        type_: 1,
        ne: [2, 1, 1, 1],
        ..GgmlTensor::default()
    };
    for bits in [
        0,
        0x3a83_126f,
        0x8000_0000,
        0x7f80_0000,
        0x7fc0_1234,
        0xff80_0001,
    ] {
        // SAFETY: construction copies the scalar bits and reads only type/ne.
        unsafe {
            let result = ggml_rms_norm_back(
                context.0,
                &mut gradient,
                ptr::null_mut(),
                f32::from_bits(bits),
            );
            header(result, 26, &[&mut gradient, ptr::null_mut()]);
            assert_eq!((*result).op_params[0] as u32, bits);
            assert!((*result).data.is_null());
        }
    }
}

#[test]
fn cross_entropy_backward_duplicates_logits_and_preserves_source_order() {
    let context = Context::new(true);
    let mut gradient = GgmlTensor {
        type_: 26,
        ne: [1; 4],
        ..GgmlTensor::default()
    };
    let mut logits = GgmlTensor {
        type_: 30,
        ne: [4, 2, 1, 1],
        nb: [usize::MAX; 4],
        name: [b'x' as _; 64],
        ..GgmlTensor::default()
    };
    let mut labels = GgmlTensor {
        type_: 1,
        ne: logits.ne,
        ..GgmlTensor::default()
    };
    let original = [gradient, logits, labels];
    // SAFETY: metadata construction does not require matching dtypes or payloads.
    unsafe {
        let result =
            ggml_cross_entropy_loss_back(context.0, &mut gradient, &mut logits, &mut labels);
        header(result, 98, &[&mut gradient, &mut logits, &mut labels]);
        assert_eq!((*result).type_, 30);
        assert_eq!((*result).ne, [4, 2, 1, 1]);
        assert_eq!((*result).nb, [2, 8, 16, 16]);
        assert_eq!((*result).op_params[0], 0);
        assert_eq!((*result).name, [0; 64]);
        assert!((*result).data.is_null());
        assert!((*result).view_src.is_null());
    }
    assert_eq!([gradient, logits, labels], original);
}

#[test]
fn optimizer_construction_retains_canonical_alias_and_nonvector_parameters() {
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
        let mut weights = GgmlTensor {
            type_: 0,
            ne: [2, 1, 1, 1],
            nb: [4, 16, 16, 16],
            flags: FLAG_PARAM,
            view_src: &mut base,
            view_offs: 4,
            data: payload.as_mut_ptr().wrapping_add(1).cast(),
            ..GgmlTensor::default()
        };
        for (destination, byte) in weights.name.iter_mut().zip(b"weights") {
            *destination = *byte as _;
        }
        let mut gradient = GgmlTensor {
            type_: 26,
            ne: weights.ne,
            ..GgmlTensor::default()
        };
        let mut first = GgmlTensor {
            type_: 1,
            ne: weights.ne,
            ..GgmlTensor::default()
        };
        let mut second = GgmlTensor {
            type_: 30,
            ne: weights.ne,
            ..GgmlTensor::default()
        };
        let mut adam = GgmlTensor {
            type_: 0,
            ne: [1, 7, 1, 1],
            ..GgmlTensor::default()
        };
        let mut sgd = GgmlTensor {
            type_: 0,
            ne: [1, 1, 1, 2],
            ..GgmlTensor::default()
        };
        let original = [base, weights, gradient, first, second, adam, sgd];
        // SAFETY: all descriptors and the base payload remain live; no payload is used.
        unsafe {
            let adam_result = ggml_opt_step_adamw(
                context.0,
                &mut weights,
                &mut gradient,
                &mut first,
                &mut second,
                &mut adam,
            );
            header(
                adam_result,
                99,
                &[
                    &mut weights,
                    &mut gradient,
                    &mut first,
                    &mut second,
                    &mut adam,
                ],
            );
            let sgd_result = ggml_opt_step_sgd(context.0, &mut weights, &mut gradient, &mut sgd);
            header(sgd_result, 100, &[&mut weights, &mut gradient, &mut sgd]);
            for result in [adam_result, sgd_result] {
                assert_eq!((*result).type_, weights.type_);
                assert_eq!((*result).ne, weights.ne);
                assert_eq!((*result).nb, weights.nb);
                assert_eq!((*result).view_src, &mut base as *mut _);
                assert_eq!((*result).view_offs, 4);
                assert_eq!((*result).data, weights.data);
                assert_eq!((*result).op_params[0], 0);
                assert_eq!(
                    CStr::from_ptr((*result).name.as_ptr()).to_bytes(),
                    b"weights (view)"
                );
            }
        }
        assert_eq!(
            [base, weights, gradient, first, second, adam, sgd],
            original
        );
        assert_eq!(payload, [7.0; 8]);
    }
}

#[test]
fn source_assertion_boundaries_reject_before_context_allocation() {
    let context = Context::new(true);
    let mut a = GgmlTensor {
        type_: 0,
        ne: [2, 1, 1, 1],
        nb: [4, 8, 8, 8],
        ..GgmlTensor::default()
    };
    let mut gradient = a;
    let mut first = a;
    let mut second = a;
    let mut params = GgmlTensor {
        type_: 0,
        ne: [2, 1, 1, 1],
        ..GgmlTensor::default()
    };
    let before = context.used();
    // SAFETY: all descriptors are live; each rejection precedes allocation.
    unsafe {
        context.rejected(
            before,
            ggml_opt_step_sgd(context.0, &mut a, &mut gradient, &mut params),
            "parameter tensor",
        );
        context.rejected(
            before,
            ggml_opt_step_adamw(
                context.0,
                &mut a,
                &mut gradient,
                &mut first,
                &mut second,
                &mut params,
            ),
            "parameter tensor",
        );
        a.flags = FLAG_PARAM;
        gradient.ne[0] = 3;
        context.rejected(
            before,
            ggml_opt_step_sgd(context.0, &mut a, &mut gradient, &mut params),
            "matching weight",
        );
        context.rejected(
            before,
            ggml_opt_step_adamw(
                context.0,
                &mut a,
                &mut gradient,
                &mut first,
                &mut second,
                &mut params,
            ),
            "matching gradient",
        );
        gradient.ne = a.ne;
        params.type_ = 1;
        context.rejected(
            before,
            ggml_opt_step_sgd(context.0, &mut a, &mut gradient, &mut params),
            "two F32",
        );
        params.type_ = 0;
        params.ne[0] = 7;
        context.rejected(
            before,
            ggml_opt_step_sgd(context.0, &mut a, &mut gradient, &mut params),
            "two F32",
        );
        first.ne[0] = 3;
        context.rejected(
            before,
            ggml_opt_step_adamw(
                context.0,
                &mut a,
                &mut gradient,
                &mut first,
                &mut second,
                &mut params,
            ),
            "matching gradient",
        );
        first.ne = a.ne;
        second.ne[0] = 3;
        context.rejected(
            before,
            ggml_opt_step_adamw(
                context.0,
                &mut a,
                &mut gradient,
                &mut first,
                &mut second,
                &mut params,
            ),
            "matching gradient",
        );
        second.ne = a.ne;
        params.type_ = 1;
        context.rejected(
            before,
            ggml_opt_step_adamw(
                context.0,
                &mut a,
                &mut gradient,
                &mut first,
                &mut second,
                &mut params,
            ),
            "seven F32",
        );
        params.type_ = 0;
        params.ne[0] = 2;
        context.rejected(
            before,
            ggml_opt_step_adamw(
                context.0,
                &mut a,
                &mut gradient,
                &mut first,
                &mut second,
                &mut params,
            ),
            "seven F32",
        );
        context.rejected(
            before,
            ggml_cross_entropy_loss_back(context.0, &mut gradient, &mut a, &mut first),
            "scalar gradient",
        );
        gradient.ne = [1; 4];
        first.ne[0] = 3;
        context.rejected(
            before,
            ggml_cross_entropy_loss_back(context.0, &mut gradient, &mut a, &mut first),
            "equal logit",
        );
    }
}

#[test]
fn public_backward_nodes_execute_exact_small_derivatives() {
    let context = Context::new(false);
    let gradient = context.f32(&[2.0, -4.0]);
    let input = context.f32(&[0.0, 0.0]);
    // SAFETY: all tensors and their independent payloads are context-owned.
    unsafe {
        let result = ggml_silu_back(context.0, gradient, input);
        assert!(!result.is_null(), "{}", error());
        context.compute(result);
        words(result, &[1.0, -2.0]);
        words(gradient, &[2.0, -4.0]);
        words(input, &[0.0, 0.0]);

        let gradient = context.f32(&[1.0, 1.0]);
        let input = context.f32(&[1.0, -1.0]);
        let result = ggml_rms_norm_back(context.0, gradient, input, 0.0);
        assert!(!result.is_null(), "{}", error());
        context.compute(result);
        words(result, &[1.0, 1.0]);

        let gradient = context.f32(&[2.0]);
        let logits = context.f32(&[0.0, 0.0]);
        let labels = context.f32(&[1.0, 0.0]);
        let result = ggml_cross_entropy_loss_back(context.0, gradient, logits, labels);
        assert!(!result.is_null(), "{}", error());
        context.compute(result);
        words(result, &[-1.0, 1.0]);
    }
}

#[test]
fn public_optimizer_nodes_update_weights_and_adam_moments() {
    let context = Context::new(false);
    // SAFETY: all tensors and their independent payloads are context-owned.
    unsafe {
        let weights = context.f32(&[1.0, 2.0]);
        let gradient = context.f32(&[2.0, -4.0]);
        let parameters = context.f32(&[0.25, 0.125]);
        ggml_set_param(weights);
        let result = ggml_opt_step_sgd(context.0, weights, gradient, parameters);
        assert!(!result.is_null(), "{}", error());
        assert_eq!((*result).data, (*weights).data);
        context.compute(result);
        words(weights, &[0.46875, 2.9375]);
        words(result, &[0.46875, 2.9375]);
        words(gradient, &[2.0, -4.0]);
        words(parameters, &[0.25, 0.125]);

        let weights = context.f32(&[1.0, 2.0]);
        let gradient = context.f32(&[1.0, -1.0]);
        let first = context.f32(&[99.0, -99.0]);
        let second = context.f32(&[64.0, 64.0]);
        let parameters = context.f32(&[0.5, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0]);
        ggml_set_param(weights);
        let result = ggml_opt_step_adamw(context.0, weights, gradient, first, second, parameters);
        assert!(!result.is_null(), "{}", error());
        assert_eq!((*result).data, (*weights).data);
        context.compute(result);
        words(weights, &[0.75, 2.25]);
        words(first, &[1.0, -1.0]);
        words(second, &[1.0, 1.0]);
        words(gradient, &[1.0, -1.0]);
        words(parameters, &[0.5, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0]);
        context.compute(result);
        words(weights, &[0.5, 2.5]);
        words(first, &[1.0, -1.0]);
        words(second, &[1.0, 1.0]);
    }
}
