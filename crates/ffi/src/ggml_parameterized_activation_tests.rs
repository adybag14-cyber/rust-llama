//! Source-derived descriptor, alias ordering and transactional graph regressions.
//! Exact provider captures remain required before native qualification.

use super::*;
use crate::GgmlInitParams;
use crate::ggml::*;
use std::ffi::CStr;

fn error() -> String {
    // SAFETY: copy this thread's diagnostic before another ABI call.
    unsafe { CStr::from_ptr(crate::llama_rust_last_error()) }
        .to_str()
        .unwrap()
        .to_owned()
}

struct Context(*mut GgmlContext);
impl Context {
    fn new(no_alloc: bool) -> Self {
        // SAFETY: a null pool requests context-owned allocation.
        let pointer = unsafe {
            ggml_init(GgmlInitParams {
                mem_size: 262_144,
                mem_buffer: ptr::null_mut(),
                no_alloc: u8::from(no_alloc),
            })
        };
        assert!(!pointer.is_null(), "{}", error());
        Self(pointer)
    }
    fn tensor(&self, dtype: i32, shape: [i64; 4]) -> *mut GgmlTensor {
        // SAFETY: the context and dimensions remain live.
        let pointer = unsafe { ggml_new_tensor(self.0, dtype, 4, shape.as_ptr()) };
        assert!(!pointer.is_null(), "{}", error());
        pointer
    }
    fn compute(&self, tensor: *mut GgmlTensor) -> i32 {
        // SAFETY: graph, descriptors, and exclusive payloads stay owned by us.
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
        // SAFETY: all borrows and graph calls ended before the context.
        unsafe { ggml_free(self.0) }
    }
}

unsafe fn put_f32(tensor: *mut GgmlTensor, values: &[f32]) {
    // SAFETY: callers provide a live allocation with enough initialized slots.
    unsafe { ptr::copy_nonoverlapping(values.as_ptr(), (*tensor).data.cast(), values.len()) }
}
unsafe fn get_f32(tensor: *const GgmlTensor, count: usize) -> Vec<f32> {
    // SAFETY: callers retain this live contiguous allocation of count floats.
    unsafe { std::slice::from_raw_parts((*tensor).data.cast::<f32>(), count) }.to_vec()
}
unsafe fn prepared_xielu(
    context: &Context,
    source: *mut GgmlTensor,
    output_type: i32,
) -> *mut GgmlTensor {
    let shape = unsafe { (*source).ne };
    let output = context.tensor(output_type, shape);
    // SAFETY: the fresh descriptor is exclusively owned by this context.
    unsafe {
        (*output).op = OpCode::UNARY.id() as i32;
        (*output).op_params[0] = UnaryOp::XIELU.id() as i32;
        for (word, value) in (&mut (*output).op_params)[1..5]
            .iter_mut()
            .zip([0.0_f32, 2.0, 0.0, 0.0])
        {
            *word = value.to_bits() as i32;
        }
        (*output).src[0] = source;
    }
    output
}

#[test]
fn leaky_constructor_preserves_raw_slope_and_view_metadata() {
    for no_alloc in [false, true] {
        let context = Context::new(no_alloc);
        let source = context.tensor(0, [16, 1, 1, 1]);
        // SAFETY: all descriptors are live; the revised span fits16 floats.
        unsafe {
            (*source).ne = [2, 2, 2, 1];
            (*source).nb = [4, 16, 32, 64];
            (*source).flags = 15;
            ggml_set_name(source, c"parameter-source".as_ptr());
            let original = *source;
            for bits in [0, 0x8000_0000, 0x3e80_0000, 0x7f80_0000, 0x7fc1_2345] {
                for inplace in [false, true] {
                    let result = ggml_leaky_relu(context.0, source, f32::from_bits(bits), inplace);
                    assert!(!result.is_null(), "{}", error());
                    assert_eq!((*result).op, OpCode::LEAKY_RELU.id() as i32);
                    assert_eq!((*result).op_params[0] as u32, bits);
                    assert!((&(*result).op_params)[1..].iter().all(|&word| word == 0));
                    assert_eq!((*result).ne, original.ne);
                    assert_eq!(
                        (*result).nb,
                        if inplace { original.nb } else { [4, 8, 16, 32] }
                    );
                    assert_eq!((*result).src[0], source);
                    assert!((&(*result).src)[1..].iter().all(|p| p.is_null()));
                    assert_eq!((*result).flags, 0);
                    assert_eq!(
                        (*result).view_src,
                        if inplace { source } else { ptr::null_mut() }
                    );
                    assert_eq!((*result).view_offs, 0);
                    assert_eq!((*result).data.is_null(), no_alloc);
                    if inplace {
                        assert_eq!((*result).data, original.data);
                    }
                    assert_eq!(*source, original);
                }
            }
        }
    }
}

#[test]
fn xielu_constructor_writes_prepared_alphas_and_literal_beta_eps() {
    for no_alloc in [false, true] {
        let context = Context::new(no_alloc);
        let source = context.tensor(1, [4, 2, 1, 1]);
        // SAFETY: source/context remain live; constructors read metadata only.
        unsafe {
            let eps = f32::from_bits(0x7fc2_3456);
            let result = ggml_xielu(context.0, source, 21.0, 32.0, -0.0, eps);
            assert!(!result.is_null(), "{}", error());
            assert_eq!((*result).type_, 1);
            assert_eq!((*result).op, OpCode::UNARY.id() as i32);
            assert_eq!((*result).op_params[0], UnaryOp::XIELU.id() as i32);
            let words: Vec<u32> = (&(*result).op_params)[1..5]
                .iter()
                .map(|&word| word as u32)
                .collect();
            assert_eq!(
                words,
                [
                    21.0_f32.to_bits(),
                    32.0_f32.to_bits(),
                    0x8000_0000,
                    0x7fc2_3456
                ]
            );
            assert!((&(*result).op_params)[5..].iter().all(|&word| word == 0));
            assert_eq!((*result).src[0], source);
            assert!((*result).view_src.is_null());
            assert_eq!((*result).data.is_null(), no_alloc);
            let underflow = ggml_xielu(context.0, source, -32.0, -32.0, 0.0, 0.0);
            assert!(!underflow.is_null(), "{}", error());
            assert_eq!((&(*underflow).op_params)[1..5], [0; 4]);
        }
    }
}

#[test]
fn leaky_inplace_f32_keeps_nan_branch_and_signed_zero_semantics() {
    let context = Context::new(false);
    let source = context.tensor(0, [4, 1, 1, 1]);
    // SAFETY: exclusive, complete F32 allocation; inplace alias is intentional.
    unsafe {
        put_f32(source, &[-4.0, -0.0, f32::NAN, 4.0]);
        let result = ggml_leaky_relu(context.0, source, 0.25, true);
        assert_eq!(context.compute(result), 0, "{}", error());
        assert_eq!(
            get_f32(source, 4)
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
            [(-1.0_f32).to_bits(), 0, 0, 4.0_f32.to_bits()]
        );
    }
}

#[test]
fn leaky_f16_decodes_and_encodes_each_scalar() {
    let context = Context::new(false);
    let source = context.tensor(1, [4, 1, 1, 1]);
    // SAFETY: both buffers provide the declared F16 scalar slots.
    unsafe {
        let input = [0xc400_u16, 0x8000, 0, 0x4400];
        ptr::copy_nonoverlapping(input.as_ptr(), (*source).data.cast(), input.len());
        let result = ggml_leaky_relu(context.0, source, 0.25, false);
        assert_eq!(context.compute(result), 0, "{}", error());
        assert_eq!(
            std::slice::from_raw_parts((*result).data.cast::<u16>(), 4),
            [0xbc00, 0, 0, 0x4400]
        );
    }
}

#[test]
fn overlapping_leaky_payload_reads_observe_earlier_scalar_writes() {
    let context = Context::new(false);
    let source = context.tensor(0, [5, 1, 1, 1]);
    // SAFETY: output fits the last4 slots of the retained5-slot allocation.
    unsafe {
        put_f32(source, &[-8.0, -4.0, -2.0, -1.0, 99.0]);
        (*source).ne[0] = 4;
        let result = ggml_leaky_relu(context.0, source, 0.25, false);
        (*result).data = (*source).data.cast::<f32>().add(1).cast();
        assert_eq!(context.compute(result), 0, "{}", error());
        assert_eq!(get_f32(source, 5), [-8.0, -2.0, -0.5, -0.125, -0.03125]);
    }
}

#[test]
fn padded_leaky_rows_write_values_without_publishing_holes() {
    let context = Context::new(false);
    let source = context.tensor(0, [8, 1, 1, 1]);
    let result = context.tensor(0, [8, 1, 1, 1]);
    // SAFETY: each revised descriptor fits its8-slot allocation.
    unsafe {
        put_f32(source, &[-8.0, 4.0, 99.0, 99.0, -4.0, 8.0, 99.0, 99.0]);
        put_f32(result, &[77.0; 8]);
        for pointer in [source, result] {
            (*pointer).ne = [2, 2, 1, 1];
            (*pointer).nb = [4, 16, 32, 32];
        }
        (*result).op = OpCode::LEAKY_RELU.id() as i32;
        (*result).op_params[0] = 0.25_f32.to_bits() as i32;
        (*result).src[0] = source;
        assert_eq!(context.compute(result), 0, "{}", error());
        assert_eq!(
            get_f32(result, 8),
            [-2.0, 4.0, 77.0, 77.0, -1.0, 8.0, 77.0, 77.0]
        );
    }
}

#[test]
fn prepared_xielu_covers_all_five_frozen_type_pairs() {
    for (input_type, output_type) in [(0, 0), (1, 1), (30, 30), (1, 0), (30, 0)] {
        let context = Context::new(false);
        let source = context.tensor(input_type, [4, 1, 1, 1]);
        // SAFETY: typed input/output slots match the declared storage widths.
        unsafe {
            let values = [0.5_f32, 1.0, 2.0, 4.0];
            if input_type == 0 {
                put_f32(source, &values);
            } else {
                let packed = values.map(|x| {
                    if input_type == 1 {
                        llama_quant::f32_to_f16(x)
                    } else {
                        llama_quant::f32_to_bf16(x)
                    }
                });
                ptr::copy_nonoverlapping(packed.as_ptr(), (*source).data.cast(), 4);
            }
            let result = prepared_xielu(&context, source, output_type);
            assert_eq!(context.compute(result), 0, "{}", error());
            if output_type == 0 {
                assert_eq!(get_f32(result, 4), [0.5, 2.0, 8.0, 32.0]);
            } else {
                let expected = [0.5_f32, 2.0, 8.0, 32.0].map(|x| {
                    if output_type == 1 {
                        llama_quant::f32_to_f16(x)
                    } else {
                        llama_quant::f32_to_bf16(x)
                    }
                });
                assert_eq!(
                    std::slice::from_raw_parts((*result).data.cast::<u16>(), 4),
                    expected
                );
            }
        }
    }
}

#[test]
fn overlapping_xielu_payload_retains_single_worker_order() {
    let context = Context::new(false);
    let source = context.tensor(0, [5, 1, 1, 1]);
    // SAFETY: the two declared4-slot windows fit the5-slot retained allocation.
    unsafe {
        put_f32(source, &[1.0, 3.0, 5.0, 7.0, 99.0]);
        (*source).ne[0] = 4;
        let result = prepared_xielu(&context, source, 0);
        (*result).data = (*source).data.cast::<f32>().add(1).cast();
        assert_eq!(context.compute(result), 0, "{}", error());
        assert_eq!(get_f32(source, 5), [1.0, 2.0, 8.0, 128.0, 32768.0]);
    }
}

#[test]
fn invalid_nonempty_layout_rejects_without_publishing_prior_writer() {
    let context = Context::new(false);
    let source = context.tensor(0, [4, 1, 1, 1]);
    // SAFETY: payloads remain fully allocated; only unused scalar strides change.
    unsafe {
        put_f32(source, &[-8.0, -4.0, -2.0, -1.0]);
        let writer = ggml_leaky_relu(context.0, source, 0.25, true);
        let invalid = ggml_xielu(context.0, writer, 21.0, 32.0, 0.0, 0.0);
        // A wrong native scalar stride violates the source kernel assertion.
        (*invalid).ne = [1, 1, 1, 1];
        (*writer).ne = [1, 1, 1, 1];
        (*source).ne = [1, 1, 1, 1];
        (*invalid).nb[0] = 8;
        assert_ne!(context.compute(invalid), 0);
        assert!(error().contains("native scalar strides"), "{}", error());
        assert_eq!(get_f32(source, 4), [-8.0, -4.0, -2.0, -1.0]);
    }
}

#[test]
fn unsupported_leaky_bf16_and_xielu_type_pairs_are_transactional() {
    for leaky in [false, true] {
        let context = Context::new(false);
        let source = context.tensor(if leaky { 30 } else { 0 }, [4, 1, 1, 1]);
        let result = context.tensor(30, [4, 1, 1, 1]);
        // SAFETY: byte fills stay within each live8-byte minimum allocation.
        unsafe {
            ptr::write_bytes((*source).data.cast::<u8>(), 0, if leaky { 8 } else { 16 });
            ptr::write_bytes((*result).data.cast::<u8>(), 0x5a, 8);
            (*result).src[0] = source;
            (*result).op = if leaky {
                OpCode::LEAKY_RELU
            } else {
                OpCode::UNARY
            }
            .id() as i32;
            (*result).op_params[0] = if leaky {
                0.25_f32.to_bits() as i32
            } else {
                UnaryOp::XIELU.id() as i32
            };
            assert_ne!(context.compute(result), 0);
            assert!(error().contains("type pair"), "{}", error());
            assert_eq!(
                std::slice::from_raw_parts((*result).data.cast::<u8>(), 8),
                [0x5a; 8]
            );
        }
    }
}

#[test]
fn empty_output_skips_unsupported_parameterized_kernel_type() {
    for leaky in [false, true] {
        let context = Context::new(false);
        let source = context.tensor(26, [0, 1, 1, 1]);
        // SAFETY: the empty descriptors have no payload access.
        unsafe {
            let result = if leaky {
                ggml_leaky_relu(context.0, source, f32::NAN, false)
            } else {
                ggml_xielu(context.0, source, f32::NAN, f32::INFINITY, 0.0, -0.0)
            };
            assert!(!result.is_null(), "{}", error());
            assert_eq!(context.compute(result), 0, "{}", error());
        }
    }
}

#[test]
fn leaky_source_type_selects_store_width_for_retagged_destination() {
    let context = Context::new(false);
    let source = context.tensor(0, [1, 1, 1, 1]);
    let result = context.tensor(27, [1, 1, 1, 1]);
    // SAFETY: the I64 allocation has8 bytes; the source-defined F32 store uses4.
    unsafe {
        put_f32(source, &[-4.0]);
        ptr::write_bytes((*result).data.cast::<u8>(), 0x5a, 8);
        (*result).nb[0] = 4;
        (*result).op = OpCode::LEAKY_RELU.id() as i32;
        (*result).op_params[0] = 0.25_f32.to_bits() as i32;
        (*result).src[0] = source;
        assert_eq!(context.compute(result), 0, "{}", error());
        let bytes = std::slice::from_raw_parts((*result).data.cast::<u8>(), 8);
        assert_eq!(&bytes[..4], &(-1.0_f32).to_ne_bytes());
        assert_eq!(&bytes[4..], &[0x5a; 4]);
    }
}

#[test]
fn padded_four_dimensional_xielu_preserves_coordinate_rows_and_holes() {
    let context = Context::new(false);
    let source = context.tensor(0, [32, 1, 1, 1]);
    let result = context.tensor(0, [48, 1, 1, 1]);
    // SAFETY: both padded4-D views stay within the retained allocations.
    unsafe {
        put_f32(source, &[0.0; 32]);
        put_f32(result, &[77.0; 48]);
        (*source).ne = [2, 2, 2, 2];
        (*result).ne = (*source).ne;
        (*source).nb = [4, 16, 32, 64];
        (*result).nb = [4, 24, 48, 96];
        for row in 0..8 {
            *(*source).data.cast::<f32>().add(row * 4) = 1.0;
            *(*source).data.cast::<f32>().add(row * 4 + 1) = 2.0;
        }
        (*result).op = OpCode::UNARY.id() as i32;
        (*result).op_params[0] = UnaryOp::XIELU.id() as i32;
        (*result).op_params[2] = 2.0_f32.to_bits() as i32;
        (*result).src[0] = source;
        assert_eq!(context.compute(result), 0, "{}", error());
        let values = get_f32(result, 48);
        for row in 0..8 {
            assert_eq!(&values[row * 6..row * 6 + 2], &[2.0, 8.0]);
            assert_eq!(&values[row * 6 + 2..row * 6 + 6], &[77.0; 4]);
        }
    }
}

#[test]
fn live_scalar_bounds_fail_before_calling_arithmetic_or_changing_output() {
    let context = Context::new(false);
    let source = context.tensor(0, [1, 1, 1, 1]);
    let result = context.tensor(0, [1, 1, 1, 1]);
    // SAFETY: both complete input descriptors and payloads remain exclusive.
    unsafe {
        put_f32(source, &[1.0]);
        put_f32(result, &[77.0]);
        let mut memory = GraphMemory::new(&[source, result]).unwrap();
        for (from, to) in [(usize::MAX, 0), (0, usize::MAX), (4, 0), (0, 4)] {
            let mut called = false;
            let outcome = memory.map_activation_live(
                result,
                source,
                from,
                to,
                llama_quant::DType::F32,
                |x| {
                    called = true;
                    x
                },
            );
            assert!(outcome.is_err());
            assert!(!called);
        }
        assert_eq!(
            memory.snapshot(result).unwrap().to_bytes().unwrap(),
            77.0_f32.to_ne_bytes()
        );
        assert_eq!(get_f32(result, 1), [77.0]);
    }
}
