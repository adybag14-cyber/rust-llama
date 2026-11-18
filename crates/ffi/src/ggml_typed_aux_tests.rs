//! Constructor metadata, actual typed kernels and transactional rejection.
use super::*;
use crate::GgmlInitParams;
use crate::ggml::*;
use llama_tensor::{Op, Tensor};
use std::ffi::CStr;

fn error() -> String {
    // SAFETY: the thread-local error string outlives this read.
    unsafe { CStr::from_ptr(crate::llama_rust_last_error()) }
        .to_string_lossy()
        .into_owned()
}

struct Context(*mut GgmlContext);
impl Context {
    fn new(no_alloc: bool) -> Self {
        // SAFETY: this test owns the bounded context exclusively.
        unsafe {
            crate::llama_rust_clear_error();
            let context = ggml_init(GgmlInitParams {
                mem_size: 1_048_576,
                mem_buffer: ptr::null_mut(),
                no_alloc: u8::from(no_alloc),
            });
            assert!(!context.is_null(), "{}", error());
            Self(context)
        }
    }
    fn used(&self) -> usize {
        // SAFETY: the context is live and exclusively owned.
        unsafe { ggml_used_mem(self.0) }
    }
    fn graph(&self, output: *mut GgmlTensor) -> *mut crate::ggml_graph::GgmlGraph {
        // SAFETY: every source and payload outlives the test graph.
        unsafe {
            crate::llama_rust_clear_error();
            let graph = ggml_new_graph_custom(self.0, 64, 0);
            assert!(!graph.is_null(), "{}", error());
            ggml_build_forward_expand(graph, output);
            assert!(error().is_empty(), "{}", error());
            graph
        }
    }
    fn compute(&self, output: *mut GgmlTensor) -> i32 {
        let graph = self.graph(output);
        // SAFETY: graph, all descriptors and complete payloads stay live.
        unsafe { ggml_graph_compute_with_ctx(self.0, graph, 1) }
    }
    #[cfg(any(
        all(target_arch = "x86_64", target_os = "windows", target_env = "msvc"),
        all(target_arch = "x86_64", target_os = "linux", target_env = "gnu")
    ))]
    fn tensors(&self) -> Vec<*mut GgmlTensor> {
        let mut values = Vec::new();
        // SAFETY: this context owns its complete descriptor list.
        unsafe {
            let mut tensor = ggml_get_first_tensor(self.0);
            while !tensor.is_null() {
                assert!(values.len() < 32 && !values.contains(&tensor));
                values.push(tensor);
                tensor = ggml_get_next_tensor(self.0, tensor);
            }
        }
        values
    }
}
impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: this is the unique owning context.
        unsafe { ggml_free(self.0) };
    }
}

struct Guard(Vec<u64>);
impl Guard {
    fn new(bytes: &[u8], capacity: usize) -> Self {
        let mut value = Self(vec![
            0xa5a5_a5a5_a5a5_a5a5;
            bytes.len().max(capacity).div_ceil(8) + 2
        ]);
        // SAFETY: this aligned allocation contains every copied source byte.
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), value.pointer(), bytes.len()) };
        value
    }
    fn pointer(&mut self) -> *mut u8 {
        self.0.as_mut_ptr().cast::<u8>().wrapping_add(8)
    }
    fn bytes(&self) -> &[u8] {
        // SAFETY: all u64 storage is initialized, so its bytes may be read.
        unsafe { std::slice::from_raw_parts(self.0.as_ptr().cast(), self.0.len() * 8) }
    }
}

fn dense(dtype: DType, shape: [usize; 4]) -> GgmlTensor {
    let desc = TensorDesc::contiguous(dtype, shape).unwrap();
    GgmlTensor {
        type_: dtype.id() as i32,
        ne: shape.map(|v| v as i64),
        nb: desc.nb,
        ..GgmlTensor::default()
    }
}
fn install(value: &mut GgmlTensor, bytes: &[u8]) -> Guard {
    let mut guard = Guard::new(bytes, descriptor(value).unwrap().byte_span().unwrap());
    value.data = guard.pointer().cast();
    guard
}
fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn words(value: *mut GgmlTensor) -> Vec<f32> {
    // SAFETY: callers keep a live allocated F32 output throughout the read.
    unsafe {
        crate::ggml_memory::snapshot(value)
            .unwrap()
            .to_f32()
            .unwrap()
    }
}

#[test]
fn constructors_preserve_all_destination_types_and_defer_runtime_type_checks() {
    let context = Context::new(true);
    let mut a = dense(DType::F16, [256, 2, 1, 1]);
    let mut b = dense(DType::I32, [256, 1, 1, 1]);
    for dtype in DType::ALL {
        // SAFETY: no-allocation construction observes metadata only.
        unsafe {
            let output = ggml_add_cast(context.0, &mut a, &mut b, dtype.id() as i32);
            assert!(!output.is_null(), "{dtype:?}: {}", error());
            let value = &*output;
            assert_eq!(value.type_, dtype.id() as i32);
            assert_eq!(value.ne, a.ne);
            assert_eq!(
                value.nb,
                TensorDesc::contiguous(dtype, [256, 2, 1, 1]).unwrap().nb
            );
            assert_eq!(value.op, OpCode::ADD.id() as i32);
            assert_eq!(
                &value.src[..2],
                &[ptr::from_mut(&mut a), ptr::from_mut(&mut b)]
            );
            assert!(value.data.is_null());
            assert_eq!(value.op_params, [0; 16]);
        }
    }
    b.type_ = 999;
    // SAFETY: B's unknown type is deferred, exactly as in the constructor.
    unsafe {
        assert!(!ggml_add_cast(context.0, &mut a, &mut b, 0).is_null());
    }
    a.type_ = 26;
    // SAFETY: timestep construction reads ne[0], not payload or kernel dtype.
    unsafe {
        let output = ggml_timestep_embedding(context.0, &mut a, 7, i32::MIN);
        assert!(!output.is_null());
        let value = &*output;
        assert_eq!(value.ne, [7, 256, 1, 1]);
        assert_eq!(&value.op_params[..2], &[7, i32::MIN]);
    }
}

#[test]
fn constructor_rejections_and_wrong_operation_setters_do_not_allocate_or_mutate() {
    let context = Context::new(true);
    let mut a = dense(DType::F16, [4, 2, 1, 1]);
    let mut b = dense(DType::F32, [2, 2, 1, 1]);
    let before = context.used();
    // SAFETY: these are live descriptors with deliberately invalid constructor metadata.
    unsafe {
        assert!(ggml_add_cast(context.0, &mut a, &mut b, 0).is_null());
        assert_eq!(context.used(), before);
        b.ne[0] = 4;
        a.type_ = 0;
        assert!(ggml_add_cast(context.0, &mut a, &mut b, 0).is_null());
        assert_eq!(context.used(), before);
        a.op_params = std::array::from_fn(|i| i as i32 - 7);
        let saved = a.op_params;
        ggml_mul_mat_set_prec(&mut a, 123);
        assert!(!error().is_empty());
        assert_eq!(a.op_params, saved);
        ggml_mul_mat_set_hint(&mut a, 1);
        assert!(!error().is_empty());
        assert_eq!(a.op_params, saved);
    }
}

#[test]
fn negative_timestep_dimension_preserves_no_alloc_metadata_but_rejects_execution() {
    let context = Context::new(true);
    let mut a = dense(DType::F32, [4, 2, 1, 1]);
    let input = install(&mut a, &f32_bytes(&[1.0; 8]));
    let saved_input = input.bytes().to_vec();
    let before = context.used();
    // SAFETY: frozen ggml_new_tensor_impl allows this no_alloc descriptor.
    // Its signed count remains -4 and its size_t strides wrap without any
    // payload allocation. Checked execution remains a separate boundary.
    let output = unsafe { ggml_timestep_embedding(context.0, &mut a, -1, 10000) };
    assert!(!output.is_null(), "{}", error());
    let row_stride = 4usize.wrapping_mul((-1i64) as usize);
    let plane_stride = row_stride.wrapping_mul(4);
    unsafe {
        let value = &*output;
        assert_eq!(context.used() - before, ggml_tensor_overhead());
        assert_eq!(value.type_, 0);
        assert_eq!(value.ne, [-1, 4, 1, 1]);
        assert_eq!(value.nb, [4, row_stride, plane_stride, plane_stride]);
        assert_eq!(value.op, OpCode::TIMESTEP_EMBEDDING.id() as i32);
        assert_eq!(&value.op_params[..2], &[-1, 10000]);
        assert_eq!(&value.op_params[2..], &[0; 14]);
        assert_eq!(value.src[0], ptr::from_mut(&mut a));
        assert!(value.src[1..].iter().all(|source| source.is_null()));
        assert!(value.data.is_null() && value.view_src.is_null());
    }
    let mut guard = Guard::new(&[0x5a; 32], 32);
    unsafe { (*output).data = guard.pointer().cast() };
    let saved_output = guard.bytes().to_vec();
    assert_ne!(context.compute(output), 0);
    assert!(error().contains("negative tensor extent"), "{}", error());
    assert_eq!(guard.bytes(), saved_output);
    assert_eq!(input.bytes(), saved_input);
}

#[test]
fn matrix_setters_preserve_all_other_words_and_do_not_fake_hadamard_lowering() {
    let mut value = dense(DType::F32, [4, 2, 1, 1]);
    value.op = OpCode::MUL_MAT.id() as i32;
    let mut a = dense(DType::F32, [4, 4, 1, 1]);
    let mut b = dense(DType::F32, [4, 2, 1, 1]);
    value.src[..2].copy_from_slice(&[ptr::from_mut(&mut a), ptr::from_mut(&mut b)]);
    for word in [0, 10, 15, 20, 30, 40, -1, i32::MIN, i32::MAX] {
        value.op_params = std::array::from_fn(|i| i as i32 * 3 - 11);
        let mut expected = value.op_params;
        // SAFETY: the live output descriptor is exclusively borrowed.
        unsafe { ggml_mul_mat_set_prec(&mut value, word) };
        expected[0] = word;
        assert_eq!(value.op_params, expected);
        // SAFETY: setters inspect no source storage.
        unsafe { ggml_mul_mat_set_hint(&mut value, word) };
        expected[1] = word;
        assert_eq!(value.op_params, expected);
        // SAFETY: lower reads the two live source descriptors only.
        assert!(matches!(
            unsafe { crate::ggml_ops::lower(&value) }.unwrap().op,
            Op::MatMul
        ));
    }
    // SAFETY: one is the actual dedicated FWHT path, not an ordinary gradient.
    unsafe { ggml_mul_mat_set_hint(&mut value, 1) };
    assert!(
        unsafe { crate::ggml_ops::lower(&value) }
            .err()
            .unwrap()
            .contains("Hadamard")
    );
}

#[test]
fn timestep_core_metadata_roundtrip_preserves_both_parameters() {
    let context = Context::new(true);
    let mut a = dense(DType::F32, [5, 1, 1, 1]);
    let op = Op::TimestepEmbedding {
        dimensions: 7,
        max_period: 1234,
    };
    // SAFETY: context and source remain live throughout metadata conversion.
    unsafe {
        let output = crate::ggml_ops::from_core(
            &mut *context.0,
            &op,
            TensorDesc::contiguous(DType::F32, [7, 5, 1, 1]).unwrap(),
            &[ptr::from_mut(&mut a)],
            None,
        )
        .unwrap();
        let lowered = crate::ggml_ops::lower(&*output).unwrap();
        assert!(matches!(
            lowered.op,
            Op::TimestepEmbedding {
                dimensions: 7,
                max_period: 1234
            }
        ));
        assert_eq!(lowered.sources, vec![ptr::from_mut(&mut a)]);
    }
}

#[test]
fn typed_add_uses_f32_sum_before_its_single_output_encoding() {
    for (dtype, encoded, increment) in [
        (DType::F16, 0x3c00_u16, 1.0 / 4096.0),
        (DType::BF16, 0x3f80, 1.0 / 1024.0),
    ] {
        let context = Context::new(false);
        let mut a = dense(dtype, [1, 2, 1, 1]);
        let mut b = dense(DType::F32, [1, 1, 1, 1]);
        let input = [encoded.to_le_bytes(), encoded.to_le_bytes()].concat();
        let _a = install(&mut a, &input);
        let _b = install(&mut b, &f32_bytes(&[increment]));
        // SAFETY: all source bytes and the owning context remain live.
        let output = unsafe { ggml_add_cast(context.0, &mut a, &mut b, 0) };
        assert!(!output.is_null(), "{}", error());
        assert_eq!(context.compute(output), 0, "{}", error());
        assert_eq!(words(output), vec![1.0 + increment; 2]);
    }
    let context = Context::new(false);
    let mut a = dense(DType::Q4_0, [32, 1, 1, 1]);
    let mut b = dense(DType::F32, [32, 1, 1, 1]);
    let mut input = vec![0x99; 18];
    input[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
    let _a = install(&mut a, &input);
    let _b = install(&mut b, &f32_bytes(&[0.5; 32]));
    // SAFETY: Q4_0 encodes exact ones, so a single F16 encoding yields1.5.
    let output = unsafe { ggml_add_cast(context.0, &mut a, &mut b, 1) };
    assert_eq!(context.compute(output), 0, "{}", error());
    assert_eq!(
        unsafe { crate::ggml_memory::snapshot(output) }
            .unwrap()
            .to_bytes()
            .unwrap(),
        [0x3e00_u16.to_le_bytes(); 32].concat()
    );
}

#[test]
fn typed_add_rejects_unsupported_encoder_and_live_alias_without_publishing() {
    let context = Context::new(false);
    let mut a = dense(DType::Q4_0, [256, 1, 1, 1]);
    let mut b = dense(DType::F32, [256, 1, 1, 1]);
    let _a = install(&mut a, &[0; 144]);
    let mut bg = install(&mut b, &f32_bytes(&[0.25; 256]));
    // SAFETY: descriptor construction admits IQ3_S, whose CPU encoder is null.
    let output = unsafe { ggml_add_cast(context.0, &mut a, &mut b, DType::IQ3_S.id() as i32) };
    let mut guard = Guard::new(&[0x5a; 110], 110);
    unsafe { (*output).data = guard.pointer().cast() };
    let saved = guard.bytes().to_vec();
    assert_ne!(context.compute(output), 0);
    assert!(error().contains("encoder"), "{}", error());
    assert_eq!(guard.bytes(), saved);
    let output = unsafe { ggml_add_cast(context.0, &mut a, &mut b, 0) };
    unsafe { (*output).data = bg.pointer().cast() };
    let saved = bg.bytes().to_vec();
    assert_ne!(context.compute(output), 0);
    assert!(error().contains("overlap"));
    assert_eq!(bg.bytes(), saved);
}

#[test]
fn timestep_dimension_one_reads_no_empty_source_and_keeps_zero_period_semantics() {
    let context = Context::new(false);
    let mut a = dense(DType::F32, [5, 0, 1, 1]);
    // SAFETY: half width is zero, so the source has no payload reads.
    let output = unsafe { ggml_timestep_embedding(context.0, &mut a, 1, i32::MIN) };
    assert_eq!(context.compute(output), 0, "{}", error());
    assert_eq!(
        words(output)
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        vec![0; 5]
    );
    let a = Tensor::from_f32([2, 1, 1, 1], &[0.0, 1.0]).unwrap();
    let output = llama_tensor::timestep_embedding(&a, 3, 0, &AtomicBool::new(false))
        .unwrap()
        .to_f32()
        .unwrap();
    assert!(output[0].is_nan() && output[1].is_nan() && output[3].is_nan() && output[4].is_nan());
    assert_eq!(output[2].to_bits(), 0);
    assert_eq!(output[5].to_bits(), 0);
}

#[test]
fn hinted_hadamard_executes_real_butterflies_for_f32_and_f16() {
    for kind in [DType::F32, DType::F16] {
        let context = Context::new(false);
        let mut a = dense(DType::F32, [4, 4, 1, 1]);
        let mut b = dense(kind, [4, 1, 1, 1]);
        let _a = install(&mut a, &f32_bytes(&[f32::NAN; 16]));
        let input = llama_quant::quantize(kind, &[1.0, 2.0, 3.0, 4.0]).unwrap();
        let _b = install(&mut b, &input);
        // SAFETY: the source constructor's square output covers the complete FWHT row.
        let output = unsafe { ggml_mul_mat(context.0, &mut a, &mut b) };
        unsafe {
            ggml_mul_mat_set_prec(output, i32::MIN);
            ggml_mul_mat_set_hint(output, 1);
        }
        assert_eq!(context.compute(output), 0, "{}", error());
        assert_eq!(words(output), vec![5.0, -1.0, -2.0, 0.0]);
    }
    let mut raw = f32_bytes(&[1.0, 2.0, 3.0, 4.0, 99.0, 98.0, 97.0]);
    let rhs = Tensor::from_bytes(
        TensorDesc::with_strides(DType::F32, [4, 1, 1, 1], [8, 32, 32, 32]).unwrap(),
        std::mem::take(&mut raw),
    )
    .unwrap();
    assert_eq!(
        llama_tensor::hadamard_rows(&rhs, &AtomicBool::new(false))
            .unwrap()
            .to_f32()
            .unwrap(),
        vec![5.0, -1.0, -2.0, 0.0]
    );
}

#[cfg(any(
    all(target_arch = "x86_64", target_os = "windows", target_env = "msvc"),
    all(target_arch = "x86_64", target_os = "linux", target_env = "gnu")
))]
#[test]
fn hadamard_ieee_sum_and_difference_keep_the_original_distinct_nan_payloads() {
    // Exact first row of the unchanged MSVC and GNU fwht-0-8-ieee captures.
    // The full ordinary corpus below still checks every row and public ABI step.
    let input = [
        0x8000_0000_u32,
        0,
        0x7fc0_0123,
        0x3f80_0000,
        0xff80_0000,
        0x7f80_0000,
        0xffc0_0567,
        0x4000_0000,
    ]
    .map(f32::from_bits);
    let rhs = Tensor::from_f32([8, 1, 1, 1], &input).unwrap();
    let output = llama_tensor::hadamard_rows(&rhs, &AtomicBool::new(false))
        .unwrap()
        .to_f32()
        .unwrap();
    assert_eq!(
        output
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        [
            0xffc0_0567,
            0xffc0_0567,
            0xffc0_0000,
            0xffc0_0567,
            0x7fc0_0123,
            0x7fc0_0123,
            0x7fc0_0123,
            0x7fc0_0123,
        ]
    );
    // Instruction-derived control for the separately inspected F16 template,
    // not an additional original numerical capture. Half payloads 0x211/0x222
    // become the exact F32 payloads below before the scalar butterfly.
    let rhs = Tensor::from_bytes(
        TensorDesc::contiguous(DType::F16, [2, 1, 1, 1]).unwrap(),
        [0x7e11_u16.to_le_bytes(), 0xfe22_u16.to_le_bytes()].concat(),
    )
    .unwrap();
    let output = llama_tensor::hadamard_rows(&rhs, &AtomicBool::new(false))
        .unwrap()
        .to_f32()
        .unwrap();
    let sum = if cfg!(all(
        target_arch = "x86_64",
        target_os = "linux",
        target_env = "gnu"
    )) {
        0x7fc2_2000
    } else {
        0xffc4_4000
    };
    assert_eq!(
        output
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        [sum, 0x7fc2_2000]
    );
}

#[test]
fn hadamard_overlapping_output_rows_keep_native_row_order_and_rhs_alias_rejects() {
    let context = Context::new(false);
    let mut a = dense(DType::F32, [4, 4, 1, 1]);
    let mut b = dense(DType::F32, [4, 2, 1, 1]);
    let _a = install(&mut a, &[0; 64]);
    let mut bg = install(&mut b, &f32_bytes(&[1., 2., 3., 4., 5., 6., 7., 8.]));
    let output = unsafe { ggml_mul_mat(context.0, &mut a, &mut b) };
    let mut guard = Guard::new(&[0x5a; 24], 24);
    unsafe {
        ggml_mul_mat_set_hint(output, 1);
        (*output).nb = [4, 8, 16, 16];
        (*output).data = guard.pointer().cast();
    }
    assert_eq!(context.compute(output), 0, "{}", error());
    assert_eq!(
        &guard.bytes()[8..32],
        f32_bytes(&[5., -1., 13., -1., -2., 0.])
    );
    unsafe {
        (*output).data = bg.pointer().cast();
    }
    let saved = bg.bytes().to_vec();
    assert_ne!(context.compute(output), 0);
    assert!(error().contains("overlap"));
    assert_eq!(bg.bytes(), saved);
}

#[test]
fn hadamard_unaligned_active_outer_rows_reject_before_output_publication() {
    for dtype in [DType::F32, DType::F16] {
        let context = Context::new(false);
        let mut a = dense(DType::F32, [4, 4, 1, 1]);
        let mut b = dense(dtype, [4, 2, 1, 1]);
        b.nb[1] += 1;
        let _a = install(&mut a, &[0; 64]);
        let span = descriptor(&b).unwrap().byte_span().unwrap();
        let _b = install(&mut b, &vec![0; span]);
        // SAFETY: the complete unaligned source span is allocated. The checked
        // kernel must reject typed row-pointer formation without writing output.
        let output = unsafe { ggml_mul_mat(context.0, &mut a, &mut b) };
        let mut guard = Guard::new(&[0x5a; 32], 32);
        unsafe {
            ggml_mul_mat_set_hint(output, 1);
            (*output).data = guard.pointer().cast();
        }
        let saved = guard.bytes().to_vec();
        assert_ne!(context.compute(output), 0);
        assert!(error().contains("alignment"), "{}", error());
        assert_eq!(guard.bytes(), saved);
    }
}

#[test]
fn empty_outputs_skip_typed_dispatch_after_common_descriptor_validation() {
    let context = Context::new(true);
    let mut a = dense(DType::F16, [0, 2, 1, 1]);
    let mut b = dense(DType::I32, [0, 2, 1, 1]);
    let output = unsafe { ggml_add_cast(context.0, &mut a, &mut b, 30) };
    assert_eq!(context.compute(output), 0, "{}", error());
    let mut timesteps = dense(DType::I32, [4, 1, 1, 1]);
    let output = unsafe { ggml_timestep_embedding(context.0, &mut timesteps, 0, -3) };
    assert_eq!(context.compute(output), 0, "{}", error());
    let mut lhs = dense(DType::F32, [3, 0, 1, 1]);
    let mut rhs = dense(DType::F32, [3, 2, 1, 1]);
    let output = unsafe { ggml_mul_mat(context.0, &mut lhs, &mut rhs) };
    unsafe {
        ggml_mul_mat_set_hint(output, 1);
    }
    assert_eq!(context.compute(output), 0, "{}", error());
}

#[test]
fn checked_scratch_bounds_and_kernel_rejections_do_not_allocate_large_work() {
    let output = TensorDesc::contiguous(DType::F32, [1 << 28, 1, 1, 1]).unwrap();
    assert!(
        scratch_bound(output, &[output])
            .unwrap_err()
            .contains("limit")
    );
    let rhs = Tensor::from_f32([3, 1, 1, 1], &[1., 2., 3.]).unwrap();
    assert!(llama_tensor::hadamard_rows(&rhs, &AtomicBool::new(false)).is_err());
    let rhs = Tensor::from_f32([4, 1, 1, 1], &[1., 2., 3., 4.]).unwrap();
    assert!(llama_tensor::hadamard_rows(&rhs, &AtomicBool::new(true)).is_err());
    let a = Tensor::from_bytes(
        TensorDesc::contiguous(DType::Q8_1, [32, 1, 1, 1]).unwrap(),
        vec![0; 36],
    )
    .unwrap();
    let b = Tensor::from_f32([32, 1, 1, 1], &[0.; 32]).unwrap();
    assert!(llama_tensor::add_cast(&a, &b, DType::F32, &AtomicBool::new(false)).is_err());
}

#[cfg(any(
    all(target_arch = "x86_64", target_os = "windows", target_env = "msvc"),
    all(target_arch = "x86_64", target_os = "linux", target_env = "gnu")
))]
mod original {
    use super::*;
    use llama_conformance::digest::sha256;
    struct Reader<'a> {
        bytes: &'a [u8],
        at: usize,
    }
    impl<'a> Reader<'a> {
        fn take(&mut self, count: usize) -> &'a [u8] {
            let result = &self.bytes[self.at..self.at.checked_add(count).unwrap()];
            self.at += count;
            result
        }
        fn word(&mut self) -> u32 {
            u32::from_le_bytes(self.take(4).try_into().unwrap())
        }
        fn byte(&mut self) -> u8 {
            self.take(1)[0]
        }
        fn signed(&mut self) -> i32 {
            i32::from_le_bytes(self.take(4).try_into().unwrap())
        }
        fn long(&mut self) -> i64 {
            i64::from_le_bytes(self.take(8).try_into().unwrap())
        }
        fn wide(&mut self) -> usize {
            u64::from_le_bytes(self.take(8).try_into().unwrap())
                .try_into()
                .unwrap()
        }
        fn blob(&mut self) -> &'a [u8] {
            let n = self.word() as usize;
            assert!(n <= 1_048_576);
            self.take(n)
        }
        fn indices(&mut self) -> Vec<usize> {
            let n = self.word();
            assert!(n <= 32);
            (0..n).map(|_| self.word() as usize).collect()
        }
        fn string(&mut self) -> &'a str {
            let n = self.word() as usize;
            assert!(n < 4096);
            std::str::from_utf8(self.take(n)).unwrap()
        }
    }
    struct PublicRecord<'a> {
        metadata: GgmlTensor,
        sources: [i32; 10],
        view: i32,
        null_flags: u32,
        name: &'a [u8],
        graph_flags: i32,
        graph_name: &'a [u8],
        initial_kind: i32,
        initial: &'a [u8],
        logical: &'a [u8],
    }
    impl<'a> PublicRecord<'a> {
        fn read(reader: &mut Reader<'a>) -> Self {
            let kind = reader.signed();
            let code = reader.signed();
            let ne = std::array::from_fn(|_| reader.long());
            let nb = std::array::from_fn(|_| reader.wide());
            let parameters = std::array::from_fn(|_| reader.signed());
            let flags = reader.signed();
            let sources = std::array::from_fn(|_| reader.signed());
            let view = reader.signed();
            let offset = reader.wide();
            let null_flags = reader.word();
            let name = reader.blob();
            let graph_flags = reader.signed();
            let graph_name = reader.blob();
            let initial_kind = reader.signed();
            let initial = reader.blob();
            let logical = reader.blob();
            Self {
                metadata: GgmlTensor {
                    type_: kind,
                    op: code,
                    ne,
                    nb,
                    op_params: parameters,
                    flags,
                    view_offs: offset,
                    ..GgmlTensor::default()
                },
                sources,
                view,
                null_flags,
                name,
                graph_flags,
                graph_name,
                initial_kind,
                initial,
                logical,
            }
        }
        /// # Safety
        /// The descriptor and all referenced tensor-table entries remain live.
        unsafe fn check(
            &self,
            pointer: *mut GgmlTensor,
            tensors: &[*mut GgmlTensor],
            built: bool,
            label: &str,
        ) {
            // SAFETY: the caller retains all actual descriptor/source owners.
            let actual = unsafe { &*pointer };
            let expected = &self.metadata;
            let resolve = |index: i32| {
                if index < 0 {
                    ptr::null_mut()
                } else {
                    tensors[index as usize]
                }
            };
            assert_eq!(actual.type_, expected.type_, "{label}: type");
            assert_eq!(actual.ne, expected.ne, "{label}: shape");
            assert_eq!(actual.nb, expected.nb, "{label}: strides");
            assert_eq!(actual.op, expected.op, "{label}: operation");
            assert_eq!(actual.op_params, expected.op_params, "{label}: parameters");
            assert_eq!(
                actual.flags,
                if built {
                    self.graph_flags
                } else {
                    expected.flags
                },
                "{label}: flags"
            );
            assert_eq!(
                actual.src,
                self.sources.map(resolve),
                "{label}: source slots"
            );
            assert_eq!(actual.view_src, resolve(self.view), "{label}: view owner");
            assert_eq!(actual.view_offs, expected.view_offs, "{label}: view offset");
            assert_eq!(
                crate::ggml_ops::name(actual).unwrap(),
                if built { self.graph_name } else { self.name },
                "{label}: name"
            );
            let flags = u32::from(actual.buffer.is_null())
                | (u32::from(actual.data.is_null()) << 1)
                | (u32::from(actual.extra.is_null()) << 2)
                | (u32::from(actual.view_src.is_null()) << 3);
            assert_eq!(flags, self.null_flags, "{label}: pointer presence");
            if self.view >= 0 && !actual.data.is_null() {
                // SAFETY: this captured view lies within its earlier canonical owner.
                let owner = unsafe { &*resolve(self.view) };
                assert_eq!(
                    actual.data.cast::<u8>(),
                    owner.data.cast::<u8>().wrapping_add(actual.view_offs),
                    "{label}: view data"
                );
            }
        }
    }

    fn scalar_size(kind: i32) -> usize {
        DType::from_id(kind as u32).unwrap().type_size()
    }
    fn physical_span(value: &GgmlTensor) -> usize {
        assert!(value.ne.iter().all(|&n| (0..=4096).contains(&n)));
        let span = descriptor(value).unwrap().byte_span().unwrap();
        assert!(span <= 1_048_576);
        span
    }
    fn offsets(value: &GgmlTensor) -> Vec<usize> {
        let block = DType::from_id(value.type_ as u32).unwrap().block_size();
        let mut result = Vec::new();
        for i3 in 0..value.ne[3] as usize {
            for i2 in 0..value.ne[2] as usize {
                for i1 in 0..value.ne[1] as usize {
                    for i0 in 0..value.ne[0] as usize / block {
                        result.push(
                            i0 * value.nb[0]
                                + i1 * value.nb[1]
                                + i2 * value.nb[2]
                                + i3 * value.nb[3],
                        );
                    }
                }
            }
        }
        result
    }
    /// # Safety
    /// A full captured physical owner span remains live for the call.
    unsafe fn physical(pointer: *mut GgmlTensor) -> Vec<u8> {
        // SAFETY: the descriptor and owner are retained by the caller.
        let value = unsafe { &*pointer };
        let span = physical_span(value);
        if span == 0 {
            return Vec::new();
        }
        assert!(!value.data.is_null());
        // SAFETY: the owner contains this validated captured span.
        unsafe { std::slice::from_raw_parts(value.data.cast::<u8>(), span).to_vec() }
    }
    /// # Safety
    /// The descriptor and its full captured owner span remain live.
    unsafe fn logical(pointer: *mut GgmlTensor) -> Vec<u8> {
        // SAFETY: the caller retains the complete source/result owner.
        let value = unsafe { &*pointer };
        let bytes = unsafe { physical(pointer) };
        let width = scalar_size(value.type_);
        offsets(value)
            .into_iter()
            .flat_map(|at| bytes[at..at + width].iter().copied())
            .collect()
    }
    fn raw_words(reader: &mut Reader<'_>) -> Vec<(usize, i32)> {
        let count = reader.word();
        assert!(count <= 16);
        (0..count)
            .map(|_| {
                let index = reader.word() as usize;
                assert!(index < 16);
                (index, reader.signed())
            })
            .collect()
    }

    #[test]
    fn all_289_original_typed_constructor_setter_graph_and_numerical_observations_replay() {
        #[cfg(target_os = "windows")]
        let (data, digest) = (
            include_bytes!("../tests/fixtures/ggml-typed-aux-constructors-msvc.bin").as_slice(),
            "6655f96791f3d4b87a91ce51dbf5acc27ab355c7039f36cad6424c69bb18b60b",
        );
        #[cfg(target_os = "linux")]
        let (data, digest) = (
            include_bytes!("../tests/fixtures/ggml-typed-aux-constructors-gnu.bin").as_slice(),
            "02cbb1ca63269a5011dcf42a883bd2dac5fa862233f3813f5e5e9c7d3edf8c87",
        );
        assert_eq!(data.len(), 847_805);
        assert_eq!(sha256(data), digest);
        let mut reader = Reader { bytes: data, at: 0 };
        assert_eq!(reader.take(8), b"GGTYABI1");
        assert_eq!(reader.word(), 289);
        let (
            mut metadata_cases,
            mut numerical_cases,
            mut empty_computes,
            mut descriptors,
            mut setter_records,
            mut initial_bytes,
            mut logical_bytes,
            mut physical_bytes,
        ) = (0, 0, 0, 0, 0, 0, 0, 0);
        for _ in 0..289 {
            let label = reader.string();
            let kind = reader.word();
            assert!(kind < 4);
            let no_alloc = reader.byte() != 0;
            let compute = reader.byte() != 0;
            let count = reader.word();
            assert!(count <= 2);
            let arguments = (0..count).map(|_| reader.signed()).collect::<Vec<_>>();
            assert_eq!(arguments.len(), if kind == 1 { 2 } else { 1 });
            let raw = raw_words(&mut reader);
            let initial_parameters = raw_words(&mut reader);
            let count = reader.word();
            assert!(count <= 4);
            let stages = (0..count)
                .map(|_| {
                    let word = reader.signed();
                    let delta = reader.wide();
                    let before = PublicRecord::read(&mut reader);
                    let after = PublicRecord::read(&mut reader);
                    (word, delta, before, after)
                })
                .collect::<Vec<_>>();
            assert_eq!(stages.is_empty(), kind < 2);
            let source_indices = reader.indices();
            assert_eq!(source_indices.len(), if kind == 1 { 1 } else { 2 });
            let result_index = reader.word() as usize;
            let allocation = reader.wide();
            let strides = (reader.byte() != 0).then(|| std::array::from_fn(|_| reader.wide()));
            let count = reader.word() as usize;
            assert!(count <= 16);
            let records = (0..count)
                .map(|_| PublicRecord::read(&mut reader))
                .collect::<Vec<_>>();
            let graph_order = reader.indices();
            let expected_physical = reader.blob();
            assert_eq!(result_index + 1, records.len());
            let context = Context::new(no_alloc);
            let mut tensors: Vec<*mut GgmlTensor> = Vec::new();
            let mut owners = Vec::new();
            for record in &records[..result_index] {
                assert_eq!(record.metadata.op, 0, "{label}: source op");
                // SAFETY: owners allocate their original declared dtype before
                // raw metadata changes; NONE views borrow only prior owners.
                let tensor = unsafe {
                    if record.view < 0 {
                        assert!(record.initial_kind >= 0);
                        let tensor = ggml_new_tensor(
                            context.0,
                            record.initial_kind,
                            4,
                            record.metadata.ne.as_ptr(),
                        );
                        assert!(!tensor.is_null(), "{label}: {}", error());
                        (*tensor).type_ = record.metadata.type_;
                        (*tensor).nb = record.metadata.nb;
                        (*tensor).flags = record.metadata.flags;
                        crate::ggml_ops::set_name(&mut *tensor, record.name);
                        if !record.initial.is_empty() {
                            assert!(!no_alloc);
                            let mut guard = Guard::new(record.initial, record.initial.len());
                            (*tensor).data = guard.pointer().cast();
                            owners.push(guard);
                        }
                        tensor
                    } else {
                        assert_eq!(record.initial_kind, -1);
                        assert!((record.view as usize) < tensors.len());
                        crate::ggml_alias_constructors::ggml_view_tensor(
                            context.0,
                            tensors[record.view as usize],
                        )
                    }
                };
                assert!(!tensor.is_null(), "{label}: {}", error());
                tensors.push(tensor);
            }
            let sources = source_indices
                .iter()
                .map(|&index| tensors[index])
                .collect::<Vec<_>>();
            let before = context.used();
            // SAFETY: context and all complete source descriptors stay live.
            let output = unsafe {
                match kind {
                    0 => ggml_add_cast(context.0, sources[0], sources[1], arguments[0]),
                    1 => ggml_timestep_embedding(context.0, sources[0], arguments[0], arguments[1]),
                    2 | 3 => ggml_mul_mat(context.0, sources[0], sources[1]),
                    _ => unreachable!(),
                }
            };
            assert!(!output.is_null(), "{label}: {}", error());
            // SAFETY: setters change only their one captured parameter word.
            unsafe {
                for (index, word) in initial_parameters {
                    (*output).op_params[index] = word;
                }
                for (word, delta, before, after) in &stages {
                    before.check(output, &sources, false, label);
                    let used = context.used();
                    if kind == 2 {
                        ggml_mul_mat_set_prec(output, *word);
                    } else {
                        ggml_mul_mat_set_hint(output, *word);
                    }
                    assert!(error().is_empty(), "{label}: {}", error());
                    assert_eq!(context.used() - used, *delta, "{label}: setter allocation");
                    after.check(output, &sources, false, label);
                    setter_records += 2;
                }
            }
            assert_eq!(
                context.used() - before,
                allocation,
                "{label}: constructor allocation"
            );
            tensors.push(output);
            assert_eq!(
                context.tensors(),
                tensors,
                "{label}: context allocation order"
            );
            // SAFETY: apply only captured raw output fields and independent
            // fresh output storage, preserving source/view pointer identities.
            unsafe {
                if let Some(strides) = strides {
                    (*output).nb = strides;
                }
                for (index, word) in raw {
                    (*output).op_params[index] = word;
                }
                if !no_alloc && !records[result_index].initial.is_empty() {
                    let start = records[result_index].initial;
                    let mut guard = Guard::new(start, start.len());
                    (*output).data = guard.pointer().cast();
                    owners.push(guard);
                }
                for (record, &tensor) in records.iter().zip(&tensors) {
                    record.check(tensor, &tensors, false, label);
                    if !no_alloc {
                        assert_eq!(
                            physical(tensor),
                            record.initial,
                            "{label}: initial physical bytes"
                        );
                        initial_bytes += record.initial.len();
                    }
                }
            }
            descriptors += records.len();
            let graph = context.graph(output);
            // SAFETY: all recorded node indices and public descriptors belong
            // to this live context, including separate graph-build name/flags.
            unsafe {
                assert_eq!(
                    ggml_graph_n_nodes(graph) as usize,
                    graph_order.len(),
                    "{label}: graph nodes"
                );
                for (index, &expected) in graph_order.iter().enumerate() {
                    assert_eq!(
                        ggml_graph_node(graph, index as i32),
                        tensors[expected],
                        "{label}: graph order"
                    );
                }
                for (record, &tensor) in records.iter().zip(&tensors) {
                    record.check(tensor, &tensors, true, label);
                }
            }
            if no_alloc {
                metadata_cases += 1;
            } else {
                numerical_cases += 1;
            }
            if !compute {
                assert!(no_alloc);
                continue;
            }
            let saved = owners
                .iter()
                .map(|g| g.bytes().to_vec())
                .collect::<Vec<_>>();
            let mut writable = std::collections::BTreeSet::new();
            if !no_alloc {
                // SAFETY: the complete physical destination allocation lives.
                let value = unsafe { &*output };
                let base = value.data as usize;
                let width = scalar_size(value.type_);
                for offset in offsets(value) {
                    writable.extend(base + offset..base + offset + width);
                }
            }
            // SAFETY: all source/destination owners outlive compute; empty
            // no-allocation outputs invoke no kernel or payload read.
            unsafe {
                assert_eq!(
                    ggml_graph_compute_with_ctx(context.0, graph, 1),
                    0,
                    "{label}: {}",
                    error()
                );
            }
            for (owner, saved) in owners.iter().zip(saved) {
                let base = owner.0.as_ptr() as usize;
                for (index, (&actual, expected)) in owner.bytes().iter().zip(saved).enumerate() {
                    if !writable.contains(&(base + index)) {
                        assert_eq!(
                            actual, expected,
                            "{label}: untouched input/guard/padding byte {index}"
                        );
                    }
                }
            }
            // SAFETY: compute must preserve every post-build descriptor field.
            unsafe {
                for (record, &tensor) in records.iter().zip(&tensors) {
                    record.check(tensor, &tensors, true, label);
                }
            }
            assert_eq!(
                context.tensors(),
                tensors,
                "{label}: compute allocation order"
            );
            if no_alloc {
                empty_computes += 1;
                assert!(records[result_index].metadata.ne.contains(&0));
                assert!(expected_physical.is_empty());
                continue;
            }
            for (record, &tensor) in records.iter().zip(&tensors) {
                // SAFETY: each full captured owner remains live.
                let actual = unsafe { logical(tensor) };
                assert_eq!(actual, record.logical, "{label}: original logical words");
                logical_bytes += actual.len();
            }
            // SAFETY: the complete captured destination span is retained.
            assert_eq!(
                unsafe { physical(output) },
                expected_physical,
                "{label}: original physical destination"
            );
            physical_bytes += expected_physical.len();
        }
        assert_eq!(reader.at, data.len());
        assert_eq!(
            (
                metadata_cases,
                numerical_cases,
                empty_computes,
                descriptors,
                setter_records,
                initial_bytes,
                logical_bytes,
                physical_bytes
            ),
            (170, 119, 6, 837, 168, 255_204, 251_344, 79_688)
        );
    }
}
