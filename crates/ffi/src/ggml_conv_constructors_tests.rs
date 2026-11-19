//! Constructor contracts and retained unchanged-original convolution fixtures.
use super::*;
use crate::GgmlInitParams;
use crate::ggml::*;
use std::ffi::CStr;

fn error() -> String {
    // SAFETY: this thread's diagnostic remains live until the next FFI call.
    unsafe { CStr::from_ptr(crate::llama_rust_last_error()) }
        .to_string_lossy()
        .into_owned()
}

struct Context(*mut GgmlContext);
impl Context {
    fn new(no_alloc: bool) -> Self {
        // SAFETY: the test exclusively owns the new bounded context.
        let pointer = unsafe {
            ggml_init(GgmlInitParams {
                mem_size: 1_048_576,
                mem_buffer: ptr::null_mut(),
                no_alloc: u8::from(no_alloc),
            })
        };
        assert!(!pointer.is_null(), "{}", error());
        Self(pointer)
    }
    fn used(&self) -> usize {
        // SAFETY: this test owns the live context.
        unsafe { ggml_used_mem(self.0) }
    }
    fn tensor(&self, kind: i32, shape: [i64; 4]) -> *mut GgmlTensor {
        // SAFETY: dimensions remain live and the context is exclusive.
        let tensor = unsafe { ggml_new_tensor(self.0, kind, 4, shape.as_ptr()) };
        assert!(!tensor.is_null(), "{}", error());
        tensor
    }
    fn f32(&self, shape: [i64; 4], values: &[f32]) -> *mut GgmlTensor {
        let tensor = self.tensor(0, shape);
        // SAFETY: the shape and exact number of initialized values agree.
        unsafe {
            assert_eq!(ggml_nelements(tensor) as usize, values.len());
            ptr::copy_nonoverlapping(values.as_ptr(), (*tensor).data.cast(), values.len());
        }
        tensor
    }
    fn compute(&self, tensor: *mut GgmlTensor) -> i32 {
        // SAFETY: every graph descriptor/payload outlives its synchronous use.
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
        // SAFETY: all test borrows have ended; this is the only context owner.
        unsafe { ggml_free(self.0) }
    }
}

unsafe fn header(
    tensor: *mut GgmlTensor,
    kind: i32,
    shape: [i64; 4],
    code: OpCode,
    sources: &[*mut GgmlTensor],
    parameters: &[i32],
) {
    assert!(!tensor.is_null(), "{}", error());
    // SAFETY: each caller passes a successful result in a live context.
    let value = unsafe { &*tensor };
    assert_eq!(value.type_, kind);
    assert_eq!(value.ne, shape);
    assert_eq!(value.op, code.id() as i32);
    assert_eq!(&value.src[..sources.len()], sources);
    assert!(value.src[sources.len()..].iter().all(|p| p.is_null()));
    assert_eq!(&value.op_params[..parameters.len()], parameters);
    assert!(value.op_params[parameters.len()..].iter().all(|&p| p == 0));
    assert_eq!(value.flags, 0);
    assert_eq!(value.name, [0; 64]);
    assert!(value.buffer.is_null());
    assert!(value.view_src.is_null());
    assert_eq!(value.view_offs, 0);
}

unsafe fn packed(tensor: *mut GgmlTensor) -> Vec<u8> {
    // SAFETY: test-owned descriptor and complete payload remain live.
    unsafe { crate::ggml_memory::snapshot(tensor) }
        .unwrap()
        .to_bytes()
        .unwrap()
}
fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn constructor_metadata_preserves_source_roles_types_and_signed_words() {
    for no_alloc in [false, true] {
        let context = Context::new(no_alloc);
        // These unsupported execution dtype pairs are legal constructor metadata;
        // execution deliberately performs its dtype checks separately.
        let a1 = context.tensor(26, [3, 2, 2, 1]);
        let b1 = context.tensor(30, [4, 2, 1, 1]);
        let a2 = context.tensor(26, [2, 3, 4, 2]);
        let b2 = context.tensor(30, [3, 2, 2, 1]);
        let kernel = context.tensor(26, [3, 2, 2, 4]);
        let image = context.tensor(26, [5, 4, 2, 3]);
        let dw = context.tensor(26, [3, 2, 1, 2]);
        let k3 = context.tensor(26, [2, 3, 2, 6]);
        let i3 = context.tensor(30, [5, 4, 3, 4]);
        let pool = context.tensor(26, [7, 2, 3, 1]);
        // SAFETY: constructors inspect these live descriptors, never payloads.
        unsafe {
            header(
                ggml_conv_transpose_1d(context.0, a1, b1, 2, 0, 1),
                0,
                [9, 2, 1, 1],
                OpCode::CONV_TRANSPOSE_1D,
                &[a1, b1],
                &[2, 0, 1],
            );
            header(
                ggml_conv_transpose_2d_p0(context.0, a2, b2, 2),
                0,
                [6, 5, 4, 1],
                OpCode::CONV_TRANSPOSE_2D,
                &[a2, b2],
                &[2],
            );
            header(
                ggml_conv_2d_direct(context.0, kernel, image, 2, 1, 1, 0, 1, 1),
                26,
                [3, 3, 4, 3],
                OpCode::CONV_2D,
                &[kernel, image],
                &[2, 1, 1, 0, 1, 1],
            );
            header(
                ggml_conv_2d_dw_direct(context.0, dw, image, 2, 1, 1, 0, 1, 1),
                26,
                [3, 3, 2, 3],
                OpCode::CONV_2D_DW,
                &[dw, image],
                &[2, 1, 1, 0, 1, 1],
            );
            header(
                ggml_conv_3d_direct(context.0, k3, i3, 2, 1, 1, 1, 1, 0, 1, 1, 1, 2, 2, 3),
                0,
                [3, 4, 2, 6],
                OpCode::CONV_3D,
                &[k3, i3],
                &[2, 1, 1, 1, 1, 0, 1, 1, 1, 2, 2, 3],
            );
            header(
                ggml_pool_1d(context.0, pool, 77, 3, 2, 1),
                0,
                [4, 2, 3, 1],
                OpCode::POOL_1D,
                &[pool],
                &[77, 3, 2, 1],
            );
            (*image).nb = [8, 40, 4, 160];
            let output = ggml_conv_2d_dw_direct(context.0, dw, image, 2, 1, 1, 0, 1, 1);
            header(
                output,
                26,
                [3, 3, 2, 3],
                OpCode::CONV_2D_DW,
                &[dw, image],
                &[2, 1, 1, 0, 1, 1],
            );
            assert_eq!((*output).nb, [8, 24, 4, 72]);
        }
    }
}

#[test]
fn interpolation_wrappers_preserve_raw_flags_and_exact_output_extents() {
    for no_alloc in [false, true] {
        let context = Context::new(no_alloc);
        let input = context.tensor(0, [2, 3, 1, 2]);
        let flags = 0x8001_0101u32; // bilinear + align + source-ignored high bits
        // SAFETY: all source metadata is live; unused source strides are not read.
        unsafe {
            (*input).nb = [0, 0, 0, 0];
            header(
                ggml_upscale(context.0, input, 3, flags as i32),
                0,
                [6, 9, 1, 2],
                OpCode::UPSCALE,
                &[input],
                &[flags as i32],
            );
            header(
                ggml_upscale_ext(context.0, input, 5, 2, 4, 1, flags as i32),
                0,
                [5, 2, 4, 1],
                OpCode::UPSCALE,
                &[input],
                &[flags as i32],
            );
            header(
                ggml_interpolate(context.0, input, 5, 2, 4, 1, flags),
                0,
                [5, 2, 4, 1],
                OpCode::UPSCALE,
                &[input],
                &[flags as i32],
            );
        }
    }
}

#[test]
fn pooling_geometry_uses_float_rounding_and_convolution_truncates_toward_zero() {
    let context = Context::new(true);
    let input = context.tensor(0, [16_777_217, 1, 1, 1]);
    let tiny = context.tensor(0, [1, 1, 1, 1]);
    let kernel = context.tensor(0, [3, 3, 1, 1]);
    // SAFETY: no-allocation construction reads only the live metadata.
    unsafe {
        let output = ggml_pool_1d(context.0, input, 0, 1, 1, 0);
        assert!(!output.is_null(), "{}", error());
        assert_eq!((*output).ne[0], 16_777_216);
        let output = ggml_conv_2d_direct(context.0, kernel, tiny, 3, 3, 0, 0, 1, 1);
        assert!(!output.is_null(), "{}", error());
        assert_eq!((*output).ne, [1; 4]);
        // Construction retains zero dilation; the checked kernel rejects it.
        let output = ggml_conv_2d_direct(context.0, kernel, tiny, 1, 1, 0, 0, 0, 0);
        assert!(!output.is_null(), "{}", error());
        assert_eq!((*output).ne, [1; 4]);
        assert_eq!(&(&(*output).op_params)[..6], &[1, 1, 0, 0, 0, 0]);
    }
}

#[test]
fn constructor_rejections_leave_context_allocation_unchanged() {
    let context = Context::new(true);
    let input = context.tensor(0, [1; 4]);
    let kernel = context.tensor(0, [1; 4]);
    let half = context.tensor(1, [1; 4]);
    for case in 0..10 {
        let before = context.used();
        // SAFETY: only test-owned descriptors are changed and passed to FFI.
        let output = unsafe {
            crate::llama_rust_clear_error();
            match case {
                0 => ggml_conv_2d_direct(context.0, kernel, input, 0, 1, 0, 0, 1, 1),
                1 => ggml_conv_2d_direct(context.0, kernel, input, 1, 1, i32::MAX, 0, 1, 1),
                2 => ggml_conv_transpose_1d(context.0, kernel, input, 1, 1, 1),
                3 => ggml_pool_1d(context.0, input, 0, 1, 0, 0),
                4 => ggml_upscale(context.0, input, 1, 0),
                5 => ggml_interpolate(context.0, input, 1, 1, 1, 1, 3),
                6 => ggml_interpolate(context.0, input, 1, 1, 1, 1, 1 << 9),
                7 => ggml_interpolate(context.0, half, 1, 1, 1, 1, 0),
                8 => {
                    (*kernel).ne[0] = i64::MIN;
                    let value = ggml_conv_transpose_1d(context.0, kernel, input, 1, 0, 1);
                    (*kernel).ne[0] = 1;
                    value
                }
                9 => {
                    (*input).ne[0] = i64::MAX;
                    let value = ggml_upscale(context.0, input, 2, 0);
                    (*input).ne[0] = 1;
                    value
                }
                _ => unreachable!(),
            }
        };
        assert!(output.is_null(), "case {case}");
        assert!(!error().is_empty(), "case {case}");
        assert_eq!(context.used(), before, "case {case}");
    }
}

/// # Safety
/// Both pointers are live compatible one-element descriptors.
unsafe fn small(
    context: &Context,
    code: usize,
    a: *mut GgmlTensor,
    b: *mut GgmlTensor,
) -> *mut GgmlTensor {
    unsafe {
        match code {
            0 => ggml_conv_transpose_1d(context.0, a, b, 1, 0, 1),
            1 => ggml_conv_transpose_2d_p0(context.0, a, b, 1),
            2 => ggml_conv_2d_direct(context.0, a, b, 1, 1, 0, 0, 1, 1),
            3 => ggml_conv_2d_dw_direct(context.0, a, b, 1, 1, 0, 0, 1, 1),
            4 => ggml_conv_3d_direct(context.0, a, b, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1),
            5 => ggml_pool_1d(context.0, a, 0, 1, 1, 0),
            6 => ggml_interpolate(context.0, a, 1, 1, 1, 1, 0),
            _ => unreachable!(),
        }
    }
}

#[test]
fn all_spatial_outputs_reject_aliases_without_writing_any_source() {
    for code in 0..7 {
        for source in 0..if code < 5 { 2 } else { 1 } {
            let context = Context::new(false);
            let a = context.f32([1; 4], &[2.0]);
            let b = context.f32([1; 4], &[3.0]);
            // SAFETY: rebinding stays within a live one-element input payload.
            unsafe {
                let output = small(&context, code, a, b);
                assert!(!output.is_null(), "{}", error());
                (*output).data = (*[a, b][source]).data;
                let before_a = packed(a);
                let before_b = packed(b);
                assert_ne!(
                    context.compute(output),
                    0,
                    "operation {code}, source {source}"
                );
                assert!(error().contains("overlap"), "{}", error());
                assert_eq!(packed(a), before_a);
                assert_eq!(packed(b), before_b);
            }
        }
    }
    let context = Context::new(false);
    let input = context.f32([1; 4], &[3.0]);
    // SAFETY: shared input reads are immutable and the output is disjoint.
    unsafe {
        let output = ggml_conv_2d_direct(context.0, input, input, 1, 1, 0, 0, 1, 1);
        assert_eq!(context.compute(output), 0, "{}", error());
        assert_eq!(packed(output), bytes(&[9.0]));
        assert_eq!(packed(input), bytes(&[3.0]));
    }
}

#[test]
fn direct_and_resize_output_layout_checks_preserve_guards() {
    for resize in [false, true] {
        let context = Context::new(false);
        let input = context.f32([2, 2, 1, 1], &[1., 2., 3., 4.]);
        let kernel = context.f32([1; 4], &[2.]);
        // SAFETY: output borrows the separate aligned guard vector until done.
        unsafe {
            let output = if resize {
                ggml_interpolate(context.0, input, 2, 2, 1, 1, 0)
            } else {
                ggml_conv_2d_direct(context.0, kernel, input, 1, 1, 0, 0, 1, 1)
            };
            assert!(!output.is_null(), "{}", error());
            let mut guard = vec![0xa5a5_a5a5u32; 8];
            (*output).data = guard.as_mut_ptr().cast();
            (*output).nb = [4, 4, 16, 16];
            let before = guard.clone();
            assert_ne!(context.compute(output), 0);
            assert!(error().contains("overlapping"), "{}", error());
            assert_eq!(guard, before);
            (*output).nb = [4, 12, 24, 24];
            assert_eq!(context.compute(output), 0, "{}", error());
            let multiplier = if resize { 1. } else { 2. };
            for (index, value) in [(0, 1.0f32), (1, 2.), (3, 3.), (4, 4.)] {
                assert_eq!(guard[index], (value * multiplier).to_bits());
            }
            for index in [2, 5, 6, 7] {
                assert_eq!(guard[index], 0xa5a5_a5a5);
            }
        }
    }
}

#[test]
fn flat_and_source_selected_outputs_reject_strided_scatter_without_writes() {
    for code in [0, 1, 3, 5] {
        let context = Context::new(false);
        let kernel = context.f32([1; 4], &[2.]);
        let input = context.f32([2, 1, 1, 1], &[3., 4.]);
        // SAFETY: the destination borrows an independent aligned guard vector.
        unsafe {
            let output = if code == 5 {
                small(&context, code, input, kernel)
            } else {
                small(&context, code, kernel, input)
            };
            assert!(!output.is_null(), "{}", error());
            assert_eq!((*output).ne, [2, 1, 1, 1]);
            let mut guard = vec![0xa5a5_a5a5u32; 6];
            (*output).data = guard.as_mut_ptr().cast();
            // This layout has no self-overlap. A logical scatter would write
            // words 0 and 2, unlike the native flat/source-selected write loop.
            (*output).nb[0] = 8;
            let before = guard.clone();
            assert_ne!(context.compute(output), 0, "operation {code}");
            assert!(
                error().contains("strides") || error().contains("source-selected"),
                "{}",
                error()
            );
            assert_eq!(guard, before);
            assert_eq!(packed(kernel), bytes(&[2.]));
            assert_eq!(packed(input), bytes(&[3., 4.]));
        }
    }
}

#[test]
fn empty_spatial_nodes_skip_parameters_and_unallocated_payloads() {
    for code in 0..7 {
        let context = Context::new(true);
        let a = context.tensor(0, [1; 4]);
        let b = context.tensor(0, [1; 4]);
        // SAFETY: empty descriptors and their no-allocation owners remain live.
        unsafe {
            let output = small(&context, code, a, b);
            assert!(!output.is_null(), "{}", error());
            (*output).ne[0] = 0;
            (*output).op_params = [i32::MIN; 16];
            (*output).nb = [usize::MAX; 4];
            assert_eq!(context.compute(output), 0, "operation {code}: {}", error());
        }
    }
}

#[test]
fn raw_transpose_unused_words_and_resize_high_flags_keep_execution() {
    let context = Context::new(false);
    let a = context.f32([1; 4], &[2.]);
    let b = context.f32([1; 4], &[3.]);
    // SAFETY: documented mutable op words are in live owned descriptors.
    unsafe {
        let output = ggml_conv_transpose_1d(context.0, a, b, 1, 0, 1);
        (*output).op_params[1] = i32::MIN;
        (*output).op_params[2] = i32::MAX;
        assert_eq!(context.compute(output), 0, "{}", error());
        assert_eq!(packed(output), bytes(&[6.]));
        let flags = 0x8001_0000;
        let output = ggml_interpolate(context.0, a, 2, 2, 1, 1, flags);
        assert_eq!(context.compute(output), 0, "{}", error());
        assert_eq!(packed(output), bytes(&[2.; 4]));
        assert_eq!((*output).op_params[0] as u32, flags);
    }
}

#[test]
fn execution_rejects_unsupported_types_and_inconsistent_raw_3d_counts() {
    for code in [2, 5] {
        let context = Context::new(false);
        let bad = context.tensor(26, [1; 4]);
        let input = context.f32([1; 4], &[3.]);
        // SAFETY: initialized input and output bytes remain available for checks.
        unsafe {
            (*bad).data.cast::<i32>().write(7);
            let output = small(&context, code, bad, input);
            assert!(!output.is_null(), "{}", error());
            (*output).data.cast::<u32>().write(0xa5a5_a5a5);
            assert_ne!(context.compute(output), 0);
            assert_eq!((*output).data.cast::<u32>().read(), 0xa5a5_a5a5);
            assert_eq!((*bad).data.cast::<i32>().read(), 7);
        }
    }
    let context = Context::new(false);
    let a = context.f32([1; 4], &[2.]);
    let b = context.f32([1; 4], &[3.]);
    // SAFETY: raw count mutation must be rejected before changing output bytes.
    unsafe {
        let output = small(&context, 4, a, b);
        (*output).data.cast::<u32>().write(0xa5a5_a5a5);
        (*output).op_params[10] = 2;
        assert_ne!(context.compute(output), 0);
        assert!(error().contains("channel/batch"), "{}", error());
        assert_eq!((*output).data.cast::<u32>().read(), 0xa5a5_a5a5);
    }
}

#[test]
fn spatial_core_encoding_roundtrips_constructor_parameters() {
    let context = Context::new(false);
    let a = context.f32([1; 4], &[2.]);
    let b = context.f32([1; 4], &[3.]);
    for code in 0..7 {
        // SAFETY: all sources and both fresh results share this live context.
        unsafe {
            let output = small(&context, code, a, b);
            let lowered = crate::ggml_ops::lower(&*output).unwrap();
            let rebuilt = crate::ggml_ops::from_core(
                &mut *context.0,
                &lowered.op,
                descriptor(&*output).unwrap(),
                &lowered.sources,
                None,
            )
            .unwrap();
            assert_eq!((*rebuilt).type_, (*output).type_);
            assert_eq!((*rebuilt).ne, (*output).ne);
            assert_eq!((*rebuilt).nb, (*output).nb);
            assert_eq!((*rebuilt).op, (*output).op);
            assert_eq!((*rebuilt).op_params, (*output).op_params);
            assert_eq!((*rebuilt).src, (*output).src);
        }
    }
}

struct Reader {
    bytes: &'static [u8],
    at: usize,
}
impl Reader {
    fn take(&mut self, count: usize) -> &'static [u8] {
        let result = &self.bytes[self.at..self.at + count];
        self.at += count;
        result
    }
    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().unwrap())
    }
    fn u64(&mut self) -> usize {
        usize::try_from(u64::from_le_bytes(self.take(8).try_into().unwrap())).unwrap()
    }
    fn i64(&mut self) -> i64 {
        i64::from_le_bytes(self.take(8).try_into().unwrap())
    }
    fn string(&mut self) -> &'static str {
        let n = self.u32() as usize;
        std::str::from_utf8(self.take(n)).unwrap()
    }
    fn tensor(&mut self, strided: bool) -> FixtureTensor {
        let kind = self.u32() as i32;
        let shape = std::array::from_fn(|_| self.i64());
        let strides = if strided {
            std::array::from_fn(|_| self.u64())
        } else {
            [0; 4]
        };
        let size = self.u64();
        FixtureTensor {
            kind,
            shape,
            strides,
            bytes: self.take(size),
        }
    }
}
struct FixtureTensor {
    kind: i32,
    shape: [i64; 4],
    strides: [usize; 4],
    bytes: &'static [u8],
}
struct BorrowedInput {
    header: Box<GgmlTensor>,
    storage: Vec<u64>,
    before: Vec<u64>,
}
impl BorrowedInput {
    fn new(source: &FixtureTensor) -> Self {
        let mut storage = vec![0xa5a5_a5a5_a5a5_a5a5u64; source.bytes.len().div_ceil(8) + 1];
        // SAFETY: the aligned backing vector contains the complete raw span.
        unsafe {
            ptr::copy_nonoverlapping(
                source.bytes.as_ptr(),
                storage.as_mut_ptr().cast(),
                source.bytes.len(),
            );
        }
        let header = Box::new(GgmlTensor {
            type_: source.kind,
            ne: source.shape,
            nb: source.strides,
            data: storage.as_mut_ptr().cast(),
            ..GgmlTensor::default()
        });
        let before = storage.clone();
        Self {
            header,
            storage,
            before,
        }
    }
}

unsafe fn fixture_constructor(
    context: &Context,
    tag: &str,
    p: &[i64],
    inputs: &[*mut GgmlTensor],
) -> *mut GgmlTensor {
    let a = inputs[0];
    let b = inputs.get(1).copied().unwrap_or(ptr::null_mut());
    let i = |at: usize| i32::try_from(p[at]).unwrap();
    // SAFETY: fixture spans, descriptors and context remain live throughout.
    unsafe {
        match tag {
            "conv_transpose_1d" => ggml_conv_transpose_1d(context.0, a, b, i(0), 0, 1),
            "conv_transpose_2d" => ggml_conv_transpose_2d_p0(context.0, a, b, i(0)),
            "conv_2d_direct" => {
                ggml_conv_2d_direct(context.0, a, b, i(0), i(1), i(2), i(3), i(4), i(5))
            }
            "conv_2d_dw_direct" => {
                ggml_conv_2d_dw_direct(context.0, a, b, i(0), i(1), i(2), i(3), i(4), i(5))
            }
            "conv_3d_direct" => ggml_conv_3d_direct(
                context.0,
                a,
                b,
                i(0),
                i(1),
                i(2),
                i(3),
                i(4),
                i(5),
                i(6),
                i(7),
                i(8),
                i(9),
                i(10),
                i(11),
            ),
            "pool_1d" => ggml_pool_1d(context.0, a, i(0), i(1), i(2), i(3)),
            "interpolate" => ggml_interpolate(context.0, a, p[0], p[1], p[2], p[3], p[4] as u32),
            _ => unreachable!(),
        }
    }
}

fn compare_fixture(bytes: &'static [u8], expected_count: usize, expected_bytes: usize) {
    let mut reader = Reader { bytes, at: 0 };
    assert_eq!(reader.take(8), b"GGTR0002");
    let cases = reader.u32();
    let mut compared = 0;
    let mut output_bytes = 0;
    for _ in 0..cases {
        let name = reader.string();
        let tag = reader.string();
        assert_eq!(reader.u32(), 0);
        let count = reader.u32();
        let parameters = (0..count).map(|_| reader.i64()).collect::<Vec<_>>();
        let count = reader.u32();
        for _ in 0..count {
            reader.u32();
        }
        let count = reader.u32();
        let sources = (0..count).map(|_| reader.tensor(true)).collect::<Vec<_>>();
        let expected = reader.tensor(false);
        if !matches!(
            tag,
            "conv_transpose_1d"
                | "conv_transpose_2d"
                | "conv_2d_direct"
                | "conv_2d_dw_direct"
                | "conv_3d_direct"
                | "pool_1d"
                | "interpolate"
        ) {
            continue;
        }
        let context = Context::new(false);
        let mut inputs = sources.iter().map(BorrowedInput::new).collect::<Vec<_>>();
        let pointers = inputs
            .iter_mut()
            .map(|source| &mut *source.header as *mut GgmlTensor)
            .collect::<Vec<_>>();
        let split = parameters.len() - 4;
        let strides: [usize; 4] = std::array::from_fn(|at| parameters[split + at] as usize);
        // SAFETY: descriptors and complete aligned fixture spans stay live.
        unsafe {
            let result = fixture_constructor(&context, tag, &parameters[..split], &pointers);
            assert!(!result.is_null(), "{name}: {}", error());
            assert_eq!((*result).type_, expected.kind, "{name}");
            assert_eq!((*result).ne, expected.shape, "{name}");
            assert_eq!((*result).nb, strides, "{name}");
            assert_eq!(context.compute(result), 0, "{name}: {}", error());
            assert_eq!(packed(result), expected.bytes, "{name}");
        }
        for input in &inputs {
            assert_eq!(input.storage, input.before, "{name}: input/guard bytes");
        }
        compared += 1;
        output_bytes += expected.bytes.len();
    }
    assert_eq!(reader.at, bytes.len());
    assert_eq!(compared, expected_count);
    assert_eq!(output_bytes, expected_bytes);
}

#[test]
fn public_spatial_constructors_match_273_retained_original_graph_outputs() {
    compare_fixture(
        include_bytes!("../../tensor/tests/fixtures/cpu-convolution-reference.bin"),
        273,
        216_296,
    );
}

#[test]
fn public_pooling_and_depthwise_match_248_retained_original_edge_outputs() {
    compare_fixture(
        include_bytes!("../../tensor/tests/fixtures/cpu-convolution-edges-reference.bin"),
        248,
        2_472,
    );
}

#[test]
fn public_direct_convolution_matches_14_retained_original_signed_geometry_cases() {
    compare_fixture(
        include_bytes!("../../tensor/tests/fixtures/cpu-convolution-corners-reference.bin"),
        14,
        56,
    );
}

#[test]
fn upscale_wrappers_execute_the_same_exact_nearest_mapping() {
    let context = Context::new(false);
    let input = context.f32([2, 2, 1, 1], &[1., 2., 3., 4.]);
    let expected = bytes(&[
        1., 1., 2., 2., 1., 1., 2., 2., 3., 3., 4., 4., 3., 3., 4., 4.,
    ]);
    // SAFETY: all three outputs own their separate context payloads.
    unsafe {
        for output in [
            ggml_upscale(context.0, input, 2, 0),
            ggml_upscale_ext(context.0, input, 4, 4, 1, 1, 0),
            ggml_interpolate(context.0, input, 4, 4, 1, 1, 0),
        ] {
            assert!(!output.is_null(), "{}", error());
            assert_eq!(context.compute(output), 0, "{}", error());
            assert_eq!(packed(output), expected);
        }
    }
}
