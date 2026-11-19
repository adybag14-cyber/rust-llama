use super::*;
use crate::ggml::{
    ggml_build_forward_expand, ggml_free, ggml_graph_compute_with_ctx, ggml_init,
    ggml_new_graph_custom, ggml_new_tensor, ggml_prec_set_acc, ggml_used_mem,
};
use crate::ggml_metadata::ggml_prec_get_acc;
use crate::{GgmlGraph, GgmlInitParams};
use std::ffi::CStr;

fn error() -> String {
    unsafe { CStr::from_ptr(crate::llama_rust_last_error()) }
        .to_string_lossy()
        .into_owned()
}

struct Context(*mut GgmlContext);
impl Context {
    fn new(no_alloc: bool) -> Self {
        unsafe { crate::llama_rust_clear_error() };
        let result = unsafe {
            ggml_init(GgmlInitParams {
                mem_size: 262_144,
                mem_buffer: ptr::null_mut(),
                no_alloc: u8::from(no_alloc),
            })
        };
        assert!(!result.is_null(), "{}", error());
        Self(result)
    }
    fn used(&self) -> usize {
        unsafe { ggml_used_mem(self.0) }
    }
    fn tensor(&self, kind: i32, shape: [i64; 4], bytes: &[u8]) -> *mut GgmlTensor {
        let result = unsafe { ggml_new_tensor(self.0, kind, 4, shape.as_ptr()) };
        assert!(!result.is_null(), "{}", error());
        unsafe { crate::ggml_memory::write(&*result, 0, bytes).unwrap() };
        result
    }
    fn graph(&self, target: *mut GgmlTensor) -> *mut GgmlGraph {
        unsafe {
            crate::llama_rust_clear_error();
            let graph = ggml_new_graph_custom(self.0, 32, 0);
            assert!(!graph.is_null(), "{}", error());
            ggml_build_forward_expand(graph, target);
            assert!(error().is_empty(), "{}", error());
            graph
        }
    }
    fn compute(&self, target: *mut GgmlTensor) -> i32 {
        let graph = self.graph(target);
        unsafe { ggml_graph_compute_with_ctx(self.0, graph, 1) }
    }
}
impl Drop for Context {
    fn drop(&mut self) {
        unsafe { ggml_free(self.0) };
    }
}

fn metadata(kind: i32, ne: [i64; 4]) -> Box<GgmlTensor> {
    Box::new(GgmlTensor {
        type_: kind,
        ne,
        nb: crate::ggml_context::contiguous_strides(crate::ggml_context::dtype(kind).unwrap(), ne)
            .unwrap(),
        ..GgmlTensor::default()
    })
}
fn floats(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}
fn halves(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&value| llama_quant::f32_to_f16(value).to_le_bytes())
        .collect()
}
fn integers(values: &[i32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}
unsafe fn values(tensor: *mut GgmlTensor) -> Vec<f32> {
    unsafe {
        crate::ggml_memory::snapshot(tensor)
            .unwrap()
            .to_f32()
            .unwrap()
    }
}

#[test]
fn dense_constructor_preserves_raw_words_without_payload_or_execution_checks() {
    let context = Context::new(true);
    let mut q = metadata(0, [8, 3, 4, 2]);
    let mut k = metadata(1, [8, 7, 2, 2]);
    let mut v = metadata(0, [5, 9, 3, 2]);
    // No dtype, V-row/head, source-stride or source-name restriction exists
    // in the original constructor. These descriptors cannot execute as-is.
    q.type_ = 30;
    k.type_ = 24;
    v.type_ = -17;
    q.nb = [37, 11, 3, usize::MAX];
    k.nb = [0; 4];
    q.name = [65; 64];
    let parameters = [0x8000_0000u32, 0x7fc1_2345, 0xff80_0000];
    let before = context.used();
    let result = unsafe {
        ggml_flash_attn_ext(
            context.0,
            &mut *q,
            &mut *k,
            &mut *v,
            ptr::null_mut(),
            f32::from_bits(parameters[0]),
            f32::from_bits(parameters[1]),
            f32::from_bits(parameters[2]),
        )
    };
    assert!(!result.is_null(), "{}", error());
    assert!(context.used() > before);
    unsafe {
        let result = &*result;
        assert_eq!(result.type_, 0);
        assert_eq!(result.ne, [5, 4, 3, 2]);
        assert_eq!(result.nb, [4, 20, 80, 240]);
        assert_eq!(result.op, FLASH);
        assert_eq!(result.op_params[..3], parameters.map(|word| word as i32));
        assert_eq!(result.op_params[3..], [0; 13]);
        assert_eq!(
            result.src[..3],
            [&mut *q, &mut *k, &mut *v].map(ptr::from_mut)
        );
        assert!(result.src[3..].iter().all(|source| source.is_null()));
        assert!(result.view_src.is_null() && result.data.is_null() && result.buffer.is_null());
        assert_eq!(result.view_offs, 0);
        assert_eq!(result.flags, 0);
        assert_eq!(result.name, [0; 64]);
    }
    // Defined metadata-only signed dimensions remain faithful on the qualified
    // 64-bit ABI; execution continues to reject negative extents independently.
    q.ne[1] = -1;
    let result = unsafe {
        ggml_flash_attn_ext(
            context.0,
            &mut *q,
            &mut *k,
            &mut *v,
            ptr::null_mut(),
            1.0,
            0.0,
            0.0,
        )
    };
    assert!(!result.is_null(), "{}", error());
    unsafe {
        assert_eq!((*result).ne, [5, 4, -1, 2]);
        assert_eq!((*result).nb, [4, 20, 80, 80usize.wrapping_mul(usize::MAX)]);
        assert!(crate::ggml_memory::descriptor(&*result).is_err());
    }
}

#[test]
fn mapped_constructor_keeps_shared_batches_mask_padding_and_fixed_source_slots() {
    let context = Context::new(true);
    let mut q = metadata(0, [8, 3, 4, 2]);
    let mut k = metadata(1, [8, 9, 2, 1]);
    let mut v = metadata(0, [5, 11, 1, 1]);
    let mut mask = metadata(1, [5, 7, 2, 2]);
    let mut rows = metadata(26, [5, 2, 1, 1]);
    let mut sinks = metadata(0, [4, 0, 2, 3]);
    sinks.nb = [91, 0, 7, 3];
    let result = unsafe {
        ggml_flash_attn_ext_rows(
            context.0, &mut *q, &mut *k, &mut *v, &mut *mask, &mut *rows, 0.125, 8.0, 2.0,
        )
    };
    assert!(!result.is_null(), "{}", error());
    unsafe {
        ggml_flash_attn_ext_add_sinks(result, &mut *sinks);
        assert!(error().is_empty(), "{}", error());
        assert_eq!((*result).ne, [5, 4, 3, 2]);
        assert_eq!(
            (&(*result).src)[..6],
            [
                &mut *q,
                &mut *k,
                &mut *v,
                &mut *mask,
                &mut *sinks,
                &mut *rows
            ]
            .map(ptr::from_mut),
        );
    }
    // The rows API accepts null and then applies the dense batch assertions.
    k.ne[3] = 2;
    v.ne[3] = 2;
    let dense = unsafe {
        ggml_flash_attn_ext_rows(
            context.0,
            &mut *q,
            &mut *k,
            &mut *v,
            ptr::null_mut(),
            ptr::null_mut(),
            1.0,
            0.0,
            0.0,
        )
    };
    assert!(!dense.is_null(), "{}", error());
    assert!(unsafe { (*dense).src[5].is_null() });
}

#[test]
fn setters_preserve_raw_precision_and_fail_without_mutating_existing_fields() {
    let mut q = metadata(0, [1, 1, 2, 1]);
    let mut sink = metadata(0, [2, 1, 1, 1]);
    let mut other = metadata(0, [2, 1, 1, 1]);
    let mut tensor = GgmlTensor {
        op: FLASH,
        ..GgmlTensor::default()
    };
    tensor.src[0] = &mut *q;
    unsafe {
        for precision in [0, 10, 15, 20, 30, 40, -1, i32::MIN, i32::MAX] {
            ggml_flash_attn_ext_set_prec(&mut tensor, precision);
            assert_eq!(ggml_flash_attn_ext_get_prec(&tensor), precision);
            assert_eq!(ggml_prec_get_acc(&tensor), precision);
            assert!(ggml_prec_set_acc(&mut tensor, precision));
            assert_eq!(ggml_flash_attn_ext_get_prec(&tensor), precision);
        }
        ggml_flash_attn_ext_set_n_kv_max(&mut tensor, i32::MAX);
        let before = tensor.op_params;
        crate::llama_rust_clear_error();
        ggml_flash_attn_ext_set_n_kv_max(&mut tensor, -1);
        assert!(!error().is_empty());
        assert_eq!(tensor.op_params, before);
        crate::llama_rust_clear_error();
        ggml_flash_attn_ext_add_sinks(&mut tensor, &mut *sink);
        assert!(error().is_empty(), "{}", error());
        ggml_flash_attn_ext_add_sinks(&mut tensor, &mut *other);
        assert!(!error().is_empty());
        assert_eq!(tensor.src[4], ptr::from_mut(&mut *sink));
        ggml_flash_attn_ext_add_sinks(&mut tensor, ptr::null_mut());
        assert!(tensor.src[4].is_null());
        other.type_ = 1;
        crate::llama_rust_clear_error();
        ggml_flash_attn_ext_add_sinks(&mut tensor, &mut *other);
        assert!(!error().is_empty());
        assert!(tensor.src[4].is_null());
        tensor.op = 0;
        tensor.src[4] = &mut *sink;
        crate::llama_rust_clear_error();
        ggml_flash_attn_ext_add_sinks(&mut tensor, ptr::null_mut());
        assert!(error().is_empty(), "{}", error());
        assert!(tensor.src[4].is_null());
        let before = tensor.op_params;
        ggml_flash_attn_ext_set_prec(&mut tensor, 10);
        assert_eq!(tensor.op_params, before);
        assert!(!error().is_empty());
    }
}

#[test]
fn rejected_constructor_assertions_reserve_no_context_storage() {
    for invalid in 0..9 {
        let context = Context::new(true);
        let mut q = metadata(0, [2, 3, 4, 2]);
        let mut k = metadata(0, [2, 5, 2, 1]);
        let mut v = metadata(0, [3, 5, 2, 1]);
        let mut mask = metadata(1, [5, 3, 2, 2]);
        let mut rows = metadata(26, [5, 2, 1, 1]);
        let mut mask_pointer = ptr::from_mut(&mut *mask);
        let mut rows_pointer = ptr::from_mut(&mut *rows);
        match invalid {
            0 => k.ne[0] = 3,
            1 => k.ne[2] = 0,
            2 => rows.type_ = 0,
            3 => rows.nb[0] = 8,
            4 => rows.ne[1] = 1,
            5 => mask.type_ = 0,
            6 => mask.ne[2] = 0,
            7 => mask_pointer = ptr::null_mut(),
            8 => rows_pointer = ptr::null_mut(), // mismatched dense batches
            _ => unreachable!(),
        }
        let before = context.used();
        let result = unsafe {
            ggml_flash_attn_ext_rows(
                context.0,
                &mut *q,
                &mut *k,
                &mut *v,
                mask_pointer,
                rows_pointer,
                1.0,
                1.0,
                0.0,
            )
        };
        assert!(result.is_null(), "case {invalid}");
        assert!(!error().is_empty(), "case {invalid}");
        assert_eq!(context.used(), before, "case {invalid}");
    }
}

#[test]
fn lowering_and_core_metadata_round_trip_every_optional_role() {
    let context = Context::new(true);
    let mut q = metadata(0, [2, 3, 2, 1]);
    let mut k = metadata(1, [2, 4, 1, 1]);
    let mut v = metadata(0, [3, 4, 1, 1]);
    let mut mask = metadata(1, [4, 3, 1, 1]);
    let mut rows = metadata(26, [4, 1, 1, 1]);
    let mut sinks = metadata(0, [2, 1, 1, 1]);
    for flags in [0u8, 1, 2, 3, 5, 7] {
        let mask_pointer = if flags & 1 != 0 {
            ptr::from_mut(&mut *mask)
        } else {
            ptr::null_mut()
        };
        let rows_pointer = if flags & 4 != 0 {
            ptr::from_mut(&mut *rows)
        } else {
            ptr::null_mut()
        };
        let result = unsafe {
            ggml_flash_attn_ext_rows(
                context.0,
                &mut *q,
                &mut *k,
                &mut *v,
                mask_pointer,
                rows_pointer,
                0.5,
                0.0,
                -2.0,
            )
        };
        assert!(!result.is_null(), "{}", error());
        unsafe {
            if flags & 2 != 0 {
                ggml_flash_attn_ext_add_sinks(result, &mut *sinks);
            }
            ggml_flash_attn_ext_set_prec(result, 15);
            ggml_flash_attn_ext_set_n_kv_max(result, 17);
            let lowered = crate::ggml_ops::lower(&*result).unwrap();
            let Op::FlashAttnExt {
                options,
                with_mask,
                with_sinks,
                with_rows,
            } = &lowered.op
            else {
                panic!("wrong lowered operation");
            };
            assert_eq!(
                (*with_mask, *with_sinks, *with_rows),
                (flags & 1 != 0, flags & 2 != 0, flags & 4 != 0)
            );
            assert_eq!(options.precision, 15);
            assert_eq!(options.n_kv_max, 17);
            assert_eq!(options.params.scale.to_bits(), 0.5f32.to_bits());
            assert_eq!(options.params.logit_softcap.to_bits(), (-2.0f32).to_bits());
            assert_eq!(options.params.workers, 1);
            assert!(!options.params.force_reference);
            let copy = crate::ggml_ops::from_core(
                &mut *context.0,
                &lowered.op,
                crate::ggml_memory::descriptor(&*result).unwrap(),
                &lowered.sources,
                None,
            )
            .unwrap();
            assert_eq!((*copy).src, (*result).src);
            assert_eq!((*copy).op_params, (*result).op_params);
            assert_eq!((*copy).ne, (*result).ne);
            assert_eq!((*copy).nb, (*result).nb);
        }
    }
}

#[test]
fn metadata_encoding_rejects_nonrepresentable_execution_policy() {
    let mut tensor = GgmlTensor::default();
    let mut options = FlashAttentionOptions::default();
    options.params.workers = 2;
    let op = Op::FlashAttnExt {
        options,
        with_mask: false,
        with_sinks: false,
        with_rows: false,
    };
    assert!(encode(&mut tensor, &op, &[ptr::null_mut(); 3]).is_err());
    assert_eq!(tensor.op_params, [0; 16]);
    options.params.workers = 1;
    options.params.force_reference = true;
    let op = Op::FlashAttnExt {
        options,
        with_mask: false,
        with_sinks: false,
        with_rows: false,
    };
    assert!(encode(&mut tensor, &op, &[ptr::null_mut(); 3]).is_err());
}

#[test]
fn dense_graph_executes_all_f32_f16_cache_pairs_and_raw_precision_aliases() {
    for k_type in [0, 1] {
        for v_type in [0, 1] {
            for precision in [0, 10, 15] {
                let context = Context::new(false);
                let q = context.tensor(0, [2, 1, 2, 1], &floats(&[0.0; 4]));
                let k_bytes = if k_type == 0 {
                    floats(&[0.0; 4])
                } else {
                    halves(&[0.0; 4])
                };
                let k = context.tensor(k_type, [2, 2, 1, 1], &k_bytes);
                let v_bytes = if v_type == 0 {
                    floats(&[2.0, 4.0, 6.0, 8.0])
                } else {
                    halves(&[2.0, 4.0, 6.0, 8.0])
                };
                let v = context.tensor(v_type, [2, 2, 1, 1], &v_bytes);
                let result = unsafe {
                    ggml_flash_attn_ext(context.0, q, k, v, ptr::null_mut(), 1.0, 0.0, 0.0)
                };
                assert!(!result.is_null(), "{}", error());
                unsafe {
                    ggml_flash_attn_ext_set_prec(result, precision);
                    ggml_flash_attn_ext_set_n_kv_max(result, i32::MAX);
                }
                assert_eq!(context.compute(result), 0, "{}", error());
                assert_eq!(unsafe { values(result) }, [4.0, 6.0, 4.0, 6.0]);
                let mask = context.tensor(1, [2, 1, 1, 1], &halves(&[0.0, f32::NEG_INFINITY]));
                let sinks = context.tensor(0, [2, 1, 1, 1], &floats(&[0.0, 0.0]));
                let masked =
                    unsafe { ggml_flash_attn_ext(context.0, q, k, v, mask, 1.0, 0.0, 0.0) };
                unsafe { ggml_flash_attn_ext_add_sinks(masked, sinks) };
                assert_eq!(context.compute(masked), 0, "{}", error());
                assert_eq!(unsafe { values(masked) }, [1.0, 2.0, 1.0, 2.0]);
            }
        }
    }
}

#[test]
fn mapped_graph_reads_sparse_rows_and_flat_sink_prefix() {
    let context = Context::new(false);
    let q = context.tensor(0, [1, 1, 2, 2], &floats(&[0.0; 4]));
    let k = context.tensor(0, [1, 3, 1, 1], &floats(&[0.0; 3]));
    let v = context.tensor(0, [1, 3, 1, 1], &floats(&[2.0, 6.0, 10.0]));
    let mask = context.tensor(
        1,
        [2, 1, 1, 2],
        &halves(&[0.0, 0.0, 0.0, f32::NEG_INFINITY]),
    );
    let rows = context.tensor(26, [2, 2, 1, 1], &integers(&[2, 0, 1, -1]));
    // Source ignores sink strides: a gathered logical [0, 100] would produce
    // a different second head. Its actual flat prefix is [0, 0].
    let mut sink_storage = [0.0f32, 0.0, 100.0];
    let mut sinks = metadata(0, [2, 1, 1, 1]);
    sinks.nb = [8, 16, 16, 16];
    sinks.data = sink_storage.as_mut_ptr().cast();
    let result = unsafe { ggml_flash_attn_ext_rows(context.0, q, k, v, mask, rows, 1.0, 0.0, 0.0) };
    assert!(!result.is_null(), "{}", error());
    unsafe { ggml_flash_attn_ext_add_sinks(result, &mut *sinks) };
    assert_eq!(context.compute(result), 0, "{}", error());
    assert_eq!(unsafe { values(result) }, [4.0, 4.0, 3.0, 3.0]);
    assert_eq!(sink_storage, [0.0, 0.0, 100.0]);
}

#[test]
fn empty_output_ignores_unsupported_cpu_precision_and_nonfinite_arithmetic() {
    let context = Context::new(false);
    let q = context.tensor(0, [1, 0, 2, 1], &[]);
    let k = context.tensor(0, [1, 2, 1, 1], &floats(&[0.0; 2]));
    let v = context.tensor(0, [2, 2, 1, 1], &floats(&[2.0; 4]));
    let sinks = context.tensor(0, [2, 0, 1, 1], &[]);
    let result = unsafe {
        ggml_flash_attn_ext(
            context.0,
            q,
            k,
            v,
            ptr::null_mut(),
            f32::NAN,
            0.0,
            f32::INFINITY,
        )
    };
    assert!(!result.is_null(), "{}", error());
    unsafe {
        ggml_flash_attn_ext_set_prec(result, 40);
        ggml_flash_attn_ext_add_sinks(result, sinks);
    }
    assert_eq!(context.compute(result), 0, "{}", error());
    assert_eq!(unsafe { (*result).ne }, [2, 2, 0, 1]);
    assert!(unsafe { values(result) }.is_empty());
}

#[test]
fn nonempty_cpu_rejections_leave_output_and_inputs_unchanged() {
    for invalid in 0..6 {
        let context = Context::new(false);
        let q = context.tensor(0, [1, 1, 1, 1], &floats(&[0.0]));
        let k = context.tensor(0, [1, 1, 1, 1], &floats(&[0.0]));
        let v = context.tensor(0, [1, 1, 1, 1], &floats(&[2.0]));
        let result =
            unsafe { ggml_flash_attn_ext(context.0, q, k, v, ptr::null_mut(), 1.0, 0.0, 0.0) };
        assert!(!result.is_null(), "{}", error());
        unsafe {
            crate::ggml_memory::write(&*result, 0, &73.0f32.to_le_bytes()).unwrap();
            match invalid {
                0 => ggml_flash_attn_ext_set_prec(result, 20),
                1 => (*q).nb[0] = 0,
                2 => (*result).nb[0] = 0,
                3 => (*result).op_params[4] = -1,
                4 => {
                    // Constructor accepts this sink descriptor, but the FFI
                    // memory bridge retains no physical prefix for zero span.
                    let sink = context.tensor(0, [1, 0, 1, 1], &[]);
                    ggml_flash_attn_ext_add_sinks(result, sink);
                }
                5 => {
                    let owner = context.tensor(0, [1, 1, 1, 1], &floats(&[0.0]));
                    let sink = crate::ggml::ggml_view_2d(context.0, owner, 1, 0, 4, 0);
                    assert!(!sink.is_null(), "{}", error());
                    assert_eq!((*sink).view_src, owner);
                    // Even this valid nonempty canonical owner is dropped by
                    // the generic snapshot's zero-logical-span fast path.
                    ggml_flash_attn_ext_add_sinks(result, sink);
                }
                _ => unreachable!(),
            }
        }
        assert_ne!(context.compute(result), 0, "case {invalid}");
        assert!(!error().is_empty(), "case {invalid}");
        assert_eq!(unsafe { values(result) }, [73.0], "case {invalid}");
        assert_eq!(unsafe { values(v) }, [2.0], "case {invalid}");
    }
}

#[test]
fn lowering_checks_singleton_output_stride_without_forbidding_padded_rows() {
    let mut q = metadata(0, [1, 1, 1, 1]);
    let mut k = metadata(0, [1, 1, 1, 1]);
    let mut v = metadata(0, [1, 1, 1, 1]);
    let mut tensor = metadata(0, [1, 1, 1, 1]);
    tensor.op = FLASH;
    tensor.op_params[0] = 1.0f32.to_bits() as i32;
    tensor.src[..3].copy_from_slice(&[&mut *q, &mut *k, &mut *v].map(ptr::from_mut));
    for nb in [[0, 4, 4, 4], [8, 8, 8, 8], [4, 16, 8, 32]] {
        tensor.nb = nb;
        assert!(unsafe { lower(&tensor) }.is_err());
    }
    tensor.nb = [4, 16, 32, 64];
    assert!(unsafe { lower(&tensor) }.is_ok());
    q.ne[1] = 2;
    q.ne[2] = 2;
    tensor.ne = [1, 2, 2, 1];
    tensor.nb = [4, 4, 4, 8];
    assert!(unsafe { lower(&tensor) }.is_err());
}

#[test]
fn output_aliases_each_numeric_source_are_rejected_but_shared_inputs_execute() {
    for slot in 0..6 {
        let context = Context::new(false);
        let q = context.tensor(0, [1, 1, 1, 1], &floats(&[0.0]));
        let k = context.tensor(0, [1, 2, 1, 1], &floats(&[0.0, 0.0]));
        let v = context.tensor(0, [1, 2, 1, 1], &floats(&[2.0, 6.0]));
        let mask = context.tensor(1, [2, 1, 1, 1], &halves(&[0.0, 0.0]));
        let sinks = context.tensor(0, [1, 1, 1, 1], &floats(&[0.0]));
        let rows = context.tensor(26, [2, 1, 1, 1], &integers(&[0, 1]));
        let sources = [q, k, v, mask, sinks, rows];
        let before: Vec<_> = sources
            .iter()
            .map(|&source| unsafe {
                crate::ggml_memory::snapshot(source)
                    .unwrap()
                    .to_bytes()
                    .unwrap()
            })
            .collect();
        let result =
            unsafe { ggml_flash_attn_ext_rows(context.0, q, k, v, mask, rows, 1.0, 0.0, 0.0) };
        assert!(!result.is_null(), "{}", error());
        unsafe {
            ggml_flash_attn_ext_add_sinks(result, sinks);
            // Every chosen owner has at least one complete F32 word. This is
            // a physical alias between otherwise independent descriptors.
            (*result).data = (*sources[slot]).data;
        }
        assert_ne!(context.compute(result), 0, "source slot {slot}");
        assert!(
            error().contains("overlap"),
            "source slot {slot}: {}",
            error()
        );
        for (&source, bytes) in sources.iter().zip(&before) {
            assert_eq!(
                unsafe {
                    crate::ggml_memory::snapshot(source)
                        .unwrap()
                        .to_bytes()
                        .unwrap()
                },
                *bytes
            );
        }
    }
    let context = Context::new(false);
    let input = context.tensor(0, [1, 1, 1, 1], &floats(&[2.0]));
    let result = unsafe {
        ggml_flash_attn_ext(
            context.0,
            input,
            input,
            input,
            ptr::null_mut(),
            1.0,
            0.0,
            0.0,
        )
    };
    assert!(!result.is_null(), "{}", error());
    assert_eq!(context.compute(result), 0, "{}", error());
    assert_eq!(unsafe { values(result) }, [2.0]);
    assert_eq!(unsafe { values(input) }, [2.0]);
}

#[test]
fn empty_c_graph_skips_unused_unallocated_payloads_and_raw_kernel_words() {
    let context = Context::new(true);
    let mut q = metadata(0, [1, 0, 2, 1]);
    let mut k = metadata(0, [1, 2, 1, 1]);
    let mut v = metadata(0, [2, 2, 1, 1]);
    let result = unsafe {
        ggml_flash_attn_ext(
            context.0,
            &mut *q,
            &mut *k,
            &mut *v,
            ptr::null_mut(),
            1.0,
            0.0,
            0.0,
        )
    };
    assert!(!result.is_null(), "{}", error());
    unsafe {
        (*result).op_params[3] = i32::MIN;
        (*result).op_params[4] = -1;
        // The raw dispatcher skips this empty result before all kernel checks.
        // Metadata remains valid; no pointer references an unowned allocation.
        (*result).nb[0] = 0;
    }
    assert_eq!(context.compute(result), 0, "{}", error());
    assert!(unsafe { values(result) }.is_empty());
}

// Match the existing corpus' two measured compiler/libm profiles. This tests
// public constructors and graph lowering against independently captured C
// bytes; it does not recapture or generate expected values from Rust.
#[cfg(all(
    target_arch = "x86_64",
    any(
        all(target_os = "windows", target_env = "msvc"),
        all(target_os = "linux", target_env = "gnu")
    )
))]
mod original {
    use super::*;

    struct Reader {
        bytes: &'static [u8],
        at: usize,
    }
    impl Reader {
        fn take(&mut self, count: usize) -> &'static [u8] {
            let end = self.at.checked_add(count).unwrap();
            let value = &self.bytes[self.at..end];
            self.at = end;
            value
        }
        fn u32(&mut self) -> u32 {
            u32::from_le_bytes(self.take(4).try_into().unwrap())
        }
        fn u64(&mut self) -> u64 {
            u64::from_le_bytes(self.take(8).try_into().unwrap())
        }
        fn usize(&mut self) -> usize {
            usize::try_from(self.u64()).unwrap()
        }
    }

    // Stable foreign descriptors and scalar-aligned owners, including each
    // captured physical gap and origin. Logical gathering would destroy the
    // native sink-prefix controls and is deliberately not used here.
    struct Input {
        descriptor: Box<GgmlTensor>,
        _owner: Vec<u64>,
    }
    fn input(reader: &mut Reader) -> Input {
        let kind = reader.u32() as i32;
        let ne = std::array::from_fn(|_| i64::try_from(reader.u64()).unwrap());
        let nb = std::array::from_fn(|_| reader.usize());
        let origin = reader.usize();
        let length = reader.usize();
        let raw = reader.take(length);
        let mut owner = vec![0u64; length.div_ceil(8)];
        let data = if length == 0 {
            ptr::null_mut()
        } else {
            assert!(origin <= length);
            unsafe {
                ptr::copy_nonoverlapping(raw.as_ptr(), owner.as_mut_ptr().cast::<u8>(), length);
                owner.as_mut_ptr().cast::<u8>().add(origin).cast()
            }
        };
        Input {
            descriptor: Box::new(GgmlTensor {
                type_: kind,
                ne,
                nb,
                data,
                ..GgmlTensor::default()
            }),
            _owner: owner,
        }
    }

    #[test]
    fn original_one_chunk_rows_and_empty_outputs_cross_the_public_ffi_boundary() {
        #[cfg(target_os = "windows")]
        let bytes: &'static [u8] =
            include_bytes!("../../tensor/tests/fixtures/flash-attention/base-msvc-reference.bin");
        #[cfg(target_os = "linux")]
        let bytes: &'static [u8] =
            include_bytes!("../../tensor/tests/fixtures/flash-attention/base-gnu-reference.bin");
        let mut reader = Reader { bytes, at: 0 };
        assert_eq!(reader.take(8), b"TFAT0001");
        let count = reader.u32();
        let mut executed = 0;
        let mut words = 0;
        for _ in 0..count {
            let length = reader.u32() as usize;
            let name = std::str::from_utf8(reader.take(length)).unwrap();
            let domain = reader.u32();
            let workers = reader.u32();
            let flags = reader.u32();
            let precision = reader.u32() as i32;
            let hint = reader.u32() as i32;
            let parameters = std::array::from_fn::<_, 3, _>(|_| f32::from_bits(reader.u32()));
            let branch = reader.u32();
            let count = reader.u32();
            let mut inputs: Vec<_> = (0..count).map(|_| input(&mut reader)).collect();
            assert_eq!(reader.u32(), 0);
            let shape = std::array::from_fn::<_, 4, _>(|_| i64::try_from(reader.u64()).unwrap());
            let length = reader.usize();
            let expected = reader.take(length);
            let length = reader.usize();
            let forced = reader.take(length);
            // One-chunk rows have no cross-worker reduction: the frozen worker
            // schedule assigns whole rows, preserving every operation within
            // each row. The source captures used three workers; this FFI path
            // intentionally uses one. Tiled/split captures remain excluded.
            if !(domain == 0 && branch == 0 || expected.is_empty()) {
                continue;
            }
            assert_eq!(expected, forced, "one-chunk reference difference: {name}");
            assert!(matches!(workers, 1 | 3));
            let context = Context::new(false);
            let pointers: Vec<_> = inputs
                .iter_mut()
                .map(|value| ptr::from_mut(&mut *value.descriptor))
                .collect();
            let mut next = 3;
            let mask = if flags & 1 != 0 {
                let value = pointers[next];
                next += 1;
                value
            } else {
                ptr::null_mut()
            };
            let sinks = if flags & 2 != 0 {
                let value = pointers[next];
                next += 1;
                value
            } else {
                ptr::null_mut()
            };
            let rows = if flags & 4 != 0 {
                pointers[next]
            } else {
                ptr::null_mut()
            };
            let result = unsafe {
                ggml_flash_attn_ext_rows(
                    context.0,
                    pointers[0],
                    pointers[1],
                    pointers[2],
                    mask,
                    rows,
                    parameters[0],
                    parameters[1],
                    parameters[2],
                )
            };
            assert!(!result.is_null(), "{name}: {}", error());
            unsafe {
                ggml_flash_attn_ext_add_sinks(result, sinks);
                ggml_flash_attn_ext_set_prec(result, precision);
                ggml_flash_attn_ext_set_n_kv_max(result, hint);
            }
            assert_eq!(context.compute(result), 0, "{name}: {}", error());
            assert_eq!(unsafe { (*result).ne }, shape, "{name}");
            let actual = unsafe {
                crate::ggml_memory::snapshot(result)
                    .unwrap()
                    .to_bytes()
                    .unwrap()
            };
            assert_eq!(actual, expected, "{name}");
            executed += 1;
            words += expected.len() / 4;
        }
        assert_eq!(reader.at, bytes.len());
        assert_eq!((executed, words), (49, 9936));
    }
}
