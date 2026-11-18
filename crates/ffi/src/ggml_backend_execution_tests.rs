use super::*;
use crate::ggml_backend::{
    ggml_backend_buft_get_device, ggml_backend_cpu_buffer_type, ggml_backend_cpu_init,
    ggml_backend_cpu_set_n_threads, ggml_backend_free,
};
use std::ffi::CStr;

struct Backend(*mut GgmlBackend);
impl Backend {
    fn new() -> Self {
        let value = unsafe { ggml_backend_cpu_init() };
        assert!(!value.is_null());
        Self(value)
    }
}
impl Drop for Backend {
    fn drop(&mut self) {
        unsafe { ggml_backend_free(self.0) };
    }
}

fn tensor(shape: [usize; 4], payload: Option<&mut [f32]>) -> Box<GgmlTensor> {
    let desc = TensorDesc::contiguous(DType::F32, shape).unwrap();
    if let Some(values) = payload.as_ref() {
        assert_eq!(values.len(), desc.elements().unwrap());
    }
    Box::new(GgmlTensor {
        ne: shape.map(|value| value as i64),
        nb: desc.nb,
        data: payload.map_or(ptr::null_mut(), |values| values.as_mut_ptr().cast()),
        ..GgmlTensor::default()
    })
}

fn binary(
    code: OpCode,
    a: &mut GgmlTensor,
    b: &mut GgmlTensor,
    values: &mut [f32],
) -> Box<GgmlTensor> {
    let mut output = tensor(a.ne.map(|value| value as usize), Some(values));
    output.op = code.id() as i32;
    output.src[0] = a;
    output.src[1] = b;
    output
}

fn graph(root: &mut GgmlTensor) -> GgmlGraph {
    let mut graph = GgmlGraph::new(16, false).unwrap();
    unsafe { graph.expand(root).unwrap() };
    graph
}

fn error() -> String {
    unsafe { CStr::from_ptr(crate::llama_rust_last_error()) }
        .to_string_lossy()
        .into_owned()
}

#[test]
fn cpu_identity_preserves_native_null_guid_and_device_relationships() {
    let first = Backend::new();
    let second = Backend::new();
    unsafe {
        assert_eq!(
            CStr::from_ptr(ggml_backend_name(ptr::null_mut())).to_bytes(),
            b"NULL"
        );
        assert!(ggml_backend_guid(ptr::null_mut()).is_null());
        assert!(!ggml_backend_is_cpu(ptr::null_mut()));
        assert!(ggml_backend_is_cpu(first.0));
        assert_eq!(
            CStr::from_ptr(ggml_backend_name(first.0)).to_bytes(),
            b"CPU"
        );
        assert_eq!(ggml_backend_guid(first.0), ggml_backend_guid(second.0));
        assert_eq!(
            *ggml_backend_guid(first.0),
            [
                0xaa, 0x67, 0xc7, 0x43, 0x96, 0xe6, 0xa3, 0x8a, 0xe3, 0xaf, 0xea, 0x92, 0x36, 0xbc,
                0xfc, 0x89,
            ]
        );
        let device = ggml_backend_get_device(first.0);
        assert!(!device.is_null());
        assert_eq!(device, ggml_backend_get_device(second.0));
        assert_eq!(
            CStr::from_ptr(ggml_backend_dev_name(device)).to_bytes(),
            b"CPU"
        );
        assert_eq!(ggml_backend_dev_type(device), 0);
        let buft = ggml_backend_cpu_buffer_type();
        assert_eq!(ggml_backend_dev_buffer_type(device), buft);
        assert!(ggml_backend_dev_host_buffer_type(device).is_null());
        // The frozen ordinary and mapped CPU buffer types deliberately have no device.
        assert!(ggml_backend_buft_get_device(buft).is_null());
        assert!(ggml_backend_supports_buft(first.0, buft));
        assert!(ggml_backend_dev_supports_buft(device, buft));
        // CPU's missing offload callback returns false without reading the op pointer.
        assert!(!ggml_backend_offload_op(first.0, ptr::null()));
        assert!(!ggml_backend_dev_offload_op(device, ptr::null()));
    }
}

#[test]
fn supports_op_reads_only_metadata_and_rejects_unqualified_domains() {
    let backend = Backend::new();
    let mut a = tensor([4, 2, 1, 1], None);
    let mut b = tensor([4, 1, 1, 1], None);
    let mut output = tensor([4, 2, 1, 1], None);
    output.src[0] = &mut *a;
    output.src[1] = &mut *b;
    output.op = OpCode::ADD.id() as i32;
    unsafe {
        assert!(ggml_backend_supports_op(backend.0, &*output));
        assert!(ggml_backend_dev_supports_op(
            ggml_backend_get_device(backend.0),
            &*output
        ));
        // No input or output has a payload: a query must not evaluate the node.
        assert!(a.data.is_null() && b.data.is_null() && output.data.is_null());
        b.ne[0] = 3;
        assert!(!ggml_backend_supports_op(backend.0, &*output));
        b.ne[0] = 4;
        output.nb[0] = 8;
        assert!(!ggml_backend_supports_op(backend.0, &*output));
        output.nb[0] = 4;
        output.op = OpCode::FLASH_ATTN_EXT.id() as i32;
        assert!(!ggml_backend_supports_op(backend.0, &*output));
        output.op = -1;
        assert!(!ggml_backend_supports_op(backend.0, &*output));
        output.op = OpCode::SCALE.id() as i32;
        output.op_params[0] = f32::INFINITY.to_bits() as i32;
        assert!(!ggml_backend_supports_op(backend.0, &*output));
        output.op_params[0] = 2.0f32.to_bits() as i32;
        assert!(ggml_backend_supports_op(backend.0, &*output));
    }
}

#[test]
fn native_copy_iq_exclusions_are_never_advertised() {
    let backend = Backend::new();
    // These seven types are explicitly false in frozen CPU supports_op for CPY.
    for type_id in [16, 17, 18, 19, 21, 22, 29] {
        let dtype = crate::ggml_context::dtype(type_id).unwrap();
        let desc = TensorDesc::contiguous(dtype, [256, 1, 1, 1]).unwrap();
        let output = GgmlTensor {
            type_: type_id,
            ne: [256, 1, 1, 1],
            nb: desc.nb,
            op: OpCode::CPY.id() as i32,
            ..GgmlTensor::default()
        };
        assert!(!unsafe { ggml_backend_supports_op(backend.0, &output) });
    }
}

#[test]
fn capability_and_execution_reject_noncanonical_scalar_axis_strides() {
    let backend = Backend::new();
    let mut av = [1.0, 2.0];
    let mut bv = [3.0, 4.0];
    let mut output_values = [-1.0; 2];
    let mut a = tensor([1, 2, 1, 1], Some(&mut av));
    let mut b = tensor([1, 2, 1, 1], Some(&mut bv));
    let mut output = binary(OpCode::ADD, &mut a, &mut b, &mut output_values);
    let mut graph = graph(&mut output);
    for stride in [0, 8] {
        // is_contiguous ignores unused strides, but the frozen binary kernel
        // still asserts that src0 and destination have scalar-width nb[0].
        a.nb[0] = stride;
        unsafe {
            assert!(!ggml_backend_supports_op(backend.0, &*output));
            crate::llama_rust_clear_error();
            assert_eq!(ggml_backend_graph_compute(backend.0, &mut graph), -1);
            assert!(error().contains("contiguous rows"));
        }
        a.nb[0] = 4;
        output.nb[0] = stride;
        unsafe {
            assert!(!ggml_backend_supports_op(backend.0, &*output));
            crate::llama_rust_clear_error();
            assert_eq!(ggml_backend_graph_compute(backend.0, &mut graph), -1);
            assert!(error().contains("contiguous rows"));
        }
        output.nb[0] = 4;
        assert_eq!(output_values, [-1.0; 2]);
    }
}

#[test]
fn direct_sync_and_async_observe_live_weights_and_publish_before_returning() {
    let backend = Backend::new();
    let mut av = [1.0, 2.0, 3.0, 4.0];
    let mut bv = [10.0, 20.0, 30.0, 40.0];
    let mut output_values = [-99.0; 4];
    let mut a = tensor([4, 1, 1, 1], Some(&mut av));
    let mut b = tensor([4, 1, 1, 1], Some(&mut bv));
    let mut output = binary(OpCode::ADD, &mut a, &mut b, &mut output_values);
    let mut graph = graph(&mut output);
    unsafe {
        assert_eq!(
            ggml_backend_graph_compute(backend.0, &mut graph),
            0,
            "{}",
            error()
        );
        assert_eq!(output_values, [11.0, 22.0, 33.0, 44.0]);
        av.copy_from_slice(&[-1.0, -2.0, -3.0, -4.0]);
        assert_eq!(
            ggml_backend_graph_compute_async(backend.0, &mut graph),
            0,
            "{}",
            error()
        );
        assert_eq!(output_values, [9.0, 18.0, 27.0, 36.0]);
    }
}

#[test]
fn direct_execution_does_not_allocate_missing_payloads_or_fake_worker_support() {
    let backend = Backend::new();
    let mut av = [1.0, 2.0];
    let mut bv = [3.0, 4.0];
    let mut output_values = [-1.0; 2];
    let mut a = tensor([2, 1, 1, 1], Some(&mut av));
    let mut b = tensor([2, 1, 1, 1], Some(&mut bv));
    let mut output = binary(OpCode::ADD, &mut a, &mut b, &mut output_values);
    let mut graph = graph(&mut output);
    output.data = ptr::null_mut();
    unsafe {
        crate::llama_rust_clear_error();
        assert_eq!(ggml_backend_graph_compute(backend.0, &mut graph), -1);
        assert!(error().contains("allocated tensor payloads"));
        assert!(output.data.is_null());
        assert_eq!(output_values, [-1.0; 2]);
        output.data = output_values.as_mut_ptr().cast();
        ggml_backend_cpu_set_n_threads(backend.0, 2);
        crate::llama_rust_clear_error();
        assert_eq!(ggml_backend_graph_compute_async(backend.0, &mut graph), -1);
        assert!(error().contains("one CPU worker"));
        assert_eq!(output_values, [-1.0; 2]);
        assert!(ggml_backend_graph_plan_create(backend.0, &mut graph).is_null());
    }
}

#[test]
fn direct_and_planned_copy_contiguous_and_metadata_aliases_preserve_layouts() {
    let backend = Backend::new();
    let mut av = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut a = tensor([2, 3, 1, 1], Some(&mut av));
    for code in [OpCode::CPY, OpCode::CONT] {
        let mut values = [-1.0; 6];
        let mut destination = tensor([3, 2, 1, 1], Some(&mut values));
        let mut output = Box::new(*destination);
        output.op = code.id() as i32;
        output.src[0] = &mut *a;
        if code == OpCode::CPY {
            output.src[1] = &mut *destination;
            output.view_src = &mut *destination;
        }
        let mut graph = graph(&mut output);
        unsafe {
            assert!(ggml_backend_supports_op(backend.0, &*output));
            let plan = ggml_backend_graph_plan_create(backend.0, &mut graph);
            assert!(!plan.is_null(), "{}", error());
            assert_eq!(
                ggml_backend_graph_compute(backend.0, &mut graph),
                0,
                "{}",
                error()
            );
            assert_eq!(values, av);
            values.fill(-2.0);
            assert_eq!(
                ggml_backend_graph_plan_compute(backend.0, plan),
                0,
                "{}",
                error()
            );
            assert_eq!(values, av);
            ggml_backend_graph_plan_free(backend.0, plan);
        }
    }
    let mut alias = Box::new(*a);
    alias.op = OpCode::TRANSPOSE.id() as i32;
    alias.ne.swap(0, 1);
    alias.nb.swap(0, 1);
    alias.src[0] = &mut *a;
    alias.view_src = &mut *a;
    let mut values = [-1.0; 6];
    let mut output = tensor([3, 2, 1, 1], Some(&mut values));
    output.op = OpCode::CONT.id() as i32;
    output.src[0] = &mut *alias;
    let mut graph = graph(&mut output);
    unsafe {
        assert!(ggml_backend_supports_op(backend.0, &*alias));
        let plan = ggml_backend_graph_plan_create(backend.0, &mut graph);
        assert!(!plan.is_null(), "{}", error());
        assert_eq!(
            ggml_backend_graph_compute(backend.0, &mut graph),
            0,
            "{}",
            error()
        );
        assert_eq!(values, [1.0, 3.0, 5.0, 2.0, 4.0, 6.0]);
        av.copy_from_slice(&[7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
        assert_eq!(
            ggml_backend_graph_plan_compute(backend.0, plan),
            0,
            "{}",
            error()
        );
        assert_eq!(values, [7.0, 9.0, 11.0, 8.0, 10.0, 12.0]);
        ggml_backend_graph_plan_free(backend.0, plan);
    }
}

#[test]
fn plans_capture_counts_and_workers_but_borrow_pointer_entries_and_payloads() {
    let backend = Backend::new();
    let other = Backend::new();
    let mut av = [1.0, 2.0];
    let mut bv = [3.0, 4.0];
    let mut sum_values = [-1.0; 2];
    let mut product_values = [-2.0; 2];
    let mut a = tensor([2, 1, 1, 1], Some(&mut av));
    let mut b = tensor([2, 1, 1, 1], Some(&mut bv));
    let mut sum = binary(OpCode::ADD, &mut a, &mut b, &mut sum_values);
    let mut product = binary(OpCode::MUL, &mut a, &mut b, &mut product_values);
    let mut graph = graph(&mut sum);
    unsafe {
        let plan = ggml_backend_graph_plan_create(backend.0, &mut graph);
        assert!(!plan.is_null(), "{}", error());
        graph.expand(&mut *product).unwrap();
        assert_eq!(graph.nodes.len(), 2);
        ggml_backend_cpu_set_n_threads(backend.0, 2);
        ggml_backend_cpu_set_n_threads(other.0, 3);
        // A plan uses creation-time settings and its captured one-node count.
        assert_eq!(
            ggml_backend_graph_plan_compute(other.0, plan),
            0,
            "{}",
            error()
        );
        assert_eq!(sum_values, [4.0, 6.0]);
        assert_eq!(product_values, [-2.0; 2]);
        // The original cgraph copy borrows node arrays; it does not freeze slots.
        graph.clear();
        graph.expand(&mut *product).unwrap();
        av.copy_from_slice(&[5.0, 6.0]);
        assert_eq!(
            ggml_backend_graph_plan_compute(backend.0, plan),
            0,
            "{}",
            error()
        );
        assert_eq!(product_values, [15.0, 24.0]);
        assert_eq!(sum_values, [4.0, 6.0]);
        ggml_backend_graph_plan_free(other.0, plan);
        ggml_backend_cpu_set_n_threads(backend.0, 1);
        av.copy_from_slice(&[7.0, 8.0]);
        assert_eq!(
            ggml_backend_graph_compute(backend.0, &mut graph),
            0,
            "{}",
            error()
        );
        assert_eq!(product_values, [21.0, 32.0]);
    }
}

#[test]
fn plan_creation_is_metadata_only_and_detects_replaced_graph_tables() {
    let backend = Backend::new();
    let mut av = [1.0, 2.0];
    let mut bv = [3.0, 4.0];
    let mut output_values = [-1.0; 2];
    let mut a = tensor([2, 1, 1, 1], Some(&mut av));
    let mut b = tensor([2, 1, 1, 1], Some(&mut bv));
    let mut output = binary(OpCode::ADD, &mut a, &mut b, &mut output_values);
    let mut graph = graph(&mut output);
    output.data = ptr::null_mut();
    unsafe {
        let plan = ggml_backend_graph_plan_create(backend.0, &mut graph);
        assert!(!plan.is_null(), "{}", error());
        output.data = output_values.as_mut_ptr().cast();
        assert_eq!(
            ggml_backend_graph_plan_compute(backend.0, plan),
            0,
            "{}",
            error()
        );
        assert_eq!(output_values, [4.0, 6.0]);
        let replacement = graph.nodes.clone();
        let previous = std::mem::replace(&mut graph.nodes, replacement);
        crate::llama_rust_clear_error();
        assert_eq!(ggml_backend_graph_plan_compute(backend.0, plan), -1);
        assert!(error().contains("pointer-table allocation changed"));
        assert_eq!(output_values, [4.0, 6.0]);
        ggml_backend_graph_plan_free(backend.0, plan);
        drop(previous);
    }
}

#[test]
fn empty_graphs_and_invalid_handles_have_explicit_results() {
    let backend = Backend::new();
    let mut graph = GgmlGraph::new(0, false).unwrap();
    unsafe {
        assert_eq!(
            ggml_backend_graph_compute(backend.0, &mut graph),
            0,
            "{}",
            error()
        );
        let plan = ggml_backend_graph_plan_create(backend.0, &mut graph);
        assert!(!plan.is_null());
        assert_eq!(
            ggml_backend_graph_plan_compute(backend.0, plan),
            0,
            "{}",
            error()
        );
        ggml_backend_graph_plan_free(backend.0, plan);
        let mut unallocated = tensor([4, 1, 1, 1], None);
        let mut leaves_only = GgmlGraph::new(16, false).unwrap();
        leaves_only.expand(&mut *unallocated).unwrap();
        assert_eq!(leaves_only.nodes.len(), 0);
        assert_eq!(leaves_only.leaves.len(), 1);
        assert_eq!(
            ggml_backend_graph_compute(backend.0, &mut leaves_only),
            0,
            "{}",
            error()
        );
        let leaf_plan = ggml_backend_graph_plan_create(backend.0, &mut leaves_only);
        assert!(!leaf_plan.is_null());
        assert_eq!(
            ggml_backend_graph_plan_compute(backend.0, leaf_plan),
            0,
            "{}",
            error()
        );
        assert!(unallocated.data.is_null());
        ggml_backend_graph_plan_free(backend.0, leaf_plan);
        crate::llama_rust_clear_error();
        assert_eq!(ggml_backend_graph_compute(ptr::null_mut(), &mut graph), -1);
        assert!(!error().is_empty());
        assert!(ggml_backend_dev_name(ptr::null_mut()).is_null());
        assert!(!ggml_backend_supports_op(backend.0, ptr::null()));
    }
}
