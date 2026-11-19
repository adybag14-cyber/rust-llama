//! Graph control, checked failure publication and independently captured traces.
use super::*;
use crate::GgmlInitParams;
use crate::ggml::*;
use crate::ggml_backend::{ggml_backend_cpu_init, ggml_backend_free};
use crate::ggml_backend_execution::*;
use std::ffi::CStr;

fn error() -> String {
    // SAFETY: the thread-local error string lives until the next FFI call.
    unsafe { CStr::from_ptr(crate::llama_rust_last_error()) }
        .to_string_lossy()
        .into_owned()
}
struct Context(*mut GgmlContext);
impl Context {
    fn new(no_alloc: bool) -> Self {
        // SAFETY: this test exclusively owns the bounded context and its arena.
        unsafe {
            crate::llama_rust_clear_error();
            let pointer = ggml_init(GgmlInitParams {
                mem_size: 1_048_576,
                mem_buffer: ptr::null_mut(),
                no_alloc: u8::from(no_alloc),
            });
            assert!(!pointer.is_null(), "{}", error());
            Self(pointer)
        }
    }
    fn tensor(&self, shape: [i64; 4]) -> *mut GgmlTensor {
        // SAFETY: dimensions are four live signed extents and the owner is live.
        let tensor = unsafe { ggml_new_tensor(self.0, 0, 4, shape.as_ptr()) };
        assert!(!tensor.is_null(), "{}", error());
        tensor
    }
    fn graph(&self, capacity: usize, gradients: bool) -> *mut GgmlGraph {
        // SAFETY: the context owns the new fixed-capacity graph tables.
        let graph = unsafe { ggml_new_graph_custom(self.0, capacity, u8::from(gradients)) };
        assert!(!graph.is_null(), "{}", error());
        graph
    }
}
impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: no graph/tensor use survives this sole context owner.
        unsafe { ggml_free(self.0) };
    }
}
struct Backend(*mut crate::GgmlBackend);
impl Backend {
    fn new() -> Self {
        // SAFETY: this test owns the returned backend handle.
        let pointer = unsafe { ggml_backend_cpu_init() };
        assert!(!pointer.is_null(), "{}", error());
        Self(pointer)
    }
}
impl Drop for Backend {
    fn drop(&mut self) {
        // SAFETY: plans and all backend calls end before this sole handle drops.
        unsafe { ggml_backend_free(self.0) };
    }
}

fn descriptor_state(tensor: *mut GgmlTensor) -> (i32, [std::ffi::c_char; 64]) {
    // SAFETY: each caller retains the live descriptor exclusively.
    unsafe { ((*tensor).flags, (*tensor).name) }
}

#[test]
fn selection_preflights_every_root_before_names_flags_or_tables_change() {
    let context = Context::new(true);
    let x = context.tensor([4, 1, 1, 1]);
    // SAFETY: all owners remain live, and none of these calls reads payloads.
    unsafe {
        let a = ggml_scale(context.0, x, 2.0);
        let b = ggml_scale(context.0, a, 3.0);
        let graph = context.graph(1, false);
        let before = [x, a, b].map(descriptor_state);
        let mut roots = [a, b];
        assert!(ggml_build_forward_select(graph, roots.as_mut_ptr(), 2, 0).is_null());
        assert!(error().contains("visited table"));
        assert_eq!([x, a, b].map(descriptor_state), before);
        assert!(
            (*graph).nodes.is_empty() && (*graph).leaves.is_empty() && (*graph).visited.is_empty()
        );
        for (count, index) in [(-1, 0), (0, 0), (2, -1), (2, 2)] {
            assert!(ggml_build_forward_select(graph, roots.as_mut_ptr(), count, index).is_null());
            assert!(!error().is_empty());
        }
        let larger = context.graph(8, false);
        roots[1] = ptr::null_mut();
        assert!(ggml_build_forward_select(larger, roots.as_mut_ptr(), 2, 0).is_null());
        assert_eq!([x, a, b].map(descriptor_state), before);
        assert!((*larger).nodes.is_empty() && (*larger).visited.is_empty());
        (*a).src[0] = b;
        ggml_build_forward_expand(larger, b);
        assert!(error().contains("cyclic"));
        assert_eq!([x, a, b].map(descriptor_state), before);
        assert!((*larger).nodes.is_empty() && (*larger).visited.is_empty());
        (*a).src[0] = x;
        crate::llama_rust_clear_error();
        ggml_build_forward_order(larger, b);
        assert!(error().is_empty(), "{}", error());
        assert_eq!((*a).flags & FLAG_COMPUTE, 0);
        assert_eq!((*b).flags & FLAG_COMPUTE, 0);
        assert_eq!((*larger).nodes, [a, b]);
        ggml_build_forward_expand(larger, b);
        assert_eq!((*a).flags & FLAG_COMPUTE, FLAG_COMPUTE);
        assert_eq!((*b).flags & FLAG_COMPUTE, FLAG_COMPUTE);
        assert_eq!((*larger).nodes, [a, b]);
    }
}

#[test]
fn graph_copy_rejects_source_memory_error_domain_and_capacity_without_changes() {
    let context = Context::new(true);
    let x = context.tensor([4, 1, 1, 1]);
    // SAFETY: every graph and descriptor shares this retained exclusive owner.
    unsafe {
        let a = ggml_scale(context.0, x, 2.0);
        let source = context.graph(33, false);
        ggml_build_forward_expand(source, a);
        let destination = context.graph(64, false);
        ggml_build_forward_expand(destination, x);
        let before = (
            (*destination).nodes.clone(),
            (*destination).leaves.clone(),
            (*destination).visited.clone(),
        );
        let source_state = (
            (*source).nodes.clone(),
            (*source).leaves.clone(),
            (*source).visited.clone(),
        );
        ggml_graph_cpy(source, destination);
        assert!(error().contains("already-visited"));
        assert_eq!(
            (
                (*destination).nodes.clone(),
                (*destination).leaves.clone(),
                (*destination).visited.clone()
            ),
            before
        );
        ggml_graph_cpy(source, source);
        assert!(error().contains("distinct"));
        assert_eq!(
            (
                (*source).nodes.clone(),
                (*source).leaves.clone(),
                (*source).visited.clone()
            ),
            source_state
        );
        let too_small_hash = context.graph(17, false);
        ggml_graph_cpy(source, too_small_hash);
        assert!(error().contains("capacity"));
        assert!((*too_small_hash).nodes.is_empty() && (*too_small_hash).visited.is_empty());
        let same_bucket = context.graph(32, false);
        crate::llama_rust_clear_error();
        ggml_graph_cpy(source, same_bucket);
        assert!(error().is_empty(), "{}", error());
        assert_eq!((*same_bucket).nodes, [a]);
        assert_eq!((*same_bucket).leaves, [x]);
        assert_eq!(graph_hash_size(32).unwrap(), graph_hash_size(33).unwrap());
    }
}

#[test]
fn copied_visited_union_and_gradient_storage_fail_before_publication() {
    let context = Context::new(true);
    let x = context.tensor([1; 4]);
    let old = context.tensor([1; 4]);
    // SAFETY: no numerical computation occurs and all graph owners are retained.
    unsafe {
        let a = ggml_scale(context.0, x, 2.0);
        let source = context.graph(1, false);
        ggml_build_forward_expand(source, a);
        let destination = context.graph(1, false);
        ggml_build_forward_order(destination, old);
        let before = (*destination).visited.clone();
        ggml_graph_cpy(source, destination);
        assert!(error().contains("visited table"));
        assert_eq!((*destination).visited, before);
        assert_eq!((*destination).leaves, [old]);
        let gradient_source = context.graph(8, true);
        ggml_build_forward_expand(gradient_source, a);
        let ordinary_target = context.graph(8, false);
        ggml_graph_cpy(gradient_source, ordinary_target);
        assert!(error().contains("gradient storage"));
        assert!((*ordinary_target).nodes.is_empty() && (*ordinary_target).visited.is_empty());
        let raw_gradient = context.graph(8, true);
        ggml_graph_add_node(raw_gradient, a);
        let gradient_target = context.graph(8, true);
        ggml_graph_cpy(raw_gradient, gradient_target);
        assert!(error().contains("visited source nodes"));
        assert!((*gradient_target).nodes.is_empty() && (*gradient_target).visited.is_empty());
    }
}

#[test]
fn raw_append_lookup_failures_preserve_metadata_and_support_byte_names() {
    let context = Context::new(true);
    let x = context.tensor([1; 4]);
    // SAFETY: all descriptors, fixed name arrays and C queries remain live.
    unsafe {
        let a = ggml_scale(context.0, x, 2.0);
        let graph = context.graph(1, false);
        let before = descriptor_state(a);
        ggml_graph_add_node(graph, a);
        assert_eq!(descriptor_state(a), before);
        assert!((*graph).visited.is_empty());
        ggml_graph_add_node(graph, x);
        assert!(error().contains("capacity"));
        assert_eq!((*graph).nodes, [a]);
        ggml_graph_add_node(graph, ptr::null_mut());
        assert!(!error().is_empty());
        assert_eq!((*graph).nodes, [a]);
        set_name(&mut *a, &[0xff, 0x80]);
        let query = [0xffu8, 0x80, 0];
        crate::llama_rust_clear_error();
        assert_eq!(ggml_graph_get_tensor(graph, query.as_ptr().cast()), a);
        assert!(ggml_graph_get_tensor(graph, c"missing".as_ptr()).is_null());
        assert!(error().is_empty());
        assert!(ggml_graph_get_tensor(graph, ptr::null()).is_null());
        assert!(!error().is_empty());
        (*a).name.fill(1);
        assert!(ggml_graph_get_tensor(graph, c"missing".as_ptr()).is_null());
        assert!(error().contains("unterminated"));
    }
}

#[test]
fn copied_graph_tables_keep_existing_backend_plan_borrows_live() {
    let context = Context::new(false);
    let backend = Backend::new();
    let x = context.tensor([4, 1, 1, 1]);
    let y = context.tensor([4, 1, 1, 1]);
    // SAFETY: all descriptors, payloads, graphs, backend and plan stay live.
    unsafe {
        ptr::copy_nonoverlapping([1.0f32, 2.0, 3.0, 4.0].as_ptr(), (*x).data.cast(), 4);
        ptr::copy_nonoverlapping([0.5f32, -1.0, 2.0, 0.0].as_ptr(), (*y).data.cast(), 4);
        let sum = ggml_add(context.0, x, y);
        let unused = ggml_scale(context.0, x, 3.0);
        let source = context.graph(64, false);
        ggml_build_forward_expand(source, sum);
        let target = context.graph(128, false);
        ggml_graph_add_node(target, unused);
        let pointer_table = (*target).nodes.as_ptr();
        let plan = ggml_backend_graph_plan_create(backend.0, target);
        assert!(!plan.is_null(), "{}", error());
        ggml_graph_cpy(source, target);
        assert!(error().is_empty(), "{}", error());
        assert_eq!((*target).nodes.as_ptr(), pointer_table);
        assert_eq!(
            ggml_backend_graph_plan_compute(backend.0, plan),
            0,
            "{}",
            error()
        );
        assert_eq!(
            std::slice::from_raw_parts((*sum).data.cast::<f32>(), 4),
            [1.5, 1.0, 5.0, 4.0]
        );
        (*sum).flags &= !FLAG_COMPUTE;
        ptr::write_bytes((*sum).data, 0x5a, 16);
        assert_eq!(ggml_backend_graph_plan_compute(backend.0, plan), 0);
        assert_eq!(
            std::slice::from_raw_parts((*sum).data.cast::<u8>(), 16),
            [0x5a; 16]
        );
        ggml_backend_graph_plan_free(backend.0, plan);
        assert!(error().is_empty(), "{}", error());
    }
}

#[test]
fn active_numeric_failure_rolls_back_earlier_outputs_and_inactive_branches_stay_unread() {
    let context = Context::new(false);
    let x = context.tensor([4, 1, 1, 1]);
    // SAFETY: each complete allocation remains live, with exclusive writes.
    unsafe {
        ptr::copy_nonoverlapping([1.0f32, 2.0, 3.0, 4.0].as_ptr(), (*x).data.cast(), 4);
        let output = ggml_scale(context.0, x, 2.0);
        ptr::write_bytes((*output).data, 0x5a, 16);
        let matrix = context.tensor([2, 2, 1, 1]);
        let rhs = context.tensor([2, 2, 1, 1]);
        ptr::write_bytes((*matrix).data, 0, 16);
        ptr::write_bytes((*rhs).data, 0, 16);
        let solve =
            crate::ggml_attention_aux::ggml_solve_tri(context.0, matrix, rhs, true, true, false);
        assert!(!solve.is_null());
        ptr::write_bytes((*solve).data, 0x5a, 16);
        let graph = context.graph(16, false);
        ggml_build_forward_expand(graph, output);
        ggml_build_forward_expand(graph, solve);
        assert_ne!(ggml_graph_compute_with_ctx(context.0, graph, 1), 0);
        assert_eq!(
            std::slice::from_raw_parts((*output).data.cast::<u8>(), 16),
            [0x5a; 16]
        );
        assert_eq!(
            std::slice::from_raw_parts((*solve).data.cast::<u8>(), 16),
            [0x5a; 16]
        );
        (*solve).flags &= !FLAG_COMPUTE;
        (*solve).data = ptr::null_mut();
        (*matrix).data = ptr::null_mut();
        (*rhs).data = ptr::null_mut();
        let backend = Backend::new();
        assert_eq!(
            ggml_backend_graph_compute(backend.0, graph),
            0,
            "{}",
            error()
        );
        assert_eq!(
            std::slice::from_raw_parts((*output).data.cast::<f32>(), 4),
            [2.0, 4.0, 6.0, 8.0]
        );
    }
}

#[test]
fn zero_workspace_context_objects_repeat_with_no_alloc_and_scan_inactive_nodes() {
    for no_alloc in [false, true] {
        let context = Context::new(no_alloc);
        let x = context.tensor([4, 1, 1, 1]);
        let graph = context.graph(8, false);
        // SAFETY: all graph entries and context storage stay exclusively live.
        unsafe {
            let before = ggml_used_mem(context.0);
            assert_eq!(
                ggml_graph_compute_with_ctx(context.0, graph, 1),
                0,
                "{}",
                error()
            );
            assert_eq!(ggml_used_mem(context.0), before + 32);
            let output = ggml_scale(context.0, x, 2.0);
            assert!(!output.is_null());
            ggml_build_forward_order(graph, output);
            assert_eq!((*output).flags & FLAG_COMPUTE, 0);
            for _ in 0..2 {
                let before = ggml_used_mem(context.0);
                assert_eq!(
                    ggml_graph_compute_with_ctx(context.0, graph, 1),
                    0,
                    "{}",
                    error()
                );
                assert_eq!(ggml_used_mem(context.0), before + 32);
                assert_eq!(ggml_get_first_tensor(context.0), x);
                assert_eq!(ggml_get_next_tensor(context.0, x), output);
                assert!(ggml_get_next_tensor(context.0, output).is_null());
            }
        }
    }

    let context = Context::new(true);
    let x = context.tensor([32, 1, 1, 1]);
    let y = context.tensor([32, 1, 1, 1]);
    // SAFETY: these no-allocation descriptors have valid scalar/packed shapes.
    // Only planner metadata is inspected; no source payload is ever read.
    unsafe {
        let add = ggml_add(context.0, x, y);
        let graph = context.graph(8, false);
        ggml_build_forward_order(graph, add);
        assert_eq!((*add).flags & FLAG_COMPUTE, 0);
        assert!((*graph).has_qualified_zero_workspace().unwrap());
        (*x).type_ = 2; // Q4_0 has a real nonzero ADD row workspace in C.
        (*x).nb = [18; 4];
        assert!(!(*graph).has_qualified_zero_workspace().unwrap());
        (*x).type_ = 43; // F8 uses the same planner workspace branch.
        (*x).nb = [1, 32, 32, 32];
        assert!(!(*graph).has_qualified_zero_workspace().unwrap());
        let matrix = ggml_mul_mat(context.0, y, y);
        assert!(!matrix.is_null());
        let matrix_graph = context.graph(8, false);
        ggml_build_forward_order(matrix_graph, matrix);
        assert!(!(*matrix_graph).has_qualified_zero_workspace().unwrap());
    }
}

#[test]
fn zero_workspace_context_exhaustion_precedes_foreign_output_writes() {
    let context = Context::new(false);
    let x = context.tensor([4, 1, 1, 1]);
    // SAFETY: the arena, descriptors, graph and full output buffers stay live.
    unsafe {
        ptr::copy_nonoverlapping([1.0f32, 2.0, 3.0, 4.0].as_ptr(), (*x).data.cast(), 4);
        let output = ggml_scale(context.0, x, 2.0);
        assert!(!output.is_null());
        ptr::write_bytes((*output).data.cast::<u8>(), 0x5a, 16);
        let graph = context.graph(8, false);
        ggml_build_forward_expand(graph, output);
        let remaining = (*context.0).memory_size() - (*context.0).used();
        assert!(remaining >= 32 && remaining.is_multiple_of(16));
        (*context.0).work_buffer(remaining - 32).unwrap();
        let full = ggml_used_mem(context.0);
        assert_eq!(full, (*context.0).memory_size());
        assert_ne!(ggml_graph_compute_with_ctx(context.0, graph, 1), 0);
        assert!(error().contains("insufficient space"));
        assert_eq!(ggml_used_mem(context.0), full);
        assert_eq!(
            std::slice::from_raw_parts((*output).data.cast::<u8>(), 16),
            [0x5a; 16]
        );

        // Direct CPU execution owns its workspace separately and adds no
        // context work-buffer object, even when the caller's arena is full.
        crate::llama_rust_clear_error();
        let backend = Backend::new();
        assert_eq!(
            ggml_backend_graph_compute(backend.0, graph),
            0,
            "{}",
            error()
        );
        assert_eq!(ggml_used_mem(context.0), full);
        assert_eq!(
            std::slice::from_raw_parts((*output).data.cast::<f32>(), 4),
            [2.0, 4.0, 6.0, 8.0]
        );
    }
}

#[cfg(all(
    target_arch = "x86_64",
    any(
        all(target_os = "windows", target_env = "msvc"),
        all(target_os = "linux", target_env = "gnu"),
    )
))]
#[path = "ggml_graph_control_original_tests.rs"]
mod original;
