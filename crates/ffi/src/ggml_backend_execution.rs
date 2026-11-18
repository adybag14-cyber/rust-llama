//! Direct execution for this library's synchronous, single-worker CPU backend.
//!
//! The frozen CPU adapter implements its async entrypoint synchronously. A
//! backend graph plan copies graph counts but borrows its pointer tables and
//! tensors; creation-time worker settings do not follow later backend setters.
//! Capability queries are deliberately conservative: they describe the
//! descriptor-only domain checked below, not every operation in the registry.

use crate::ggml_backend::{GgmlBackend, GgmlBufferType, cpu_buffer_kind};
use crate::ggml_graph::GgmlGraph;
use crate::ggml_memory::{MAX_GRAPH_BYTES, descriptor};
use crate::ggml_ops::lower;
use crate::ggml_storage::tensor_nbytes;
use crate::{GgmlTensor, Result, ffi, input_slice, reference, reference_mut};
use llama_tensor::{DType, Op, OpCode, TensorDesc, UnaryOp};
use std::ffi::c_char;
use std::ptr;

// ggml-cpu.cpp's public CPU identity. The original pointer refers to writable
// static bytes. Any caller mutation requires exclusive access to that identity.
static mut CPU_GUID: [u8; 16] = [
    0xaa, 0x67, 0xc7, 0x43, 0x96, 0xe6, 0xa3, 0x8a, 0xe3, 0xaf, 0xea, 0x92, 0x36, 0xbc, 0xfc, 0x89,
];

/// Borrowed opaque identity; there is one CPU device for this library.
pub struct GgmlBackendDevice {
    _identity: u8,
}
static CPU_DEVICE: GgmlBackendDevice = GgmlBackendDevice { _identity: 0 };

fn cpu_device() -> *mut GgmlBackendDevice {
    (&raw const CPU_DEVICE).cast_mut()
}

fn checked_device(device: *mut GgmlBackendDevice) -> Result<()> {
    if device == cpu_device() {
        Ok(())
    } else {
        Err("device is not this library's borrowed CPU device".into())
    }
}

fn checked_worker_count(threads: i32) -> Result<()> {
    if threads == 1 {
        Ok(())
    } else {
        Err("direct CPU graph execution currently requires one CPU worker".into())
    }
}

/// # Safety
/// The complete graph, its descriptors and their declared storage stay live
/// and exclusive. This is a metadata-only check and never allocates payloads.
unsafe fn check_allocated(graph: &GgmlGraph) -> Result<()> {
    for &pointer in graph.leaves.iter().chain(&graph.nodes) {
        let tensor = unsafe { reference(pointer)? };
        let bytes = tensor_nbytes(tensor)?;
        if bytes > MAX_GRAPH_BYTES {
            return Err("direct CPU tensor exceeds the graph byte limit".into());
        }
        if bytes != 0 && tensor.data.is_null() {
            return Err("direct CPU execution requires allocated tensor payloads".into());
        }
    }
    Ok(())
}

/// # Safety
/// Graph descriptors and any used storage are live and exclusively accessible.
unsafe fn execute_graph(graph: &GgmlGraph) -> Result<()> {
    // Frozen CPU computation does not inspect leaf payloads when there are no
    // nodes to execute. In particular, a no_alloc context's leaf-only graph is
    // a successful no-op and must not enter the shadow-storage allocator.
    if graph.nodes.is_empty() {
        return Ok(());
    }
    unsafe {
        check_allocated(graph)?;
        graph.compute()
    }
}

/// # Safety
/// Backend, graph, descriptors and storage are live and exclusively accessible.
unsafe fn compute(backend: *mut GgmlBackend, graph: *mut GgmlGraph) -> Result<()> {
    checked_worker_count(unsafe { reference(backend)? }.threads)?;
    unsafe { execute_graph(reference(graph)?) }
}

/// Owned plan metadata with borrowed graph tables and live tensor payloads.
/// The source graph and its table allocations must outlive this plan. Replacing
/// pointer entries is observed; the table lengths are captured at creation.
pub struct GgmlBackendGraphPlan {
    source: *const GgmlGraph,
    nodes: *const *mut GgmlTensor,
    leaves: *const *mut GgmlTensor,
    node_count: usize,
    leaf_count: usize,
    threads: i32,
    graph: GgmlGraph,
}

impl GgmlBackendGraphPlan {
    /// # Safety
    /// Source graph, pointer tables and tensor owners outlive the returned plan.
    unsafe fn new(backend: *mut GgmlBackend, source: *mut GgmlGraph) -> Result<Self> {
        let threads = unsafe { reference(backend)? }.threads;
        checked_worker_count(threads)?;
        let graph = unsafe { reference(source)? };
        let node_count = graph.nodes.len();
        let leaf_count = graph.leaves.len();
        let mut result = Self {
            source,
            nodes: graph.nodes.as_ptr(),
            leaves: graph.leaves.as_ptr(),
            node_count,
            leaf_count,
            threads,
            graph: GgmlGraph::new(node_count.max(leaf_count), false)?,
        };
        unsafe { result.refresh()? };
        Ok(result)
    }

    /// # Safety
    /// Source graph/table allocations and every captured table slot remain live.
    /// Even after ggml_graph_clear, these Copy pointer slots retain their values
    /// until replaced; the fixed-capacity graph tables are not deallocated.
    unsafe fn refresh(&mut self) -> Result<()> {
        let source = unsafe { reference(self.source)? };
        if source.nodes.as_ptr() != self.nodes
            || source.leaves.as_ptr() != self.leaves
            || source.nodes.capacity() < self.node_count
            || source.leaves.capacity() < self.leaf_count
        {
            return Err("CPU graph plan's borrowed pointer-table allocation changed".into());
        }
        let nodes = unsafe { input_slice(self.nodes, self.node_count)? };
        let leaves = unsafe { input_slice(self.leaves, self.leaf_count)? };
        self.graph.nodes.clear();
        self.graph.nodes.extend_from_slice(nodes);
        self.graph.leaves.clear();
        self.graph.leaves.extend_from_slice(leaves);
        Ok(())
    }

    /// # Safety
    /// The borrowed graph and tensor lifetimes and exclusive storage contract apply.
    unsafe fn compute(&mut self) -> Result<()> {
        checked_worker_count(self.threads)?;
        unsafe {
            self.refresh()?;
            execute_graph(&self.graph)
        }
    }
}

fn admitted_f32(desc: TensorDesc) -> bool {
    desc.dtype == DType::F32
        && desc.nb[0] == std::mem::size_of::<f32>()
        && desc.is_contiguous()
        && !desc.ne.contains(&0)
        && desc.byte_span().is_ok_and(|bytes| bytes <= MAX_GRAPH_BYTES)
}

fn repeats_into(small: [usize; 4], large: [usize; 4]) -> bool {
    small
        .into_iter()
        .zip(large)
        .all(|(a, b)| a != 0 && b.is_multiple_of(a))
}

/// A bounded, conservative support query with no payload reads or evaluation.
/// Runtime value, allocation and alias checks remain separate from capabilities.
/// Returning false for an unqualified configuration does not assert that the
/// frozen CPU rejects it, nor does it widen any existing constructor's domain.
/// # Safety
/// Tensor and any used source descriptors are live and readable for this call.
unsafe fn supports_op(tensor: *const GgmlTensor) -> Result<bool> {
    let tensor = unsafe { reference(tensor)? };
    let output = descriptor(tensor)?;
    let Some(code) = u32::try_from(tensor.op).ok().and_then(OpCode::from_id) else {
        return Ok(false);
    };
    if matches!(
        code,
        OpCode::NONE | OpCode::RESHAPE | OpCode::VIEW | OpCode::PERMUTE | OpCode::TRANSPOSE
    ) {
        return Ok(output
            .byte_span()
            .is_ok_and(|bytes| bytes <= MAX_GRAPH_BYTES));
    }
    if !admitted_f32(output) {
        return Ok(false);
    }
    let Ok(lowered) = (unsafe { lower(tensor) }) else {
        return Ok(false);
    };
    let mut inputs = Vec::new();
    inputs
        .try_reserve_exact(lowered.sources.len())
        .map_err(|_| "CPU capability metadata allocation failed")?;
    for source in lowered.sources {
        let desc = descriptor(unsafe { reference(source)? })?;
        if !admitted_f32(desc) {
            return Ok(false);
        }
        inputs.push(desc);
    }
    let Some(a) = inputs.first().copied() else {
        return Ok(false);
    };
    Ok(match lowered.op {
        Op::Dup => output.ne == a.ne,
        Op::ContiguousShape { .. } | Op::Copy { .. } => output.elements() == a.elements(),
        Op::Add | Op::Sub | Op::Mul | Op::Div | Op::AddScalar => {
            inputs.len() == 2
                && output.ne == a.ne
                && repeats_into(inputs[1].ne, a.ne)
                && (!matches!(code, OpCode::ADD1) || inputs[1].ne == [1; 4])
        }
        Op::Square | Op::Sqrt | Op::Log | Op::Sin | Op::Cos => output.ne == a.ne,
        Op::Unary(kind) => kind != UnaryOp::XIELU && output.ne == a.ne,
        Op::Scale { scale, bias } => scale.is_finite() && bias.is_finite() && output.ne == a.ne,
        Op::Norm { epsilon } | Op::RmsNorm { epsilon } => {
            epsilon.is_finite() && epsilon >= 0.0 && output.ne == a.ne
        }
        Op::Sum => output.ne == [1; 4],
        Op::SumRows | Op::Mean => output.ne == [1, a.ne[1], a.ne[2], a.ne[3]],
        Op::MatMul => {
            inputs.len() == 2
                && inputs[1].ne[0] == a.ne[0]
                && inputs[1].ne[2].is_multiple_of(a.ne[2])
                && inputs[1].ne[3].is_multiple_of(a.ne[3])
                && output.ne == [a.ne[1], inputs[1].ne[1], inputs[1].ne[2], inputs[1].ne[3]]
        }
        _ => false,
    })
}

ffi!(
    ggml_backend_name(backend: *mut GgmlBackend) -> *const c_char,
    ptr::null(),
    {
        if backend.is_null() {
            return Ok(c"NULL".as_ptr());
        }
        unsafe { reference(backend)? };
        Ok(c"CPU".as_ptr())
    }
);
ffi!(
    ggml_backend_guid(backend: *mut GgmlBackend) -> *mut [u8; 16],
    ptr::null_mut(),
    {
        if backend.is_null() {
            return Ok(ptr::null_mut());
        }
        unsafe { reference(backend)? };
        Ok(&raw mut CPU_GUID)
    }
);
ffi!(
    ggml_backend_is_cpu(backend: *mut GgmlBackend) -> bool,
    false,
    {
        if backend.is_null() {
            return Ok(false);
        }
        unsafe { reference(backend)? };
        Ok(true)
    }
);
ffi!(
    ggml_backend_get_device(backend: *mut GgmlBackend) -> *mut GgmlBackendDevice,
    ptr::null_mut(),
    {
        unsafe { reference(backend)? };
        Ok(cpu_device())
    }
);
ffi!(
    ggml_backend_dev_name(device: *mut GgmlBackendDevice) -> *const c_char,
    ptr::null(),
    {
        checked_device(device)?;
        Ok(c"CPU".as_ptr())
    }
);
ffi!(
    ggml_backend_dev_type(device: *mut GgmlBackendDevice) -> i32,
    -1,
    {
        checked_device(device)?;
        Ok(0)
    }
);
ffi!(
    ggml_backend_dev_buffer_type(device: *mut GgmlBackendDevice) -> *mut GgmlBufferType,
    ptr::null_mut(),
    {
        checked_device(device)?;
        Ok(unsafe { crate::ggml_backend::ggml_backend_cpu_buffer_type() })
    }
);
ffi!(
    ggml_backend_dev_host_buffer_type(device: *mut GgmlBackendDevice) -> *mut GgmlBufferType,
    ptr::null_mut(),
    {
        checked_device(device)?;
        Ok(ptr::null_mut())
    }
);
ffi!(
    ggml_backend_supports_op(backend: *mut GgmlBackend, tensor: *const GgmlTensor) -> bool,
    false,
    {
        unsafe { reference(backend)? };
        unsafe { supports_op(tensor) }
    }
);
ffi!(
    ggml_backend_dev_supports_op(device: *mut GgmlBackendDevice, tensor: *const GgmlTensor) -> bool,
    false,
    {
        checked_device(device)?;
        unsafe { supports_op(tensor) }
    }
);
ffi!(
    ggml_backend_supports_buft(backend: *mut GgmlBackend, buft: *mut GgmlBufferType) -> bool,
    false,
    {
        unsafe { reference(backend)? };
        cpu_buffer_kind(buft)?;
        Ok(true)
    }
);
ffi!(
    ggml_backend_dev_supports_buft(
        device: *mut GgmlBackendDevice,
        buft: *mut GgmlBufferType,
    ) -> bool,
    false,
    {
        checked_device(device)?;
        cpu_buffer_kind(buft)?;
        Ok(true)
    }
);
ffi!(
    ggml_backend_offload_op(backend: *mut GgmlBackend, _tensor: *const GgmlTensor) -> bool,
    false,
    {
        unsafe { reference(backend)? };
        Ok(false)
    }
);
ffi!(
    ggml_backend_dev_offload_op(device: *mut GgmlBackendDevice, _tensor: *const GgmlTensor) -> bool,
    false,
    {
        checked_device(device)?;
        Ok(false)
    }
);
ffi!(
    ggml_backend_graph_compute(backend: *mut GgmlBackend, graph: *mut GgmlGraph) -> i32,
    -1,
    {
        unsafe { compute(backend, graph)? };
        Ok(0)
    }
);
ffi!(
    ggml_backend_graph_compute_async(backend: *mut GgmlBackend, graph: *mut GgmlGraph) -> i32,
    -1,
    {
        // The original CPU iface has a synchronous graph_compute and no synchronize hook.
        unsafe { compute(backend, graph)? };
        Ok(0)
    }
);
ffi!(
    ggml_backend_graph_plan_create(
        backend: *mut GgmlBackend,
        graph: *mut GgmlGraph,
    ) -> *mut GgmlBackendGraphPlan,
    ptr::null_mut(),
    {
        Ok(Box::into_raw(Box::new(unsafe {
            GgmlBackendGraphPlan::new(backend, graph)?
        })))
    }
);
ffi!(
    ggml_backend_graph_plan_free(backend: *mut GgmlBackend, plan: *mut GgmlBackendGraphPlan) -> (),
    (),
    {
        unsafe {
            reference(backend)?;
            reference(plan)?;
            drop(Box::from_raw(plan));
        }
        Ok(())
    }
);
ffi!(
    ggml_backend_graph_plan_compute(
        backend: *mut GgmlBackend,
        plan: *mut GgmlBackendGraphPlan,
    ) -> i32,
    -1,
    {
        // The original CPU implementation ignores this backend's current settings.
        unsafe {
            reference(backend)?;
            reference_mut(plan)?.compute()?;
        }
        Ok(0)
    }
);

#[cfg(test)]
#[path = "ggml_backend_execution_tests.rs"]
mod tests;
