//! Synchronous CPU backend and owned/borrowed public buffer contracts.

use crate::ggml_context::GgmlContext;
use crate::ggml_graph::GgmlGraph;
use crate::ggml_memory::{
    MAX_GRAPH_BYTES, allocate_context, allocate_graph_tensors, allocate_tensors, initialize_view,
};
use crate::ggml_storage::{
    CPU_ALIGNMENT, CpuBuffer, CpuBufferKind, align_offset, tensor_buffer, tensor_fill, tensor_get,
    tensor_nbytes, tensor_set,
};
use crate::{GgmlTensor, Result, boolean, ffi, input_slice, reference, reference_mut};
use std::ffi::{c_char, c_void};
use std::ptr;
use std::sync::Arc;

pub struct GgmlBufferType {
    kind: CpuBufferKind,
}
static CPU_TYPE: GgmlBufferType = GgmlBufferType {
    kind: CpuBufferKind::OwnedType,
};
static MAPPED_TYPE: GgmlBufferType = GgmlBufferType {
    kind: CpuBufferKind::MappedType,
};

pub struct GgmlBackend {
    pub(crate) threads: i32,
}

pub struct GgmlScheduler {
    pub(crate) backend: *mut GgmlBackend,
    // The public scheduler retains its existing single-worker admission.
    // Llama supplies its separate, retained source loss reduction policy.
    loss_partitions: usize,
    capacity: usize,
    buffers: Vec<Arc<CpuBuffer>>,
    allocated: *mut GgmlGraph,
}

impl GgmlScheduler {
    pub(crate) fn new(backend: *mut GgmlBackend, capacity: usize) -> Result<Box<Self>> {
        if capacity == 0 || capacity > crate::MAX_FOREIGN_ELEMENTS {
            return Err("invalid CPU scheduler graph capacity".into());
        }
        Ok(Box::new(Self {
            backend,
            loss_partitions: 1,
            capacity,
            buffers: Vec::new(),
            allocated: ptr::null_mut(),
        }))
    }

    pub(crate) fn set_loss_partitions(&mut self, partitions: usize) -> Result<()> {
        if !(1..=256).contains(&partitions) {
            return Err("cross entropy partitions must be in 1..=256".into());
        }
        self.loss_partitions = partitions;
        Ok(())
    }

    pub(crate) fn reset(&mut self) {
        // Tensor data/buffer fields borrow these owners. The frozen scheduler
        // resets graph bookkeeping without freeing its gallocr backing buffers.
        // Keep earlier bindings live until this scheduler is freed, including
        // when a later graph reuses a tensor from the preceding graph.
        self.allocated = ptr::null_mut();
    }

    /// # Safety
    /// Graph descriptors and the borrowed backend are live and exclusive.
    /// Published tensor payloads borrow the scheduler and must not be accessed
    /// after it is freed. Resetting it does not invalidate their backing storage.
    pub(crate) unsafe fn allocate(&mut self, graph: *mut GgmlGraph) -> Result<()> {
        let value = unsafe { reference(graph)? };
        if value.nodes.len() > self.capacity || value.leaves.len() > self.capacity {
            return Err("CPU scheduler graph capacity exceeded".into());
        }
        let tensors = value.ordered();
        let additional = unsafe { planned_size(&tensors)? };
        let retained = self.buffers.iter().try_fold(0usize, |bytes, buffer| {
            bytes
                .checked_add(buffer.len())
                .ok_or("CPU scheduler retained size overflow")
        })?;
        if retained
            .checked_add(additional)
            .is_none_or(|bytes| bytes > MAX_GRAPH_BYTES)
        {
            return Err("CPU scheduler retained storage exceeds its byte limit".into());
        }
        if additional != 0 {
            // Reserve owner metadata before publishing any borrowed tensor
            // binding. A later Vec growth failure must not drop its backing.
            self.buffers
                .try_reserve(1)
                .map_err(|_| "CPU scheduler buffer ownership allocation failed")?;
        }
        if let Some(owner) = unsafe { allocate_graph_tensors(&tensors)? } {
            self.buffers.push(owner);
        }
        self.allocated = graph;
        Ok(())
    }

    /// # Safety
    /// Graph/backend lifetime and exclusive payload access apply.
    pub(crate) unsafe fn compute(&self, graph: *mut GgmlGraph) -> Result<()> {
        let backend = unsafe { reference(self.backend)? };
        if backend.threads != 1 {
            return Err("C training graph execution currently requires one CPU worker".into());
        }
        unsafe { reference(graph)?.compute_with_loss_partitions(self.loss_partitions) }
    }
}

fn buffer_type(kind: CpuBufferKind) -> *mut GgmlBufferType {
    match kind {
        CpuBufferKind::OwnedType => (&CPU_TYPE as *const GgmlBufferType).cast_mut(),
        CpuBufferKind::MappedType => (&MAPPED_TYPE as *const GgmlBufferType).cast_mut(),
    }
}

fn checked_type(pointer: *mut GgmlBufferType) -> Result<&'static GgmlBufferType> {
    if pointer == buffer_type(CpuBufferKind::OwnedType) {
        Ok(&CPU_TYPE)
    } else if pointer == buffer_type(CpuBufferKind::MappedType) {
        Ok(&MAPPED_TYPE)
    } else {
        Err("buffer type is not one of this library's CPU buffer types".into())
    }
}

/// Resolve the library-owned CPU type without calling an exported fallback boundary.
pub(crate) fn cpu_buffer_kind(pointer: *mut GgmlBufferType) -> Result<CpuBufferKind> {
    Ok(checked_type(pointer)?.kind)
}

unsafe fn buffer<'a>(pointer: *mut c_void) -> Result<&'a CpuBuffer> {
    unsafe { reference(pointer.cast::<CpuBuffer>()) }
}

fn owned_handle(owner: Arc<CpuBuffer>) -> *mut c_void {
    Arc::into_raw(owner).cast_mut().cast()
}

/// # Safety
/// The pointer references n bytes. Reads are synchronized and the output does
/// not overlap any writable destination used during this call.
unsafe fn source_bytes<'a>(pointer: *const c_void, n: usize) -> Result<&'a [u8]> {
    if n == 0 {
        return Ok(&[]);
    }
    if n > isize::MAX as usize || pointer.is_null() {
        return Err("invalid CPU copy source range".into());
    }
    (pointer as usize)
        .checked_add(n)
        .ok_or("CPU copy source address overflow")?;
    Ok(unsafe { std::slice::from_raw_parts(pointer.cast(), n) })
}

unsafe fn destination_bytes<'a>(pointer: *mut c_void, n: usize) -> Result<&'a mut [u8]> {
    if n == 0 {
        return Ok(&mut []);
    }
    if n > isize::MAX as usize || pointer.is_null() {
        return Err("invalid CPU copy destination range".into());
    }
    (pointer as usize)
        .checked_add(n)
        .ok_or("CPU copy destination address overflow")?;
    Ok(unsafe { std::slice::from_raw_parts_mut(pointer.cast(), n) })
}

pub(crate) unsafe fn planned_size(tensors: &[*mut GgmlTensor]) -> Result<usize> {
    let mut bytes = 0usize;
    for &pointer in tensors {
        let tensor = unsafe { reference(pointer)? };
        if tensor.data.is_null() && tensor.view_src.is_null() {
            bytes = bytes
                .checked_add(align_offset(tensor_nbytes(tensor)?)?)
                .ok_or("CPU allocation plan overflow")?;
        }
    }
    Ok(bytes)
}

ffi!(ggml_backend_cpu_buffer_type() -> *mut GgmlBufferType, ptr::null_mut(), { Ok(buffer_type(CpuBufferKind::OwnedType)) });
ffi!(
    ggml_backend_buft_name(kind: *mut GgmlBufferType) -> *const c_char,
    ptr::null(),
    {
        Ok(match checked_type(kind)?.kind {
            CpuBufferKind::OwnedType => c"CPU".as_ptr(),
            CpuBufferKind::MappedType => c"CPU_Mapped".as_ptr(),
        })
    }
);
ffi!(
    ggml_backend_buft_get_alignment(kind: *mut GgmlBufferType) -> usize,
    0,
    {
        checked_type(kind)?;
        Ok(CPU_ALIGNMENT)
    }
);
ffi!(
    ggml_backend_buft_get_max_size(kind: *mut GgmlBufferType) -> usize,
    0,
    {
        checked_type(kind)?;
        Ok(usize::MAX)
    }
);
ffi!(
    ggml_backend_buft_is_host(kind: *mut GgmlBufferType) -> bool,
    false,
    {
        checked_type(kind)?;
        Ok(true)
    }
);
ffi!(
    ggml_backend_buft_get_device(kind: *mut GgmlBufferType) -> *mut c_void,
    ptr::null_mut(),
    {
        checked_type(kind)?;
        Ok(ptr::null_mut())
    }
);
ffi!(
    ggml_backend_buft_get_alloc_size(kind: *mut GgmlBufferType, tensor: *const GgmlTensor) -> usize,
    0,
    {
        checked_type(kind)?;
        tensor_nbytes(unsafe { reference(tensor)? })
    }
);
ffi!(
    ggml_backend_buft_get_alloc_size_n(
        kind: *mut GgmlBufferType,
        tensors: *const *mut GgmlTensor,
        n: i32,
    ) -> usize,
    0,
    {
        checked_type(kind)?;
        unsafe { planned_size(input_slice(tensors, crate::count(n)?)?) }
    }
);
ffi!(
    ggml_backend_buft_alloc_buffer(kind: *mut GgmlBufferType, bytes: usize) -> *mut c_void,
    ptr::null_mut(),
    {
        let kind = checked_type(kind)?.kind;
        Ok(owned_handle(CpuBuffer::allocate_with_kind(
            bytes,
            MAX_GRAPH_BYTES,
            kind,
        )?))
    }
);
ffi!(
    ggml_backend_buft_alloc_buffer_n(
        kind: *mut GgmlBufferType,
        tensors: *const *mut GgmlTensor,
        n: i32,
    ) -> *mut c_void,
    ptr::null_mut(),
    {
        if checked_type(kind)?.kind != CpuBufferKind::OwnedType {
            return Err("allocation-list helper currently requires the ordinary CPU type".into());
        }
        Ok(
            unsafe { allocate_tensors(input_slice(tensors, crate::count(n)?)?)? }
                .map_or(ptr::null_mut(), owned_handle),
        )
    }
);
ffi!(
    ggml_backend_cpu_buffer_from_ptr(pointer: *mut c_void, bytes: usize) -> *mut c_void,
    ptr::null_mut(),
    {
        Ok(owned_handle(unsafe {
            CpuBuffer::mapped(pointer.cast(), bytes)?
        }))
    }
);
ffi!(ggml_backend_buffer_free(pointer: *mut c_void) -> (), (), {
    if !pointer.is_null() {
        unsafe {
            buffer(pointer)?;
            drop(Arc::from_raw(pointer.cast::<CpuBuffer>()));
        }
    }
    Ok(())
});
ffi!(
    ggml_backend_buffer_name(pointer: *mut c_void) -> *const c_char,
    ptr::null(),
    {
        Ok(match unsafe { buffer(pointer)? }.kind() {
            CpuBufferKind::OwnedType => c"CPU".as_ptr(),
            CpuBufferKind::MappedType => c"CPU_Mapped".as_ptr(),
        })
    }
);
ffi!(
    ggml_backend_buffer_get_base(pointer: *mut c_void) -> *mut c_void,
    ptr::null_mut(),
    { Ok(unsafe { buffer(pointer)? }.data().cast()) }
);
ffi!(
    ggml_backend_buffer_get_size(pointer: *mut c_void) -> usize,
    0,
    { Ok(unsafe { buffer(pointer)? }.len()) }
);
ffi!(
    ggml_backend_buffer_get_alignment(pointer: *mut c_void) -> usize,
    0,
    {
        unsafe {
            buffer(pointer)?;
        }
        Ok(CPU_ALIGNMENT)
    }
);
ffi!(
    ggml_backend_buffer_get_max_size(pointer: *mut c_void) -> usize,
    0,
    {
        unsafe {
            buffer(pointer)?;
        }
        Ok(usize::MAX)
    }
);
ffi!(
    ggml_backend_buffer_get_type(pointer: *mut c_void) -> *mut GgmlBufferType,
    ptr::null_mut(),
    { Ok(buffer_type(unsafe { buffer(pointer)? }.kind())) }
);
ffi!(
    ggml_backend_buffer_get_alloc_size(pointer: *mut c_void, tensor: *const GgmlTensor) -> usize,
    0,
    {
        unsafe {
            buffer(pointer)?;
        }
        tensor_nbytes(unsafe { reference(tensor)? })
    }
);
ffi!(
    ggml_backend_buffer_is_host(pointer: *mut c_void) -> bool,
    false,
    {
        unsafe {
            buffer(pointer)?;
        }
        Ok(true)
    }
);
ffi!(
    ggml_backend_buffer_get_usage(pointer: *mut c_void) -> i32,
    0,
    { Ok(unsafe { buffer(pointer)? }.usage()) }
);
ffi!(
    ggml_backend_buffer_set_usage(pointer: *mut c_void, usage: i32) -> (),
    (),
    {
        unsafe { buffer(pointer)? }.set_usage(usage);
        Ok(())
    }
);
ffi!(
    ggml_backend_buffer_clear(pointer: *mut c_void, value: u8) -> (),
    (),
    {
        let owner = unsafe { buffer(pointer)? };
        unsafe { owner.fill(0, owner.len(), value)? };
        Ok(())
    }
);
ffi!(ggml_backend_buffer_reset(pointer: *mut c_void) -> (), (), {
    unsafe {
        buffer(pointer)?;
    }
    Ok(())
});
ffi!(
    ggml_backend_tensor_alloc(
        pointer: *mut c_void,
        tensor: *mut GgmlTensor,
        address: *mut c_void,
    ) -> i32,
    -1,
    {
        let owner = unsafe { buffer(pointer)? };
        let tensor = unsafe { reference_mut(tensor)? };
        if !tensor.buffer.is_null() || !tensor.data.is_null() || !tensor.view_src.is_null() {
            return Err("backend tensor allocation requires a fresh non-view tensor".into());
        }
        let offset = (address as usize)
            .checked_sub(owner.data() as usize)
            .ok_or("tensor allocation address precedes buffer base")?;
        if offset
            .checked_add(tensor_nbytes(tensor)?)
            .is_none_or(|end| end > owner.len())
        {
            return Err("tensor allocation exceeds buffer storage".into());
        }
        tensor.buffer = pointer;
        tensor.data = address;
        Ok(0)
    }
);
ffi!(
    ggml_backend_view_init(tensor: *mut GgmlTensor) -> i32,
    -1,
    {
        unsafe { initialize_view(tensor)? };
        Ok(0)
    }
);
ffi!(
    ggml_backend_tensor_set(
        tensor: *mut GgmlTensor,
        source: *const c_void,
        offset: usize,
        bytes: usize,
    ) -> (),
    (),
    { unsafe { tensor_set(reference(tensor)?, offset, source_bytes(source, bytes)?) } }
);
ffi!(
    ggml_backend_tensor_get(
        tensor: *const GgmlTensor,
        destination: *mut c_void,
        offset: usize,
        bytes: usize,
    ) -> (),
    (),
    {
        unsafe {
            tensor_get(
                reference(tensor)?,
                offset,
                destination_bytes(destination, bytes)?,
            )
        }
    }
);
ffi!(
    ggml_backend_tensor_memset(
        tensor: *mut GgmlTensor,
        value: u8,
        offset: usize,
        bytes: usize,
    ) -> (),
    (),
    { unsafe { tensor_fill(reference(tensor)?, value, offset, bytes) } }
);
ffi!(
    ggml_backend_alloc_ctx_tensors_from_buft_size(
        context: *mut GgmlContext,
        kind: *mut GgmlBufferType,
    ) -> usize,
    0,
    {
        checked_type(kind)?;
        let context = unsafe { reference(context)? };
        if !context.no_alloc() {
            return Err("backend planning requires a no-alloc context".into());
        }
        unsafe { planned_size(context.tensors()) }
    }
);
ffi!(
    ggml_backend_alloc_ctx_tensors_from_buft(
        context: *mut GgmlContext,
        kind: *mut GgmlBufferType,
    ) -> *mut c_void,
    ptr::null_mut(),
    {
        if checked_type(kind)?.kind != CpuBufferKind::OwnedType {
            return Err("context allocation currently requires the ordinary CPU type".into());
        }
        Ok(unsafe { allocate_context(reference_mut(context)?)? }
            .map_or(ptr::null_mut(), owned_handle))
    }
);

ffi!(ggml_backend_cpu_init() -> *mut GgmlBackend, ptr::null_mut(), { Ok(Box::into_raw(Box::new(GgmlBackend { threads: 1 }))) });
ffi!(
    ggml_backend_cpu_set_n_threads(backend: *mut GgmlBackend, threads: i32) -> (),
    (),
    {
        if threads <= 0 {
            return Err("CPU backend thread count must be positive".into());
        }
        unsafe { reference_mut(backend)? }.threads = threads;
        Ok(())
    }
);
ffi!(ggml_backend_free(backend: *mut GgmlBackend) -> (), (), {
    if !backend.is_null() {
        unsafe {
            reference(backend)?;
            drop(Box::from_raw(backend));
        }
    }
    Ok(())
});
ffi!(
    ggml_backend_get_default_buffer_type(backend: *mut GgmlBackend) -> *mut GgmlBufferType,
    ptr::null_mut(),
    {
        unsafe {
            reference(backend)?;
        }
        Ok(buffer_type(CpuBufferKind::OwnedType))
    }
);
ffi!(
    ggml_backend_alloc_ctx_tensors(
        context: *mut GgmlContext,
        backend: *mut GgmlBackend,
    ) -> *mut c_void,
    ptr::null_mut(),
    {
        unsafe {
            reference(backend)?;
        }
        Ok(unsafe { allocate_context(reference_mut(context)?)? }
            .map_or(ptr::null_mut(), owned_handle))
    }
);
ffi!(
    ggml_backend_sched_new(
        backends: *const *mut GgmlBackend,
        types: *const *mut GgmlBufferType,
        n_backends: i32,
        capacity: usize,
        parallel: u8,
        op_offload: u8,
    ) -> *mut GgmlScheduler,
    ptr::null_mut(),
    {
        if n_backends != 1 || boolean(parallel)? || boolean(op_offload)? {
            return Err("training scheduler currently supports one synchronous CPU backend".into());
        }
        let backend = unsafe { *reference(backends)? };
        unsafe {
            reference(backend)?;
        }
        if !types.is_null() {
            checked_type(unsafe { *reference(types)? })?;
        }
        Ok(Box::into_raw(GgmlScheduler::new(backend, capacity)?))
    }
);
ffi!(
    ggml_backend_sched_free(scheduler: *mut GgmlScheduler) -> (),
    (),
    {
        if !scheduler.is_null() {
            unsafe {
                reference(scheduler)?;
                drop(Box::from_raw(scheduler));
            }
        }
        Ok(())
    }
);
ffi!(
    ggml_backend_sched_reset(scheduler: *mut GgmlScheduler) -> (),
    (),
    {
        unsafe { reference_mut(scheduler)? }.reset();
        Ok(())
    }
);
ffi!(
    ggml_backend_sched_get_backend(scheduler: *mut GgmlScheduler, index: i32) -> *mut GgmlBackend,
    ptr::null_mut(),
    {
        if index != 0 {
            return Err("CPU scheduler backend index is out of range".into());
        }
        Ok(unsafe { reference(scheduler)? }.backend)
    }
);
ffi!(
    ggml_backend_sched_alloc_graph(scheduler: *mut GgmlScheduler, graph: *mut GgmlGraph) -> bool,
    false,
    {
        unsafe { reference_mut(scheduler)?.allocate(graph)? };
        Ok(true)
    }
);
ffi!(
    ggml_backend_sched_graph_compute(scheduler: *mut GgmlScheduler, graph: *mut GgmlGraph) -> i32,
    -1,
    {
        let scheduler = unsafe { reference_mut(scheduler)? };
        // The public scheduler allocates a newly submitted graph before its first
        // computation, as specified by the frozen backend interface.
        if scheduler.allocated != graph {
            unsafe { scheduler.allocate(graph)? };
        }
        unsafe { scheduler.compute(graph)? };
        Ok(0)
    }
);
ffi!(
    ggml_backend_synchronize(backend: *mut GgmlBackend) -> (),
    (),
    {
        unsafe {
            reference(backend)?;
        }
        Ok(())
    }
);

/// Frozen `ggml-alloc.h` linear allocator, returned by value through the C ABI.
/// Both pointers borrow the supplied CPU buffer; copying this value does not
/// retain or transfer buffer ownership. The caller keeps the buffer alive.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GgmlTallocr {
    pub buffer: *mut c_void,
    pub base: *mut c_void,
    pub alignment: usize,
    pub offset: usize,
}

impl Default for GgmlTallocr {
    fn default() -> Self {
        Self {
            buffer: ptr::null_mut(),
            base: ptr::null_mut(),
            alignment: 0,
            offset: 0,
        }
    }
}

#[derive(Clone, Copy)]
enum CpuTransfer {
    Set,
    Get,
}

struct CpuTransferRows {
    offset: usize,
    bytes: usize,
    copies: usize,
    tensor_stride: usize,
    data_stride: usize,
}

/// Form one foreign data address without borrowing any other row's bytes.
/// Zero-byte transfers never access the supplied data pointer.
fn transfer_data_address(data: *mut c_void, offset: usize, bytes: usize) -> Result<*mut c_void> {
    if bytes == 0 {
        return Ok(ptr::null_mut());
    }
    if data.is_null() || bytes > isize::MAX as usize {
        return Err("invalid CPU transfer data range".into());
    }
    (data as usize)
        .checked_add(offset)
        .and_then(|start| start.checked_add(bytes))
        .ok_or("CPU transfer data address overflow")?;
    Ok(data.cast::<u8>().wrapping_add(offset).cast())
}

/// # Safety
/// Tensor/view/buffer handles remain live and descriptor storage is not written.
/// Only this copy's data range is borrowed. Its source and destination must be
/// disjoint; later rows/entries may observe this row's completed writes.
unsafe fn transfer_cpu_row(
    tensor: *const GgmlTensor,
    data: *mut c_void,
    offset: usize,
    bytes: usize,
    direction: CpuTransfer,
) -> Result<()> {
    let tensor = unsafe { reference(tensor)? };
    match direction {
        CpuTransfer::Set => unsafe {
            tensor_set(tensor, offset, source_bytes(data.cast_const(), bytes)?)
        },
        CpuTransfer::Get => unsafe { tensor_get(tensor, offset, destination_bytes(data, bytes)?) },
    }
}

/// CPU and CPU_Mapped have no 2D hooks in the frozen backend. Validate/copy
/// each row in order, so a later invalid row does not undo preceding writes.
/// # Safety
/// The foreign pointer contract and transfer_cpu_row requirements apply to
/// every row. No descriptor, handle or request storage overlaps written bytes.
unsafe fn transfer_cpu_rows(
    tensor: *const GgmlTensor,
    data: *mut c_void,
    rows: CpuTransferRows,
    direction: CpuTransfer,
) -> Result<()> {
    // The outer native call checks the descriptor and selected buffer even when
    // copies is zero. Its scalar zero-size path does not inspect tensor data.
    unsafe { tensor_buffer(reference(tensor)?)? };
    if rows.copies == 0 || rows.bytes == 0 {
        return Ok(());
    }
    if rows.copies > crate::MAX_FOREIGN_ELEMENTS {
        return Err("CPU transfer row count exceeds supported limit".into());
    }
    for row in 0..rows.copies {
        let offset = row
            .checked_mul(rows.tensor_stride)
            .and_then(|stride| rows.offset.checked_add(stride))
            .ok_or("CPU transfer tensor row offset overflow")?;
        let data_offset = row
            .checked_mul(rows.data_stride)
            .ok_or("CPU transfer data row offset overflow")?;
        let address = transfer_data_address(data, data_offset, rows.bytes)?;
        unsafe { transfer_cpu_row(tensor, address, offset, rows.bytes, direction)? };
    }
    Ok(())
}

/// Visit CPU buffer TYPE groups in first-seen order, retaining input order
/// within each group. CPU and CPU_Mapped are distinct types even if they expose
/// the same host allocation. No payload snapshots may span these calls.
/// # Safety
/// Every descriptor/view/handle is live and stable through the last callback.
/// The callback writes only payload ranges, never this array or metadata.
unsafe fn transfer_cpu_groups(
    tensors: &[*const GgmlTensor],
    mut transfer: impl FnMut(usize) -> Result<()>,
) -> Result<()> {
    if tensors.is_empty() {
        return Ok(());
    }
    // Native grouping examines every destination/type before executing a group.
    // This matters for copy_n, whose preceding pass checks layouts only.
    for &tensor in tensors {
        unsafe { tensor_buffer(reference(tensor)?)? };
    }
    let first = unsafe { tensor_buffer(reference(tensors[0])?)? }.kind();
    let second = match first {
        CpuBufferKind::OwnedType => CpuBufferKind::MappedType,
        CpuBufferKind::MappedType => CpuBufferKind::OwnedType,
    };
    for kind in [first, second] {
        for (index, &tensor) in tensors.iter().enumerate() {
            if unsafe { tensor_buffer(reference(tensor)?)? }.kind() == kind {
                transfer(index)?;
            }
        }
    }
    Ok(())
}

/// The batched native APIs require allocated data and valid ranges for every
/// entry, including zero-byte entries, before any payload transfer occurs.
/// # Safety
/// All arrays contain n entries and remain immutable. Each data access is live,
/// synchronized and disjoint from its current tensor copy; cross-entry payload
/// dependencies are permitted in the frozen buffer-type group order.
unsafe fn transfer_cpu_batch(
    tensors: *const *const GgmlTensor,
    data: *mut c_void,
    offsets: *const usize,
    sizes: *const usize,
    data_offsets: *const usize,
    n: usize,
    direction: CpuTransfer,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let tensors = unsafe { input_slice(tensors, n)? };
    let offsets = unsafe { input_slice(offsets, n)? };
    let sizes = unsafe { input_slice(sizes, n)? };
    let data_offsets = unsafe { input_slice(data_offsets, n)? };
    for (index, &pointer) in tensors.iter().enumerate() {
        let tensor = unsafe { reference(pointer)? };
        unsafe { tensor_buffer(tensor)? };
        if tensor.data.is_null() {
            return Err("batched CPU transfer requires allocated tensor data".into());
        }
        let span = tensor_nbytes(tensor)?;
        if offsets[index]
            .checked_add(sizes[index])
            .is_none_or(|end| end > span)
        {
            return Err("batched CPU transfer exceeds a tensor byte span".into());
        }
    }
    // The frozen CPU interfaces have no bulk hooks. Repeated-tensor 2D
    // detection also falls back to these same scalar copies, in the same order.
    unsafe {
        transfer_cpu_groups(tensors, |index| {
            let address = transfer_data_address(data, data_offsets[index], sizes[index])?;
            transfer_cpu_row(
                tensors[index],
                address,
                offsets[index],
                sizes[index],
                direction,
            )
        })
    }
}

fn check_copy_layout(source: &GgmlTensor, destination: &GgmlTensor) -> Result<()> {
    // ggml-impl.h::ggml_are_same_layout ignores operation, flags, name and data.
    if source.type_ != destination.type_
        || source.ne != destination.ne
        || source.nb != destination.nb
    {
        return Err("cannot copy tensors with different layouts".into());
    }
    Ok(())
}

/// # Safety
/// Both descriptors and buffer owners are live. Nonidentity copies require
/// disjoint payload ranges, matching the native CPU memcpy precondition.
unsafe fn copy_cpu_tensor(source: *const GgmlTensor, destination: *mut GgmlTensor) -> Result<()> {
    let source_tensor = unsafe { reference(source)? };
    let destination_tensor = unsafe { reference(destination)? };
    check_copy_layout(source_tensor, destination_tensor)?;
    if ptr::eq(source, destination.cast_const()) {
        return Ok(());
    }
    // Scalar copy checks src->buffer directly, unlike set/get's selected view
    // buffer. Do not let an uninitialized view borrow its parent's handle here.
    let owner = unsafe { buffer(source_tensor.buffer)? };
    let bytes = tensor_nbytes(source_tensor)?;
    if bytes != 0 {
        if source_tensor.data.is_null() {
            return Err("CPU tensor copy source has no allocated payload".into());
        }
        let offset = (source_tensor.data as usize)
            .checked_sub(owner.data() as usize)
            .ok_or("CPU tensor copy source precedes its buffer")?;
        if offset
            .checked_add(bytes)
            .is_none_or(|end| end > owner.len())
        {
            return Err("CPU tensor copy source exceeds its buffer".into());
        }
    }
    unsafe {
        tensor_set(
            destination_tensor,
            0,
            source_bytes(source_tensor.data.cast_const(), bytes)?,
        )
    }
}

ffi!(
    ggml_tallocr_new(pointer: *mut c_void) -> GgmlTallocr,
    GgmlTallocr::default(),
    {
        let owner = unsafe { buffer(pointer)? };
        let base = owner.data().cast();
        let offset = (CPU_ALIGNMENT - (base as usize % CPU_ALIGNMENT)) % CPU_ALIGNMENT;
        Ok(GgmlTallocr {
            buffer: pointer,
            base,
            alignment: CPU_ALIGNMENT,
            offset,
        })
    }
);
ffi!(
    ggml_tallocr_alloc(allocator: *mut GgmlTallocr, tensor: *mut GgmlTensor) -> i32,
    -1,
    {
        let allocator = unsafe { reference_mut(allocator)? };
        let owner = unsafe { buffer(allocator.buffer)? };
        let bytes = tensor_nbytes(unsafe { reference(tensor)? })?;
        if !allocator.alignment.is_power_of_two() {
            return Err("CPU linear allocator alignment must be a nonzero power of two".into());
        }
        let padded = bytes
            .checked_add(allocator.alignment - 1)
            .map(|value| value & !(allocator.alignment - 1))
            .ok_or("CPU linear allocator padding overflow")?;
        let next = allocator
            .offset
            .checked_add(padded)
            .ok_or("CPU linear allocator offset overflow")?;
        if next > owner.len() {
            return Err("not enough space in the CPU linear allocator buffer".into());
        }
        (owner.data() as usize)
            .checked_add(allocator.offset)
            .ok_or("CPU linear allocator address overflow")?;
        let address = owner.data().wrapping_add(allocator.offset).cast();
        // Source updates this public field BEFORE alignment/tensor_alloc guards.
        // Preserve that advancement on a failed allocation of an existing tensor.
        allocator.offset = next;
        if !(address as usize).is_multiple_of(allocator.alignment) {
            return Err("CPU linear allocator address is misaligned".into());
        }
        // The public base field is observational: native alloc gets the current
        // base from the borrowed buffer. Delegation preserves the existing enum
        // result and immediate TLS diagnostic without clearing or replacing it.
        Ok(unsafe { ggml_backend_tensor_alloc(allocator.buffer, tensor, address) })
    }
);
ffi!(
    ggml_backend_buffer_init_tensor(pointer: *mut c_void, tensor: *mut GgmlTensor) -> i32,
    -1,
    {
        unsafe { buffer(pointer)? };
        // Both frozen CPU interfaces omit init_tensor. Even a null tensor is
        // ignored by the source when this optional hook is absent.
        let _ = tensor;
        Ok(0)
    }
);
ffi!(
    ggml_backend_alloc_buffer(backend: *mut GgmlBackend, bytes: usize) -> *mut c_void,
    ptr::null_mut(),
    {
        unsafe { reference(backend)? };
        Ok(owned_handle(CpuBuffer::allocate(bytes, MAX_GRAPH_BYTES)?))
    }
);
ffi!(
    ggml_backend_get_alignment(backend: *mut GgmlBackend) -> usize,
    0,
    {
        unsafe { reference(backend)? };
        Ok(CPU_ALIGNMENT)
    }
);
ffi!(
    ggml_backend_get_max_size(backend: *mut GgmlBackend) -> usize,
    0,
    {
        unsafe { reference(backend)? };
        Ok(usize::MAX)
    }
);
ffi!(
    ggml_backend_tensor_set_2d(
        tensor: *mut GgmlTensor,
        data: *const c_void,
        offset: usize,
        bytes: usize,
        copies: usize,
        tensor_stride: usize,
        data_stride: usize,
    ) -> (),
    (),
    {
        unsafe {
            transfer_cpu_rows(
                tensor,
                data.cast_mut(),
                CpuTransferRows {
                    offset,
                    bytes,
                    copies,
                    tensor_stride,
                    data_stride,
                },
                CpuTransfer::Set,
            )
        }
    }
);
ffi!(
    ggml_backend_tensor_get_2d(
        tensor: *const GgmlTensor,
        data: *mut c_void,
        offset: usize,
        bytes: usize,
        copies: usize,
        tensor_stride: usize,
        data_stride: usize,
    ) -> (),
    (),
    {
        unsafe {
            transfer_cpu_rows(
                tensor,
                data,
                CpuTransferRows {
                    offset,
                    bytes,
                    copies,
                    tensor_stride,
                    data_stride,
                },
                CpuTransfer::Get,
            )
        }
    }
);
ffi!(
    ggml_backend_tensor_set_n(
        tensors: *const *mut GgmlTensor,
        data: *const c_void,
        offsets: *const usize,
        sizes: *const usize,
        data_offsets: *const usize,
        n: usize,
    ) -> (),
    (),
    {
        // C const qualification changes no pointer representation. The private
        // implementation reads descriptors and writes only their payload bytes.
        unsafe {
            transfer_cpu_batch(
                tensors.cast(),
                data.cast_mut(),
                offsets,
                sizes,
                data_offsets,
                n,
                CpuTransfer::Set,
            )
        }
    }
);
ffi!(
    ggml_backend_tensor_get_n(
        tensors: *const *const GgmlTensor,
        data: *mut c_void,
        offsets: *const usize,
        sizes: *const usize,
        data_offsets: *const usize,
        n: usize,
    ) -> (),
    (),
    {
        unsafe {
            transfer_cpu_batch(
                tensors,
                data,
                offsets,
                sizes,
                data_offsets,
                n,
                CpuTransfer::Get,
            )
        }
    }
);
ffi!(
    ggml_backend_tensor_copy(source: *const GgmlTensor, destination: *mut GgmlTensor) -> (),
    (),
    { unsafe { copy_cpu_tensor(source, destination) } }
);
ffi!(
    ggml_backend_tensor_copy_n(
        sources: *const *const GgmlTensor,
        destinations: *const *mut GgmlTensor,
        n: usize,
    ) -> (),
    (),
    {
        if n == 0 {
            return Ok(());
        }
        let sources = unsafe { input_slice(sources, n)? };
        let destinations = unsafe { input_slice(destinations.cast::<*const GgmlTensor>(), n)? };
        // Only layout validation is transactional in native copy_n. Allocation
        // failures in later copies leave earlier copies visible.
        for (&source, &destination) in sources.iter().zip(destinations) {
            check_copy_layout(unsafe { reference(source)? }, unsafe {
                reference(destination)?
            })?;
        }
        unsafe {
            transfer_cpu_groups(destinations, |index| {
                copy_cpu_tensor(sources[index], destinations[index].cast_mut())
            })
        }
    }
);

/// CPU has no asynchronous transfer hooks in the frozen backend. Its async
/// scalar entry points validate allocation and bounds even for zero bytes,
/// synchronize the CPU (a no-op), then perform the ordinary blocking transfer.
/// # Safety
/// The backend and descriptors are live library handles. The foreign pointer
/// contract and transfer_cpu_row's disjoint-copy requirements apply.
unsafe fn transfer_cpu_async_row(
    backend: *mut GgmlBackend,
    tensor: *const GgmlTensor,
    data: *mut c_void,
    offset: usize,
    bytes: usize,
    direction: CpuTransfer,
) -> Result<()> {
    unsafe { reference(backend)? };
    let descriptor = unsafe { reference(tensor)? };
    if descriptor.data.is_null() {
        return Err("CPU async transfer tensor has no allocated payload".into());
    }
    let span = tensor_nbytes(descriptor)?;
    if offset.checked_add(bytes).is_none_or(|end| end > span) {
        return Err("CPU async transfer exceeds its tensor byte span".into());
    }
    // CPU synchronization has no hook; no queued work or backend state exists.
    // Keep the fallible private path so a failed inner transfer is propagated.
    unsafe { transfer_cpu_row(tensor, data, offset, bytes, direction) }
}

/// CPU's null 2D hooks enter the scalar async fallback once per row. Unlike
/// the synchronous 2D API, zero copies validate data but do not select a buffer;
/// zero bytes with nonzero copies still validate every scalar row's bounds.
/// # Safety
/// transfer_cpu_async_row's requirements apply to every row. Ordered payload
/// dependencies may cross rows; descriptor storage never overlaps writes.
unsafe fn transfer_cpu_async_rows(
    backend: *mut GgmlBackend,
    tensor: *const GgmlTensor,
    data: *mut c_void,
    rows: CpuTransferRows,
    direction: CpuTransfer,
) -> Result<()> {
    unsafe { reference(backend)? };
    if unsafe { reference(tensor)? }.data.is_null() {
        return Err("CPU async transfer tensor has no allocated payload".into());
    }
    if rows.copies > crate::MAX_FOREIGN_ELEMENTS {
        return Err("CPU async transfer row count exceeds supported limit".into());
    }
    for row in 0..rows.copies {
        let offset = row
            .checked_mul(rows.tensor_stride)
            .and_then(|stride| rows.offset.checked_add(stride))
            .ok_or("CPU async transfer tensor row offset overflow")?;
        let data_offset = row
            .checked_mul(rows.data_stride)
            .ok_or("CPU async transfer data row offset overflow")?;
        let address = transfer_data_address(data, data_offset, rows.bytes)?;
        unsafe { transfer_cpu_async_row(backend, tensor, address, offset, rows.bytes, direction)? };
    }
    Ok(())
}

ffi!(
    ggml_backend_tensor_set_async(
        backend: *mut GgmlBackend,
        tensor: *mut GgmlTensor,
        data: *const c_void,
        offset: usize,
        bytes: usize,
    ) -> (),
    (),
    {
        unsafe {
            transfer_cpu_async_row(
                backend,
                tensor,
                data.cast_mut(),
                offset,
                bytes,
                CpuTransfer::Set,
            )
        }
    }
);
ffi!(
    ggml_backend_tensor_get_async(
        backend: *mut GgmlBackend,
        tensor: *const GgmlTensor,
        data: *mut c_void,
        offset: usize,
        bytes: usize,
    ) -> (),
    (),
    { unsafe { transfer_cpu_async_row(backend, tensor, data, offset, bytes, CpuTransfer::Get) } }
);
ffi!(
    ggml_backend_tensor_set_2d_async(
        backend: *mut GgmlBackend,
        tensor: *mut GgmlTensor,
        data: *const c_void,
        offset: usize,
        bytes: usize,
        copies: usize,
        tensor_stride: usize,
        data_stride: usize,
    ) -> (),
    (),
    {
        unsafe {
            transfer_cpu_async_rows(
                backend,
                tensor,
                data.cast_mut(),
                CpuTransferRows {
                    offset,
                    bytes,
                    copies,
                    tensor_stride,
                    data_stride,
                },
                CpuTransfer::Set,
            )
        }
    }
);
ffi!(
    ggml_backend_tensor_get_2d_async(
        backend: *mut GgmlBackend,
        tensor: *const GgmlTensor,
        data: *mut c_void,
        offset: usize,
        bytes: usize,
        copies: usize,
        tensor_stride: usize,
        data_stride: usize,
    ) -> (),
    (),
    {
        unsafe {
            transfer_cpu_async_rows(
                backend,
                tensor,
                data,
                CpuTransferRows {
                    offset,
                    bytes,
                    copies,
                    tensor_stride,
                    data_stride,
                },
                CpuTransfer::Get,
            )
        }
    }
);
ffi!(
    ggml_backend_tensor_copy_async(
        source_backend: *mut GgmlBackend,
        destination_backend: *mut GgmlBackend,
        source: *const GgmlTensor,
        destination: *mut GgmlTensor,
    ) -> (),
    (),
    {
        check_copy_layout(unsafe { reference(source)? }, unsafe {
            reference(destination)?
        })?;
        // Frozen self-copy returns before validating either backend or buffer.
        if ptr::eq(source, destination.cast_const()) {
            return Ok(());
        }
        unsafe { reference(destination_backend)? };
        // Neither CPU has queued work. Both synchronize calls still require a
        // live backend, including a zero-byte nonidentity copy.
        unsafe { reference(source_backend)? };
        unsafe { copy_cpu_tensor(source, destination) }
    }
);

#[cfg(test)]
#[path = "ggml_backend_async_tests.rs"]
mod async_transfer_tests;

#[cfg(test)]
mod scheduler_lifetime_tests {
    use super::*;
    use llama_tensor::{DType, OpCode, TensorDesc};

    fn tensor(ne: [usize; 4], data: *mut c_void) -> Box<GgmlTensor> {
        let desc = TensorDesc::contiguous(DType::F32, ne).unwrap();
        Box::new(GgmlTensor {
            type_: 0,
            ne: ne.map(|value| value as i64),
            nb: desc.nb,
            data,
            ..GgmlTensor::default()
        })
    }

    #[test]
    fn reset_and_recompute_preserve_borrowed_tensor_storage() {
        let mut values = [2.0f32, 5.0];
        let mut input = tensor([2, 1, 1, 1], values.as_mut_ptr().cast());
        let mut output = tensor([2, 1, 1, 1], ptr::null_mut());
        output.op = OpCode::MUL.id() as i32;
        output.src[0] = &mut *input;
        output.src[1] = &mut *input;
        let mut graph = GgmlGraph::new(8, false).unwrap();
        let mut backend = GgmlBackend { threads: 1 };
        let mut scheduler = GgmlScheduler::new(&mut backend, 8).unwrap();
        // SAFETY: descriptors, external input and scheduler-owned output remain
        // live and exclusive until all graph execution and snapshots finish.
        unsafe {
            graph.expand(&mut *output).unwrap();
            assert_eq!(
                ggml_backend_sched_graph_compute(&mut *scheduler, &mut graph),
                0
            );
        }
        let owner = Arc::downgrade(&scheduler.buffers[0]);
        let binding = (output.data, output.buffer);
        assert_eq!(
            unsafe { crate::ggml_memory::snapshot(&*output) }
                .unwrap()
                .to_f32()
                .unwrap(),
            [4.0, 25.0]
        );

        unsafe { ggml_backend_sched_reset(&mut *scheduler) };
        // Check ownership before dereferencing a tensor; this regression fails
        // without accessing freed memory on the old reset implementation.
        assert_eq!(owner.strong_count(), 1);
        assert!(scheduler.allocated.is_null());
        assert_eq!((output.data, output.buffer), binding);
        values.copy_from_slice(&[3.0, 4.0]);
        unsafe {
            assert_eq!(
                ggml_backend_sched_graph_compute(&mut *scheduler, &mut graph),
                0
            );
        }
        assert_eq!(scheduler.buffers.len(), 1);
        assert_eq!((output.data, output.buffer), binding);
        assert_eq!(
            unsafe { crate::ggml_memory::snapshot(&*output) }
                .unwrap()
                .to_f32()
                .unwrap(),
            [9.0, 16.0]
        );

        // A freed scheduler is the end of the payload borrow. Do not inspect
        // either tensor's old data or buffer pointers after this point.
        drop(scheduler);
        assert_eq!(owner.strong_count(), 0);
    }

    #[test]
    fn changing_graph_preserves_shared_tensors_and_prior_owners() {
        let mut values = [2.0f32, 5.0];
        let mut input = tensor([2, 1, 1, 1], values.as_mut_ptr().cast());
        let mut squared = tensor([2, 1, 1, 1], ptr::null_mut());
        squared.op = OpCode::MUL.id() as i32;
        squared.src[0] = &mut *input;
        squared.src[1] = &mut *input;
        let mut first = GgmlGraph::new(8, false).unwrap();
        let mut second = GgmlGraph::new(8, false).unwrap();
        let mut root = tensor([2, 1, 1, 1], ptr::null_mut());
        root.op = OpCode::SQRT.id() as i32;
        root.src[0] = &mut *squared;
        let mut backend = GgmlBackend { threads: 1 };
        let mut scheduler = GgmlScheduler::new(&mut backend, 8).unwrap();
        // SAFETY: both graphs share live descriptors and payloads; all access is
        // sequential and the scheduler retains their owned backing allocations.
        unsafe {
            first.expand(&mut *squared).unwrap();
            second.expand(&mut *root).unwrap();
            scheduler.allocate(&mut first).unwrap();
            scheduler.compute(&mut first).unwrap();
        }
        let original_owner = Arc::downgrade(&scheduler.buffers[0]);
        let binding = (squared.data, squared.buffer);
        // The frozen public contract resets between allocated graphs. Reusing
        // its retained buffer does not require touching the old descriptors.
        scheduler.reset();
        assert_eq!(original_owner.strong_count(), 1);
        unsafe { scheduler.allocate(&mut second).unwrap() };
        assert_eq!(original_owner.strong_count(), 1);
        assert_eq!((squared.data, squared.buffer), binding);
        assert_eq!(scheduler.buffers.len(), 2);
        unsafe { scheduler.compute(&mut second).unwrap() };
        assert_eq!(
            unsafe { crate::ggml_memory::snapshot(&*root) }
                .unwrap()
                .to_f32()
                .unwrap(),
            values
        );
        // Returning to the first graph must reuse its existing live binding.
        scheduler.reset();
        unsafe {
            scheduler.allocate(&mut first).unwrap();
            scheduler.compute(&mut first).unwrap();
        }
        assert_eq!(scheduler.buffers.len(), 2);
        assert_eq!(original_owner.strong_count(), 1);
    }

    #[test]
    fn retained_storage_limit_rejects_growth_before_binding_or_reset() {
        let mut small = tensor([1; 4], ptr::null_mut());
        let mut first = GgmlGraph::new(8, false).unwrap();
        first.leaves.push(&mut *small);
        let mut oversized = tensor([MAX_GRAPH_BYTES / 4, 1, 1, 1], ptr::null_mut());
        let mut second = GgmlGraph::new(8, false).unwrap();
        second.leaves.push(&mut *oversized);
        let mut backend = GgmlBackend { threads: 1 };
        let mut scheduler = GgmlScheduler::new(&mut backend, 8).unwrap();
        // SAFETY: descriptors stay live and exclusive. The second graph is only
        // measured: its allocation would exceed the cumulative retained limit.
        unsafe { scheduler.allocate(&mut first).unwrap() };
        let owner = Arc::downgrade(&scheduler.buffers[0]);
        let binding = (small.data, small.buffer);
        let allocated = scheduler.allocated;
        let error = unsafe { scheduler.allocate(&mut second) }.unwrap_err();
        assert_eq!(
            error,
            "CPU scheduler retained storage exceeds its byte limit"
        );
        assert_eq!(scheduler.allocated, allocated);
        assert_eq!(scheduler.buffers.len(), 1);
        assert_eq!(owner.strong_count(), 1);
        assert_eq!((small.data, small.buffer), binding);
        assert!(oversized.data.is_null());
        assert!(oversized.buffer.is_null());
    }
}
