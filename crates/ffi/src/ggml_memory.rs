//! Checked payload access used by the C graph adapter and optimizer owners.
//! Arithmetic stays in llama-tensor. Public buffers use the same CpuBuffer
//! owner as retained model tensors, without a second allocation registry.

use crate::ggml_context::GgmlContext;
use crate::ggml_storage::{
    CpuBuffer, align_offset, tensor_buffer, tensor_get, tensor_nbytes, tensor_set,
};
use crate::{GgmlTensor, Result, reference, reference_mut};
use llama_tensor::{Tensor, TensorDesc};
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::ops::Range;
use std::ptr;
use std::sync::Arc;

pub(crate) const MAX_GRAPH_BYTES: usize = 2 * 1024 * 1024 * 1024;

pub(crate) fn descriptor(tensor: &GgmlTensor) -> Result<TensorDesc> {
    let mut shape = [0; 4];
    for (out, value) in shape.iter_mut().zip(tensor.ne) {
        *out = usize::try_from(value).map_err(|_| "negative tensor extent")?;
    }
    TensorDesc::with_strides(crate::ggml_context::dtype(tensor.type_)?, shape, tensor.nb)
        .map_err(|error| error.to_string())
}

pub(crate) fn zeros(bytes: usize) -> Result<Vec<u8>> {
    if bytes > MAX_GRAPH_BYTES {
        return Err("GGML graph payload exceeds the supported byte limit".into());
    }
    let mut result = Vec::new();
    result
        .try_reserve_exact(bytes)
        .map_err(|_| "GGML payload allocation failed")?;
    result.resize(bytes, 0);
    Ok(result)
}

/// # Safety
/// The descriptor and its declared payload are live; there are no concurrent
/// writers. A bufferless tensor borrows a caller or context-owned allocation.
pub(crate) unsafe fn read(tensor: &GgmlTensor, offset: usize, output: &mut [u8]) -> Result<()> {
    let span = tensor_nbytes(tensor)?;
    if offset
        .checked_add(output.len())
        .is_none_or(|end| end > span)
    {
        return Err("tensor read exceeds its storage span".into());
    }
    if output.is_empty() {
        return Ok(());
    }
    if !tensor.buffer.is_null()
        || !tensor.view_src.is_null() && unsafe { !reference(tensor.view_src)?.buffer.is_null() }
    {
        return unsafe { tensor_get(tensor, offset, output) };
    }
    if tensor.data.is_null() {
        return Err("tensor input has no allocated payload".into());
    }
    // SAFETY: complete foreign payload is promised; bounds checked above.
    unsafe {
        ptr::copy_nonoverlapping(
            tensor.data.cast::<u8>().add(offset),
            output.as_mut_ptr(),
            output.len(),
        )
    };
    Ok(())
}

/// # Safety
/// The descriptor and its declared exclusive payload are live. Source bytes
/// are disjoint, and no callback or other thread accesses the destination.
pub(crate) unsafe fn write(tensor: &GgmlTensor, offset: usize, input: &[u8]) -> Result<()> {
    let span = tensor_nbytes(tensor)?;
    if offset.checked_add(input.len()).is_none_or(|end| end > span) {
        return Err("tensor write exceeds its storage span".into());
    }
    if input.is_empty() {
        return Ok(());
    }
    if !tensor.buffer.is_null()
        || !tensor.view_src.is_null() && unsafe { !reference(tensor.view_src)?.buffer.is_null() }
    {
        return unsafe { tensor_set(tensor, offset, input) };
    }
    if tensor.data.is_null() {
        return Err("tensor output has no allocated payload".into());
    }
    // SAFETY: complete exclusive foreign payload is promised; bounds checked.
    unsafe {
        ptr::copy_nonoverlapping(
            input.as_ptr(),
            tensor.data.cast::<u8>().add(offset),
            input.len(),
        )
    };
    Ok(())
}

/// # Safety
/// Foreign descriptor/payload lifetime and read synchronization apply.
pub(crate) unsafe fn snapshot(pointer: *const GgmlTensor) -> Result<Tensor> {
    let tensor = unsafe { reference(pointer)? };
    let desc = descriptor(tensor)?;
    let mut bytes = zeros(desc.byte_span().map_err(|error| error.to_string())?)?;
    unsafe { read(tensor, 0, &mut bytes)? };
    Tensor::from_bytes(desc, bytes).map_err(|error| error.to_string())
}

/// # Safety
/// Tensor and view source are live, exclusively accessible descriptors, and the
/// source buffer owner outlives every use of the initialized view.
pub(crate) unsafe fn initialize_view(pointer: *mut GgmlTensor) -> Result<()> {
    let value = unsafe { *reference(pointer)? };
    if value.view_src.is_null() || !value.buffer.is_null() {
        return Err("tensor is not an uninitialized backend view".into());
    }
    let source = unsafe { *reference(value.view_src)? };
    if source.buffer.is_null() || source.data.is_null() {
        return Err("GGML view source has no backend allocation".into());
    }
    let bytes = tensor_nbytes(&value)?;
    let source_bytes = tensor_nbytes(&source)?;
    if bytes > 0
        && value
            .view_offs
            .checked_add(bytes)
            .is_none_or(|end| end > source_bytes)
    {
        return Err("GGML view exceeds its source payload".into());
    }
    (source.data as usize)
        .checked_add(value.view_offs)
        .ok_or("GGML view address overflow")?;
    let target = unsafe { reference_mut(pointer)? };
    target.buffer = source.buffer;
    target.data = source
        .data
        .cast::<u8>()
        .wrapping_add(value.view_offs)
        .cast();
    Ok(())
}

/// Original CPU allocation plan: skip already allocated tensors and views,
/// align each new payload to 32 bytes, and return null if no bytes are needed.
/// # Safety
/// All descriptors and view dependencies are live and exclusively accessible.
pub(crate) unsafe fn allocate_tensors(
    tensors: &[*mut GgmlTensor],
) -> Result<Option<Arc<CpuBuffer>>> {
    unsafe { allocate_tensors_inner(tensors, false) }
}

/// The scheduler's gallocr accepts views of ordinary context-owned payloads.
/// The public buffer-list allocator has a different view-initialization path.
/// # Safety
/// Graph descriptors, view sources and their allocations are live/exclusive.
pub(crate) unsafe fn allocate_graph_tensors(
    tensors: &[*mut GgmlTensor],
) -> Result<Option<Arc<CpuBuffer>>> {
    unsafe { allocate_tensors_inner(tensors, true) }
}

struct TensorBindingSnapshot {
    tensor: *mut GgmlTensor,
    data: *mut c_void,
    buffer: *mut c_void,
}

struct TensorBindingRollback {
    originals: Vec<TensorBindingSnapshot>,
}

impl Drop for TensorBindingRollback {
    fn drop(&mut self) {
        for original in &self.originals {
            // SAFETY: allocation requires live, exclusive descriptors. The
            // guard drops before the new buffer owner on errors and unwinding.
            unsafe {
                (*original.tensor).data = original.data;
                (*original.tensor).buffer = original.buffer;
            }
        }
    }
}

unsafe fn allocate_tensors_inner(
    tensors: &[*mut GgmlTensor],
    graph: bool,
) -> Result<Option<Arc<CpuBuffer>>> {
    let mut bytes = 0usize;
    for &pointer in tensors {
        let value = unsafe { reference(pointer)? };
        if value.data.is_null() && value.view_src.is_null() {
            bytes = bytes
                .checked_add(align_offset(tensor_nbytes(value)?)?)
                .ok_or("CPU tensor allocation overflow")?;
        }
    }
    if bytes == 0 && !graph {
        return Ok(None);
    }
    let owner = if bytes == 0 {
        None
    } else {
        Some(CpuBuffer::allocate(bytes, MAX_GRAPH_BYTES)?)
    };
    // Capture every binding before publishing any new pointer. Keep this guard
    // after `owner` so rollback runs before the allocation is released.
    let mut rollback = TensorBindingRollback {
        originals: Vec::new(),
    };
    rollback
        .originals
        .try_reserve_exact(tensors.len())
        .map_err(|_| "CPU tensor binding rollback allocation failed")?;
    for &pointer in tensors {
        let value = unsafe { reference(pointer)? };
        rollback.originals.push(TensorBindingSnapshot {
            tensor: pointer,
            data: value.data,
            buffer: value.buffer,
        });
    }
    let mut offset = 0;
    for &pointer in tensors {
        let value = unsafe { *reference(pointer)? };
        if value.data.is_null() && value.view_src.is_null() {
            if let Some(owner) = &owner {
                CpuBuffer::bind_tensor(owner, unsafe { reference_mut(pointer)? }, offset)?;
            }
            offset += align_offset(tensor_nbytes(&value)?)?;
        } else if !value.view_src.is_null() && value.buffer.is_null() {
            let source = unsafe { reference(value.view_src)? };
            if graph && source.buffer.is_null() {
                continue;
            }
            unsafe { initialize_view(pointer)? };
        }
    }
    rollback.originals.clear();
    Ok(owner)
}

/// # Safety
/// Context and all its live tensors are exclusive; it must be no-alloc.
pub(crate) unsafe fn allocate_context(context: &mut GgmlContext) -> Result<Option<Arc<CpuBuffer>>> {
    if !context.no_alloc() {
        return Err("backend allocation requires a no-alloc context".into());
    }
    unsafe { allocate_tensors(context.tensors()) }
}

/// Initialized or changed intervals in a shadow allocation. An addressless
/// temporary starts with no initialized bytes; reserving its storage never
/// manufactures an input value for an operation.
#[derive(Default)]
struct ByteRanges(Vec<Range<usize>>);

impl ByteRanges {
    fn contains(&self, range: &Range<usize>) -> bool {
        if range.is_empty() {
            return true;
        }
        let index = self.0.partition_point(|old| old.end <= range.start);
        self.0
            .get(index)
            .is_some_and(|old| old.start <= range.start && range.end <= old.end)
    }

    fn insert(&mut self, mut range: Range<usize>) -> Result<()> {
        if range.is_empty() {
            return Ok(());
        }
        let first = self.0.partition_point(|old| old.end < range.start);
        let mut last = first;
        while let Some(old) = self.0.get(last).filter(|old| old.start <= range.end) {
            range.start = range.start.min(old.start);
            range.end = range.end.max(old.end);
            last += 1;
        }
        if first == last {
            if self.0.len() >= crate::MAX_FOREIGN_ELEMENTS {
                return Err("graph shadow interval limit exceeded".into());
            }
            self.0
                .try_reserve(1)
                .map_err(|_| "graph shadow interval allocation failed")?;
            self.0.insert(first, range);
        } else {
            self.0[first] = range;
            self.0.drain(first + 1..last);
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct ShadowBinding {
    storage: usize,
    offset: usize,
    desc: TensorDesc,
}

struct ForeignSpan {
    tensor: GgmlTensor,
    range: Range<usize>,
}

struct ShadowStorage {
    size: usize,
    bytes: Option<Vec<u8>>,
    initialized: ByteRanges,
    changed: ByteRanges,
    foreign: Vec<ForeignSpan>,
}

/// Storage identity is independent of graph dependencies. Canonical views and
/// overlapping caller allocations share one shadow, including when a view was
/// visited before a later writer. No metadata descriptor is changed here.
pub(crate) struct GraphMemory {
    bindings: HashMap<usize, ShadowBinding>,
    storage: Vec<ShadowStorage>,
}

fn logical_ranges(
    desc: TensorDesc,
    mut visit: impl FnMut(usize, usize, usize) -> Result<()>,
) -> Result<()> {
    let elements = desc.elements().map_err(|error| error.to_string())?;
    if elements == 0 {
        return Ok(());
    }
    let width = desc.dtype.type_size();
    let blocks = desc.ne[0] / desc.dtype.block_size();
    let packed = (elements / desc.dtype.block_size())
        .checked_mul(width)
        .ok_or("graph logical payload size overflow")?;
    if desc.is_contiguous() {
        return visit(0, packed, 0);
    }
    let mut cursor = 0;
    for i3 in 0..desc.ne[3] {
        for i2 in 0..desc.ne[2] {
            for i1 in 0..desc.ne[1] {
                let row = i3 * desc.nb[3] + i2 * desc.nb[2] + i1 * desc.nb[1];
                if desc.nb[0] == width {
                    let bytes = blocks * width;
                    visit(row, bytes, cursor)?;
                    cursor += bytes;
                } else {
                    for i0 in 0..blocks {
                        visit(row + i0 * desc.nb[0], width, cursor)?;
                        cursor += width;
                    }
                }
            }
        }
    }
    Ok(())
}

unsafe fn storage_root(mut pointer: *mut GgmlTensor) -> Result<(*mut GgmlTensor, usize)> {
    let mut seen = HashSet::new();
    let mut offset = 0usize;
    loop {
        if !seen.insert(pointer as usize) {
            return Err("cyclic GGML storage view".into());
        }
        if seen.len() > crate::MAX_FOREIGN_ELEMENTS {
            return Err("GGML storage view depth limit exceeded".into());
        }
        let tensor = unsafe { reference(pointer)? };
        if tensor.view_src.is_null() {
            return Ok((pointer, offset));
        }
        offset = offset
            .checked_add(tensor.view_offs)
            .ok_or("GGML storage view offset overflow")?;
        pointer = tensor.view_src;
    }
}

/// Validate a complete write before any foreign byte is changed. The eventual
/// copy uses this checked address and cannot fail after publication begins.
unsafe fn publication_address(tensor: &GgmlTensor, offset: usize, bytes: usize) -> Result<*mut u8> {
    let span = tensor_nbytes(tensor)?;
    if offset.checked_add(bytes).is_none_or(|end| end > span) || span > isize::MAX as usize {
        return Err("graph publication exceeds its tensor storage".into());
    }
    if tensor.data.is_null() {
        return Err("graph publication has no foreign allocation".into());
    }
    (tensor.data as usize)
        .checked_add(span)
        .ok_or("graph publication address overflow")?;
    if !tensor.buffer.is_null() {
        let owner = unsafe { tensor_buffer(tensor)? };
        let begin = (tensor.data as usize)
            .checked_sub(owner.data() as usize)
            .ok_or("graph publication precedes its CPU buffer")?;
        if begin.checked_add(span).is_none_or(|end| end > owner.len()) {
            return Err("graph publication exceeds its CPU buffer".into());
        }
    }
    Ok(tensor.data.cast::<u8>().wrapping_add(offset))
}

impl GraphMemory {
    /// # Safety
    /// Descriptors, canonical view sources and all real payloads stay live and
    /// exclusive until publication finishes. No callback runs in that interval.
    pub(crate) unsafe fn new(tensors: &[*mut GgmlTensor]) -> Result<Self> {
        let mut roots: Vec<GgmlTensor> = Vec::new();
        let mut root_indices = HashMap::new();
        let mut requests = Vec::new();
        for &pointer in tensors {
            let tensor = unsafe { reference(pointer)? };
            let desc = descriptor(tensor)?;
            let (root, offset) = unsafe { storage_root(pointer)? };
            let base = unsafe { *reference(root)? };
            let root_span = tensor_nbytes(&base)?;
            let span = desc.byte_span().map_err(|error| error.to_string())?;
            if tensor.type_ != base.type_
                || span > 0 && offset.checked_add(span).is_none_or(|end| end > root_span)
            {
                return Err("graph view exceeds its canonical storage".into());
            }
            if !tensor.data.is_null() {
                let expected = (base.data as usize)
                    .checked_add(offset)
                    .ok_or("graph view address overflow")?;
                if base.data.is_null() || tensor.data as usize != expected {
                    return Err("graph view data differs from its canonical storage".into());
                }
            }
            let index = match root_indices.get(&(root as usize)).copied() {
                Some(index) => index,
                None => {
                    let index = roots.len();
                    roots.push(base);
                    root_indices.insert(root as usize, index);
                    index
                }
            };
            requests.push((pointer as usize, index, offset, desc));
        }

        let mut locations = vec![(0usize, 0usize); roots.len()];
        let mut physical = Vec::new();
        let mut storage = Vec::new();
        let mut total = 0usize;
        for (index, root) in roots.iter().enumerate() {
            let size = tensor_nbytes(root)?;
            if !root.data.is_null() && size > 0 {
                let begin = root.data as usize;
                let end = begin
                    .checked_add(size)
                    .ok_or("graph storage address overflow")?;
                physical.push((begin, end, index));
            } else {
                total = total
                    .checked_add(size)
                    .ok_or("graph shadow size overflow")?;
                if total > MAX_GRAPH_BYTES {
                    return Err("graph shadow storage exceeds its byte limit".into());
                }
                locations[index] = (storage.len(), 0);
                storage.push(ShadowStorage {
                    size,
                    bytes: None,
                    initialized: ByteRanges::default(),
                    changed: ByteRanges::default(),
                    foreign: Vec::new(),
                });
            }
        }
        physical.sort_unstable_by_key(|entry| entry.0);
        let mut first = 0;
        while first < physical.len() {
            let begin = physical[first].0;
            let mut end = physical[first].1;
            let mut last = first + 1;
            while last < physical.len() && physical[last].0 < end {
                end = end.max(physical[last].1);
                last += 1;
            }
            let size = end - begin;
            total = total
                .checked_add(size)
                .ok_or("graph shadow size overflow")?;
            if total > MAX_GRAPH_BYTES {
                return Err("graph shadow storage exceeds its byte limit".into());
            }
            let mut bytes = zeros(size)?;
            let mut foreign = Vec::new();
            for &(start, stop, index) in &physical[first..last] {
                let range = start - begin..stop - begin;
                unsafe { read(&roots[index], 0, &mut bytes[range.clone()])? };
                locations[index] = (storage.len(), range.start);
                foreign.push(ForeignSpan {
                    tensor: roots[index],
                    range,
                });
            }
            let mut initialized = ByteRanges::default();
            initialized.insert(0..size)?;
            storage.push(ShadowStorage {
                size,
                bytes: Some(bytes),
                initialized,
                changed: ByteRanges::default(),
                foreign,
            });
            first = last;
        }
        let mut bindings = HashMap::new();
        for (pointer, root, offset, desc) in requests {
            let (storage, base) = locations[root];
            let offset = base
                .checked_add(offset)
                .ok_or("graph shadow offset overflow")?;
            bindings.insert(
                pointer,
                ShadowBinding {
                    storage,
                    offset,
                    desc,
                },
            );
        }
        Ok(Self { bindings, storage })
    }

    fn binding(&self, pointer: *const GgmlTensor) -> Result<ShadowBinding> {
        self.bindings
            .get(&(pointer as usize))
            .copied()
            .ok_or_else(|| "graph tensor is absent from its storage plan".into())
    }

    /// The contribution's signed byte offset relative to the base, only when
    /// their actual canonical spans overlap. Independent descriptors that
    /// overlap physically were already merged into the same owned storage.
    pub(crate) fn overlap_offset(
        &self,
        base: *const GgmlTensor,
        contribution: *const GgmlTensor,
    ) -> Result<Option<i64>> {
        let a = self.binding(base)?;
        let b = self.binding(contribution)?;
        let a_size = a.desc.byte_span().map_err(|error| error.to_string())?;
        let b_size = b.desc.byte_span().map_err(|error| error.to_string())?;
        let a_end = a.offset.checked_add(a_size).ok_or("base extent overflow")?;
        let b_end = b
            .offset
            .checked_add(b_size)
            .ok_or("contribution extent overflow")?;
        if a.storage != b.storage
            || a_size == 0
            || b_size == 0
            || a.offset >= b_end
            || b.offset >= a_end
        {
            return Ok(None);
        }
        let a_offset = i64::try_from(a.offset).map_err(|_| "base offset exceeds I64")?;
        let b_offset = i64::try_from(b.offset).map_err(|_| "contribution offset exceeds I64")?;
        Ok(Some(b_offset - a_offset))
    }

    pub(crate) fn snapshot(&self, pointer: *const GgmlTensor) -> Result<Tensor> {
        let binding = self.binding(pointer)?;
        let size = binding
            .desc
            .byte_span()
            .map_err(|error| error.to_string())?;
        if size == 0 {
            return Tensor::from_bytes(binding.desc, Vec::new()).map_err(|error| error.to_string());
        }
        let range = binding.offset
            ..binding
                .offset
                .checked_add(size)
                .ok_or("graph snapshot extent overflow")?;
        let storage = &self.storage[binding.storage];
        if !storage.initialized.contains(&range) {
            return Err("graph input contains uninitialized transient bytes".into());
        }
        let source = storage
            .bytes
            .as_ref()
            .ok_or("graph input has no computed or allocated payload")?;
        let mut bytes = zeros(size)?;
        bytes.copy_from_slice(
            source
                .get(range)
                .ok_or("graph snapshot exceeds its storage")?,
        );
        Tensor::from_bytes(binding.desc, bytes).map_err(|error| error.to_string())
    }

    pub(crate) fn store(&mut self, pointer: *const GgmlTensor, value: &Tensor) -> Result<()> {
        let binding = self.binding(pointer)?;
        if binding.desc.dtype != value.dtype() || binding.desc.ne != value.shape() {
            return Err("computed output differs from its public metadata".into());
        }
        let packed = value.to_bytes().map_err(|error| error.to_string())?;
        self.store_packed(binding, binding.desc, &packed)
    }

    /// Sort kernels address every row through row*nb[1], including dimensions
    /// two and three. Preserve those destination addresses and existing gaps.
    pub(crate) fn store_flat_rows(
        &mut self,
        pointer: *const GgmlTensor,
        value: &Tensor,
    ) -> Result<()> {
        let binding = self.binding(pointer)?;
        if binding.desc.dtype != value.dtype() || binding.desc.ne != value.shape() {
            return Err("computed row output differs from its public metadata".into());
        }
        let rows = binding.desc.ne[1]
            .checked_mul(binding.desc.ne[2])
            .and_then(|n| n.checked_mul(binding.desc.ne[3]))
            .ok_or("graph row count overflow")?;
        let layout = TensorDesc::with_strides(
            binding.desc.dtype,
            [binding.desc.ne[0], rows, 1, 1],
            [binding.desc.dtype.type_size(), binding.desc.nb[1], 0, 0],
        )
        .map_err(|error| error.to_string())?;
        if layout.byte_span().map_err(|error| error.to_string())?
            > binding
                .desc
                .byte_span()
                .map_err(|error| error.to_string())?
        {
            return Err("flattened graph rows exceed their tensor storage".into());
        }
        let packed = value.to_bytes().map_err(|error| error.to_string())?;
        self.store_packed(binding, layout, &packed)
    }

    /// Read a scalar's current bytes without hiding prior aliased writes behind
    /// an immutable tensor snapshot. Both binding and initialization are checked.
    pub(crate) fn read_live<const N: usize>(
        &self,
        pointer: *const GgmlTensor,
        offset: usize,
    ) -> Result<[u8; N]> {
        let binding = self.binding(pointer)?;
        let local_end = offset
            .checked_add(N)
            .ok_or("graph live read extent overflow")?;
        if local_end
            > binding
                .desc
                .byte_span()
                .map_err(|error| error.to_string())?
        {
            return Err("graph live read exceeds its tensor storage".into());
        }
        let start = binding
            .offset
            .checked_add(offset)
            .ok_or("graph live read offset overflow")?;
        let end = start
            .checked_add(N)
            .ok_or("graph live read extent overflow")?;
        let storage = &self.storage[binding.storage];
        if !storage.initialized.contains(&(start..end)) {
            return Err("graph live read contains uninitialized transient bytes".into());
        }
        let source = storage
            .bytes
            .as_ref()
            .ok_or("graph live read has no payload")?
            .get(start..end)
            .ok_or("graph live read exceeds its canonical storage")?;
        let mut result = [0; N];
        result.copy_from_slice(source);
        Ok(result)
    }

    /// Write an already owned scalar/row into canonical shadow storage. No
    /// foreign writes occur until the complete graph has passed publication.
    pub(crate) fn write_live(
        &mut self,
        pointer: *const GgmlTensor,
        offset: usize,
        bytes: &[u8],
    ) -> Result<()> {
        let binding = self.binding(pointer)?;
        let local_end = offset
            .checked_add(bytes.len())
            .ok_or("graph live write extent overflow")?;
        if local_end
            > binding
                .desc
                .byte_span()
                .map_err(|error| error.to_string())?
        {
            return Err("graph live write exceeds its tensor storage".into());
        }
        if bytes.is_empty() {
            return Ok(());
        }
        let start = binding
            .offset
            .checked_add(offset)
            .ok_or("graph live write offset overflow")?;
        let end = start
            .checked_add(bytes.len())
            .ok_or("graph live write extent overflow")?;
        let storage = &mut self.storage[binding.storage];
        if end > storage.size {
            return Err("graph live write exceeds its canonical storage".into());
        }
        if storage.bytes.is_none() {
            storage.bytes = Some(zeros(storage.size)?);
        }
        storage.bytes.as_mut().expect("allocated live-write shadow")[start..end]
            .copy_from_slice(bytes);
        storage.initialized.insert(start..end)?;
        storage.changed.insert(start..end)
    }

    /// Execute one source-kernel copy in canonical owned shadow storage.
    /// Global input/output aliases remain live across calls. CONCAT's individual
    /// memcpy precondition is checked here; REPEAT's one-scalar assignment may
    /// alias. No foreign pointers are dereferenced or published by this method.
    pub(crate) fn copy_live(
        &mut self,
        destination: *const GgmlTensor,
        source: *const GgmlTensor,
        operation: llama_tensor::SequenceCopy,
    ) -> Result<()> {
        let input = self.binding(source)?;
        let output = self.binding(destination)?;
        let range = |binding: ShadowBinding, offset: usize| -> Result<Range<usize>> {
            let local_end = offset
                .checked_add(operation.bytes)
                .ok_or("graph live copy extent overflow")?;
            if local_end
                > binding
                    .desc
                    .byte_span()
                    .map_err(|error| error.to_string())?
            {
                return Err("graph live copy exceeds its tensor storage".into());
            }
            let start = binding
                .offset
                .checked_add(offset)
                .ok_or("graph live copy offset overflow")?;
            let end = start
                .checked_add(operation.bytes)
                .ok_or("graph live copy extent overflow")?;
            if end > self.storage[binding.storage].size {
                return Err("graph live copy exceeds its canonical storage".into());
            }
            Ok(start..end)
        };
        let from = range(input, operation.source_offset)?;
        let to = range(output, operation.destination_offset)?;
        if operation.bytes == 0 {
            return Ok(());
        }
        if operation.kind == llama_tensor::SequenceCopyKind::Nonoverlapping
            && input.storage == output.storage
            && from.start < to.end
            && to.start < from.end
        {
            return Err("individual memcpy source and destination ranges overlap".into());
        }
        let source_storage = &self.storage[input.storage];
        if !source_storage.initialized.contains(&from) || source_storage.bytes.is_none() {
            return Err("graph live copy reads uninitialized transient bytes".into());
        }
        if self.storage[output.storage].bytes.is_none() {
            self.storage[output.storage].bytes = Some(zeros(self.storage[output.storage].size)?);
        }
        if input.storage == output.storage {
            // One scalar is read before it is written; later calls observe
            // that write. CONCAT reaches here only for disjoint copy ranges.
            self.storage[output.storage]
                .bytes
                .as_mut()
                .expect("allocated shadow")
                .copy_within(from, to.start);
        } else {
            let (source_storage, destination_storage) = if input.storage < output.storage {
                let (before, after) = self.storage.split_at_mut(output.storage);
                (&before[input.storage], &mut after[0])
            } else {
                let (before, after) = self.storage.split_at_mut(input.storage);
                (&after[0], &mut before[output.storage])
            };
            destination_storage
                .bytes
                .as_mut()
                .expect("allocated shadow")[to.clone()]
            .copy_from_slice(&source_storage.bytes.as_ref().expect("initialized source")[from]);
        }
        let storage = &mut self.storage[output.storage];
        storage.initialized.insert(to.clone())?;
        storage.changed.insert(to)
    }

    /// Read, transform and write one scalar in canonical shadow storage. Later
    /// scalar calls observe earlier writes through every overlapping binding.
    /// This does not create a foreign mutable reference or publish any payload.
    pub(crate) fn map_activation_live(
        &mut self,
        destination: *const GgmlTensor,
        source: *const GgmlTensor,
        source_offset: usize,
        destination_offset: usize,
        destination_kind: llama_quant::DType,
        operation: impl FnOnce(f32) -> f32,
    ) -> Result<()> {
        use llama_quant::DType;
        let input = self.binding(source)?;
        let output = self.binding(destination)?;
        let range = |binding: ShadowBinding, offset: usize, kind: DType| -> Result<Range<usize>> {
            if !matches!(kind, DType::F32 | DType::F16 | DType::BF16) {
                return Err("activation scalar has an unsupported storage type".into());
            }
            let width = kind.type_size();
            let local_end = offset
                .checked_add(width)
                .ok_or("activation scalar extent overflow")?;
            if local_end
                > binding
                    .desc
                    .byte_span()
                    .map_err(|error| error.to_string())?
            {
                return Err("activation scalar exceeds its tensor storage".into());
            }
            let start = binding
                .offset
                .checked_add(offset)
                .ok_or("activation scalar offset overflow")?;
            let end = start
                .checked_add(width)
                .ok_or("activation canonical extent overflow")?;
            if end > self.storage[binding.storage].size {
                return Err("activation scalar exceeds its canonical storage".into());
            }
            Ok(start..end)
        };
        let from = range(input, source_offset, input.desc.dtype)?;
        let to = range(output, destination_offset, destination_kind)?;
        let storage = &self.storage[input.storage];
        if !storage.initialized.contains(&from) {
            return Err("activation reads uninitialized transient bytes".into());
        }
        let bytes = storage
            .bytes
            .as_ref()
            .ok_or("activation input has no computed or allocated payload")?
            .get(from)
            .ok_or("activation source exceeds its storage")?;
        let value = match input.desc.dtype {
            DType::F32 => f32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            DType::F16 => {
                crate::ggml_conversions::ggml_fp16_to_fp32(u16::from_ne_bytes([bytes[0], bytes[1]]))
            }
            DType::BF16 => llama_quant::bf16_to_f32(u16::from_ne_bytes([bytes[0], bytes[1]])),
            _ => unreachable!("scalar range validated the storage type"),
        };
        let value = operation(value);
        let mut encoded = [0; 4];
        match destination_kind {
            DType::F32 => encoded = value.to_ne_bytes(),
            DType::F16 => encoded[..2]
                .copy_from_slice(&crate::ggml_conversions::ggml_fp32_to_fp16(value).to_ne_bytes()),
            DType::BF16 => {
                encoded[..2].copy_from_slice(&llama_quant::f32_to_bf16(value).to_ne_bytes())
            }
            _ => unreachable!("scalar range validated the storage type"),
        }
        let storage = &mut self.storage[output.storage];
        if storage.bytes.is_none() {
            storage.bytes = Some(zeros(storage.size)?);
        }
        storage.bytes.as_mut().expect("allocated activation shadow")[to.clone()]
            .copy_from_slice(&encoded[..to.len()]);
        storage.initialized.insert(to.clone())?;
        storage.changed.insert(to)
    }

    /// ARANGE writes a flat float array even when a caller reshapes its public
    /// descriptor. The count and complete linear destination span are checked;
    /// higher-dimensional strides are not used by the original kernel.
    pub(crate) fn store_contiguous(
        &mut self,
        pointer: *const GgmlTensor,
        value: &Tensor,
    ) -> Result<()> {
        let binding = self.binding(pointer)?;
        let count = binding.desc.elements().map_err(|error| error.to_string())?;
        if binding.desc.dtype != value.dtype()
            || count != value.desc().elements().map_err(|error| error.to_string())?
        {
            return Err("computed flat output differs from its public metadata".into());
        }
        let layout = TensorDesc::contiguous(binding.desc.dtype, [count, 1, 1, 1])
            .map_err(|error| error.to_string())?;
        if layout.byte_span().map_err(|error| error.to_string())?
            > binding
                .desc
                .byte_span()
                .map_err(|error| error.to_string())?
        {
            return Err("flat graph output exceeds its tensor storage".into());
        }
        let packed = value.to_bytes().map_err(|error| error.to_string())?;
        self.store_packed(binding, layout, &packed)
    }

    /// Apply one original zero-fill to current canonical shadow bytes. Later
    /// scalar copies observe the write, including across aliased descriptors.
    pub(crate) fn clear_live(
        &mut self,
        pointer: *const GgmlTensor,
        offset: usize,
        bytes: usize,
    ) -> Result<()> {
        let binding = self.binding(pointer)?;
        let end = offset
            .checked_add(bytes)
            .ok_or("graph zero-fill extent overflow")?;
        if end
            > binding
                .desc
                .byte_span()
                .map_err(|error| error.to_string())?
        {
            return Err("graph zero-fill exceeds its tensor storage".into());
        }
        if bytes == 0 {
            return Ok(());
        }
        let start = binding
            .offset
            .checked_add(offset)
            .ok_or("graph zero-fill offset overflow")?;
        let end = start
            .checked_add(bytes)
            .ok_or("graph zero-fill extent overflow")?;
        let storage = &mut self.storage[binding.storage];
        if end > storage.size {
            return Err("graph zero-fill exceeds its canonical storage".into());
        }
        if storage.bytes.is_none() {
            storage.bytes = Some(zeros(storage.size)?);
        }
        storage.bytes.as_mut().expect("allocated zero-fill shadow")[start..end].fill(0);
        storage.initialized.insert(start..end)?;
        storage.changed.insert(start..end)
    }

    /// Native optimizer kernels index all state buffers with the weight layout.
    /// A moment's own descriptor may contain different padding; read the actual
    /// returned bytes at the kernel's offsets before copying those same offsets.
    pub(crate) fn store_optimizer(
        &mut self,
        pointer: *const GgmlTensor,
        value: &Tensor,
        layout: TensorDesc,
    ) -> Result<()> {
        let binding = self.binding(pointer)?;
        if binding.desc.dtype != value.dtype()
            || binding.desc.ne != value.shape()
            || layout.dtype != value.dtype()
            || layout.ne != value.shape()
        {
            return Err("optimizer output differs from its public metadata".into());
        }
        let projected = value.view(layout, 0).map_err(|error| error.to_string())?;
        let packed = projected.to_bytes().map_err(|error| error.to_string())?;
        self.store_packed(binding, layout, &packed)
    }

    fn store_packed(
        &mut self,
        binding: ShadowBinding,
        layout: TensorDesc,
        packed: &[u8],
    ) -> Result<()> {
        let storage = &mut self.storage[binding.storage];
        if storage.bytes.is_none() {
            storage.bytes = Some(zeros(storage.size)?);
        }
        logical_ranges(layout, |offset, bytes, cursor| {
            let start = binding
                .offset
                .checked_add(offset)
                .ok_or("graph write offset overflow")?;
            let end = start
                .checked_add(bytes)
                .ok_or("graph write extent overflow")?;
            let input = packed
                .get(cursor..cursor + bytes)
                .ok_or("computed payload is shorter than its logical shape")?;
            storage
                .bytes
                .as_mut()
                .expect("allocated shadow")
                .get_mut(start..end)
                .ok_or("graph write exceeds its canonical storage")?
                .copy_from_slice(input);
            storage.initialized.insert(start..end)?;
            storage.changed.insert(start..end)
        })
    }

    /// The existing immutable optimizer kernels reject overlapping inputs. Do
    /// not hide a physical alias by taking separate owned input snapshots.
    pub(crate) fn require_disjoint(&self, pointers: &[*mut GgmlTensor]) -> Result<()> {
        for (index, &pointer) in pointers.iter().enumerate() {
            let a = self.binding(pointer)?;
            let a_size = a.desc.byte_span().map_err(|error| error.to_string())?;
            for &other in &pointers[index + 1..] {
                let b = self.binding(other)?;
                let b_size = b.desc.byte_span().map_err(|error| error.to_string())?;
                if a.storage == b.storage
                    && a_size > 0
                    && b_size > 0
                    && a.offset < b.offset + b_size
                    && b.offset < a.offset + a_size
                {
                    return Err("overlapping optimizer input buffers".into());
                }
            }
        }
        Ok(())
    }

    /// # Safety
    /// The original live/exclusive foreign-storage contract still holds. Every
    /// destination and copy extent is checked before the first write; no fallible
    /// operation or allocation remains once publication starts.
    pub(crate) unsafe fn publish(&self) -> Result<()> {
        let mut copies = Vec::new();
        for (index, storage) in self.storage.iter().enumerate() {
            if storage.foreign.is_empty() {
                continue;
            }
            for range in &storage.changed.0 {
                let mut start = range.start;
                while start < range.end {
                    let span = storage
                        .foreign
                        .iter()
                        .find(|span| span.range.contains(&start))
                        .ok_or("changed graph bytes have no foreign destination")?;
                    let end = range.end.min(span.range.end);
                    let address = unsafe {
                        publication_address(&span.tensor, start - span.range.start, end - start)?
                    };
                    if !storage.initialized.contains(&(start..end))
                        || storage.bytes.as_ref().is_none_or(|bytes| end > bytes.len())
                    {
                        return Err("graph publication contains uninitialized bytes".into());
                    }
                    copies
                        .try_reserve(1)
                        .map_err(|_| "graph publication plan allocation failed")?;
                    copies.push((index, start..end, address));
                    start = end;
                }
            }
        }
        for (index, range, destination) in copies {
            let bytes = self.storage[index]
                .bytes
                .as_ref()
                .expect("validated publication storage");
            // SAFETY: all ranges were checked above. Shadows are distinct owned
            // allocations and the foreign payloads remain live and exclusive.
            unsafe {
                ptr::copy_nonoverlapping(bytes.as_ptr().add(range.start), destination, range.len());
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use llama_tensor::DType;

    fn tensor(ne: [usize; 4], data: *mut std::ffi::c_void) -> Box<GgmlTensor> {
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
    fn partial_views_and_independent_overlapping_descriptors_share_current_bytes() {
        let mut values = vec![1.0f32, 2.0, 3.0, 4.0];
        let mut base = tensor([4, 1, 1, 1], values.as_mut_ptr().cast());
        let mut view = tensor([2, 1, 1, 1], values.as_mut_ptr().wrapping_add(1).cast());
        view.view_src = &mut *base;
        view.view_offs = 4;
        let mut alias = tensor([3, 1, 1, 1], values.as_mut_ptr().wrapping_add(1).cast());
        // SAFETY: all descriptors and the exclusive vector stay live; shadow
        // mutation makes no foreign write before the final publication.
        let mut memory =
            unsafe { GraphMemory::new(&[&mut *base, &mut *view, &mut *alias]).unwrap() };
        memory
            .store(
                &*view,
                &Tensor::from_f32([2, 1, 1, 1], &[20.0, 30.0]).unwrap(),
            )
            .unwrap();
        assert_eq!(
            memory.snapshot(&*base).unwrap().to_f32().unwrap(),
            [1.0, 20.0, 30.0, 4.0]
        );
        assert_eq!(
            memory.snapshot(&*alias).unwrap().to_f32().unwrap(),
            [20.0, 30.0, 4.0]
        );
        assert_eq!(values, [1.0, 2.0, 3.0, 4.0]);
        unsafe {
            memory.publish().unwrap();
        }
        assert_eq!(values, [1.0, 20.0, 30.0, 4.0]);
    }

    #[test]
    fn overlap_offsets_preserve_signed_physical_and_canonical_relations() {
        let mut values = vec![0.0f32; 6];
        let mut unrelated = vec![0.0f32; 2];
        let mut leaf = tensor([6, 1, 1, 1], values.as_mut_ptr().cast());
        let mut base = tensor([3, 1, 1, 1], values.as_mut_ptr().wrapping_add(1).cast());
        base.view_src = &mut *leaf;
        base.view_offs = 4;
        let mut physical = tensor([2, 1, 1, 1], values.as_mut_ptr().cast());
        let mut adjacent = tensor([2, 1, 1, 1], values.as_mut_ptr().wrapping_add(4).cast());
        adjacent.view_src = &mut *leaf;
        adjacent.view_offs = 16;
        let mut empty = tensor([0, 1, 1, 1], values.as_mut_ptr().cast());
        empty.view_src = &mut *leaf;
        let mut distinct = tensor([2, 1, 1, 1], unrelated.as_mut_ptr().cast());
        // SAFETY: all descriptors and both exclusive allocations remain live.
        let memory = unsafe {
            GraphMemory::new(&[
                &mut *leaf,
                &mut *base,
                &mut *physical,
                &mut *adjacent,
                &mut *empty,
                &mut *distinct,
            ])
            .unwrap()
        };
        assert_eq!(memory.overlap_offset(&*leaf, &*base).unwrap(), Some(4));
        assert_eq!(memory.overlap_offset(&*base, &*leaf).unwrap(), Some(-4));
        assert_eq!(memory.overlap_offset(&*base, &*physical).unwrap(), Some(-4));
        assert_eq!(memory.overlap_offset(&*base, &*base).unwrap(), Some(0));
        for source in [&*adjacent, &*empty, &*distinct] {
            assert_eq!(memory.overlap_offset(&*base, source).unwrap(), None);
        }
    }

    #[test]
    fn failed_shadow_work_does_not_publish_and_strided_padding_is_preserved() {
        let mut values = vec![1.0f32, 2.0, 77.0, 88.0, 3.0, 4.0];
        let mut target = tensor([2, 2, 1, 1], values.as_mut_ptr().cast());
        target.nb = [4, 16, 32, 32];
        let replacement = Tensor::from_f32([2, 2, 1, 1], &[10.0, 20.0, 30.0, 40.0]).unwrap();
        {
            // SAFETY: target/vector are live, exclusively accessed raw payloads.
            let mut memory = unsafe { GraphMemory::new(&[&mut *target]).unwrap() };
            memory.store(&*target, &replacement).unwrap();
            assert!(
                memory
                    .store(&*target, &Tensor::from_f32([1; 4], &[0.0]).unwrap())
                    .is_err()
            );
        }
        assert_eq!(values, [1.0, 2.0, 77.0, 88.0, 3.0, 4.0]);
        let mut memory = unsafe { GraphMemory::new(&[&mut *target]).unwrap() };
        memory.store(&*target, &replacement).unwrap();
        unsafe {
            memory.publish().unwrap();
        }
        assert_eq!(values, [10.0, 20.0, 77.0, 88.0, 30.0, 40.0]);
    }

    #[test]
    fn transient_storage_requires_computed_bytes_and_keeps_public_data_null() {
        let mut target = tensor([3, 1, 1, 1], ptr::null_mut());
        // SAFETY: metadata stays live; no foreign allocation is declared.
        let mut memory = unsafe { GraphMemory::new(&[&mut *target]).unwrap() };
        assert!(memory.snapshot(&*target).is_err());
        memory
            .store(
                &*target,
                &Tensor::from_f32([3, 1, 1, 1], &[4.0, 5.0, 6.0]).unwrap(),
            )
            .unwrap();
        assert_eq!(
            memory.snapshot(&*target).unwrap().to_f32().unwrap(),
            [4.0, 5.0, 6.0]
        );
        unsafe {
            memory.publish().unwrap();
        }
        assert!(target.data.is_null());
    }

    #[test]
    fn live_copies_initialize_transients_and_reject_unwritten_ranges() {
        use llama_tensor::{SequenceCopy, SequenceCopyKind};
        let mut input = vec![7.0_f32, 9.0];
        let mut source = tensor([2, 1, 1, 1], input.as_mut_ptr().cast());
        let mut transient = tensor([2, 1, 1, 1], ptr::null_mut());
        let scalar = SequenceCopy {
            source: 0,
            source_offset: 0,
            destination_offset: 0,
            bytes: 4,
            kind: SequenceCopyKind::Scalar,
        };
        // SAFETY: the complete source allocation and descriptors stay live.
        let mut memory = unsafe { GraphMemory::new(&[&mut *source, &mut *transient]).unwrap() };
        assert!(memory.copy_live(&*source, &*transient, scalar).is_err());
        memory.copy_live(&*transient, &*source, scalar).unwrap();
        assert!(memory.snapshot(&*transient).is_err());
        memory
            .copy_live(
                &*transient,
                &*transient,
                SequenceCopy {
                    destination_offset: 4,
                    ..scalar
                },
            )
            .unwrap();
        assert_eq!(
            memory.snapshot(&*transient).unwrap().to_f32().unwrap(),
            [7.0, 7.0]
        );
        unsafe { memory.publish().unwrap() };
        assert_eq!(input, [7.0, 9.0]);
        assert!(transient.data.is_null());
    }

    #[test]
    fn late_live_copy_range_failure_never_publishes_earlier_shadow_writes() {
        use llama_tensor::{SequenceCopy, SequenceCopyKind};
        let mut input = vec![11.0_f32, 22.0];
        let mut output = vec![33.0_f32, 44.0];
        let mut source = tensor([2, 1, 1, 1], input.as_mut_ptr().cast());
        let mut destination = tensor([2, 1, 1, 1], output.as_mut_ptr().cast());
        let scalar = SequenceCopy {
            source: 0,
            source_offset: 0,
            destination_offset: 0,
            bytes: 4,
            kind: SequenceCopyKind::Scalar,
        };
        {
            // SAFETY: both complete foreign allocations stay exclusive.
            let mut memory =
                unsafe { GraphMemory::new(&[&mut *source, &mut *destination]).unwrap() };
            memory.copy_live(&*destination, &*source, scalar).unwrap();
            assert_eq!(
                memory.snapshot(&*destination).unwrap().to_f32().unwrap(),
                [11.0, 44.0]
            );
            assert!(
                memory
                    .copy_live(
                        &*destination,
                        &*source,
                        SequenceCopy {
                            source_offset: usize::MAX,
                            ..scalar
                        }
                    )
                    .is_err()
            );
            assert!(
                memory
                    .copy_live(
                        &*destination,
                        &*source,
                        SequenceCopy {
                            destination_offset: 8,
                            ..scalar
                        }
                    )
                    .is_err()
            );
        }
        assert_eq!(input, [11.0, 22.0]);
        assert_eq!(output, [33.0, 44.0]);
    }

    #[test]
    fn optimizer_moment_writes_use_weight_offsets_including_moment_padding() {
        let mut values = vec![1.0f32, 9.0, 2.0];
        let mut moment = tensor([1, 2, 1, 1], values.as_mut_ptr().cast());
        moment.nb = [4, 8, 16, 16];
        let desc = descriptor(&moment).unwrap();
        let returned = Tensor::from_bytes(
            desc,
            [10.0f32, 90.0, 2.0]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        )
        .unwrap();
        let weight_layout = TensorDesc::contiguous(DType::F32, [1, 2, 1, 1]).unwrap();
        // SAFETY: exclusive moment vector and its descriptor remain live.
        let mut memory = unsafe { GraphMemory::new(&[&mut *moment]).unwrap() };
        memory
            .store_optimizer(&*moment, &returned, weight_layout)
            .unwrap();
        assert_eq!(values, [1.0, 9.0, 2.0]);
        unsafe {
            memory.publish().unwrap();
        }
        assert_eq!(values, [10.0, 90.0, 2.0]);
    }

    #[test]
    fn scheduler_allocation_accepts_views_of_embedded_context_payloads() {
        let mut values = vec![1.0f32, 2.0];
        let mut base = tensor([2, 1, 1, 1], values.as_mut_ptr().cast());
        let mut view = tensor([1; 4], values.as_mut_ptr().wrapping_add(1).cast());
        view.view_src = &mut *base;
        view.view_offs = 4;
        let mut output = tensor([1; 4], ptr::null_mut());
        // SAFETY: descriptors and embedded payload stay live; returned owner
        // keeps the new output allocation live until the assertions complete.
        let owner =
            unsafe { allocate_graph_tensors(&[&mut *base, &mut *view, &mut *output]).unwrap() };
        assert!(owner.is_some());
        assert!(view.buffer.is_null());
        assert_eq!(view.data, values.as_mut_ptr().wrapping_add(1).cast());
        assert!(!output.data.is_null());
        assert!(!output.buffer.is_null());
    }

    #[test]
    fn failed_allocation_restores_base_and_views_before_retry() {
        use crate::ggml::{ggml_new_tensor_1d, ggml_view_1d};
        use crate::ggml_types::GgmlInitParams;

        for graph in [false, true] {
            // SAFETY: the owned context and all descriptors remain live and
            // exclusive; successful buffer owners survive every payload access.
            unsafe {
                let mut context = GgmlContext::new(GgmlInitParams {
                    mem_size: 4096,
                    mem_buffer: ptr::null_mut(),
                    no_alloc: 1,
                })
                .unwrap();
                let base = ggml_new_tensor_1d(&mut *context, 0, 4);
                assert!(!base.is_null());
                let view = ggml_view_1d(&mut *context, base, 1, 4);
                assert!(!view.is_null());
                // A zero-sized view of an unallocated base is admitted without
                // forming an address. Binding later rejects address overflow.
                let invalid = ggml_view_1d(&mut *context, base, 0, usize::MAX);
                assert!(!invalid.is_null());
                let failed = if graph {
                    allocate_graph_tensors(context.tensors())
                } else {
                    allocate_context(&mut context)
                };
                assert_eq!(failed.err().as_deref(), Some("GGML view address overflow"));
                for pointer in [base, view, invalid] {
                    assert!((*pointer).data.is_null());
                    assert!((*pointer).buffer.is_null());
                }
                (*invalid).view_offs = 0;
                let owner = if graph {
                    allocate_graph_tensors(context.tensors())
                } else {
                    allocate_context(&mut context)
                }
                .unwrap()
                .expect("retry must allocate the restored base");
                assert_eq!((*base).buffer, CpuBuffer::handle(&owner));
                assert_eq!((*view).buffer, (*base).buffer);
                assert_eq!((*invalid).buffer, (*base).buffer);
                assert_eq!((*view).data, (*base).data.cast::<u8>().add(4).cast());
                assert_eq!((*invalid).data, (*base).data);
                write(&*base, 4, &7.0f32.to_le_bytes()).unwrap();
                let mut actual = [0; 4];
                read(&*view, 0, &mut actual).unwrap();
                assert_eq!(f32::from_le_bytes(actual), 7.0);
            }
        }
    }

    #[test]
    fn unallocated_external_view_source_leaves_context_reusable() {
        use crate::ggml::{ggml_new_tensor_1d, ggml_view_1d};
        use crate::ggml_types::GgmlInitParams;

        // SAFETY: both contexts and their descriptors remain live/exclusive;
        // retained owners outlive every use of the initialized payloads.
        unsafe {
            let mut source = GgmlContext::new(GgmlInitParams {
                mem_size: 4096,
                mem_buffer: ptr::null_mut(),
                no_alloc: 1,
            })
            .unwrap();
            let external = ggml_new_tensor_1d(&mut *source, 0, 4);
            assert!(!external.is_null());
            let mut context = GgmlContext::new(GgmlInitParams {
                mem_size: 4096,
                mem_buffer: ptr::null_mut(),
                no_alloc: 1,
            })
            .unwrap();
            let base = ggml_new_tensor_1d(&mut *context, 0, 4);
            assert!(!base.is_null());
            let view = ggml_view_1d(&mut *context, external, 1, 4);
            assert!(!view.is_null());
            assert_eq!(
                allocate_context(&mut context).err().as_deref(),
                Some("GGML view source has no backend allocation")
            );
            for pointer in [base, view, external] {
                assert!((*pointer).data.is_null());
                assert!((*pointer).buffer.is_null());
            }
            let source_owner = allocate_context(&mut source).unwrap().unwrap();
            let owner = allocate_context(&mut context).unwrap().unwrap();
            assert_eq!((*base).buffer, CpuBuffer::handle(&owner));
            assert_eq!((*view).buffer, CpuBuffer::handle(&source_owner));
            write(&*external, 4, &11.0f32.to_le_bytes()).unwrap();
            let mut actual = [0; 4];
            read(&*view, 0, &mut actual).unwrap();
            assert_eq!(f32::from_le_bytes(actual), 11.0);
        }
    }
}
