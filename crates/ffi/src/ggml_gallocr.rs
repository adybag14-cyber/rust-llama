//! Frozen GGML graph allocation for the library's CPU buffer types.
//!
//! Plans retain offsets and maximum tensor spans, never borrowed graph owners.
//! Leaves/inputs are placed before execution, output lifetimes are preserved,
//! and dead storage is recycled with the source's best-fit ordering. Identical
//! buffer types share one allocation. CPU types have no backend chunk limit;
//! the existing 2 GiB graph bound therefore needs only the source's first chunk.
//! Other backend types fail explicitly at construction. The caller keeps graph
//! descriptors and external allocations live/exclusive during each operation,
//! and keeps this allocator alive while its published tensor pointers are used.
//! Reservation or automatic growth can invalidate prior tensor bindings, as in
//! the C API. A failed binding leaves descriptor fields unchanged; it does not
//! undo a successful reservation that occurred earlier in the same call.

use crate::ggml_backend::{GgmlBufferType, cpu_buffer_kind};
use crate::ggml_graph::GgmlGraph;
use crate::ggml_memory::MAX_GRAPH_BYTES;
use crate::ggml_storage::{CpuBuffer, CpuBufferKind, align_offset, tensor_nbytes};
use crate::ggml_types::{FLAG_INPUT, FLAG_OUTPUT};
use crate::{GgmlTensor, Result, ffi, input_slice, reference, reference_mut};
use llama_tensor::OpCode;
use std::collections::HashMap;
use std::ffi::c_void;
use std::mem::{align_of, size_of};
use std::ptr;
use std::sync::Arc;

const MAX_FREE_BLOCKS: usize = 256;

fn vector<T>(capacity: usize) -> Result<Vec<T>> {
    let mut value = Vec::new();
    value
        .try_reserve_exact(capacity)
        .map_err(|_| "GGML graph allocator metadata allocation failed")?;
    Ok(value)
}

#[derive(Clone, Copy, Debug)]
struct Block {
    offset: usize,
    bytes: usize,
}

#[derive(Default)]
struct DynamicPool {
    free: Vec<Block>,
    peak: usize,
    used: bool,
}

impl DynamicPool {
    fn allocate(&mut self, bytes: usize) -> Result<usize> {
        let bytes = align_offset(bytes)?;
        if bytes > MAX_GRAPH_BYTES {
            return Err("GGML graph allocation exceeds the supported byte limit".into());
        }
        if !self.used {
            self.free = vector(MAX_FREE_BLOCKS)?;
            self.free.push(Block {
                offset: 0,
                bytes: usize::MAX / 2,
            });
            self.used = true;
        }
        // The final free block is the extensible tail. Search all earlier
        // blocks first, taking the last equal best fit as in ggml-alloc.c.
        let mut best = None;
        let mut best_size = usize::MAX;
        for (index, block) in self
            .free
            .iter()
            .enumerate()
            .take(self.free.len().saturating_sub(1))
        {
            if block.bytes >= bytes && block.bytes <= best_size {
                best = Some(index);
                best_size = block.bytes;
            }
        }
        let index = best
            .or_else(|| {
                self.free
                    .len()
                    .checked_sub(1)
                    .filter(|&last| self.free[last].bytes >= bytes)
            })
            .ok_or("GGML CPU graph allocation exhausted its address range")?;
        let block = &mut self.free[index];
        let offset = block.offset;
        let end = offset
            .checked_add(bytes)
            .ok_or("GGML graph allocation offset overflow")?;
        if end > MAX_GRAPH_BYTES {
            return Err("GGML graph allocation exceeds the supported byte limit".into());
        }
        block.offset = end;
        block.bytes -= bytes;
        if block.bytes == 0 {
            self.free.remove(index);
        }
        self.peak = self.peak.max(end);
        Ok(offset)
    }

    fn release(&mut self, offset: usize, bytes: usize) -> Result<()> {
        let bytes = align_offset(bytes)?;
        let end = offset
            .checked_add(bytes)
            .ok_or("GGML graph release offset overflow")?;
        if end > self.peak || !self.used {
            return Err("GGML graph release is outside its planned allocation".into());
        }
        for index in 0..self.free.len() {
            let block = self.free[index];
            let block_end = block
                .offset
                .checked_add(block.bytes)
                .ok_or("GGML graph free block overflow")?;
            if block_end == offset {
                self.free[index].bytes = block
                    .bytes
                    .checked_add(bytes)
                    .ok_or("GGML graph free block overflow")?;
                if index + 1 < self.free.len() && end == self.free[index + 1].offset {
                    self.free[index].bytes = self.free[index]
                        .bytes
                        .checked_add(self.free[index + 1].bytes)
                        .ok_or("GGML graph free block overflow")?;
                    self.free.remove(index + 1);
                }
                return Ok(());
            }
            if end == block.offset {
                self.free[index].offset = offset;
                self.free[index].bytes = block
                    .bytes
                    .checked_add(bytes)
                    .ok_or("GGML graph free block overflow")?;
                if index > 0
                    && self.free[index - 1]
                        .offset
                        .checked_add(self.free[index - 1].bytes)
                        == Some(offset)
                {
                    self.free[index - 1].bytes = self.free[index - 1]
                        .bytes
                        .checked_add(self.free[index].bytes)
                        .ok_or("GGML graph free block overflow")?;
                    self.free.remove(index);
                }
                return Ok(());
            }
            if bytes != 0 && block.bytes != 0 && offset < block_end && block.offset < end {
                return Err("GGML graph released storage overlaps an existing free range".into());
            }
        }
        if self.free.len() == MAX_FREE_BLOCKS {
            return Err("GGML graph allocator free-block limit exceeded".into());
        }
        let index = self.free.partition_point(|block| block.offset < offset);
        self.free.insert(index, Block { offset, bytes });
        Ok(())
    }
}

#[derive(Clone, Copy, Default)]
struct Lifetime {
    children: i64,
    views: i64,
    pool: usize,
    offset: usize,
    owned: bool,
}

#[derive(Clone, Copy)]
struct Entry {
    pointer: *mut GgmlTensor,
    tensor: GgmlTensor,
    bytes: usize,
    life: Lifetime,
}

struct Snapshot {
    entries: Vec<Entry>,
    lookup: HashMap<usize, usize>,
    nodes: Vec<usize>,
    leaves: Vec<usize>,
}

impl Snapshot {
    /// # Safety
    /// Every graph/source/view descriptor is live and exclusively accessible.
    unsafe fn read(graph: &GgmlGraph) -> Result<Self> {
        let count = graph
            .nodes
            .len()
            .checked_add(graph.leaves.len())
            .ok_or("GGML graph allocator descriptor count overflow")?;
        if count > crate::MAX_FOREIGN_ELEMENTS {
            return Err("GGML graph allocator descriptor limit exceeded".into());
        }
        let mut entries = vector(count)?;
        let mut lookup = HashMap::new();
        lookup
            .try_reserve(count)
            .map_err(|_| "GGML graph allocator lookup allocation failed")?;
        let mut pending = vector(count)?;
        pending.extend(graph.leaves.iter().chain(&graph.nodes).copied());
        while let Some(pointer) = pending.pop() {
            if lookup.contains_key(&(pointer as usize)) {
                continue;
            }
            if entries.len() == crate::MAX_FOREIGN_ELEMENTS {
                return Err("GGML graph allocator dependency limit exceeded".into());
            }
            let tensor = unsafe { *reference(pointer)? };
            let bytes = tensor_nbytes(&tensor)?;
            if bytes > MAX_GRAPH_BYTES {
                return Err("GGML graph tensor exceeds the supported byte limit".into());
            }
            if tensor.data.is_null() && !tensor.buffer.is_null() && tensor.view_src.is_null() {
                return Err(
                    "GGML CPU graph tensor has an external buffer without a data address".into(),
                );
            }
            entries
                .try_reserve(1)
                .map_err(|_| "GGML graph descriptor allocation failed")?;
            lookup
                .try_reserve(1)
                .map_err(|_| "GGML graph lookup allocation failed")?;
            lookup.insert(pointer as usize, entries.len());
            entries.push(Entry {
                pointer,
                tensor,
                bytes,
                life: Lifetime::default(),
            });
            pending
                .try_reserve(11)
                .map_err(|_| "GGML graph dependency allocation failed")?;
            for source in tensor
                .src
                .into_iter()
                .chain([tensor.view_src])
                .filter(|p| !p.is_null())
            {
                pending.push(source);
            }
            if pending.len() > crate::MAX_FOREIGN_ELEMENTS.saturating_mul(11) {
                return Err("GGML graph allocator dependency work limit exceeded".into());
            }
        }
        let mut nodes = vector(graph.nodes.len())?;
        let mut leaves = vector(graph.leaves.len())?;
        for pointer in &graph.nodes {
            nodes.push(lookup[&(*pointer as usize)]);
        }
        for pointer in &graph.leaves {
            leaves.push(lookup[&(*pointer as usize)]);
        }
        Ok(Self {
            entries,
            lookup,
            nodes,
            leaves,
        })
    }

    fn index(&self, pointer: *mut GgmlTensor) -> Result<usize> {
        self.lookup
            .get(&(pointer as usize))
            .copied()
            .ok_or_else(|| "GGML graph allocation dependency is absent".into())
    }

    fn allocate(
        &mut self,
        index: usize,
        requested_pool: usize,
        pools: &mut [DynamicPool],
    ) -> Result<()> {
        let entry = self.entries[index];
        if entry.life.owned
            || !entry.tensor.data.is_null()
            || !entry.tensor.buffer.is_null()
            || !entry.tensor.view_src.is_null()
        {
            return Ok(());
        }
        if can_inplace(entry.tensor.op) {
            for pointer in entry.tensor.src.into_iter().filter(|p| !p.is_null()) {
                let parent_index = self.index(pointer)?;
                let parent = self.entries[parent_index];
                if !parent.life.owned
                    || parent.tensor.flags & FLAG_OUTPUT != 0
                    || !same_layout(&entry.tensor, &parent.tensor)
                    || parent.life.children != 1
                    || parent.life.views != 0
                {
                    continue;
                }
                // Views never become owned in the frozen allocation traversal;
                // they keep their source alive through the separate view count.
                if !parent.tensor.view_src.is_null() {
                    continue;
                }
                if parent.bytes < entry.bytes {
                    return Err("GGML inplace allocation exceeds its parent".into());
                }
                self.entries[index].life.pool = parent.life.pool;
                self.entries[index].life.offset = parent.life.offset;
                self.entries[index].life.owned = true;
                self.entries[parent_index].life.owned = false;
                let parent_bytes = align_offset(parent.bytes)?;
                let node_bytes = align_offset(entry.bytes)?;
                if parent_bytes > node_bytes {
                    pools[parent.life.pool]
                        .release(parent.life.offset + node_bytes, parent_bytes - node_bytes)?;
                }
                return Ok(());
            }
        }
        let offset = pools[requested_pool].allocate(entry.bytes)?;
        self.entries[index].life.pool = requested_pool;
        self.entries[index].life.offset = offset;
        self.entries[index].life.owned = true;
        Ok(())
    }

    fn release(&mut self, index: usize, pools: &mut [DynamicPool]) -> Result<()> {
        let entry = self.entries[index];
        if entry.tensor.flags & FLAG_OUTPUT != 0 {
            return Ok(());
        }
        pools[entry.life.pool].release(entry.life.offset, entry.bytes)?;
        self.entries[index].life.owned = false;
        Ok(())
    }

    fn slot(&self, index: usize) -> Option<Slot> {
        let entry = self.entries[index];
        if !entry.tensor.view_src.is_null() || !entry.tensor.data.is_null() {
            None
        } else {
            Some(Slot {
                pool: entry.life.pool,
                offset: entry.life.offset,
                capacity: entry.bytes,
            })
        }
    }
}

fn same_layout(a: &GgmlTensor, b: &GgmlTensor) -> bool {
    a.type_ == b.type_ && a.ne == b.ne && a.nb == b.nb
}

fn can_inplace(op: i32) -> bool {
    [
        OpCode::FILL,
        OpCode::SCALE,
        OpCode::DIAG_MASK_ZERO,
        OpCode::DIAG_MASK_INF,
        OpCode::ADD,
        OpCode::ADD_ID,
        OpCode::ADD1,
        OpCode::SUB,
        OpCode::MUL,
        OpCode::DIV,
        OpCode::SQR,
        OpCode::SQRT,
        OpCode::LOG,
        OpCode::UNARY,
        OpCode::ROPE,
        OpCode::ROPE_BACK,
        OpCode::SILU_BACK,
        OpCode::RMS_NORM,
        OpCode::RMS_NORM_BACK,
        OpCode::CLAMP,
        OpCode::SOFT_MAX,
        OpCode::SOFT_MAX_BACK,
    ]
    .into_iter()
    .any(|candidate| candidate.id() as i32 == op)
}

#[derive(Clone, Copy, Debug)]
struct Slot {
    pool: usize,
    offset: usize,
    capacity: usize,
}

#[derive(Clone)]
struct NodeSlots {
    destination: Option<Slot>,
    sources: [Option<Slot>; 10],
}

struct Plan {
    nodes: Vec<NodeSlots>,
    leaves: Vec<Option<Slot>>,
    sizes: Vec<usize>,
    used: Vec<bool>,
}

impl Plan {
    fn empty(pools: usize) -> Result<Self> {
        let mut sizes = vector(pools)?;
        let mut used = vector(pools)?;
        sizes.resize(pools, 0);
        used.resize(pools, false);
        Ok(Self {
            nodes: Vec::new(),
            leaves: Vec::new(),
            sizes,
            used,
        })
    }

    fn measure(
        mut graph: Snapshot,
        pool_count: usize,
        node_pools: &[usize],
        leaf_pools: &[usize],
    ) -> Result<Self> {
        let mut pools = vector(pool_count)?;
        pools.resize_with(pool_count, DynamicPool::default);
        for (i, &pool) in leaf_pools.iter().enumerate() {
            graph.allocate(graph.leaves[i], pool, &mut pools)?;
        }
        for (i, &pool) in node_pools.iter().enumerate() {
            let index = graph.nodes[i];
            let tensor = graph.entries[index].tensor;
            if !tensor.view_src.is_null() && tensor.op != 0 {
                let source = graph.index(tensor.view_src)?;
                graph.entries[source].life.views += 1;
            }
            if tensor.flags & FLAG_INPUT != 0 {
                graph.allocate(index, pool, &mut pools)?;
            }
            for pointer in tensor.src.into_iter().filter(|p| !p.is_null()) {
                let source = graph.index(pointer)?;
                graph.entries[source].life.children += 1;
                if graph.entries[source].tensor.flags & FLAG_INPUT != 0 {
                    graph.allocate(source, pool, &mut pools)?;
                }
            }
        }
        for (i, &pool) in node_pools.iter().enumerate() {
            let index = graph.nodes[i];
            let sources = graph.entries[index].tensor.src;
            for pointer in sources.into_iter().filter(|p| !p.is_null()) {
                let parent = graph.index(pointer)?;
                graph.allocate(parent, pool, &mut pools)?;
            }
            graph.allocate(index, pool, &mut pools)?;
            for pointer in sources.into_iter().filter(|p| !p.is_null()) {
                let parent = graph.index(pointer)?;
                graph.entries[parent].life.children -= 1;
                let value = graph.entries[parent];
                if value.life.children == 0 && value.life.views == 0 {
                    if !value.tensor.view_src.is_null() {
                        let source = graph.index(value.tensor.view_src)?;
                        graph.entries[source].life.views -= 1;
                        let source_life = graph.entries[source].life;
                        if source_life.views == 0 && source_life.children == 0 && source_life.owned
                        {
                            graph.release(source, &mut pools)?;
                        }
                    } else if value.life.owned {
                        graph.release(parent, &mut pools)?;
                    }
                }
            }
        }
        let mut plan = Self::empty(pool_count)?;
        plan.nodes = vector(graph.nodes.len())?;
        for &index in &graph.nodes {
            let mut sources = [None; 10];
            for (slot, pointer) in sources.iter_mut().zip(graph.entries[index].tensor.src) {
                if !pointer.is_null() {
                    *slot = graph.slot(graph.index(pointer)?);
                }
            }
            plan.nodes.push(NodeSlots {
                destination: graph.slot(index),
                sources,
            });
        }
        plan.leaves = vector(graph.leaves.len())?;
        for &index in &graph.leaves {
            plan.leaves.push(graph.slot(index));
        }
        let mut total = 0usize;
        for (index, pool) in pools.iter().enumerate() {
            plan.sizes[index] = pool.peak;
            plan.used[index] = pool.used;
            total = total
                .checked_add(pool.peak)
                .ok_or("GGML combined graph allocation overflow")?;
        }
        if total > MAX_GRAPH_BYTES {
            return Err("GGML combined graph allocation exceeds its byte limit".into());
        }
        Ok(plan)
    }

    fn fits_slot(entry: &Entry, slot: Option<Slot>) -> bool {
        !entry.tensor.data.is_null()
            || !entry.tensor.view_src.is_null()
            || slot.is_some_and(|slot| slot.capacity >= entry.bytes)
    }

    fn fits(&self, graph: &Snapshot) -> Result<bool> {
        if self.nodes.len() != graph.nodes.len() || self.leaves.len() != graph.leaves.len() {
            return Ok(false);
        }
        // The original validates nodes and source slots. Check leaf capacity
        // too, so a larger unused leaf returns failure instead of overrunning.
        for (&index, &slot) in graph.leaves.iter().zip(&self.leaves) {
            if !Self::fits_slot(&graph.entries[index], slot) {
                return Ok(false);
            }
        }
        for (&index, slots) in graph.nodes.iter().zip(&self.nodes) {
            let entry = &graph.entries[index];
            if !Self::fits_slot(entry, slots.destination) {
                return Ok(false);
            }
            for (pointer, slot) in entry.tensor.src.into_iter().zip(slots.sources) {
                if !pointer.is_null()
                    && !Self::fits_slot(&graph.entries[graph.index(pointer)?], slot)
                {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }
}

struct BufferPool {
    kind: CpuBufferKind,
    buffer: Option<Arc<CpuBuffer>>,
}

/// Opaque C allocator owner. Published tensor/buffer handles borrow this object.
pub struct GgmlGallocr {
    mapping: Vec<usize>,
    pools: Vec<BufferPool>,
    plan: Plan,
}

impl GgmlGallocr {
    fn new(types: &[*mut GgmlBufferType]) -> Result<Box<Self>> {
        if types.is_empty() || types.len() > crate::MAX_FOREIGN_ELEMENTS {
            return Err("GGML graph allocator requires a bounded nonempty buffer-type list".into());
        }
        let mut mapping = vector(types.len())?;
        let mut pools: Vec<BufferPool> = vector(types.len().min(2))?;
        for &pointer in types {
            let kind = cpu_buffer_kind(pointer)?;
            let index = match pools.iter().position(|pool| pool.kind == kind) {
                Some(index) => index,
                None => {
                    let index = pools.len();
                    pools
                        .try_reserve(1)
                        .map_err(|_| "GGML graph buffer metadata allocation failed")?;
                    pools.push(BufferPool { kind, buffer: None });
                    index
                }
            };
            mapping.push(index);
        }
        let plan = Plan::empty(pools.len())?;
        Ok(Box::new(Self {
            mapping,
            pools,
            plan,
        }))
    }

    fn ids(&self, count: usize, ids: Option<&[i32]>) -> Result<Vec<usize>> {
        if ids.is_some_and(|ids| ids.len() != count) {
            return Err("GGML graph buffer ID count differs from the graph".into());
        }
        let mut result = vector(count)?;
        for index in 0..count {
            let id = ids.map_or(0, |ids| ids[index]);
            let id = usize::try_from(id).map_err(|_| "negative GGML graph buffer ID")?;
            result.push(
                *self
                    .mapping
                    .get(id)
                    .ok_or("GGML graph buffer ID is out of range")?,
            );
        }
        Ok(result)
    }

    fn reserve_snapshot(
        &mut self,
        graph: Snapshot,
        node_ids: Option<&[i32]>,
        leaf_ids: Option<&[i32]>,
        measure_only: bool,
    ) -> Result<()> {
        let node_pools = self.ids(graph.nodes.len(), node_ids)?;
        let leaf_pools = self.ids(graph.leaves.len(), leaf_ids)?;
        let plan = Plan::measure(graph, self.pools.len(), &node_pools, &leaf_pools)?;
        let mut replacements = vector(self.pools.len())?;
        let mut retained = 0usize;
        // Check the combined retained size before any replacement allocation.
        // Keeping old owners until commit may temporarily use additional memory.
        for (index, pool) in self.pools.iter().enumerate() {
            let adequate = pool
                .buffer
                .as_ref()
                .is_some_and(|buffer| buffer.len() >= plan.sizes[index]);
            let bytes = if adequate {
                pool.buffer.as_ref().unwrap().len()
            } else if measure_only || !plan.used[index] {
                0
            } else {
                plan.sizes[index]
            };
            retained = retained
                .checked_add(bytes)
                .ok_or("GGML retained graph allocation overflow")?;
        }
        if retained > MAX_GRAPH_BYTES {
            return Err("GGML retained graph buffers exceed their combined byte limit".into());
        }
        for (index, pool) in self.pools.iter().enumerate() {
            let adequate = pool
                .buffer
                .as_ref()
                .is_some_and(|buffer| buffer.len() >= plan.sizes[index]);
            let buffer = if adequate {
                pool.buffer.clone()
            } else if measure_only || !plan.used[index] {
                None
            } else {
                let buffer =
                    CpuBuffer::allocate_with_kind(plan.sizes[index], MAX_GRAPH_BYTES, pool.kind)?;
                buffer.set_usage(2); // GGML_BACKEND_BUFFER_USAGE_COMPUTE
                Some(buffer)
            };
            replacements.push(buffer);
        }
        // Commit only after every fallible allocation succeeds. No graph data,
        // buffer or other descriptor field is changed by reservation.
        for (pool, buffer) in self.pools.iter_mut().zip(replacements) {
            pool.buffer = buffer;
        }
        self.plan = plan;
        Ok(())
    }

    fn backing_present(&self) -> bool {
        self.plan.used.iter().enumerate().all(|(index, used)| {
            !used
                || self.pools[index]
                    .buffer
                    .as_ref()
                    .is_some_and(|b| b.len() >= self.plan.sizes[index])
        })
    }

    fn initialize(&self, graph: &mut Snapshot, index: usize, slot: Option<Slot>) -> Result<()> {
        let value = graph.entries[index];
        if !value.tensor.view_src.is_null() {
            if !value.tensor.buffer.is_null() {
                return Ok(());
            }
            let source = graph.entries[graph.index(value.tensor.view_src)?];
            if source.tensor.buffer.is_null() {
                return Ok(());
            }
            if source.tensor.data.is_null() {
                return Err("GGML graph view source has no allocated data".into());
            }
            if value.bytes > 0
                && value
                    .tensor
                    .view_offs
                    .checked_add(value.bytes)
                    .is_none_or(|end| end > source.bytes)
            {
                return Err("GGML graph view exceeds its source allocation".into());
            }
            let data = (source.tensor.data as usize)
                .checked_add(value.tensor.view_offs)
                .ok_or("GGML graph view address overflow")?;
            graph.entries[index].tensor.data = data as *mut c_void;
            graph.entries[index].tensor.buffer = source.tensor.buffer;
        } else if value.tensor.data.is_null() {
            let slot = slot.ok_or("GGML graph tensor lacks a reserved slot")?;
            if value.bytes > slot.capacity {
                return Err("GGML graph tensor exceeds its reserved slot".into());
            }
            let buffer = self
                .pools
                .get(slot.pool)
                .and_then(|p| p.buffer.as_ref())
                .ok_or("GGML graph backing buffer has not been reserved")?;
            CpuBuffer::bind_tensor(buffer, &mut graph.entries[index].tensor, slot.offset)?;
        }
        Ok(())
    }

    /// # Safety
    /// Descriptors and borrowed external data stay live/exclusive for this call.
    unsafe fn allocate_graph(&mut self, graph: &GgmlGraph) -> Result<()> {
        let snapshot = unsafe { Snapshot::read(graph)? };
        if !self.plan.fits(&snapshot)? || !self.backing_present() {
            if self.mapping.len() != 1 {
                return Err("multi-buffer GGML graph requires an explicit reservation".into());
            }
            self.reserve_snapshot(snapshot, None, None, false)?;
        }
        let mut snapshot = unsafe { Snapshot::read(graph)? };
        for i in 0..snapshot.leaves.len() {
            let index = snapshot.leaves[i];
            self.initialize(&mut snapshot, index, self.plan.leaves[i])?;
        }
        for i in 0..snapshot.nodes.len() {
            let index = snapshot.nodes[i];
            let sources = snapshot.entries[index].tensor.src;
            for (pointer, slot) in sources.into_iter().zip(self.plan.nodes[i].sources) {
                if !pointer.is_null() {
                    let source = snapshot.index(pointer)?;
                    self.initialize(&mut snapshot, source, slot)?;
                }
            }
            self.initialize(&mut snapshot, index, self.plan.nodes[i].destination)?;
        }
        // Every descriptor was validated and every binding checked above.
        // Publication is infallible and cannot leave a partially bound graph.
        for entry in snapshot.entries {
            unsafe {
                (*entry.pointer).data = entry.tensor.data;
                (*entry.pointer).buffer = entry.tensor.buffer;
            }
        }
        Ok(())
    }

    fn buffer_size(&self, id: i32) -> Result<usize> {
        let id = usize::try_from(id).map_err(|_| "negative GGML graph buffer ID")?;
        let pool = *self
            .mapping
            .get(id)
            .ok_or("GGML graph buffer ID is out of range")?;
        if self.mapping[..id].contains(&pool) {
            return Ok(0);
        }
        Ok(self.pools[pool]
            .buffer
            .as_ref()
            .map_or(0, |buffer| buffer.len()))
    }
}

unsafe fn optional_ids<'a>(ids: *const i32, count: usize) -> Result<Option<&'a [i32]>> {
    if ids.is_null() {
        Ok(None)
    } else {
        Ok(Some(unsafe { input_slice(ids, count)? }))
    }
}

ffi!(
    ggml_gallocr_new(kind: *mut GgmlBufferType) -> *mut GgmlGallocr,
    ptr::null_mut(),
    { Ok(Box::into_raw(GgmlGallocr::new(&[kind])?)) }
);
ffi!(
    ggml_gallocr_new_n(types: *const *mut GgmlBufferType, count: i32) -> *mut GgmlGallocr,
    ptr::null_mut(),
    {
        Ok(Box::into_raw(GgmlGallocr::new(unsafe {
            input_slice(types, crate::count(count)?)?
        })?))
    }
);
ffi!(ggml_gallocr_free(allocator: *mut GgmlGallocr) -> (), (), {
    if !allocator.is_null() {
        unsafe {
            reference(allocator)?;
            drop(Box::from_raw(allocator));
        }
    }
    Ok(())
});
ffi!(
    ggml_gallocr_reserve(allocator: *mut GgmlGallocr, graph: *mut GgmlGraph) -> bool,
    false,
    {
        let snapshot = unsafe { Snapshot::read(reference(graph)?)? };
        unsafe { reference_mut(allocator)? }.reserve_snapshot(snapshot, None, None, false)?;
        Ok(true)
    }
);
ffi!(
    ggml_gallocr_reserve_n(
        allocator: *mut GgmlGallocr,
        graph: *mut GgmlGraph,
        node_ids: *const i32,
        leaf_ids: *const i32,
    ) -> bool,
    false,
    {
        let graph = unsafe { reference(graph)? };
        let nodes = unsafe { optional_ids(node_ids, graph.nodes.len())? };
        let leaves = unsafe { optional_ids(leaf_ids, graph.leaves.len())? };
        let snapshot = unsafe { Snapshot::read(graph)? };
        unsafe { reference_mut(allocator)? }.reserve_snapshot(snapshot, nodes, leaves, false)?;
        Ok(true)
    }
);
ffi!(
    ggml_gallocr_reserve_n_size(
        allocator: *mut GgmlGallocr,
        graph: *mut GgmlGraph,
        node_ids: *const i32,
        leaf_ids: *const i32,
        sizes: *mut usize,
    ) -> (),
    (),
    {
        let allocator = unsafe { reference_mut(allocator)? };
        let bytes = allocator
            .mapping
            .len()
            .checked_mul(size_of::<usize>())
            .ok_or("GGML size output extent overflow")?;
        if sizes.is_null()
            || !(sizes as usize).is_multiple_of(align_of::<usize>())
            || (sizes as usize).checked_add(bytes).is_none()
        {
            return Err("invalid GGML graph size output range".into());
        }
        let graph = unsafe { reference(graph)? };
        let nodes = unsafe { optional_ids(node_ids, graph.nodes.len())? };
        let leaves = unsafe { optional_ids(leaf_ids, graph.leaves.len())? };
        allocator.reserve_snapshot(unsafe { Snapshot::read(graph)? }, nodes, leaves, true)?;
        for (index, &pool) in allocator.mapping.iter().enumerate() {
            unsafe {
                ptr::write(sizes.add(index), allocator.plan.sizes[pool]);
            }
        }
        Ok(())
    }
);
ffi!(
    ggml_gallocr_alloc_graph(allocator: *mut GgmlGallocr, graph: *mut GgmlGraph) -> bool,
    false,
    {
        unsafe { reference_mut(allocator)?.allocate_graph(reference(graph)?)? };
        Ok(true)
    }
);
ffi!(
    ggml_gallocr_get_buffer_size(allocator: *mut GgmlGallocr, id: i32) -> usize,
    0,
    { unsafe { reference(allocator)? }.buffer_size(id) }
);

#[cfg(test)]
#[path = "ggml_gallocr_tests.rs"]
mod tests;
