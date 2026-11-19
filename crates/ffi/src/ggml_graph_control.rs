//! Frozen graph ordering and selection with checked metadata publication.
//!
//! Graphs own pointer tables, never their tensor descriptors or payloads.
//! The original graph-copy hash insertion cannot safely accept an already
//! visited destination key. Reject that domain before changing either graph.

use crate::ggml_graph::{GgmlGraph, graph_hash_size};
use crate::ggml_ops::{name, set_name};
use crate::ggml_types::{FLAG_COMPUTE, FLAG_PARAM};
use crate::{GgmlTensor, Result, ffi, input_slice, reference, reference_mut};
use llama_tensor::OpCode;
use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, c_char};
use std::ptr;

enum Visit {
    Enter(*mut GgmlTensor, bool),
    Finish(*mut GgmlTensor, bool),
}

pub(crate) fn executes(tensor: &GgmlTensor) -> bool {
    tensor.flags & FLAG_COMPUTE != 0
        && ![
            OpCode::NONE,
            OpCode::RESHAPE,
            OpCode::VIEW,
            OpCode::PERMUTE,
            OpCode::TRANSPOSE,
        ]
        .iter()
        .any(|code| tensor.op == code.id() as i32)
}

impl GgmlGraph {
    /// Whether every listed node is in the explicitly qualified zero-workspace
    /// part of the frozen one-worker scalar CPU planner. The planner visits all
    /// nodes, including inactive ones; numerical COMPUTE flags do not affect it.
    ///
    /// This deliberately does not estimate quantized, matrix/tiled, flash,
    /// convolution or other unported workspace formulas. Those graphs keep the
    /// existing Rust workspace policy and have no original context-work-byte
    /// qualification. No predicate here depends on a fixture or graph identity.
    /// # Safety
    /// All listed nodes and the inspected ADD source descriptors remain live.
    pub(crate) unsafe fn has_qualified_zero_workspace(&self) -> Result<bool> {
        for &pointer in &self.nodes {
            let tensor = unsafe { reference(pointer)? };
            let known_zero = match OpCode::from_id(tensor.op as u32) {
                Some(
                    OpCode::NONE
                    | OpCode::RESHAPE
                    | OpCode::VIEW
                    | OpCode::PERMUTE
                    | OpCode::TRANSPOSE,
                ) => true,
                Some(OpCode::ADD) => {
                    // ggml_graph_plan gives quantized and F8 ADD an F32 row
                    // workspace; these three scalar types take no workspace.
                    matches!(unsafe { reference(tensor.src[0])? }.type_, 0 | 1 | 30)
                }
                Some(
                    OpCode::SCALE
                    | OpCode::SUB
                    | OpCode::MUL
                    | OpCode::SQR
                    | OpCode::SUM
                    | OpCode::SOLVE_TRI,
                ) => tensor.type_ == 0,
                _ => false,
            };
            if !known_zero {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Stage a complete traversal before publishing pointer tables, names or
    /// flags. Earlier selections remain active unless the caller clears flags.
    /// # Safety
    /// All transitive descriptors remain live and exclusively accessible.
    pub(crate) unsafe fn expand_control(
        &mut self,
        roots: &[(*mut GgmlTensor, bool)],
    ) -> Result<()> {
        let hash_capacity = graph_hash_size(self.capacity)?;
        let mut visited = HashSet::new();
        visited
            .try_reserve(self.visited.len())
            .map_err(|_| "GGML traversal visitation allocation failed")?;
        visited.extend(self.visited.iter().copied());
        let mut nodes = Vec::new();
        let mut leaves = Vec::new();
        let mut active = HashSet::new();
        let mut flags: HashMap<usize, (*mut GgmlTensor, i32)> = HashMap::new();
        let mut names = Vec::new();
        let mut pending = Vec::new();
        let maximum_pending = self.capacity.saturating_mul(20).saturating_add(1);

        for &(root, compute) in roots {
            pending
                .try_reserve(1)
                .map_err(|_| "GGML traversal stack allocation failed")?;
            pending.push(Visit::Enter(root, compute));
            while let Some(visit) = pending.pop() {
                match visit {
                    Visit::Finish(pointer, append) => {
                        active.remove(&(pointer as usize));
                        if !append {
                            continue;
                        }
                        let value = unsafe { reference(pointer)? };
                        let leaf = value.op == 0 && value.flags & FLAG_PARAM == 0;
                        let (entries, existing) = if leaf {
                            (&mut leaves, self.leaves.len())
                        } else {
                            (&mut nodes, self.nodes.len())
                        };
                        let index = existing
                            .checked_add(entries.len())
                            .ok_or("GGML graph entry count overflow")?;
                        if index >= self.capacity {
                            return Err("GGML graph capacity exhausted".into());
                        }
                        entries
                            .try_reserve(1)
                            .map_err(|_| "GGML traversal entry allocation failed")?;
                        if value.name[0] == 0 {
                            names
                                .try_reserve(1)
                                .map_err(|_| "GGML traversal name allocation failed")?;
                            names.push((
                                pointer,
                                format!("{}_{}", if leaf { "leaf" } else { "node" }, index),
                            ));
                        }
                        entries.push(pointer);
                    }
                    Visit::Enter(pointer, compute) => {
                        let value = unsafe { *reference(pointer)? };
                        let key = pointer as usize;
                        if active.contains(&key) {
                            return Err("cyclic GGML tensor sources".into());
                        }
                        if compute && value.op != 0 {
                            flags
                                .try_reserve(1)
                                .map_err(|_| "GGML traversal flag allocation failed")?;
                            flags.insert(key, (pointer, value.flags | FLAG_COMPUTE));
                        }
                        let known = visited.contains(&key);
                        if known && !compute {
                            continue;
                        }
                        if !known {
                            if visited.len() >= hash_capacity {
                                return Err("GGML graph visited table is full".into());
                            }
                            visited
                                .try_reserve(1)
                                .map_err(|_| "GGML traversal visitation allocation failed")?;
                            visited.insert(key);
                        }
                        active
                            .try_reserve(1)
                            .map_err(|_| "GGML traversal cycle allocation failed")?;
                        active.insert(key);
                        pending
                            .try_reserve(value.src.len() + 1)
                            .map_err(|_| "GGML traversal stack allocation failed")?;
                        pending.push(Visit::Finish(pointer, !known));
                        for (slot, source) in value.src.into_iter().enumerate().rev() {
                            if source.is_null()
                                || (value.op == OpCode::CPY.id() as i32
                                    && slot == 1
                                    && source == pointer)
                            {
                                // The maintained cast constructor retains a
                                // self destination as CPY metadata, not an edge.
                                continue;
                            }
                            if known {
                                let source_flags = flags.get(&(source as usize)).map_or_else(
                                    || unsafe { reference(source).map(|tensor| tensor.flags) },
                                    |(_, flags)| Ok(*flags),
                                )?;
                                if source_flags & FLAG_COMPUTE != 0 {
                                    continue;
                                }
                            }
                            pending.push(Visit::Enter(source, compute));
                        }
                        if pending.len() > maximum_pending {
                            return Err("GGML graph traversal limit exceeded".into());
                        }
                    }
                }
            }
        }
        // Both tables were reserved to the fixed public capacity on creation.
        // Keep those allocations stable for existing borrowed backend plans.
        self.nodes.extend_from_slice(&nodes);
        self.leaves.extend_from_slice(&leaves);
        self.visited = visited;
        for (_, (pointer, flags)) in flags {
            // SAFETY: every pointer was checked while staging; owners remain
            // exclusive and live, and there are no fallible steps after commit.
            unsafe { (*pointer).flags = flags };
        }
        for (pointer, label) in names {
            unsafe { set_name(&mut *pointer, label.as_bytes()) };
        }
        Ok(())
    }

    pub(crate) fn copy_control(&mut self, source: &Self) -> Result<()> {
        let hash_capacity = graph_hash_size(self.capacity)?;
        if self.capacity < source.nodes.len()
            || self.capacity < source.leaves.len()
            || hash_capacity < graph_hash_size(source.capacity)?
        {
            return Err("GGML graph copy destination capacity is too small".into());
        }
        if source.with_gradients && !self.with_gradients {
            return Err("GGML graph copy requires destination gradient storage".into());
        }
        if !self.visited.is_disjoint(&source.visited) {
            return Err("GGML graph copy cannot reuse already-visited source keys; clear the destination first".into());
        }
        let count = self
            .visited
            .len()
            .checked_add(source.visited.len())
            .filter(|&count| count <= hash_capacity)
            .ok_or("GGML graph copy would exhaust the destination visited table")?;
        let mut visited = HashSet::new();
        visited
            .try_reserve(count)
            .map_err(|_| "GGML graph copy visitation allocation failed")?;
        visited.extend(self.visited.iter().chain(&source.visited).copied());
        let mut gradients = HashMap::new();
        let mut accumulators = HashMap::new();
        if source.with_gradients {
            gradients
                .try_reserve(source.nodes.len())
                .map_err(|_| "GGML graph copy gradient allocation failed")?;
            accumulators
                .try_reserve(source.nodes.len())
                .map_err(|_| "GGML graph copy accumulator allocation failed")?;
            for &pointer in &source.nodes {
                let key = pointer as usize;
                if !source.visited.contains(&key) {
                    return Err("GGML gradient graph copy requires visited source nodes".into());
                }
                if let Some(&gradient) = source.gradients.get(&key) {
                    gradients.insert(key, gradient);
                }
                if let Some(&accumulator) = source.accumulators.get(&key) {
                    accumulators.insert(key, accumulator);
                }
            }
        }
        self.nodes.clear();
        self.nodes.extend_from_slice(&source.nodes);
        self.leaves.clear();
        self.leaves.extend_from_slice(&source.leaves);
        self.visited = visited;
        self.gradients = gradients;
        self.accumulators = accumulators;
        Ok(())
    }

    /// Only actual computation nodes and their immediate source descriptors
    /// need payload planning. A raw appended node need not have visited inputs.
    /// # Safety
    /// Every listed node and each non-null source descriptor is live/readable.
    pub(crate) unsafe fn execution_tensors(&self) -> Result<Vec<*mut GgmlTensor>> {
        let mut values = Vec::new();
        let mut seen = HashSet::new();
        for &pointer in &self.nodes {
            let tensor = unsafe { reference(pointer)? };
            if !executes(tensor) {
                continue;
            }
            for source in std::iter::once(pointer).chain(tensor.src) {
                if source.is_null() || seen.contains(&(source as usize)) {
                    continue;
                }
                unsafe { reference(source)? };
                values
                    .try_reserve(1)
                    .map_err(|_| "GGML execution descriptor allocation failed")?;
                seen.try_reserve(1)
                    .map_err(|_| "GGML execution visitation allocation failed")?;
                seen.insert(source as usize);
                values.push(source);
            }
        }
        // Retain the established leaf/node registration order for listed
        // descriptors, then append operands introduced only by raw nodes.
        // This order is separate from the node occurrences executed later.
        let mut ordered = Vec::new();
        ordered
            .try_reserve_exact(values.len())
            .map_err(|_| "GGML execution order allocation failed")?;
        for &pointer in self.leaves.iter().chain(&self.nodes).chain(&values) {
            if seen.remove(&(pointer as usize)) {
                ordered.push(pointer);
            }
        }
        Ok(ordered)
    }
}

ffi!(
    ggml_build_forward_order(graph: *mut GgmlGraph, tensor: *mut GgmlTensor) -> (),
    (),
    { unsafe { reference_mut(graph)?.expand_control(&[(tensor, false)]) } }
);
ffi!(
    ggml_build_forward_select(
        graph: *mut GgmlGraph,
        tensors: *mut *mut GgmlTensor,
        n_tensors: i32,
        index: i32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let count = usize::try_from(n_tensors).map_err(|_| "negative graph selection count")?;
        let selected = usize::try_from(index).map_err(|_| "negative graph selection index")?;
        if selected >= count {
            return Err("graph selection index exceeds its root count".into());
        }
        let pointers = unsafe { input_slice(tensors, count)? };
        let result = pointers[selected];
        let mut roots = Vec::new();
        roots
            .try_reserve_exact(count)
            .map_err(|_| "GGML graph selection allocation failed")?;
        roots.extend(
            pointers
                .iter()
                .enumerate()
                .map(|(i, &pointer)| (pointer, i == selected)),
        );
        unsafe { reference_mut(graph)?.expand_control(&roots)? };
        Ok(result)
    }
);
ffi!(
    ggml_graph_cpy(source: *mut GgmlGraph, destination: *mut GgmlGraph) -> (),
    (),
    {
        if source == destination {
            return Err("GGML graph copy requires distinct graph handles".into());
        }
        unsafe { reference_mut(destination)?.copy_control(reference(source)?) }
    }
);
ffi!(
    ggml_graph_add_node(graph: *mut GgmlGraph, tensor: *mut GgmlTensor) -> (),
    (),
    {
        unsafe { reference(tensor)? };
        let graph = unsafe { reference_mut(graph)? };
        if graph.nodes.len() >= graph.capacity {
            return Err("GGML graph node capacity exhausted".into());
        }
        graph.nodes.push(tensor);
        Ok(())
    }
);
ffi!(
    ggml_graph_get_tensor(graph: *const GgmlGraph, query: *const c_char) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        if query.is_null() {
            return Err("null GGML graph tensor name".into());
        }
        let bytes = unsafe { CStr::from_ptr(query) }.to_bytes();
        let graph = unsafe { reference(graph)? };
        for &pointer in graph.leaves.iter().chain(&graph.nodes) {
            if name(unsafe { reference(pointer)? })?.as_slice() == bytes {
                return Ok(pointer);
            }
        }
        Ok(ptr::null_mut())
    }
);

#[cfg(test)]
#[path = "ggml_graph_control_tests.rs"]
mod tests;
