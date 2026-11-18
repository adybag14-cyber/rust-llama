//! Public GGML graph metadata and execution through the shared Rust tensor DAG.
//!
//! No foreign library is linked. Backward expressions come from the typed
//! differentiation planner; every numeric operation uses an existing core Op.

use crate::ggml_context::GgmlContext;
use crate::ggml_memory::{GraphMemory, MAX_GRAPH_BYTES, descriptor, write, zeros};
use crate::ggml_ops::{from_core, lower, name, set_name};
use crate::ggml_types::{FLAG_COMPUTE, FLAG_LOSS, FLAG_PARAM};
use crate::{GgmlTensor, Result, reference, reference_mut};
use llama_tensor::{
    AccumulatorSpec, BackwardLimits, BackwardPlan, ForwardTensor, Graph, Op, OpCode,
    PlannedStorage, PlannedValue,
};
use std::collections::{HashMap, HashSet};
use std::ptr;

pub struct GgmlGraph {
    pub(crate) capacity: usize,
    pub(crate) with_gradients: bool,
    pub(crate) nodes: Vec<*mut GgmlTensor>,
    pub(crate) leaves: Vec<*mut GgmlTensor>,
    visited: HashSet<usize>,
    pub(crate) gradients: HashMap<usize, *mut GgmlTensor>,
    pub(crate) accumulators: HashMap<usize, *mut GgmlTensor>,
}

impl GgmlGraph {
    pub(crate) fn new(capacity: usize, with_gradients: bool) -> Result<Self> {
        if capacity > crate::MAX_FOREIGN_ELEMENTS || capacity > i32::MAX as usize {
            return Err("GGML graph capacity exceeds the supported node limit".into());
        }
        let mut nodes = Vec::new();
        let mut leaves = Vec::new();
        nodes
            .try_reserve_exact(capacity)
            .map_err(|_| "GGML graph node allocation failed")?;
        leaves
            .try_reserve_exact(capacity)
            .map_err(|_| "GGML graph leaf allocation failed")?;
        Ok(Self {
            capacity,
            with_gradients,
            nodes,
            leaves,
            visited: HashSet::new(),
            gradients: HashMap::new(),
            accumulators: HashMap::new(),
        })
    }

    pub(crate) fn duplicate(&self, force_gradients: bool) -> Result<Self> {
        let mut graph = Self::new(self.capacity, self.with_gradients || force_gradients)?;
        graph.nodes.extend_from_slice(&self.nodes);
        graph.leaves.extend_from_slice(&self.leaves);
        graph.visited = self.visited.clone();
        graph.gradients = self.gradients.clone();
        graph.accumulators = self.accumulators.clone();
        Ok(graph)
    }

    pub(crate) fn clear(&mut self) {
        self.nodes.clear();
        self.leaves.clear();
        self.visited.clear();
        // Source clears only graph visitation; stale gradients are inaccessible
        // until the next backward expansion replaces their table.
        self.gradients.clear();
        self.accumulators.clear();
    }

    /// # Safety
    /// All transitive tensor sources remain live and exclusively accessible.
    pub(crate) unsafe fn expand(&mut self, root: *mut GgmlTensor) -> Result<()> {
        let mut pending = vec![(root, false)];
        let mut active = HashSet::new();
        while let Some((pointer, after_sources)) = pending.pop() {
            let value = unsafe { *reference(pointer)? };
            if after_sources {
                active.remove(&(pointer as usize));
                let leaf = value.op == 0 && value.flags & FLAG_PARAM == 0;
                let entries = if leaf {
                    &mut self.leaves
                } else {
                    &mut self.nodes
                };
                if entries.len() >= self.capacity {
                    return Err("GGML graph capacity exhausted".into());
                }
                if value.name[0] == 0 {
                    let label = format!("{}_{}", if leaf { "leaf" } else { "node" }, entries.len());
                    set_name(unsafe { reference_mut(pointer)? }, label.as_bytes());
                }
                entries.push(pointer);
                continue;
            }
            if active.contains(&(pointer as usize)) {
                return Err("cyclic GGML tensor sources".into());
            }
            if value.op != 0 {
                unsafe { reference_mut(pointer)? }.flags |= FLAG_COMPUTE;
            }
            if !self.visited.insert(pointer as usize) {
                continue;
            }
            active.insert(pointer as usize);
            pending.push((pointer, true));
            for (slot, source) in value
                .src
                .into_iter()
                .enumerate()
                .rev()
                .filter(|(_, source)| !source.is_null())
            {
                // ggml_cast uses itself as raw CPY destination metadata. It is
                // neither a numerical dependency nor a recursive graph edge.
                if value.op == OpCode::CPY.id() as i32 && slot == 1 && source == pointer {
                    continue;
                }
                pending.push((source, false));
            }
            if pending.len() > self.capacity.saturating_mul(20).saturating_add(1) {
                return Err("GGML graph traversal limit exceeded".into());
            }
        }
        Ok(())
    }

    pub(crate) fn ordered(&self) -> Vec<*mut GgmlTensor> {
        self.leaves.iter().chain(&self.nodes).copied().collect()
    }

    /// # Safety
    /// Graph and context metadata, all sources and optional accumulators are live
    /// and exclusive. Supplied accumulator order matches the forward node list.
    pub(crate) unsafe fn backward(
        &mut self,
        context: &mut GgmlContext,
        supplied: Option<&[*mut GgmlTensor]>,
    ) -> Result<()> {
        if !self.with_gradients || self.nodes.is_empty() {
            return Err("backward expansion requires a nonempty gradient graph".into());
        }
        if supplied.is_some_and(|values| values.len() != self.nodes.len()) {
            return Err("gradient accumulator count differs from forward nodes".into());
        }
        let originals = self.ordered();
        let indices: HashMap<usize, usize> = originals
            .iter()
            .enumerate()
            .map(|(index, &pointer)| (pointer as usize, index))
            .collect();
        let mut forward = Vec::with_capacity(originals.len());
        for &pointer in &originals {
            let tensor = unsafe { reference(pointer)? };
            let lowered = if tensor.op == 0 {
                None
            } else {
                Some(unsafe { lower(tensor)? })
            };
            let sources = match &lowered {
                None => Vec::new(),
                Some(value) => value
                    .sources
                    .iter()
                    .map(|source| {
                        indices
                            .get(&(*source as usize))
                            .copied()
                            .ok_or_else(|| "forward source is absent from its graph".to_string())
                    })
                    .collect::<Result<Vec<_>>>()?,
            };
            let copy_destination =
                if tensor.op == OpCode::CPY.id() as i32 && !tensor.src[1].is_null() {
                    Some(
                        *indices
                            .get(&(tensor.src[1] as usize))
                            .ok_or("CPY destination is absent from its forward graph")?,
                    )
                } else {
                    None
                };
            forward.push(ForwardTensor {
                desc: descriptor(tensor)?,
                op: lowered.map(|value| value.op),
                sources,
                copy_destination,
                parameter: tensor.flags & FLAG_PARAM != 0,
                loss: tensor.flags & FLAG_LOSS != 0,
                has_view_source: !tensor.view_src.is_null(),
            });
        }
        let mut accumulator_pointers = Vec::new();
        let mut specs = Vec::new();
        for (node_index, &pointer) in self.nodes.iter().enumerate() {
            let tensor = unsafe { reference(pointer)? };
            let mut accumulator = supplied.map_or(ptr::null_mut(), |values| values[node_index]);
            if accumulator.is_null() && tensor.flags & FLAG_LOSS != 0 {
                accumulator = unsafe { context.tensor(0, tensor.ne, None, ptr::null_mut(), 0)? };
            }
            if !accumulator.is_null() {
                specs.push(AccumulatorSpec {
                    tensor: indices[&(pointer as usize)],
                    desc: descriptor(unsafe { reference(accumulator)? })?,
                });
                accumulator_pointers.push(accumulator);
            }
        }
        let plan = BackwardPlan::build(
            &forward,
            &specs,
            BackwardLimits {
                max_plan_nodes: self.capacity.saturating_mul(2),
                max_storage_bytes: MAX_GRAPH_BYTES,
            },
        )
        .map_err(|error| error.to_string())?;
        self.gradients.clear();
        self.accumulators.clear();
        for (spec, &pointer) in specs.iter().zip(&accumulator_pointers) {
            self.accumulators
                .insert(originals[spec.tensor] as usize, pointer);
        }
        let mut pointers = Vec::with_capacity(plan.nodes().len());
        let mut event_index = 0;
        for node in plan.nodes() {
            let pointer = match &node.storage {
                PlannedStorage::Forward { tensor } => originals[*tensor],
                _ => match &node.value {
                    PlannedValue::ForwardInput { tensor } => originals[*tensor],
                    PlannedValue::AccumulatorInput { accumulator } => {
                        accumulator_pointers[*accumulator]
                    }
                    PlannedValue::Compute { op, sources } => {
                        let input: Vec<_> = sources.iter().map(|id| pointers[id.index()]).collect();
                        let alias = match node.storage {
                            PlannedStorage::View {
                                source,
                                byte_offset,
                            } => Some((pointers[source.index()], byte_offset)),
                            PlannedStorage::Accumulator { accumulator } => {
                                Some((accumulator_pointers[accumulator], 0))
                            }
                            _ => None,
                        };
                        unsafe { from_core(context, op, node.desc, &input, alias)? }
                    }
                },
            };
            pointers.push(pointer);
            while let Some(event) = plan
                .gradient_events()
                .get(event_index)
                .filter(|event| event.after_nodes <= pointers.len())
            {
                let gradient = pointers[event.gradient.index()];
                let source = originals[event.tensor];
                let label = [
                    b"grad for ".as_slice(),
                    name(unsafe { reference(source)? })?.as_slice(),
                ]
                .concat();
                set_name(unsafe { reference_mut(gradient)? }, &label);
                unsafe { self.expand(gradient)? };
                event_index += 1;
            }
        }
        if event_index != plan.gradient_events().len() {
            return Err("backward plan omitted a metadata publication boundary".into());
        }
        for (index, gradient) in plan.gradients().iter().enumerate() {
            if let Some(id) = gradient {
                self.gradients
                    .insert(originals[index] as usize, pointers[id.index()]);
            }
        }
        Ok(())
    }

    /// # Safety
    /// All graph tensors and accumulators are live and exclusively writable.
    pub(crate) unsafe fn reset(&self) -> Result<()> {
        if !self.with_gradients {
            return Err("graph reset requires gradient storage".into());
        }
        for &pointer in &self.nodes {
            let tensor = unsafe { reference(pointer)? };
            if tensor.op == OpCode::OPT_STEP_ADAMW.id() as i32 {
                for &moment in &tensor.src[2..4] {
                    unsafe { zero(moment)? };
                }
            }
            if let Some(&accumulator) = self.accumulators.get(&(pointer as usize)) {
                if tensor.flags & FLAG_LOSS != 0 {
                    let target = unsafe { reference(accumulator)? };
                    if target.type_ != 0
                        || descriptor(target)?
                            .elements()
                            .map_err(|error| error.to_string())?
                            != 1
                    {
                        return Err("loss gradient seed must be a scalar F32".into());
                    }
                    unsafe { write(target, 0, &1.0f32.to_le_bytes())? };
                } else {
                    unsafe { zero(accumulator)? };
                }
            }
        }
        Ok(())
    }

    /// Execute nodes in native graph order against owned shadow storage. Every
    /// read resolves its current canonical bytes, including views visited before
    /// an in-place writer. Foreign storage changes only after the entire graph
    /// and every destination range have been validated successfully.
    /// # Safety
    /// Every input and writable tensor payload is live and exclusively accessed.
    /// Public buffers are not freed or edited by callbacks during execution.
    pub(crate) unsafe fn compute(&self) -> Result<()> {
        unsafe { self.compute_with_loss_partitions(1) }
    }

    /// Preserve a retained CPU backend's cross-entropy reduction partitions
    /// while executing the existing graph operations serially.
    /// # Safety
    /// The same graph lifetime and exclusive payload contract as compute applies.
    pub(crate) unsafe fn compute_with_loss_partitions(&self, partitions: usize) -> Result<()> {
        if !(1..=256).contains(&partitions) {
            return Err("cross entropy partitions must be in 1..=256".into());
        }
        let mut memory = unsafe { GraphMemory::new(&self.ordered())? };
        for &pointer in &self.nodes {
            let tensor = unsafe { reference(pointer)? };
            if tensor.op == 0
                || [
                    OpCode::RESHAPE,
                    OpCode::VIEW,
                    OpCode::PERMUTE,
                    OpCode::TRANSPOSE,
                ]
                .iter()
                .any(|code| tensor.op == code.id() as i32)
            {
                // These nodes describe aliases. The original CPU backend does
                // not copy their old values back over later storage updates.
                continue;
            }
            // The frozen CPU dispatcher skips empty results before entering
            // these kernels, including their dtype/stride/division checks.
            let sequence = [OpCode::REPEAT, OpCode::CONCAT, OpCode::ARANGE]
                .iter()
                .any(|code| tensor.op == code.id() as i32);
            if sequence && tensor.ne.contains(&0) {
                continue;
            }
            if tensor.ne.contains(&0)
                && [
                    OpCode::ACC,
                    OpCode::ADD_ID,
                    OpCode::MUL_MAT_ID,
                    OpCode::SET,
                    OpCode::SOFT_MAX,
                    OpCode::PAD,
                    OpCode::PAD_REFLECT_1D,
                    OpCode::ROLL,
                    OpCode::TRI,
                    OpCode::ARGSORT,
                    OpCode::TOP_K,
                    OpCode::TOP_K_MASK,
                    OpCode::WIN_PART,
                    OpCode::WIN_UNPART,
                    OpCode::GET_REL_POS,
                    OpCode::ADD_REL_POS,
                    OpCode::SOLVE_TRI,
                    OpCode::LIGHTNING_INDEXER,
                    OpCode::FLASH_ATTN_EXT,
                    OpCode::DSV4_HC_COMB,
                    OpCode::DSV4_HC_PRE,
                    OpCode::DSV4_HC_POST,
                    OpCode::SSM_CONV,
                    OpCode::SSM_SCAN,
                    OpCode::RWKV_WKV6,
                    OpCode::GATED_LINEAR_ATTN,
                    OpCode::RWKV_WKV7,
                    OpCode::GATED_DELTA_NET,
                    OpCode::IM2COL,
                    OpCode::IM2COL_BACK,
                    OpCode::IM2COL_3D,
                    OpCode::COL2IM_1D,
                    OpCode::CONV_TRANSPOSE_1D,
                    OpCode::CONV_TRANSPOSE_2D,
                    OpCode::CONV_2D,
                    OpCode::CONV_2D_DW,
                    OpCode::CONV_3D,
                    OpCode::POOL_1D,
                    OpCode::UPSCALE,
                ]
                .iter()
                .any(|code| tensor.op == code.id() as i32)
            {
                // The frozen CPU dispatcher skips an empty output before
                // inspecting its operation parameters or invoking its kernel.
                // Keep the existing earlier checked descriptor admission.
                continue;
            }
            if unsafe {
                crate::ggml_parameterized_activation::execute_if_needed(
                    &mut memory,
                    pointer,
                    tensor,
                )?
            } {
                continue;
            }
            if [OpCode::WIN_PART, OpCode::WIN_UNPART, OpCode::GET_REL_POS]
                .iter()
                .any(|code| tensor.op == code.id() as i32)
            {
                unsafe { crate::ggml_window::execute(&mut memory, pointer, tensor)? };
                continue;
            }
            let mut lowered = unsafe { lower(tensor)? };
            if matches!(
                lowered.op,
                Op::SsmConv
                    | Op::SsmScan { .. }
                    | Op::RwkvWkv6
                    | Op::GatedLinearAttn { .. }
                    | Op::RwkvWkv7
                    | Op::GatedDeltaNet { .. }
            ) {
                crate::ggml_recurrent_constructors::require_output(
                    &memory,
                    pointer,
                    tensor,
                    &lowered.sources,
                )?;
            }
            if matches!(
                lowered.op,
                Op::Im2col { .. }
                    | Op::Im2colBack { .. }
                    | Op::Im2col3d { .. }
                    | Op::Col2im1d { .. }
            ) {
                unsafe {
                    crate::ggml_conv_composites::require_output(
                        &memory,
                        pointer,
                        tensor,
                        &lowered.sources,
                    )?
                };
            }
            if matches!(
                lowered.op,
                Op::ConvTranspose1d { .. }
                    | Op::ConvTranspose2d { .. }
                    | Op::Conv2d { .. }
                    | Op::Conv2dDepthwise { .. }
                    | Op::Conv3d { .. }
                    | Op::Pool1d { .. }
                    | Op::Resize { .. }
            ) {
                crate::ggml_conv_constructors::require_disjoint_output(
                    &memory,
                    pointer,
                    &lowered.sources,
                )?;
            }
            if matches!(lowered.op, Op::FlashAttnExt { .. }) {
                for &source in &lowered.sources {
                    if memory.overlap_offset(pointer, source)?.is_some() {
                        return Err(
                            "FLASH_ATTN_EXT output/input overlap requires native live-write execution".into(),
                        );
                    }
                }
            }
            if matches!(
                lowered.op,
                Op::Dsv4HcComb { .. }
                    | Op::Dsv4HcPre
                    | Op::Dsv4HcPreGated { .. }
                    | Op::Dsv4HcPost { .. }
            ) {
                crate::ggml_hyperconnection::require_disjoint_output(
                    &memory,
                    pointer,
                    &lowered.sources,
                )?;
            }
            if matches!(
                lowered.op,
                Op::AddRelativePosition | Op::SolveTriangular | Op::LightningIndexer
            ) {
                crate::ggml_attention_aux::require_output(
                    &memory,
                    pointer,
                    tensor,
                    &lowered.sources,
                )?;
            }
            if matches!(lowered.op, Op::AddId | Op::MatMulId) {
                crate::ggml_moe::require_disjoint_output(&memory, pointer, &lowered.sources)?;
            }
            if matches!(lowered.op, Op::TopKMask { .. }) {
                unsafe { crate::ggml_indexing::execute_mask(&mut memory, pointer, tensor)? };
                continue;
            }
            if matches!(lowered.op, Op::Argsort { .. } | Op::TopK { .. })
                && memory
                    .overlap_offset(pointer, lowered.sources[0])?
                    .is_some()
            {
                return Err(
                    "sort input/output overlap is outside the qualified native sort domain".into(),
                );
            }
            if matches!(
                lowered.op,
                Op::Pad { .. } | Op::PadReflect1d { .. } | Op::Roll { .. } | Op::Tri { .. }
            ) && unsafe {
                crate::ggml_spatial::execute_live_if_needed(
                    &mut memory,
                    pointer,
                    tensor,
                    &lowered.op,
                )?
            } {
                continue;
            }
            if sequence {
                crate::ggml_sequence::validate_destination(tensor)?;
                if matches!(lowered.op, Op::Repeat { .. } | Op::Concat { .. }) {
                    let sources = lowered
                        .sources
                        .iter()
                        .map(|&source| descriptor(unsafe { reference(source)? }))
                        .collect::<Result<Vec<_>>>()?;
                    let plan = llama_tensor::SequenceCopyPlan::new(
                        &lowered.op,
                        &sources,
                        descriptor(tensor)?,
                    )
                    .map_err(|error| error.to_string())?;
                    if plan.logical_bytes() > MAX_GRAPH_BYTES {
                        return Err(
                            "sequence logical copy exceeds the supported graph byte limit".into(),
                        );
                    }
                    plan.visit(|operation| {
                        memory.copy_live(pointer, lowered.sources[operation.source], operation)
                    })?;
                    continue;
                }
            }
            if matches!(lowered.op, Op::MatMul) {
                for &source in &tensor.src[..2] {
                    let desc = descriptor(unsafe { reference(source)? })?;
                    if desc.nb[0] != desc.dtype.type_size() {
                        return Err(
                            "frozen CPU MUL_MAT requires contiguous rows for both operands".into(),
                        );
                    }
                }
            }
            if matches!(lowered.op, Op::Add | Op::Sub | Op::Mul | Op::Div) {
                let a = descriptor(unsafe { reference(tensor.src[0])? })?;
                // Quantized ADD uses its separate native kernel. The frozen
                // non-quantized binary dispatcher accepts these seven triples.
                if !matches!(lowered.op, Op::Add) || a.dtype.block_size() == 1 {
                    let b = descriptor(unsafe { reference(tensor.src[1])? })?;
                    let output = descriptor(tensor)?;
                    if !matches!(
                        (a.dtype.id(), b.dtype.id(), output.dtype.id()),
                        (0, 0, 0)
                            | (1, 1, 1)
                            | (30, 30, 30)
                            | (30, 0, 30)
                            | (30, 0, 0)
                            | (1, 0, 1)
                            | (1, 0, 0)
                    ) {
                        return Err("unsupported frozen CPU binary operand types".into());
                    }
                    if a.nb[0] != a.dtype.type_size() || output.nb[0] != output.dtype.type_size() {
                        return Err("frozen CPU binary operations require contiguous rows for their first operand and destination".into());
                    }
                }
            }
            if matches!(lowered.op, Op::Clamp { .. }) {
                let source = descriptor(unsafe { reference(tensor.src[0])? })?;
                let output = descriptor(tensor)?;
                // Both frozen CLAMP kernels assert the source and destination
                // scalar strides, even when an extent of one does not use it.
                let width = source.dtype.type_size();
                if source.nb[0] != width || output.nb[0] != width {
                    return Err(
                        "frozen CPU CLAMP requires contiguous rows for its source and destination"
                            .into(),
                    );
                }
            }
            let update = match lowered.op {
                Op::AccInplace { strides, offset } => Some((strides, offset, true)),
                Op::Set { strides, offset } if tensor.op_params[4] != 0 => {
                    Some((strides, offset, false))
                }
                _ => None,
            };
            if let Some((strides, offset, accumulate)) = update
                && let Some(contribution_offset) =
                    memory.overlap_offset(lowered.sources[0], lowered.sources[1])?
            {
                lowered.op = if accumulate {
                    Op::AccInplaceAliased {
                        strides,
                        offset,
                        contribution_offset,
                    }
                } else {
                    Op::SetInplaceAliased {
                        strides,
                        offset,
                        contribution_offset,
                    }
                };
            }
            if matches!(lowered.op, Op::OptStepAdamW { .. } | Op::OptStepSgd { .. }) {
                memory.require_disjoint(&lowered.sources)?;
            }
            if matches!(lowered.op, Op::CrossEntropyLoss) {
                let logits = memory.snapshot(lowered.sources[0])?;
                let labels = memory.snapshot(lowered.sources[1])?;
                let value = llama_tensor::cross_entropy_loss_with_partitions(
                    &logits,
                    &labels,
                    partitions,
                    &std::sync::atomic::AtomicBool::new(false),
                )
                .map_err(|error| error.to_string())?;
                memory.store(pointer, &value)?;
                continue;
            }
            let mut graph = Graph::new();
            let inputs = lowered
                .sources
                .iter()
                .map(|&source| memory.snapshot(source).map(|value| graph.input(value)))
                .collect::<Result<Vec<_>>>()?;
            if let Op::OptStepAdamW { limits } = lowered.op {
                let step = graph
                    .adamw_step(
                        inputs.try_into().map_err(|_| "AdamW needs five inputs")?,
                        limits,
                    )
                    .map_err(|error| error.to_string())?;
                let values = graph
                    .evaluate_many(&[step.weights, step.first_moment, step.second_moment])
                    .map_err(|error| error.to_string())?;
                let layout = descriptor(unsafe { reference(tensor.src[0])? })?;
                memory.store_optimizer(tensor.src[2], &values[1], layout)?;
                memory.store_optimizer(tensor.src[3], &values[2], layout)?;
                memory.store_optimizer(pointer, &values[0], layout)?;
            } else {
                let flat_output = matches!(lowered.op, Op::Arange { .. } | Op::Pad { .. });
                let flat_rows = matches!(lowered.op, Op::Argsort { .. } | Op::TopK { .. });
                let output = match lowered.op {
                    Op::Arange { start, stop, step } => graph.arange_kernel(start, stop, step),
                    op => graph.op(op, &inputs),
                }
                .map_err(|error| error.to_string())?;
                let value = graph.evaluate(output).map_err(|error| error.to_string())?;
                if flat_output {
                    memory.store_contiguous(pointer, &value)?;
                } else if flat_rows {
                    memory.store_flat_rows(pointer, &value)?;
                } else {
                    memory.store(pointer, &value)?;
                }
            }
        }
        unsafe { memory.publish() }
    }
}

/// # Safety
/// Tensor payload is live and exclusive. Empty tensors require no payload.
pub(crate) unsafe fn zero(pointer: *mut GgmlTensor) -> Result<()> {
    let tensor = unsafe { reference(pointer)? };
    let bytes = crate::ggml_storage::tensor_nbytes(tensor)?;
    if bytes == 0 {
        return Ok(());
    }
    let data = zeros(bytes)?;
    unsafe { write(tensor, 0, &data) }
}

pub(crate) fn graph_nbytes(size: usize, gradients: bool) -> Result<usize> {
    const PRIMES: [usize; 32] = [
        2, 3, 5, 11, 17, 37, 67, 131, 257, 521, 1031, 2053, 4099, 8209, 16411, 32771, 65537,
        131101, 262147, 524309, 1048583, 2097169, 4194319, 8388617, 16777259, 33554467, 67108879,
        134217757, 268435459, 536870923, 1073741827, 2147483659,
    ];
    let minimum = size.checked_mul(2).ok_or("graph hash size overflow")?;
    let hash = PRIMES
        .into_iter()
        .find(|&prime| prime >= minimum)
        .unwrap_or(minimum | 1);
    let mut bytes = 96usize;
    let arrays = [
        (size, 8),
        (size, 8),
        (hash, 4),
        (hash, 8),
        (if gradients { hash } else { 0 }, 8),
        (if gradients { hash } else { 0 }, 8),
        (hash.div_ceil(32), 4),
    ];
    for (count, width) in arrays {
        bytes = bytes
            .checked_add(width - 1)
            .ok_or("graph alignment overflow")?
            & !(width - 1);
        bytes = bytes
            .checked_add(
                count
                    .checked_mul(width)
                    .ok_or("graph table size overflow")?,
            )
            .ok_or("graph metadata size overflow")?;
    }
    Ok(bytes)
}

pub(crate) fn graph_overhead(size: usize, gradients: bool) -> Result<usize> {
    let bytes = graph_nbytes(size, gradients)?;
    (bytes
        .checked_add(15)
        .ok_or("graph overhead alignment overflow")?
        & !15)
        .checked_add(32)
        .ok_or_else(|| "graph overhead overflow".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use llama_tensor::{DType, TensorDesc};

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
    fn retained_loss_partitions_reach_scheduler_execution() {
        let mut logits = vec![0.0f32; 16];
        let mut labels = vec![0.0f32; 16];
        for row in 0..8 {
            logits[2 * row + 1] = if row % 5 == 1 { 33_554_432.0 } else { 20.0 };
            labels[2 * row] = 1.0;
        }
        let original_logits = logits.clone();
        let original_labels = labels.clone();
        let mut result = 0.0f32;
        let mut a = tensor([2, 8, 1, 1], logits.as_mut_ptr().cast());
        let mut b = tensor([2, 8, 1, 1], labels.as_mut_ptr().cast());
        let mut loss = tensor([1; 4], ptr::from_mut(&mut result).cast());
        loss.op = OpCode::CROSS_ENTROPY_LOSS.id() as i32;
        loss.src[0] = &mut *a;
        loss.src[1] = &mut *b;
        let mut graph = GgmlGraph::new(8, false).unwrap();
        let mut backend = crate::ggml_backend::GgmlBackend { threads: 1 };
        let mut scheduler = crate::ggml_backend::GgmlScheduler::new(&mut backend, 8).unwrap();
        // SAFETY: graph descriptors and disjoint owned payloads remain live,
        // with exclusive access for traversal and every completed evaluation.
        unsafe { graph.expand(&mut *loss).unwrap() };
        for (partitions, expected) in [(1, 1_258_291_214), (4, 1_258_291_215), (1, 1_258_291_214)] {
            scheduler.set_loss_partitions(partitions).unwrap();
            unsafe { scheduler.compute(&mut graph).unwrap() };
            assert_eq!(result.to_bits(), expected);
        }
        assert!(scheduler.set_loss_partitions(0).is_err());
        assert!(scheduler.set_loss_partitions(257).is_err());
        unsafe { scheduler.compute(&mut graph).unwrap() };
        assert_eq!(result.to_bits(), 1_258_291_214);
        // This correction does not broaden the separate public CPU admission.
        backend.threads = 4;
        assert!(unsafe { scheduler.compute(&mut graph) }.is_err());
        assert_eq!(backend.threads, 4);
        assert_eq!(logits, original_logits);
        assert_eq!(labels, original_labels);
    }

    #[test]
    fn partial_view_write_is_visible_to_a_later_base_read() {
        let mut values = vec![1.0f32, 2.0, 3.0, 4.0];
        let mut result = 0.0f32;
        let mut base = tensor([4, 1, 1, 1], values.as_mut_ptr().cast());
        let mut view = tensor([2, 1, 1, 1], values.as_mut_ptr().wrapping_add(1).cast());
        view.op = OpCode::VIEW.id() as i32;
        view.src[0] = &mut *base;
        view.view_src = &mut *base;
        view.view_offs = 4;
        view.op_params[0] = 4;
        let mut update = Box::new(*view);
        update.op = OpCode::SCALE.id() as i32;
        update.src[0] = &mut *view;
        update.op_params = [0; 16];
        update.op_params[0] = 2.0f32.to_bits() as i32;
        let mut sum = tensor([1; 4], ptr::from_mut(&mut result).cast());
        sum.op = OpCode::SUM.id() as i32;
        sum.src[0] = &mut *base;
        let mut graph = GgmlGraph::new(16, false).unwrap();
        // SAFETY: all descriptors and exclusively owned payloads stay live for
        // graph traversal, private evaluation and the final publication.
        unsafe {
            graph.expand(&mut *update).unwrap();
            graph.expand(&mut *sum).unwrap();
            graph.compute().unwrap();
        }
        assert_eq!(values, [1.0, 4.0, 6.0, 4.0]);
        assert_eq!(result, 15.0);
    }

    #[test]
    fn a_view_visited_before_a_writer_reads_the_updated_storage() {
        let mut values = vec![1.0f32, 2.0];
        let mut result = 0.0f32;
        let mut base = tensor([2, 1, 1, 1], values.as_mut_ptr().cast());
        let mut view = tensor([2, 1, 1, 1], values.as_mut_ptr().cast());
        view.op = OpCode::VIEW.id() as i32;
        view.src[0] = &mut *base;
        view.view_src = &mut *base;
        let mut update = Box::new(*view);
        update.op = OpCode::SCALE.id() as i32;
        update.op_params[0] = 3.0f32.to_bits() as i32;
        let mut sum = tensor([1; 4], ptr::from_mut(&mut result).cast());
        sum.op = OpCode::SUM.id() as i32;
        sum.src[0] = &mut *view;
        let mut graph = GgmlGraph::new(16, false).unwrap();
        // SAFETY: descriptors and vector/scalar storage remain live/exclusive.
        unsafe {
            graph.expand(&mut *view).unwrap();
            graph.expand(&mut *update).unwrap();
            graph.expand(&mut *sum).unwrap();
            graph.compute().unwrap();
        }
        assert_eq!(values, [3.0, 6.0]);
        assert_eq!(result, 9.0);
    }

    #[test]
    fn cast_self_destination_is_metadata_and_does_not_form_a_cycle() {
        let mut input = vec![2.0f32, 4.0];
        let mut output = vec![0.0f32; 2];
        let mut source = tensor([2, 1, 1, 1], input.as_mut_ptr().cast());
        let mut cast = tensor([2, 1, 1, 1], output.as_mut_ptr().cast());
        let cast_pointer = ptr::from_mut(cast.as_mut());
        cast.op = OpCode::CPY.id() as i32;
        cast.src[0] = &mut *source;
        cast.src[1] = cast_pointer;
        let mut graph = GgmlGraph::new(8, false).unwrap();
        // SAFETY: the intentional self slot is metadata; both actual payloads
        // are distinct, live and exclusively held by this test.
        unsafe {
            graph.expand(&mut *cast).unwrap();
            graph.compute().unwrap();
        }
        assert_eq!(graph.nodes.len(), 1);
        assert_eq!(graph.leaves.len(), 1);
        assert_eq!(output, input);
        assert_eq!(cast.src[1], cast_pointer);
    }

    #[test]
    fn binary_stride_assertion_occurs_at_compute_before_foreign_publication() {
        let mut values = vec![1.0f32, 2.0, 3.0, 4.0];
        let mut one = 1.0f32;
        let mut output = vec![42.0f32; 4];
        let mut base = tensor([2, 2, 1, 1], values.as_mut_ptr().cast());
        let mut update = Box::new(*base);
        update.op = OpCode::SCALE.id() as i32;
        update.src[0] = &mut *base;
        update.view_src = &mut *base;
        update.op_params[0] = 2.0f32.to_bits() as i32;
        let mut transpose = Box::new(*base);
        transpose.op = OpCode::TRANSPOSE.id() as i32;
        transpose.nb.swap(0, 1);
        transpose.src[0] = &mut *base;
        transpose.view_src = &mut *base;
        let mut scalar = tensor([1; 4], ptr::from_mut(&mut one).cast());
        let mut multiply = tensor([2, 2, 1, 1], output.as_mut_ptr().cast());
        multiply.op = OpCode::MUL.id() as i32;
        multiply.src[0] = &mut *transpose;
        multiply.src[1] = &mut *scalar;
        let mut graph = GgmlGraph::new(16, false).unwrap();
        // SAFETY: all raw descriptors/payloads remain live/exclusive. The valid
        // first node may modify shadows only; the second must fail at compute.
        unsafe {
            graph.expand(&mut *update).unwrap();
            graph.expand(&mut *multiply).unwrap();
            assert!(graph.compute().unwrap_err().contains("contiguous rows"));
        }
        assert_eq!(values, [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(output, [42.0; 4]);
    }

    #[test]
    fn aliased_contribution_updates_stay_private_after_a_later_failure() {
        for accumulate in [false, true] {
            let initial = vec![10.0f32, 20.0, 30.0, 40.0];
            let mut values = initial.clone();
            let mut one = 1.0f32;
            let mut output = vec![42.0f32; 4];
            let mut base = tensor([4, 1, 1, 1], values.as_mut_ptr().cast());
            let mut contribution = tensor([1, 2, 1, 1], values.as_mut_ptr().cast());
            let stride = if accumulate { 0 } else { 4 };
            contribution.nb = [4, stride, stride * 2, stride * 2];
            contribution.op = OpCode::VIEW.id() as i32;
            contribution.src[0] = &mut *base;
            contribution.view_src = &mut *base;
            let mut update = Box::new(*base);
            let operation = if accumulate { OpCode::ACC } else { OpCode::SET };
            update.op = operation.id() as i32;
            update.src[0] = &mut *base;
            update.src[1] = &mut *contribution;
            update.view_src = &mut *base;
            update.op_params[..5].copy_from_slice(&[stride as i32, 0, 0, stride as i32, 1]);
            let mut transpose = Box::new(*base);
            transpose.op = OpCode::TRANSPOSE.id() as i32;
            transpose.ne.swap(0, 1);
            transpose.nb.swap(0, 1);
            transpose.src[0] = &mut *base;
            transpose.view_src = &mut *base;
            let mut scalar = tensor([1; 4], ptr::from_mut(&mut one).cast());
            let mut multiply = tensor([1, 4, 1, 1], output.as_mut_ptr().cast());
            multiply.op = OpCode::MUL.id() as i32;
            multiply.src[0] = &mut *transpose;
            multiply.src[1] = &mut *scalar;
            let mut graph = GgmlGraph::new(16, false).unwrap();
            // SAFETY: descriptors and raw payloads are live and exclusive. The
            // valid alias operation writes only owned shadows; the later
            // non-contiguous MUL must fail before any foreign publication.
            unsafe {
                graph.expand(&mut *update).unwrap();
                graph.expand(&mut *multiply).unwrap();
                assert!(graph.compute().unwrap_err().contains("contiguous rows"));
            }
            assert_eq!(values, initial);
            assert_eq!(output, [42.0; 4]);
        }
    }

    #[test]
    fn overlapping_acc_preserves_the_native_in_place_flag() {
        for inplace in [false, true] {
            let mut base_values = vec![10.0f32, 20.0, 30.0, 40.0];
            let mut contributions = vec![2.0f32, 3.0];
            let mut output = vec![0.0f32; 4];
            let mut base = tensor([4, 1, 1, 1], base_values.as_mut_ptr().cast());
            let mut values = tensor([1, 2, 1, 1], contributions.as_mut_ptr().cast());
            let destination = if inplace {
                base_values.as_mut_ptr()
            } else {
                output.as_mut_ptr()
            };
            let mut update = tensor([4, 1, 1, 1], destination.cast());
            update.op = OpCode::ACC.id() as i32;
            update.src[0] = &mut *base;
            update.src[1] = &mut *values;
            update.op_params[4] = i32::from(inplace);
            if inplace {
                update.view_src = &mut *base;
            }
            let mut graph = GgmlGraph::new(16, false).unwrap();
            // SAFETY: all descriptors and their payloads remain live. Only
            // native in-place ACC aliases its destination with the base.
            // The contribution allocation is distinct and remains immutable.
            unsafe {
                graph.expand(&mut *update).unwrap();
                graph.compute().unwrap();
            }
            if inplace {
                assert_eq!(base_values, [15.0, 20.0, 30.0, 40.0]);
            } else {
                assert_eq!(output, [13.0, 20.0, 30.0, 40.0]);
                assert_eq!(base_values, [10.0, 20.0, 30.0, 40.0]);
            }
            assert_eq!(contributions, [2.0, 3.0]);
        }
    }
}
