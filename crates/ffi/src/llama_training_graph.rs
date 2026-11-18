//! Lower the safe Llama training plan into live, source-shaped C descriptors.
//!
//! This layer owns only transient graph metadata and input storage. Weights
//! retain their model-arena addresses; kernels execute through the same GGML
//! graph adapter used by the public optimizer API.

use crate::ggml_context::GgmlContext;
use crate::ggml_graph::{GgmlGraph, graph_nbytes, graph_overhead};
use crate::ggml_memory::{MAX_GRAPH_BYTES, allocate_tensors, descriptor, read, write, zeros};
use crate::ggml_ops::{from_core, name, set_name};
use crate::ggml_storage::{CpuBuffer, tensor_nbytes};
use crate::ggml_types::{FLAG_INPUT, GgmlInitParams};
use crate::{GgmlTensor, Result, reference, reference_mut};
use llama_model_runtime::training::{
    TrainingInput, TrainingPlan, TrainingStorage, TrainingValueKind,
};
use std::ptr;
use std::sync::Arc;

pub(crate) struct LlamaTrainingGraph {
    // Optimizer callbacks may inspect these descriptors until this owner drops.
    pub(crate) context: Box<GgmlContext>,
    _inputs: Option<Arc<CpuBuffer>>,
    pub(crate) graph: *mut GgmlGraph,
    pub(crate) tokens: *mut GgmlTensor,
    pub(crate) logits: *mut GgmlTensor,
    cache_keys: Vec<*mut GgmlTensor>,
    cache_values: Vec<*mut GgmlTensor>,
}

fn elements_as_i64(values: [usize; 4]) -> Result<[i64; 4]> {
    let mut output = [0; 4];
    for (out, value) in output.iter_mut().zip(values) {
        *out = i64::try_from(value).map_err(|_| "training tensor dimension exceeds INT64_MAX")?;
    }
    Ok(output)
}

impl LlamaTrainingGraph {
    /// # Safety
    /// The model pointers are live, exclusive descriptors for the complete
    /// graph/callback lifetime. Input bytes are owned snapshots of the actual
    /// native batch and its cache, never substituted numerical fixtures.
    pub(crate) unsafe fn new(
        plan: &TrainingPlan,
        model: &[*mut GgmlTensor],
        capacity: usize,
        layers: usize,
        mut input_bytes: impl FnMut(&TrainingInput) -> Result<Vec<u8>>,
    ) -> Result<Self> {
        if capacity == 0
            || capacity > crate::MAX_FOREIGN_ELEMENTS
            || plan.values.len() > capacity
            || layers > 512
        {
            return Err("training graph exceeds its metadata capacity".into());
        }
        // The native forward owner and its optimizer metadata owner coexist.
        // Keep their complete capacity, including three graph tables, in this
        // single private owner; no public descriptor is moved after creation.
        let metadata = capacity
            .checked_mul(5)
            .and_then(|n| n.checked_mul(368))
            .and_then(|n| n.checked_add(graph_overhead(capacity, false).ok()?))
            .and_then(|n| n.checked_add(graph_overhead(capacity, true).ok()?.checked_mul(2)?))
            .ok_or("training graph metadata size overflow")?;
        if metadata > MAX_GRAPH_BYTES {
            return Err("training graph metadata exceeds the owned memory limit".into());
        }
        let mut context = unsafe {
            GgmlContext::new(GgmlInitParams {
                mem_size: metadata,
                mem_buffer: ptr::null_mut(),
                no_alloc: 1,
            })?
        };
        let graph = context.graph(
            GgmlGraph::new(capacity, false)?,
            graph_nbytes(capacity, false)?,
        )?;
        let mut pointers = Vec::new();
        pointers
            .try_reserve_exact(plan.values.len())
            .map_err(|_| "training descriptor table allocation failed")?;
        let mut input_storage = Vec::new();
        let mut payloads = Vec::new();
        let mut cache_keys = vec![ptr::null_mut(); layers];
        let mut cache_values = vec![ptr::null_mut(); layers];
        let mut event = 0;
        for value in &plan.values {
            let pointer = match &value.value {
                TrainingValueKind::Input(TrainingInput::Weight {
                    arena_index,
                    name: expected_name,
                }) => {
                    let pointer = *model
                        .get(*arena_index)
                        .ok_or("training weight slot is outside its arena")?;
                    let tensor = unsafe { reference(pointer)? };
                    if descriptor(tensor)? != value.desc
                        || name(tensor)? != expected_name.as_bytes()
                    {
                        return Err(
                            "training weight role or descriptor changed after planning".into()
                        );
                    }
                    pointer
                }
                TrainingValueKind::Input(input) => {
                    let pointer = unsafe {
                        context.tensor(
                            value.desc.dtype.id() as i32,
                            elements_as_i64(value.desc.ne)?,
                            Some(value.desc.nb),
                            ptr::null_mut(),
                            0,
                        )?
                    };
                    let bytes = input_bytes(input)?;
                    if bytes.len() != tensor_nbytes(unsafe { reference(pointer)? })? {
                        return Err(
                            "native training input snapshot has the wrong byte length".into()
                        );
                    }
                    input_storage.push(pointer);
                    payloads.push(bytes);
                    match input {
                        TrainingInput::CacheKeys { layer } => {
                            *cache_keys
                                .get_mut(*layer)
                                .ok_or("invalid training key-cache layer")? = pointer;
                        }
                        TrainingInput::CacheValues { layer } => {
                            *cache_values
                                .get_mut(*layer)
                                .ok_or("invalid training value-cache layer")? = pointer;
                        }
                        _ => {}
                    }
                    pointer
                }
                TrainingValueKind::Compute { op, sources } => {
                    let inputs = sources
                        .iter()
                        .map(|source| {
                            pointers.get(source.index()).copied().ok_or_else(|| {
                                "training operation references a future descriptor".to_string()
                            })
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let alias = match value.storage {
                        TrainingStorage::Fresh => None,
                        TrainingStorage::View {
                            source,
                            byte_offset,
                        } => Some((
                            *pointers
                                .get(source.index())
                                .ok_or("training storage references a future descriptor")?,
                            byte_offset,
                        )),
                    };
                    let pointer =
                        unsafe { from_core(&mut context, op, value.desc, &inputs, alias)? };
                    if let Some(destination) = value.copy_destination {
                        let destination = *pointers
                            .get(destination.index())
                            .ok_or("training copy destination is not yet constructed")?;
                        let source_name = name(unsafe { reference(inputs[0])? })?;
                        let destination_name = name(unsafe { reference(destination)? })?;
                        let label = if destination_name.is_empty() {
                            [source_name.as_slice(), b" (copy)"].concat()
                        } else {
                            [
                                destination_name.as_slice(),
                                b" (copy of ",
                                source_name.as_slice(),
                                b")",
                            ]
                            .concat()
                        };
                        let tensor = unsafe { reference_mut(pointer)? };
                        tensor.src[1] = destination;
                        set_name(tensor, &label);
                    }
                    if let Some(precision) = value.matmul_acc_precision {
                        unsafe { reference_mut(pointer)? }.op_params[0] = precision;
                    }
                    pointer
                }
            };
            if !matches!(
                &value.value,
                TrainingValueKind::Input(TrainingInput::Weight { .. })
            ) {
                let tensor = unsafe { reference_mut(pointer)? };
                if let Some(label) = &value.name {
                    set_name(tensor, label.as_bytes());
                }
                if value.input_flag {
                    tensor.flags |= FLAG_INPUT;
                }
            }
            pointers.push(pointer);
            while let Some(expansion) = plan
                .expansion_events
                .get(event)
                .filter(|entry| entry.after_values <= pointers.len())
            {
                let root = *pointers
                    .get(expansion.root.index())
                    .ok_or("training graph root is not yet constructed")?;
                unsafe { reference_mut(graph)?.expand(root)? };
                event += 1;
            }
        }
        if event != plan.expansion_events.len() {
            return Err("training plan has an unrealized expansion event".into());
        }
        let inputs = unsafe { allocate_tensors(&input_storage)? };
        for (&pointer, bytes) in input_storage.iter().zip(&payloads) {
            unsafe { write(reference(pointer)?, 0, bytes)? };
        }
        let tokens = *pointers
            .get(plan.tokens.index())
            .ok_or("training token input is missing")?;
        let logits = *pointers
            .get(plan.logits.index())
            .ok_or("training output is missing")?;
        Ok(Self {
            context,
            _inputs: inputs,
            graph,
            tokens,
            logits,
            cache_keys,
            cache_values,
        })
    }

    /// # Safety
    /// The completed graph is idle and no callback or foreign pointer writes its
    /// live cache inputs while their actual post-compute payloads are copied.
    pub(crate) unsafe fn cache_payloads(&self) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
        let mut output = Vec::new();
        output
            .try_reserve_exact(self.cache_keys.len())
            .map_err(|_| "training cache output allocation failed")?;
        for (&key, &value) in self.cache_keys.iter().zip(&self.cache_values) {
            let key = unsafe { reference(key)? };
            let value = unsafe { reference(value)? };
            let mut keys = zeros(tensor_nbytes(key)?)?;
            let mut values = zeros(tensor_nbytes(value)?)?;
            unsafe {
                read(key, 0, &mut keys)?;
                read(value, 0, &mut values)?;
            }
            output.push((keys, values));
        }
        Ok(output)
    }
}
