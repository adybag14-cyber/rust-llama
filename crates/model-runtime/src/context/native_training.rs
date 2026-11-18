//! Actual native memory bindings for one-stream dense Llama optimizer batches.
//! Preparing publishes the source memory-apply phase. It does not evaluate the
//! model. Completed raw graph cache bytes are imported without recomputation.
use super::native_kv::KvBuffer;
use super::{Cell, NativeContext, NativeExecutionStats, NativeKvType, copy_values, invalid};
use crate::llama::LayerProjection;
use crate::training::{LlamaTrainingBatch, TrainingCacheDescriptors, validate_training_rope};
use crate::{AdapterSet, Error, Model, Result};
use llama_tensor::{DType, Graph, Op, RopeExtOptions, Tensor, TensorDesc};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct NativeTrainingOptions {
    pub full: bool,
    /// Resolved at context creation, before opt_init changes n_ctx_train.
    pub rope: RopeExtOptions,
    /// Actual optional source factor payload for each model layer.
    pub rope_factors: Vec<Option<Vec<f32>>>,
}
impl NativeTrainingOptions {
    pub(super) fn owned_bytes(&self) -> Result<usize> {
        self.rope_factors.iter().try_fold(
            add(
                std::mem::size_of::<Self>() + 2 * std::mem::size_of::<usize>(),
                mul(
                    self.rope_factors.capacity(),
                    std::mem::size_of::<Option<Vec<f32>>>(),
                )?,
            )?,
            |bytes, factors| {
                add(
                    bytes,
                    factors.as_ref().map_or(Ok(0), |v| mul(v.capacity(), 4))?,
                )
            },
        )
    }
}

/// Whole native cache tensor payloads, including masked and unused cells.
/// K is row-major. V bytes use the cache layout selected at context creation.
#[derive(Clone, Debug)]
pub struct NativeTrainingCache {
    pub descriptors: TrainingCacheDescriptors,
    pub keys: Vec<u8>,
    pub values: Vec<u8>,
}

#[derive(Debug)]
pub struct NativeTrainingBatch {
    layout: LlamaTrainingBatch,
    tokens: Vec<i32>,
    positions: Vec<i32>,
    output_ids: Vec<i32>,
    attention_mask: Vec<f32>,
    key_indices: Vec<i64>,
    value_indices: Vec<i64>,
    cache_inputs: Vec<NativeTrainingCache>,
    expected_cells: Vec<Cell>,
    expected_head: usize,
    expected_copies: Vec<(usize, usize)>,
    options: Arc<NativeTrainingOptions>,
}
impl NativeTrainingBatch {
    pub fn layout(&self) -> LlamaTrainingBatch {
        self.layout
    }
    pub fn tokens(&self) -> &[i32] {
        &self.tokens
    }
    pub fn positions(&self) -> &[i32] {
        &self.positions
    }
    pub fn output_ids(&self) -> &[i32] {
        &self.output_ids
    }
    pub fn attention_mask(&self) -> &[f32] {
        &self.attention_mask
    }
    pub fn key_indices(&self) -> &[i64] {
        &self.key_indices
    }
    pub fn value_indices(&self) -> &[i64] {
        &self.value_indices
    }
    pub fn cache_inputs(&self) -> &[NativeTrainingCache] {
        &self.cache_inputs
    }
    pub fn options(&self) -> &NativeTrainingOptions {
        &self.options
    }
}

fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .ok_or_else(|| invalid("training memory size overflow"))
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| invalid("training memory size overflow"))
}
fn tensor<T>(value: llama_tensor::Result<T>) -> Result<T> {
    value.map_err(|error| Error::Shape(error.to_string()))
}
fn reserved<T>(len: usize) -> Result<Vec<T>> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(len)
        .map_err(|_| invalid("training memory allocation failed"))?;
    Ok(result)
}

impl NativeContext {
    /// Captured when this context was created; replacing model weights and
    /// publishing a new model n_ctx_train do not change it.
    pub fn rope_context_original(&self) -> usize {
        self.rope_context_original
    }

    /// Apply an explicit caller n_ctx_orig_yarn during context initialization.
    /// This is not an optimizer-init setter and cannot change an active context.
    pub fn set_rope_context_original(&mut self, value: usize) -> Result<()> {
        if value == 0
            || value > i32::MAX as usize
            || self.training.is_some()
            || self.last_execution.microbatches != 0
            || self
                .streams
                .iter()
                .any(|s| s.cells.iter().any(Cell::occupied))
            || !self.pending_copies.is_empty()
        {
            return Err(invalid(
                "original RoPE context must be set before native execution",
            ));
        }
        self.rope_context_original = value;
        Ok(())
    }

    pub fn training_options(&self) -> Option<&NativeTrainingOptions> {
        self.training.as_deref()
    }

    /// Refresh retained factor words after the FFI owner observes live arena
    /// writes. Identical bits retain the options identity; changed factors
    /// invalidate an outstanding prepared batch through its Arc identity.
    pub fn refresh_training_rope_factors(&mut self, factors: Vec<Option<Vec<f32>>>) -> Result<()> {
        let current = self
            .training
            .as_ref()
            .ok_or_else(|| invalid("native training is not initialized"))?;
        let Model::Llama(model) = self.model.as_ref() else {
            return Err(Error::Unsupported(
                "native training requires dense Llama".into(),
            ));
        };
        let head = model.config().head_dim()?;
        if factors.len() != model.layer_count()
            || factors.iter().flatten().any(|f| f.len() != head / 2)
        {
            return Err(invalid("native training rotary factor geometry"));
        }
        let identical =
            factors
                .iter()
                .zip(&current.rope_factors)
                .all(|(new, old)| match (new, old) {
                    (None, None) => true,
                    (Some(new), Some(old)) => {
                        new.len() == old.len()
                            && new.iter().zip(old).all(|(a, b)| a.to_bits() == b.to_bits())
                    }
                    _ => false,
                });
        if identical {
            return Ok(());
        }
        let replacement = NativeTrainingOptions {
            full: current.full,
            rope: current.rope.clone(),
            rope_factors: factors,
        };
        self.check_work(replacement.owned_bytes()?)?;
        self.training = Some(Arc::new(replacement));
        Ok(())
    }

    /// Persist opt_init's execution change while preserving resident memory,
    /// its creation-time transposition, pending work and sequence metadata.
    pub fn configure_training(&mut self, options: NativeTrainingOptions) -> Result<()> {
        if self.training.is_some() {
            return Err(invalid("native training has already been initialized"));
        }
        let Model::Llama(model) = self.model.as_ref() else {
            return Err(Error::Unsupported(
                "native training requires dense Llama".into(),
            ));
        };
        if self.streams.len() != 1
            || self.key_type != NativeKvType::F32
            || self.value_type != NativeKvType::F32
            || self.execution.embeddings
            || !self.adapters.lora.is_empty()
            || !self.adapters.control_vectors.is_empty()
        {
            return Err(Error::Unsupported("native training requires one F32 cache stream and no embeddings/adapters/control vectors".into()));
        }
        validate_training_rope(model.config(), &options.rope)?;
        let head = model.config().head_dim()?;
        if options.rope.context_original != self.rope_context_original
            || options.rope_factors.len() != model.layer_count()
            || options
                .rope_factors
                .iter()
                .flatten()
                .any(|f| f.len() != head / 2)
        {
            return Err(invalid("native training RoPE context or factor geometry"));
        }
        let execution = super::NativeExecutionOptions {
            flash_attention: false,
            ..self.execution
        };
        Self::validate_execution(execution)?;
        self.check_work(options.owned_bytes()?)?;
        self.execution = execution;
        self.training = Some(Arc::new(options));
        Ok(())
    }

    /// Apply one actual sequence-0 microbatch to native cell metadata and take
    /// detached input snapshots. A successful preparation has the same memory
    /// visibility point as mctx->apply(), before constructing/evaluating a graph.
    pub fn prepare_training_batch(
        &mut self,
        tokens: &[i32],
        positions: &[i32],
    ) -> Result<NativeTrainingBatch> {
        let options = self
            .training
            .clone()
            .ok_or_else(|| invalid("native training is not initialized"))?;
        if !self.adapters.lora.is_empty() || !self.adapters.control_vectors.is_empty() {
            return Err(Error::Unsupported(
                "native training requires no adapters or control vectors".into(),
            ));
        }
        // Public context setters may have changed execution since opt_init.
        // Recheck before applying cells or capturing any detached cache input.
        Self::validate_execution(self.execution)?;
        if self.streams.len() != 1
            || self.execution.flash_attention
            || self.execution.embeddings
            || tokens.is_empty()
            || tokens.len() != positions.len()
            || tokens.len() > self.options.microbatch_tokens
            || tokens.len() > self.options.maximum_batch_tokens
        {
            return Err(invalid("invalid native training microbatch geometry"));
        }
        let position =
            usize::try_from(positions[0]).map_err(|_| invalid("negative training position"))?;
        if add(position, tokens.len())? > self.context_tokens()
            || positions[0] != self.next_position(0)?
            || positions
                .iter()
                .enumerate()
                .any(|(i, &p)| usize::try_from(p).ok() != position.checked_add(i))
        {
            return Err(invalid(
                "native training positions must continue sequence zero within context",
            ));
        }
        for &token in tokens {
            if token < 0 || token as usize >= self.model.vocabulary() {
                return Err(invalid("native training token is outside the vocabulary"));
            }
        }
        let elements = mul(self.capacity, self.width)?;
        let cache_bytes = mul(mul(elements, 8)?, self.streams[0].layers.len())?;
        let ids = if self.values_are_transposed() {
            mul(tokens.len(), self.width)?
        } else {
            tokens.len()
        };
        let input_bytes = add(
            mul(tokens.len(), 20 + std::mem::size_of::<usize>())?,
            mul(ids, 8)?,
        )?;
        let mask_bytes = mul(mul(self.capacity, tokens.len())?, 4)?;
        let metadata = add(
            mul(self.capacity, std::mem::size_of::<Cell>())?,
            add(
                mul(
                    self.streams[0].layers.len(),
                    std::mem::size_of::<NativeTrainingCache>(),
                )?,
                mul(
                    self.pending_copies.len(),
                    std::mem::size_of::<(usize, usize)>(),
                )?,
            )?,
        )?;
        // Original + staged memory and all exported snapshots coexist until
        // the source apply phase is committed below.
        self.check_work(add(
            self.storage_bytes()?,
            add(cache_bytes, add(metadata, add(input_bytes, mask_bytes)?)?)?,
        )?)?;
        let mut staged = self.try_clone()?;
        staged.apply_pending()?;
        let slots = staged.find_slots(0, tokens.len())?;
        for (&slot, &p) in slots.iter().zip(positions) {
            staged.streams[0].cells[slot] = Cell {
                position: p,
                shift: 0,
                sequences: [0].into_iter().collect(),
            };
        }
        staged.streams[0].head = slots.last().copied().unwrap_or(0) + 1;
        let used = staged.streams[0]
            .cells
            .iter()
            .rposition(Cell::occupied)
            .map_or(0, |i| i + 1);
        let rows = add(used, 255)?
            .checked_div(256)
            .and_then(|n| n.checked_mul(256))
            .ok_or_else(|| invalid("training KV row padding overflow"))?
            .max(256)
            .min(staged.capacity);
        if options.full && rows != tokens.len() {
            return Err(invalid(
                "source full-training attention requires n_kv == n_tokens",
            ));
        }
        let desc = tensor(TensorDesc::contiguous(
            DType::F32,
            [self.width, self.capacity, 1, 1],
        ))?;
        let mut cache_inputs = reserved(staged.streams[0].layers.len())?;
        for layer in &staged.streams[0].layers {
            cache_inputs.push(NativeTrainingCache {
                descriptors: TrainingCacheDescriptors {
                    keys: desc,
                    values: desc,
                },
                keys: export_cache(&layer.keys, self.capacity, self.width, false)?,
                values: export_cache(
                    &layer.values,
                    self.capacity,
                    self.width,
                    self.values_are_transposed(),
                )?,
            });
        }
        let mut key_indices = reserved(tokens.len())?;
        let mut value_indices = reserved(ids)?;
        for &slot in &slots {
            key_indices
                .push(i64::try_from(slot).map_err(|_| invalid("training K index overflow"))?);
            if self.values_are_transposed() {
                for channel in 0..self.width {
                    value_indices.push(
                        i64::try_from(add(mul(channel, self.capacity)?, slot)?)
                            .map_err(|_| invalid("training V index overflow"))?,
                    );
                }
            } else {
                value_indices
                    .push(i64::try_from(slot).map_err(|_| invalid("training V index overflow"))?);
            }
        }
        let mut attention_mask = reserved(mul(rows, tokens.len())?)?;
        for &position in positions {
            for cell in &staged.streams[0].cells[..rows] {
                attention_mask.push(
                    if cell.occupied() && cell.position <= position && cell.sequences.contains(&0) {
                        0.0
                    } else {
                        f32::NEG_INFINITY
                    },
                );
            }
        }
        let mut output_ids = reserved(tokens.len())?;
        for index in 0..tokens.len() {
            output_ids
                .push(i32::try_from(index).map_err(|_| invalid("training output index overflow"))?);
        }
        let prepared = NativeTrainingBatch {
            layout: LlamaTrainingBatch {
                context: self.context_tokens(),
                tokens: tokens.len(),
                outputs: tokens.len(),
                position,
                full_training: options.full,
                cache_capacity: self.capacity,
                cache_rows: rows,
                value_cache_transposed: self.values_are_transposed(),
            },
            tokens: copy_values(tokens)?,
            positions: copy_values(positions)?,
            output_ids,
            attention_mask,
            key_indices,
            value_indices,
            cache_inputs,
            expected_cells: copy_values(&staged.streams[0].cells)?,
            expected_head: staged.streams[0].head,
            expected_copies: copy_values(&staged.pending_copies)?,
            options,
        };
        self.streams = staged.streams;
        self.pending_copies = staged.pending_copies;
        Ok(prepared)
    }

    /// Publish a completed graph's actual K/V payloads. Model weights and FFI
    /// output buffers are owned by the caller and are never reconstructed here.
    pub fn commit_training_batch(
        &mut self,
        prepared: NativeTrainingBatch,
        cache_outputs: Option<&[NativeTrainingCache]>,
    ) -> Result<()> {
        let options = self
            .training
            .as_ref()
            .ok_or_else(|| invalid("native training is not initialized"))?;
        if !Arc::ptr_eq(options, &prepared.options)
            || self.streams.len() != 1
            || self.streams[0].cells != prepared.expected_cells
            || self.streams[0].head != prepared.expected_head
            || self.pending_copies != prepared.expected_copies
            || self.capacity != prepared.layout.cache_capacity
            || self.values_are_transposed() != prepared.layout.value_cache_transposed
            || self.streams[0].layers.len() != prepared.cache_inputs.len()
        {
            return Err(invalid("native training cache changed since preparation"));
        }
        for (layer, before) in self.streams[0].layers.iter().zip(&prepared.cache_inputs) {
            if !cache_matches(&layer.keys, &before.keys, self.capacity, self.width, false)
                || !cache_matches(
                    &layer.values,
                    &before.values,
                    self.capacity,
                    self.width,
                    self.values_are_transposed(),
                )
            {
                return Err(invalid("native training payload changed since preparation"));
            }
        }
        if options.full {
            if cache_outputs.is_some() {
                return Err(invalid("full training does not publish K/V cache writes"));
            }
        } else {
            let outputs = cache_outputs
                .ok_or_else(|| invalid("partial training requires complete K/V graph payloads"))?;
            if outputs.len() != prepared.cache_inputs.len()
                || outputs
                    .iter()
                    .zip(&prepared.cache_inputs)
                    .any(|(after, before)| {
                        after.descriptors.keys != before.descriptors.keys
                            || after.descriptors.values != before.descriptors.values
                            || after.keys.len() != before.keys.len()
                            || after.values.len() != before.values.len()
                    })
            {
                return Err(invalid("native training graph cache payload geometry"));
            }
            // All validation precedes the first write. Import preserves F32
            // words exactly, including exceptional values in masked slots.
            let transposed = self.values_are_transposed();
            for (layer, after) in self.streams[0].layers.iter_mut().zip(outputs) {
                import_cache(
                    &mut layer.keys,
                    &after.keys,
                    self.capacity,
                    self.width,
                    false,
                );
                import_cache(
                    &mut layer.values,
                    &after.values,
                    self.capacity,
                    self.width,
                    transposed,
                );
            }
        }
        self.last_execution = NativeExecutionStats {
            microbatches: 1,
            ..NativeExecutionStats::default()
        };
        Ok(())
    }
}

fn source_index(index: usize, capacity: usize, width: usize, transposed: bool) -> usize {
    if transposed {
        (index % capacity) * width + index / capacity
    } else {
        index
    }
}
fn export_cache(
    buffer: &KvBuffer,
    capacity: usize,
    width: usize,
    transposed: bool,
) -> Result<Vec<u8>> {
    if buffer.kind() != NativeKvType::F32 || buffer.len() != mul(capacity, width)? {
        return Err(invalid("training cache storage geometry"));
    }
    let mut bytes = reserved(mul(buffer.len(), 4)?)?;
    for index in 0..buffer.len() {
        bytes.extend_from_slice(
            &buffer
                .bits(source_index(index, capacity, width, transposed))
                .to_le_bytes(),
        );
    }
    Ok(bytes)
}
fn cache_matches(
    buffer: &KvBuffer,
    bytes: &[u8],
    capacity: usize,
    width: usize,
    transposed: bool,
) -> bool {
    buffer.kind() == NativeKvType::F32
        && buffer.len().checked_mul(4) == Some(bytes.len())
        && bytes
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
            .all(|(index, word)| {
                buffer.bits(source_index(index, capacity, width, transposed))
                    == u32::from_le_bytes([word[0], word[1], word[2], word[3]])
            })
}
fn import_cache(
    buffer: &mut KvBuffer,
    bytes: &[u8],
    capacity: usize,
    width: usize,
    transposed: bool,
) {
    for (index, word) in bytes.as_chunks::<4>().0.iter().enumerate() {
        buffer.set_bits(
            source_index(index, capacity, width, transposed),
            u32::from_le_bytes([word[0], word[1], word[2], word[3]]),
        );
    }
}

pub(super) fn project_layer(
    model: &Model,
    layer: usize,
    hidden: &[f32],
    position: usize,
    adapters: &AdapterSet,
    training: &NativeTrainingOptions,
) -> Result<LayerProjection> {
    let Model::Llama(model) = model else {
        return Err(Error::Unsupported(
            "native training projection requires Llama".into(),
        ));
    };
    let mut projected = model.project_layer_unrotated(layer, hidden, adapters)?;
    let factors = training
        .rope_factors
        .get(layer)
        .ok_or_else(|| invalid("training rotary layer index"))?
        .as_deref();
    let head = model.config().head_dim()?;
    let mut graph = Graph::new();
    let positions = graph.input(tensor(Tensor::from_i32(
        [1, 1, 1, 1],
        &[i32::try_from(position).map_err(|_| invalid("training rotary position overflow"))?],
    ))?);
    let factor_node = factors
        .map(|values| {
            tensor(Tensor::from_f32([head / 2, 1, 1, 1], values)).map(|value| graph.input(value))
        })
        .transpose()?;
    let mut outputs = Vec::new();
    outputs
        .try_reserve_exact(2)
        .map_err(|_| invalid("training rotary node allocation"))?;
    for values in [&projected.query, &projected.key] {
        let input = graph.input(tensor(Tensor::from_f32(
            [head, values.len() / head, 1, 1],
            values,
        ))?);
        let mut sources = vec![input, positions];
        if let Some(factors) = factor_node {
            sources.push(factors);
        }
        outputs.push(tensor(graph.op(
            Op::RopeExt {
                options: training.rope.clone(),
                with_factors: factors.is_some(),
            },
            &sources,
        ))?);
    }
    let evaluated = tensor(graph.evaluate_many(&outputs))?;
    projected.query = tensor(evaluated[0].to_f32())?;
    projected.key = tensor(evaluated[1].to_f32())?;
    Ok(projected)
}
