//! Llama's dynamic optimizer over retained model tensors and real native memory.
//!
//! Transient graph owners survive the parameter and epoch callbacks. No Rust
//! reference to a callback-visible handle is held across a foreign call.

use crate::ggml_backend::{GgmlBackend, GgmlScheduler};
use crate::ggml_dataset::GgmlDataset;
use crate::ggml_memory::{MAX_GRAPH_BYTES, descriptor, write, zeros};
use crate::ggml_ops::name;
use crate::ggml_optimizer::{GgmlOptimizer, OPTIMIZE, evaluate};
use crate::ggml_result::GgmlResult;
use crate::ggml_time::time_us;
use crate::ggml_types::{FLAG_PARAM, GgmlEpochCallback, GgmlOptParams, LlamaOptParams};
use crate::llama_training_bindings::LlamaTrainingBindings;
use crate::llama_training_graph::LlamaTrainingGraph;
use crate::user_model::UserModel;
use crate::{ContextHandle, ModelHandle, Result, boolean, ffi, reference, reference_mut};
use llama_model_runtime::training::{
    LlamaTrainingFeatures, TrainingInput, TrainingLimits, build_llama_training_plan,
};
use llama_model_runtime::{
    LlamaConfig, NativeTrainingBatch, NativeTrainingCache, NativeTrainingOptions,
};
use llama_tensor::{DType, RopeExtMode, RopeExtOptions};
use std::ptr;
use std::sync::Arc;

pub(crate) struct LlamaTraining {
    // Drop in this order: every borrowed backend/model address remains live
    // throughout the optimizer and scheduler destructors.
    optimizer: Box<GgmlOptimizer>,
    scheduler: Box<GgmlScheduler>,
    _backend: Box<GgmlBackend>,
    _arena: Arc<UserModel>,
    binding: LlamaTrainingBindings,
    config: LlamaConfig,
    features: LlamaTrainingFeatures,
    capacity: usize,
    busy: bool,
}

struct ActiveEpoch(*mut LlamaTraining);
impl Drop for ActiveEpoch {
    fn drop(&mut self) {
        // SAFETY: the caller's callback contract forbids freeing/replacing the
        // active context; this owner exists until the enclosing call returns.
        unsafe {
            (*self.0).busy = false;
        }
    }
}

unsafe fn owner(context: *mut ContextHandle) -> Result<*mut LlamaTraining> {
    Ok(unsafe { reference_mut(context)? }
        .training
        .as_deref_mut()
        .ok_or("Llama optimizer has not been initialized")? as *mut LlamaTraining)
}

fn source_sizes(context: usize, batch: usize, microbatch: usize) -> Result<(usize, usize)> {
    let batch = batch.min(context);
    let microbatch = microbatch.min(batch);
    if context == 0
        || batch == 0
        || microbatch == 0
        || !context.is_multiple_of(batch)
        || !batch.is_multiple_of(microbatch)
    {
        return Err("Llama training context, batch and microbatch must divide exactly".into());
    }
    Ok((batch, microbatch))
}

/// Re-read retained factor payloads before training or ordinary post-training
/// decode. This copies actual values; a bit-identical read preserves the safe
/// runtime's prepared-batch identity.
pub(crate) fn refresh_runtime(context: &mut ContextHandle) -> Result<()> {
    let Some(training) = context.training.as_ref() else {
        return Ok(());
    };
    let factors = unsafe { training.binding.rope_factors()? };
    context
        .decoder_mut()?
        .refresh_training_rope_factors(factors)
        .map_err(|e| e.to_string())
}

/// # Safety
/// Context and model are live, exclusive handles for the whole call. Filter
/// callbacks may inspect their borrowed tensors and read the model/context, but
/// must not free or reenter an active mutation.
unsafe fn initialize(
    context: *mut ContextHandle,
    model: *mut ModelHandle,
    params: LlamaOptParams,
) -> Result<()> {
    let data = unsafe { reference(model)? }.data.clone();
    let (
        n_ctx,
        n_batch,
        n_ubatch,
        _,
        embeddings,
        fused_rows,
        sampling,
        causal,
        config,
        original_context,
    ) = {
        let context = unsafe { reference(context)? };
        if context.training.is_some() {
            return Err("Llama optimizer is already initialized".into());
        }
        if !Arc::ptr_eq(&data, &context.model_handle.data) {
            return Err("Llama optimizer model must be the context's retained model".into());
        }
        if data.architecture != "llama" {
            return Err(
                "native Llama optimization currently requires dense Llama architecture".into(),
            );
        }
        let sizes = context.training_configuration();
        let runtime = context.decoder()?;
        let llama_model_runtime::Model::Llama(model) = runtime.model().as_ref() else {
            return Err("native Llama optimization requires a Llama execution owner".into());
        };
        (
            sizes.0,
            sizes.1,
            sizes.2,
            sizes.3,
            sizes.4,
            context.training_fused_kv_rows(),
            context.training_has_sampling(),
            context.training_is_causal(),
            model.config().clone(),
            runtime.rope_context_original(),
        )
    };
    let train_context = if params.n_ctx_train == 0 {
        n_ctx
    } else {
        params.n_ctx_train as usize
    };
    let (batch, microbatch) = source_sizes(train_context, n_batch, n_ubatch)?;
    if train_context > i32::MAX as usize || train_context > n_ctx {
        return Err("Llama training context exceeds the native token/cache allocation".into());
    }
    let filter = params
        .param_filter
        .ok_or("Llama optimizer parameter filter is null")?;
    if !(0..=1).contains(&params.optimizer_type) {
        return Err("unknown Llama optimizer type".into());
    }
    let arena = data.ensure_tensor_arena()?.clone();
    let binding = unsafe { LlamaTrainingBindings::new(&arena, data.layers as usize)? };
    let features = LlamaTrainingFeatures {
        non_causal_attention: !causal,
        // These modifiers stay at their defaults for the frozen plain-Llama
        // loader. Its other active branches are derived from actual roles and
        // metadata by LlamaTrainingBindings, not similarly named ignored keys.
        use_kq_norm: false,
        qkv_clamp: false,
        swiglu_clamp: false,
        attention_soft_cap: false,
        alibi: false,
        embedding_scale: false,
        adapters: false,
        control_vectors: false,
        folded_weights: binding.folded_weights,
        precision_policy: binding.precision_policy,
        cache_rotations: false,
        sliding_window: false,
        flash_attention: false,
        fused_kv_rows: fused_rows,
        embedding_outputs: embeddings,
        backend_sampling: sampling,
        layer_input_outputs: false,
        fused_qkv: binding.fused_qkv,
        mixture_of_experts: binding.mixture_of_experts,
    };
    features.validate().map_err(|e| e.to_string())?;
    let full = microbatch == n_ctx;
    let capacity = binding
        .pointers
        .len()
        .checked_mul(8)
        .map(|n| n.max(1024))
        .and_then(|n| n.checked_mul(if full { 4 } else { 1 }))
        .ok_or("Llama training graph capacity overflow")?;
    if capacity > crate::MAX_FOREIGN_ELEMENTS {
        return Err("Llama training graph exceeds its node limit".into());
    }
    // The model loader admits only unscaled Normal full-head RoPE and unit
    // attention gain. Context construction rejects custom overrides; the
    // creation-time original length is retained separately from n_ctx_train.
    let mut rope = RopeExtOptions::new(
        config.head_dim().map_err(|e| e.to_string())?,
        RopeExtMode::Normal,
    );
    rope.context_original = original_context;
    rope.frequency_base = config.rope_base;
    rope.beta_fast = 32.0;
    rope.beta_slow = 1.0;
    let runtime_options = NativeTrainingOptions {
        full,
        rope,
        rope_factors: unsafe { binding.rope_factors()? },
    };
    let mut backend = Box::new(GgmlBackend { threads: 1 });
    let mut scheduler = GgmlScheduler::new(&mut *backend, capacity)?;
    let optimizer = unsafe {
        GgmlOptimizer::new(GgmlOptParams {
            backend_sched: &mut *scheduler,
            ctx_compute: ptr::null_mut(),
            inputs: ptr::null_mut(),
            outputs: ptr::null_mut(),
            loss_type: 2,
            build_type: OPTIMIZE,
            opt_period: i32::try_from(batch / microbatch)
                .map_err(|_| "optimizer accumulation period overflow")?,
            get_opt_pars: params.get_opt_pars,
            get_opt_pars_ud: params.get_opt_pars_ud,
            optimizer: params.optimizer_type,
        })?
    };
    // Source opt_init exposes the new train length before invoking filters.
    data.set_train_context(train_context as i32)?;
    unsafe { reference_mut(context)? }
        .decoder_mut()?
        .configure_training(runtime_options)
        .map_err(|e| e.to_string())?;
    unsafe { reference_mut(context)? }.training = Some(Box::new(LlamaTraining {
        optimizer,
        scheduler,
        _backend: backend,
        _arena: arena,
        binding,
        config,
        features,
        capacity,
        busy: true,
    }));
    let training = unsafe { owner(context)? };
    let _active = ActiveEpoch(training);
    let order = unsafe { reference(training)? }.binding.filter_order.clone();
    for index in order {
        let pointer = *unsafe { reference(training)? }
            .binding
            .pointers
            .get(index)
            .ok_or("Llama parameter role is outside its arena")?;
        if unsafe { reference(pointer)? }.type_ != DType::F32.id() as i32 {
            continue;
        }
        let accepted = boolean(unsafe { filter(pointer, params.param_filter_ud) })?;
        if !accepted {
            continue;
        }
        let label = name(unsafe { reference(pointer)? })?;
        if label == b"token_embd.weight" || label == b"rope_freqs.weight" {
            continue;
        }
        unsafe { reference_mut(pointer)? }.flags |= FLAG_PARAM;
    }
    Ok(())
}

fn words<T, const N: usize>(values: &[T], encode: impl Fn(&T) -> [u8; N]) -> Result<Vec<u8>> {
    let bytes = values
        .len()
        .checked_mul(N)
        .ok_or("training input byte count overflow")?;
    if bytes > MAX_GRAPH_BYTES {
        return Err("training input exceeds the graph byte limit".into());
    }
    let mut output = Vec::new();
    output
        .try_reserve_exact(bytes)
        .map_err(|_| "training input allocation failed")?;
    for value in values {
        output.extend_from_slice(&encode(value));
    }
    Ok(output)
}

fn input_bytes(input: &TrainingInput, prepared: &NativeTrainingBatch) -> Result<Vec<u8>> {
    match input {
        TrainingInput::Tokens => words(prepared.tokens(), |v| v.to_le_bytes()),
        TrainingInput::Positions => words(prepared.positions(), |v| v.to_le_bytes()),
        TrainingInput::OutputIds => words(prepared.output_ids(), |v| v.to_le_bytes()),
        TrainingInput::AttentionMask => words(prepared.attention_mask(), |v| v.to_le_bytes()),
        TrainingInput::KeyIndices => words(prepared.key_indices(), |v| v.to_le_bytes()),
        TrainingInput::ValueIndices => words(prepared.value_indices(), |v| v.to_le_bytes()),
        TrainingInput::CacheKeys { layer } => prepared
            .cache_inputs()
            .get(*layer)
            .map(|cache| cache.keys.clone())
            .ok_or_else(|| "missing native key-cache input".into()),
        TrainingInput::CacheValues { layer } => prepared
            .cache_inputs()
            .get(*layer)
            .map(|cache| cache.values.clone())
            .ok_or_else(|| "missing native value-cache input".into()),
        TrainingInput::Weight { .. } => {
            Err("model tensors must retain their arena addresses".into())
        }
    }
}

fn token_words(bytes: &[u8], count: usize) -> Result<Vec<i32>> {
    if bytes.len()
        != count
            .checked_mul(4)
            .ok_or("training token byte count overflow")?
    {
        return Err(
            "Llama dataset must supply exactly one context of I32 tokens and labels".into(),
        );
    }
    let mut result = Vec::new();
    result
        .try_reserve_exact(count)
        .map_err(|_| "training token allocation failed")?;
    result.extend(
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| i32::from_le_bytes(*word)),
    );
    Ok(result)
}

unsafe fn microbatch(
    context: *mut ContextHandle,
    training: *mut LlamaTraining,
    tokens: &[i32],
    labels: &[i32],
    position: usize,
    train: bool,
    result: *mut GgmlResult,
) -> Result<(*mut GgmlOptimizer, LlamaTrainingGraph)> {
    let positions = (position
        ..position
            .checked_add(tokens.len())
            .ok_or("training position overflow")?)
        .map(|value| {
            i32::try_from(value).map_err(|_| "training position exceeds INT32_MAX".to_string())
        })
        .collect::<Result<Vec<_>>>()?;
    let prepared = {
        let context = unsafe { reference_mut(context)? };
        refresh_runtime(context)?;
        context.training_set_output_count(tokens.len())?;
        context
            .decoder_mut()?
            .prepare_training_batch(tokens, &positions)
            .map_err(|e| e.to_string())?
    };
    // opt_epoch bypasses ordinary graph_compute, so it inherits the CPU
    // backend's last partition count rather than the context's requested count.
    let partitions = unsafe { reference(context)? }
        .decoder()?
        .cpu_backend_workers();
    unsafe { reference_mut(training)? }
        .scheduler
        .set_loss_partitions(partitions)?;
    let cache = prepared
        .cache_inputs()
        .iter()
        .map(|entry| entry.descriptors)
        .collect::<Vec<_>>();
    let mut graph = {
        let training = unsafe { reference(training)? };
        let plan = build_llama_training_plan(
            &training.config,
            &training.binding.weights,
            &training.binding.bindings,
            &cache,
            prepared.layout(),
            &prepared.options().rope,
            &training.features,
            TrainingLimits {
                max_values: training.capacity,
                max_storage_bytes: MAX_GRAPH_BYTES,
            },
        )
        .map_err(|e| e.to_string())?;
        unsafe {
            LlamaTrainingGraph::new(
                &plan,
                &training.binding.pointers,
                training.capacity,
                training.binding.weights.layers.len(),
                |input| input_bytes(input, &prepared),
            )?
        }
    };
    let optimizer = &mut *unsafe { reference_mut(training)? }.optimizer as *mut GgmlOptimizer;
    unsafe {
        reference_mut(optimizer)?.prepare(
            &mut *graph.context,
            graph.graph,
            graph.tokens,
            graph.logits,
        )?;
    }
    unsafe {
        reference_mut(optimizer)?.allocate(train)?;
    }
    let label_tensor = unsafe { reference(optimizer)? }.labels;
    let label_desc = descriptor(unsafe { reference(label_tensor)? })?;
    if label_desc.dtype != DType::F32
        || label_desc.ne
            != [
                unsafe { reference(training)? }.config.vocabulary,
                labels.len(),
                1,
                1,
            ]
        || labels.len() != tokens.len()
        || !label_desc.is_contiguous()
    {
        return Err("Llama optimizer labels have incompatible storage".into());
    }
    let mut dense = zeros(label_desc.byte_span().map_err(|e| e.to_string())?)?;
    for (row, &label) in labels.iter().enumerate() {
        let label = usize::try_from(label).map_err(|_| "negative Llama training label")?;
        if label >= label_desc.ne[0] {
            return Err("Llama training label exceeds the vocabulary".into());
        }
        let offset = (row * label_desc.ne[0] + label) * 4;
        dense[offset..offset + 4].copy_from_slice(&1.0f32.to_le_bytes());
    }
    unsafe {
        write(reference(label_tensor)?, 0, &dense)?;
        evaluate(optimizer, result)?;
    }
    let cache_outputs = if prepared.options().full {
        None
    } else {
        Some(
            unsafe { graph.cache_payloads()? }
                .into_iter()
                .zip(&cache)
                .map(|((keys, values), descriptors)| NativeTrainingCache {
                    descriptors: *descriptors,
                    keys,
                    values,
                })
                .collect::<Vec<_>>(),
        )
    };
    unsafe { reference_mut(context)? }
        .decoder_mut()?
        .commit_training_batch(prepared, cache_outputs.as_deref())
        .map_err(|e| e.to_string())?;
    // The epoch callback must run before this graph is freed. Return its owner
    // through the caller-local handoff below, rather than exposing an ephemeral
    // optimizer tensor pointer after dropping graph metadata.
    Ok((optimizer, graph))
}

/// # Safety
/// Active handles and payloads are exclusive. The foreign callbacks obey the
/// read-only reentry and transient tensor lifetime contract.
#[allow(clippy::too_many_arguments)]
unsafe fn epoch(
    context: *mut ContextHandle,
    dataset: *mut GgmlDataset,
    result_train: *mut GgmlResult,
    result_eval: *mut GgmlResult,
    split: i64,
    callback_train: GgmlEpochCallback,
    callback_eval: GgmlEpochCallback,
) -> Result<()> {
    let training = unsafe { owner(context)? };
    if unsafe { reference(training)? }.busy {
        return Err("Llama optimizer is already active".into());
    }
    unsafe { reference_mut(training)? }.busy = true;
    let _active = ActiveEpoch(training);
    let (n_ctx, n_batch, n_ubatch, _, embeddings) =
        unsafe { reference(context)? }.training_configuration();
    if embeddings
        || unsafe { reference(context)? }.training_has_sampling()
        || !unsafe { reference(context)? }.training_is_causal()
    {
        return Err("active context modifiers are outside dense Llama training".into());
    }
    let progress_ubatch = n_ubatch.min(n_batch.min(n_ctx));
    if progress_ubatch == 0 {
        return Err("Llama epoch microbatch is empty".into());
    }
    let per_context = n_ctx / progress_ubatch;
    let ndata = {
        let dataset = unsafe { reference(dataset)? };
        if unsafe { reference(dataset.data)? }.type_ != DType::I32.id() as i32
            || dataset.labels.is_null()
            || unsafe { reference(dataset.labels)? }.type_ != DType::I32.id() as i32
        {
            return Err("Llama training dataset requires I32 token and label storage".into());
        }
        dataset.ndata
    };
    if split < 0 || split > ndata {
        return Err("Llama training split is outside the dataset".into());
    }
    for (train, begin, end, result, callback) in [
        (true, 0, split, result_train, callback_train),
        (false, split, ndata, result_eval, callback_eval),
    ] {
        let start = time_us()?;
        let phase_count = (end - begin)
            .checked_mul(per_context as i64)
            .ok_or("training progress count overflow")?;
        for index in begin..end {
            let (tokens, labels) = unsafe {
                reference(dataset)?.batch(
                    n_ctx
                        .checked_mul(4)
                        .ok_or("training context byte count overflow")?,
                    index,
                )?
            };
            let tokens = token_words(&tokens, n_ctx)?;
            let labels = token_words(&labels, n_ctx)?;
            let train_context = usize::try_from(
                unsafe { reference(context)? }
                    .model_handle
                    .data
                    .train_context(),
            )
            .map_err(|_| "negative model training context")?;
            let (batch, micro) = source_sizes(train_context, n_batch, n_ubatch)?;
            if train_context > n_ctx {
                return Err("model training context exceeds the epoch token allocation".into());
            }
            unsafe { reference_mut(context)? }
                .decoder_mut()?
                .clear(true);
            for pos_ctx in (0..train_context).step_by(batch) {
                unsafe { reference_mut(context)? }.training_begin_batch(batch)?;
                for pos_batch in (0..batch).step_by(micro) {
                    let pos = pos_ctx + pos_batch;
                    let (optimizer, _graph) = unsafe {
                        microbatch(
                            context,
                            training,
                            &tokens[pos..pos + micro],
                            &labels[pos..pos + micro],
                            pos,
                            train,
                            result,
                        )?
                    };
                    if let Some(callback) = callback {
                        let progress = (index - begin)
                            .checked_mul(per_context as i64)
                            .and_then(|value| value.checked_add((pos / micro) as i64 + 1))
                            .ok_or("training progress index overflow")?;
                        unsafe {
                            callback(
                                u8::from(train),
                                optimizer,
                                dataset,
                                result,
                                progress,
                                phase_count,
                                start,
                            );
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

ffi!(
    llama_opt_init(
        context: *mut ContextHandle,
        model: *mut ModelHandle,
        params: LlamaOptParams,
    ) -> (),
    (),
    { unsafe { initialize(context, model, params) } }
);
ffi!(
    llama_opt_epoch(
        context: *mut ContextHandle,
        dataset: *mut GgmlDataset,
        result_train: *mut GgmlResult,
        result_eval: *mut GgmlResult,
        split: i64,
        callback_train: GgmlEpochCallback,
        callback_eval: GgmlEpochCallback,
    ) -> (),
    (),
    {
        unsafe {
            epoch(
                context,
                dataset,
                result_train,
                result_eval,
                split,
                callback_train,
                callback_eval,
            )
        }
    }
);
