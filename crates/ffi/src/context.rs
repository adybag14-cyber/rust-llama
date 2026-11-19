use crate::*;
use llama_model_runtime::{
    Error, Input, NativeBatchToken, NativeContext, NativeContextOptions, NativeExecutionOptions,
    NativeKvType, OutputSelection,
};
use std::collections::BTreeMap;
use std::ffi::c_void;

mod decoder_output;
pub(crate) mod encoder;
pub(crate) mod sampling;

pub(crate) enum ContextRuntime {
    Decoder(Box<NativeContext>),
    Encoder(Box<encoder::BertEncoderContext>),
}

pub struct ContextHandle {
    pub(crate) performance: crate::context_perf::Performance,
    pub(crate) training: Option<Box<crate::llama_opt::LlamaTraining>>,
    training_fused_kv_rows: bool,
    training_causal: bool,
    warmup: bool,
    sampling: sampling::Sampling,
    // A distinct borrowed handle preserves model access after its original owner is freed.
    pub(crate) model_handle: Box<ModelHandle>,
    pub(crate) adapters: crate::adapter::ContextAdapters,
    pub(crate) runtime: ContextRuntime,
    pub(crate) state_snapshots: BTreeMap<i32, Vec<u8>>,
    n_ctx: u32,
    n_ctx_seq: u32,
    n_batch: u32,
    n_ubatch: u32,
    n_seq_max: u32,
    embeddings_enabled: bool,
    abort: AbortCallback,
    abort_data: *mut c_void,
    decoder_output: decoder_output::DecoderOutput,
    output_ids: Vec<Option<usize>>,
    output_count: usize,
}
unsafe fn create(model: *mut ModelHandle, p: LlamaContextParams) -> Result<*mut ContextHandle> {
    let data = unsafe { reference(model)? }.data.clone();
    let is_encoder = data.architecture == "bert";
    let loaded = data.current_model()?;
    for value in [
        p.embeddings,
        p.offload_kqv,
        p.no_perf,
        p.op_offload,
        p.swa_full,
        p.kv_unified,
    ] {
        boolean(value)?;
    }
    let cache_type = |value| match value {
        0 => Ok(NativeKvType::F32),
        1 => Ok(NativeKvType::F16),
        _ => Err("native CPU cache requires GGML_TYPE_F32 or GGML_TYPE_F16"),
    };
    let key_type = cache_type(p.type_k)?;
    let value_type = cache_type(p.type_v)?;
    if p.ctx_type != 0
        || ![-1, 0].contains(&p.rope_scaling_type)
        || !(if is_encoder { -1..=4 } else { -1..=0 }).contains(&p.pooling_type)
        || !(if is_encoder { -1..=1 } else { -1..=0 }).contains(&p.attention_type)
        || ![-1, 0, 1].contains(&p.flash_attn_type)
    {
        return Err("only default decoder, unscaled RoPE, no pooling, causal attention and defined AUTO/DISABLED/ENABLED flash modes are supported".into());
    }
    if !(p.rope_freq_base == 0.0 || p.rope_freq_base == data.rope_base)
        || !(p.rope_freq_scale == 0.0 || p.rope_freq_scale == 1.0)
        || [
            p.yarn_ext_factor,
            p.yarn_attn_factor,
            p.yarn_beta_fast,
            p.yarn_beta_slow,
        ]
        .iter()
        .any(|v| *v != -1.0)
        || p.yarn_orig_ctx != 0
        || p.defrag_thold != -1.0
    {
        return Err("custom RoPE/YaRN and defragmentation parameters are not implemented".into());
    }
    if !p.cb_eval.is_null()
        || !p.ctx_other.is_null()
        || p.moe_cache_size != 0
        || p.moe_cache_cpu_share != 0.0
        || p.n_rs_seq != 0
        || p.n_outputs_max != 0
        || p.n_outputs_max_per_seq != 1
    {
        return Err("evaluation callbacks, shared/MTP contexts, MoE caches and nondefault output limits are not implemented".into());
    }
    let threads = usize::try_from(p.n_threads).map_err(|_| "negative generation worker count")?;
    let threads_batch =
        usize::try_from(p.n_threads_batch).map_err(|_| "negative batch worker count")?;
    if p.n_seq_max == 0 || p.n_seq_max > 256 || p.n_batch == 0 || p.n_batch > 65536 {
        return Err("invalid context sequence/batch limits".into());
    }
    let n_ctx = if p.n_ctx == 0 {
        data.train_context() as u32
    } else {
        p.n_ctx
    };
    if n_ctx == 0 || n_ctx > i32::MAX as u32 {
        return Err("native context length must be in 1..=INT32_MAX".into());
    }
    let causal = !is_encoder
        || match p.attention_type {
            -1 => data.causal_attention,
            0 => true,
            _ => false,
        };
    let n_batch = if causal {
        p.n_batch.min(n_ctx)
    } else {
        p.n_batch
    };
    // The frozen output reserve asserts if n_seq_max exceeds its default
    // n_batch output-row ceiling. Reject that source-invalid configuration
    // before construction instead of exposing a process abort through C.
    if p.n_seq_max > n_batch {
        return Err("configured sequence count exceeds the default output-row ceiling".into());
    }
    let n_ubatch = (if p.n_ubatch == 0 {
        p.n_batch
    } else {
        p.n_ubatch
    })
    .min(n_batch);
    // Frozen ordinary CPU support accepts FLASH_ATTN_EXT and assigns the probe
    // to the same CPU as the model layer. Within the admitted dense decoder
    // F32/F16 domain AUTO therefore resolves to enabled; other architectures/devices
    // remain outside this constructor's compatibility scope.
    let (runtime, n_ctx, n_ctx_seq) = if is_encoder {
        let model = loaded.bert_model().map_err(|e| e.to_string())?;
        let pooling = if p.pooling_type < 0 {
            encoder::pooling_id(
                loaded
                    .default_embedding_pooling()
                    .unwrap_or(llama_model_runtime::Pooling::None),
            )
        } else {
            p.pooling_type
        };
        let encoder = encoder::BertEncoderContext::new(
            model,
            pooling,
            causal,
            n_batch as usize,
            p.n_seq_max as usize,
            NativeExecutionOptions {
                flash_attention: p.flash_attn_type != 0,
                threads,
                threads_batch,
                embeddings: p.embeddings != 0,
            },
        )?;
        let rounded = n_ctx
            .checked_add(255)
            .ok_or("BERT context padding overflow")?
            / 256
            * 256;
        let per_sequence = if p.kv_unified != 0 {
            rounded
        } else {
            (rounded / p.n_seq_max)
                .checked_add(255)
                .ok_or("BERT sequence padding overflow")?
                / 256
                * 256
        };
        let total = if p.kv_unified != 0 {
            rounded
        } else {
            per_sequence
                .checked_mul(p.n_seq_max)
                .ok_or("BERT context total overflow")?
        };
        (
            ContextRuntime::Encoder(Box::new(encoder)),
            total,
            per_sequence,
        )
    } else {
        let mut runtime = NativeContext::new_with_execution(
            loaded.runtime_model().map_err(|e| e.to_string())?,
            NativeContextOptions {
                context_tokens: n_ctx as usize,
                maximum_sequences: p.n_seq_max as usize,
                microbatch_tokens: n_ubatch as usize,
                maximum_batch_tokens: n_batch as usize,
                unified: p.kv_unified != 0,
            },
            key_type,
            value_type,
            NativeExecutionOptions {
                flash_attention: p.flash_attn_type != 0,
                threads,
                threads_batch,
                embeddings: p.embeddings != 0,
            },
        )
        .map_err(|e| e.to_string())?;
        runtime
            .set_rope_context_original(data.rope_context_original as usize)
            .map_err(|e| e.to_string())?;

        let total = runtime.context_tokens() as u32;
        let per_sequence = runtime.context_tokens_per_sequence() as u32;
        (
            ContextRuntime::Decoder(Box::new(runtime)),
            total,
            per_sequence,
        )
    };
    if p.n_samplers > 256 {
        return Err("context sampler configuration exceeds 256 entries".into());
    }
    let initial_samplers =
        unsafe { input_slice(p.samplers.cast::<LlamaSamplerSeqConfig>(), p.n_samplers)? };
    let sampling = sampling::Sampling::new(data.vocab.texts.len())?;
    // The CPU placement probe resolves flash onto this same backend. The
    // original fused-row choice is retained when opt_init later disables flash.
    // getenv tests presence, including an empty value.
    let training_fused_kv_rows = matches!(&runtime, ContextRuntime::Decoder(value)
        if value.execution_options().flash_attention)
        && p.kv_unified != 0
        && std::env::var_os("LLAMA_KV_ROWS_DISABLE").is_none();
    let training_causal = if p.attention_type < 0 {
        data.causal_attention
    } else {
        p.attention_type == 0
    };
    let mut context = Box::new(ContextHandle {
        training: None,
        training_fused_kv_rows,
        training_causal,
        performance: crate::context_perf::Performance::new(
            data.t_start_us,
            data.t_load_us,
            p.no_perf != 0,
        ),
        warmup: false,
        sampling,
        model_handle: Box::new(ModelHandle { data, owned: false }),
        adapters: crate::adapter::ContextAdapters::default(),
        runtime,
        state_snapshots: BTreeMap::new(),
        n_ctx,
        n_ctx_seq,
        n_batch,
        n_ubatch,
        n_seq_max: p.n_seq_max,
        embeddings_enabled: p.embeddings != 0,
        abort: p.abort_callback,
        abort_data: p.abort_callback_data,
        decoder_output: decoder_output::DecoderOutput::default(),
        output_ids: if is_encoder {
            vec![None; n_batch as usize]
        } else {
            Vec::new()
        },
        output_count: 0,
    });
    for config in initial_samplers {
        if config.sampler.is_null() || unsafe { sampler::llama_sampler_chain_n(config.sampler) } < 0
        {
            return Err("initial backend sampler must be a live chain".into());
        }
        unsafe {
            sampling::set(&mut context, config.seq_id, config.sampler)?;
        }
    }
    context.sampling.initialize_outputs();
    if !is_encoder {
        context.reserve_decoder_outputs(p.n_seq_max as usize)?;
    }
    Ok(Box::into_raw(context))
}
ffi!(
    llama_init_from_model(
        model: *mut ModelHandle,
        params: LlamaContextParams,
    ) -> *mut ContextHandle,
    ptr::null_mut(),
    { unsafe { create(model, params) } }
);
ffi!(
    llama_new_context_with_model(
        model: *mut ModelHandle,
        params: LlamaContextParams,
    ) -> *mut ContextHandle,
    ptr::null_mut(),
    { unsafe { create(model, params) } }
);
ffi!(llama_free(context: *mut ContextHandle) -> (), (), {
    if !context.is_null() {
        unsafe {
            reference(context)?;
            drop(Box::from_raw(context));
        }
    }
    Ok(())
});
macro_rules! query {
    ($name:ident,$field:ident) => {
        ffi!($name(context: *const ContextHandle) -> u32, 0, {
            Ok(unsafe { reference(context)? }.$field)
        });
    };
}
query!(llama_n_ctx, n_ctx);
query!(llama_n_ctx_seq, n_ctx_seq);
query!(llama_n_batch, n_batch);
query!(llama_n_ubatch, n_ubatch);
query!(llama_n_seq_max, n_seq_max);
ffi!(llama_n_rs_seq(context: *const ContextHandle) -> u32, 0, {
    unsafe {
        reference(context)?;
    }
    Ok(0)
});
ffi!(
    llama_get_model(context: *const ContextHandle) -> *const ModelHandle,
    ptr::null(),
    { Ok(unsafe { reference(context)? }.model_handle.as_ref()) }
);
ffi!(
    llama_pooling_type(context: *const ContextHandle) -> i32,
    -1,
    {
        let context = unsafe { reference(context)? };
        Ok(match &context.runtime {
            ContextRuntime::Decoder(_) => 0,
            ContextRuntime::Encoder(encoder) => encoder.pooling_id,
        })
    }
);
ffi!(llama_n_threads(context: *mut ContextHandle) -> i32, 0, {
    Ok(unsafe { reference(context)? }.execution_options().threads as i32)
});
ffi!(
    llama_n_threads_batch(context: *mut ContextHandle) -> i32,
    0,
    {
        Ok(unsafe { reference(context)? }
            .execution_options()
            .threads_batch as i32)
    }
);
ffi!(
    llama_set_n_threads(context: *mut ContextHandle, generation: i32, batch: i32) -> (),
    (),
    {
        let generation =
            usize::try_from(generation).map_err(|_| "negative generation worker count")?;
        let batch = usize::try_from(batch).map_err(|_| "negative batch worker count")?;
        let context = unsafe { reference_mut(context)? };
        match &mut context.runtime {
            ContextRuntime::Decoder(runtime) => runtime
                .set_threads(generation, batch)
                .map_err(|e| e.to_string()),
            ContextRuntime::Encoder(runtime) => runtime.set_threads(generation, batch),
        }
    }
);
ffi!(
    llama_set_embeddings(context: *mut ContextHandle, enabled: u8) -> (),
    (),
    {
        let enabled = boolean(enabled)?;
        let context = unsafe { reference_mut(context)? };
        match &mut context.runtime {
            ContextRuntime::Decoder(runtime) => runtime.set_embeddings(enabled),
            ContextRuntime::Encoder(runtime) => runtime.execution.embeddings = enabled,
        }
        context.embeddings_enabled = enabled;
        Ok(())
    }
);
ffi!(
    llama_get_causal_attn(context: *const ContextHandle) -> bool,
    false,
    {
        let context = unsafe { reference(context)? };
        Ok(match &context.runtime {
            ContextRuntime::Decoder(_) => true,
            ContextRuntime::Encoder(runtime) => runtime.causal,
        })
    }
);
ffi!(
    llama_set_causal_attn(context: *mut ContextHandle, causal: u8) -> (),
    (),
    {
        let context = unsafe { reference_mut(context)? };
        let causal = boolean(causal)?;
        match &mut context.runtime {
            ContextRuntime::Decoder(_) if !causal => {
                Err("non-causal attention is not implemented for this decoder".to_string())
            }
            ContextRuntime::Decoder(_) => Ok(()),
            ContextRuntime::Encoder(runtime) => {
                runtime.causal = causal;
                Ok(())
            }
        }?;
        context.training_causal = causal;
        Ok(())
    }
);
ffi!(
    llama_set_abort_callback(
        context: *mut ContextHandle,
        callback: AbortCallback,
        data: *mut c_void,
    ) -> (),
    (),
    {
        let c = unsafe { reference_mut(context)? };
        c.abort = callback;
        c.abort_data = data;
        Ok(())
    }
);
ffi!(llama_synchronize(context: *mut ContextHandle) -> (), (), {
    // Compute is synchronous; counters retain the frozen deferred-reporting boundary.
    unsafe { reference_mut(context)? }.performance.synchronize()
});
ffi!(
    llama_set_warmup(context: *mut ContextHandle, enabled: u8) -> (),
    (),
    {
        let enabled = boolean(enabled)?;
        let context = unsafe { reference_mut(context)? };
        context.warmup = enabled;
        // The source flag changes expert selection only in MoE graphs. The native
        // model families admitted here are dense; their computation remains the same.
        crate::logging::emit(
            1,
            if enabled {
                c"set_warmup: value = 1\n"
            } else {
                c"set_warmup: value = 0\n"
            },
        )
    }
);

unsafe fn decode(context: *mut ContextHandle, batch: LlamaBatch) -> Result<i32> {
    let c = unsafe { reference_mut(context)? };
    if matches!(c.runtime, ContextRuntime::Encoder(_)) {
        return unsafe { encoder::encode(c, batch) };
    }
    let n = count(batch.n_tokens)?;
    if n == 0 || n > c.n_batch as usize {
        return Err("empty or oversized decode batch".into());
    }
    if batch.token.is_null() == batch.embd.is_null() {
        return Err("decode batch must contain exactly one of token or embd".into());
    }
    let tokens = if batch.token.is_null() {
        None
    } else {
        Some(unsafe { input_slice(batch.token, n)? })
    };
    let width = c.model_handle.data.width as usize;
    let embeddings = if batch.embd.is_null() {
        None
    } else {
        Some(unsafe {
            input_slice(
                batch.embd,
                n.checked_mul(width)
                    .ok_or("embedding dimensions overflow")?,
            )?
        })
    };
    let positions = if batch.pos.is_null() {
        None
    } else {
        Some(unsafe { input_slice(batch.pos, n)? })
    };
    let seq_counts = if batch.n_seq_id.is_null() {
        None
    } else {
        Some(unsafe { input_slice(batch.n_seq_id, n)? })
    };
    let seq_ids = if batch.seq_id.is_null() {
        None
    } else {
        Some(unsafe { input_slice(batch.seq_id, n)? })
    };
    if seq_counts.is_some() != seq_ids.is_some() {
        return Err("n_seq_id and seq_id must both be provided, or both null".into());
    }
    let flags = if batch.logits.is_null() {
        None
    } else {
        Some(unsafe { input_slice(batch.logits, n)? })
    };
    let mut next = BTreeMap::<i32, usize>::new();
    let mut runtime_batch = Vec::with_capacity(n);
    for i in 0..n {
        let sequences = if let (Some(counts), Some(ids)) = (seq_counts, seq_ids) {
            let number = count(counts[i])?;
            if number == 0 || number > c.n_seq_max as usize {
                return Err("invalid per-token sequence count".into());
            }
            unsafe { input_slice(ids[i], number)? }.to_vec()
        } else {
            vec![0]
        };
        let sequence = sequences[0];
        for &id in &sequences {
            // Batch IDs use n_seq_max even when unified memory can address
            // all 256 sequence IDs. Reject before reserving new outputs.
            if id < 0 || id as usize >= c.decoder()?.maximum_sequences() {
                return Err("batch sequence ID exceeds the configured native memory limit".into());
            }
        }
        let expected = *next.entry(sequence).or_insert(
            c.decoder()?
                .next_position(sequence)
                .map_err(|e| e.to_string())? as usize,
        );
        let position = if let Some(pos) = positions {
            usize::try_from(pos[i]).map_err(|_| "negative token position")?
        } else {
            expected
        };
        for &id in &sequences {
            next.insert(id, position + 1);
        }
        let input = if let Some(tokens) = tokens {
            Input::Token(u32::try_from(tokens[i]).map_err(|_| "negative token id")?)
        } else {
            Input::Embedding(embeddings.unwrap()[i * width..(i + 1) * width].to_vec())
        };
        let requested = c.embeddings_enabled || flags.map_or(i == n - 1, |f| f[i] != 0);
        let output = if !requested {
            OutputSelection::None
        } else if c.embeddings_enabled {
            OutputSelection::Both
        } else {
            OutputSelection::Logits
        };
        runtime_batch.push(NativeBatchToken {
            sequences,
            position: i32::try_from(position).map_err(|_| "position exceeds INT32_MAX")?,
            input,
            output,
        });
    }
    execute_native_batch(c, &runtime_batch)
}

pub(crate) fn execute_native_batch(
    c: &mut ContextHandle,
    runtime_batch: &[NativeBatchToken],
) -> Result<i32> {
    if c.model_handle.data.user_model.get().is_some() {
        let loaded = c.model_handle.data.current_model()?;
        let replacement = loaded.runtime_model().map_err(|e| e.to_string())?;
        c.decoder_mut()?
            .replace_model_weights(replacement)
            .map_err(|e| e.to_string())?;
    }
    crate::llama_opt::refresh_runtime(c)?;
    let n = runtime_batch.len();
    if runtime_batch.iter().any(|row| matches!(row.input, Input::Token(token) if token as usize >= c.model_handle.data.vocab.texts.len())) {
        return Err("decode token ID is outside the vocabulary".into());
    }
    c.sampling.preflight(runtime_batch)?;
    let microbatches = c
        .decoder()?
        .native_microbatch_indices(runtime_batch)
        .map_err(|e| e.to_string())?;
    c.performance.queue(n)?;
    // Ordinary decode discards the preceding decode's lazy permutation before
    // reserving its new outputs. Training's output_reserve does not do this.
    c.decoder_output.clear_swaps();
    let requested_outputs = runtime_batch
        .iter()
        .filter(|row| row.output != OutputSelection::None)
        .count();
    c.reserve_decoder_outputs(requested_outputs)?;
    let abort = c.abort;
    let abort_data = c.abort_data;
    let mut sampled_outputs = None;
    let sampling = &c.sampling;
    let ContextRuntime::Decoder(runtime) = &mut c.runtime else {
        return Err("native sampling requires a decoder context".into());
    };
    let outputs = runtime.decode_batch_with_output_check(
        runtime_batch,
        || abort.is_some_and(|callback| unsafe { callback(abort_data) }),
        |outputs| {
            sampled_outputs = Some(
                sampling
                    .native_outputs(runtime_batch, outputs)
                    .map_err(Error::InvalidState)?,
            );
            Ok(())
        },
    );
    let outputs = match outputs {
        Ok(v) => v,
        Err(error) => {
            set_error(&error.to_string());
            return Ok(match error {
                Error::Cancelled => 2,
                Error::ContextFull { .. } | Error::SequenceLimit { .. } => 1,
                _ => -1,
            });
        }
    };
    let mut sampled_outputs = sampled_outputs.ok_or("native output consumer was not invoked")?;
    if sampled_outputs.allocated != c.sampling.outputs.allocated
        || outputs.len() != requested_outputs
    {
        return Err("native output consumer differs from the reserved layout".into());
    }
    let mut by_index = Vec::new();
    by_index
        .try_reserve_exact(n)
        .map_err(|_| "decoder output index allocation failed")?;
    by_index.resize(n, usize::MAX);
    for (index, output) in outputs.iter().enumerate() {
        let slot = by_index
            .get_mut(output.batch_index)
            .ok_or("native output index exceeds its batch")?;
        if *slot != usize::MAX {
            return Err("native output repeats a batch index".into());
        }
        *slot = index;
    }
    let mut physical_ids = Vec::new();
    let mut swaps = Vec::new();
    physical_ids
        .try_reserve_exact(outputs.len())
        .map_err(|_| "decoder physical output allocation failed")?;
    swaps
        .try_reserve_exact(outputs.len())
        .map_err(|_| "decoder output reorder allocation failed")?;
    for chunk in &microbatches {
        let copy_raw_logits = c.sampling.needs_raw_logits(runtime_batch, chunk)?;
        for &batch_index in chunk {
            let source = *by_index
                .get(batch_index)
                .ok_or("native microbatch index exceeds its batch")?;
            if source == usize::MAX {
                continue;
            }
            let output = &outputs[source];
            let row = physical_ids.len();
            if copy_raw_logits {
                c.decoder_output.write_logits(
                    row,
                    output
                        .logits
                        .as_ref()
                        .ok_or("decoder output has no logits")?,
                )?;
            }
            if let Some(values) = &output.embedding {
                c.decoder_output.write_embeddings(row, values)?;
            }
            if sampled_outputs.allocated {
                let sampled = sampled_outputs
                    .rows
                    .get_mut(source)
                    .ok_or("sampled output row is missing")?
                    .take();
                if let Some(values) = &sampled {
                    c.decoder_output.write_sampling(row, values)?;
                }
                *c.sampling
                    .outputs
                    .rows
                    .get_mut(row)
                    .ok_or("sampled output exceeds its reservation")? = sampled;
            }
            physical_ids.push(batch_index);
            c.output_ids[batch_index] = Some(row);
        }
    }
    if physical_ids.len() != outputs.len() {
        return Err("native planner lost an output row".into());
    }
    // This produces the same swaps as the source's selection sort, using its
    // unique caller indices and the runtime's already sorted output table.
    for (target, output) in outputs.iter().enumerate() {
        let current =
            c.output_ids[output.batch_index].ok_or("native output has no physical row")?;
        if current != target {
            let displaced = physical_ids[target];
            physical_ids.swap(target, current);
            c.output_ids[displaced] = Some(current);
            c.output_ids[output.batch_index] = Some(target);
            swaps.push((target, current));
        }
    }
    c.decoder_output.set_swaps(swaps);
    c.output_count = outputs.len();
    Ok(0)
}
ffi!(
    llama_decode(context: *mut ContextHandle, batch: LlamaBatch) -> i32,
    -1,
    { unsafe { decode(context, batch) } }
);
fn output_index(c: &ContextHandle, index: i32) -> Result<usize> {
    if index < 0 {
        let resolved = c.output_count as i64 + index as i64;
        if resolved < 0 || resolved >= c.output_count as i64 {
            return Err("negative output index out of range".into());
        }
        Ok(resolved as usize)
    } else {
        c.output_ids
            .get(index as usize)
            .copied()
            .flatten()
            .filter(|&row| row < c.output_count)
            .ok_or_else(|| "batch token did not request an output or index is out of range".into())
    }
}
ffi!(
    llama_get_logits(context: *mut ContextHandle) -> *mut f32,
    ptr::null_mut(),
    {
        let c = unsafe { reference_mut(context)? };
        c.performance.synchronize()?;
        c.reorder_decoder_outputs()?;
        if let ContextRuntime::Encoder(encoder) = &mut c.runtime {
            return Ok(encoder.logits_pointer());
        }
        Ok(c.decoder_output.logits_pointer())
    }
);
ffi!(
    llama_get_logits_ith(context: *mut ContextHandle, index: i32) -> *mut f32,
    ptr::null_mut(),
    {
        let c = unsafe { reference_mut(context)? };
        c.performance.synchronize()?;
        c.reorder_decoder_outputs()?;
        let row = output_index(c, index)?;
        if let Some(pointer) = sampling::logits_pointer(c, index) {
            return Ok(pointer);
        }
        if let ContextRuntime::Encoder(encoder) = &mut c.runtime {
            return encoder.logits_row_pointer(row);
        }
        c.decoder_output.logits_row_pointer(row)
    }
);
ffi!(
    llama_get_embeddings(context: *mut ContextHandle) -> *mut f32,
    ptr::null_mut(),
    {
        let c = unsafe { reference_mut(context)? };
        c.performance.synchronize()?;
        c.reorder_decoder_outputs()?;
        if let ContextRuntime::Encoder(encoder) = &mut c.runtime {
            return Ok(encoder.embeddings_pointer());
        }
        Ok(c.decoder_output.embeddings_pointer())
    }
);
ffi!(
    llama_get_embeddings_ith(context: *mut ContextHandle, index: i32) -> *mut f32,
    ptr::null_mut(),
    {
        let c = unsafe { reference_mut(context)? };
        c.performance.synchronize()?;
        c.reorder_decoder_outputs()?;
        let row = output_index(c, index)?;
        if let ContextRuntime::Encoder(encoder) = &mut c.runtime {
            return encoder.embeddings_row_pointer(row);
        }
        c.decoder_output.embeddings_row_pointer(row)
    }
);

impl ContextHandle {
    fn reserve_decoder_outputs(&mut self, outputs: usize) -> Result<()> {
        if outputs > self.n_batch as usize {
            return Err("decoder outputs exceed the context batch size".into());
        }
        let layout = decoder_output::Layout::new(
            outputs,
            self.n_seq_max as usize,
            self.model_handle.data.vocab.texts.len(),
            self.model_handle.data.width as usize,
            self.embeddings_enabled,
            self.sampling.active(),
        )?;
        if self.decoder_output.allocated() && self.decoder_output.grows(layout) {
            self.performance.synchronize()?;
        }
        self.decoder_output.reserve(layout)?;
        self.sampling.reserve_outputs(layout.rows)?;
        if self.output_ids.is_empty() {
            self.output_ids
                .try_reserve_exact(self.n_batch as usize)
                .map_err(|_| "decoder output map allocation failed")?;
            self.output_ids.resize(self.n_batch as usize, None);
        }
        self.output_ids.fill(None);
        self.output_count = 0;
        Ok(())
    }

    fn reorder_decoder_outputs(&mut self) -> Result<()> {
        if matches!(&self.runtime, ContextRuntime::Encoder(_)) {
            return Ok(());
        }
        let sampling = self.sampling.active();
        if sampling
            && self.decoder_output.swaps().iter().any(|&(a, b)| {
                a >= self.sampling.outputs.rows.len() || b >= self.sampling.outputs.rows.len()
            })
        {
            return Err("pending sampled output reorder exceeds its count table".into());
        }
        let swaps = self.decoder_output.reorder(sampling)?;
        if sampling {
            for (a, b) in swaps {
                self.sampling.outputs.rows.swap(a, b);
            }
        }
        Ok(())
    }

    pub(crate) fn training_configuration(&self) -> (usize, usize, usize, usize, bool) {
        (
            self.n_ctx as usize,
            self.n_batch as usize,
            self.n_ubatch as usize,
            self.n_seq_max as usize,
            self.embeddings_enabled,
        )
    }

    pub(crate) fn training_fused_kv_rows(&self) -> bool {
        self.training_fused_kv_rows
    }
    pub(crate) fn training_has_sampling(&self) -> bool {
        self.sampling.active()
    }
    pub(crate) fn training_is_causal(&self) -> bool {
        self.training_causal
    }
    pub(crate) fn training_begin_batch(&mut self, tokens: usize) -> Result<()> {
        if tokens > self.n_batch as usize {
            return Err("training batch exceeds the context batch size".into());
        }
        self.performance.queue(tokens)?;
        self.reserve_decoder_outputs(tokens)
    }
    pub(crate) fn training_set_output_count(&mut self, tokens: usize) -> Result<()> {
        if tokens > self.n_ubatch as usize {
            return Err("training microbatch exceeds the output size".into());
        }
        // opt_epoch changes n_outputs but does not copy logits to the context's
        // ordinary decode output buffer. Callback output queries use opt_ctx.
        self.output_count = tokens;
        Ok(())
    }

    pub(crate) fn decoder(&self) -> Result<&NativeContext> {
        match &self.runtime {
            ContextRuntime::Decoder(runtime) => Ok(runtime),
            ContextRuntime::Encoder(_) => {
                Err("this operation requires decoder memory; BERT has no decoder KV state".into())
            }
        }
    }
    pub(crate) fn decoder_mut(&mut self) -> Result<&mut NativeContext> {
        match &mut self.runtime {
            ContextRuntime::Decoder(runtime) => Ok(runtime),
            ContextRuntime::Encoder(_) => {
                Err("this operation requires decoder memory; BERT has no decoder KV state".into())
            }
        }
    }
    fn execution_options(&self) -> NativeExecutionOptions {
        match &self.runtime {
            ContextRuntime::Decoder(runtime) => runtime.execution_options(),
            ContextRuntime::Encoder(runtime) => runtime.execution,
        }
    }
    pub(crate) fn extended_batch_configuration(&self) -> (usize, usize, usize, usize, bool) {
        (
            self.n_batch as usize,
            self.n_seq_max as usize,
            self.model_handle.data.vocab.texts.len(),
            self.model_handle.data.width as usize,
            self.embeddings_enabled,
        )
    }
}
