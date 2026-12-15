use crate::*;
use llama_model_runtime::{
    Error, Input, NativeBatchToken, NativeContext, NativeContextOptions, NativeExecutionOptions,
    NativeKvType, OutputSelection, Pooling,
};
use std::collections::BTreeMap;
use std::ffi::c_void;

pub(crate) mod encoder;
pub(crate) mod perf;

pub(crate) enum ContextRuntime {
    Decoder(Box<NativeContext>),
    Encoder(Box<encoder::BertEncoderContext>),
}

pub struct ContextHandle {
    pub(crate) lease: crate::training::Lease,
    pub(crate) training: Option<crate::training::Training>,
    sampling: sampler::backend::Sampling,
    pub(crate) perf: perf::Performance,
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
    decoder_pooling: Pooling,
    decoder_sequences: BTreeMap<i32, Vec<f32>>,
    abort: AbortCallback,
    abort_data: *mut c_void,
    logits: Vec<f32>,
    embeddings: Vec<f32>,
    output_ids: Vec<Option<usize>>,
    output_count: usize,
}
unsafe fn create(
    model: *mut ModelHandle,
    p: LlamaContextParams,
    profile: llama_model_runtime::NativeProfile,
) -> Result<*mut ContextHandle> {
    let data = unsafe { reference(model)? }.data.clone();
    let lease = crate::training::Lease::new(&data)?;
    let is_encoder = data.architecture == "bert";
    let loaded = data
        .model
        .as_ref()
        .ok_or("vocabulary-only model cannot create a decoding context")?;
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
        || !(p.rope_scaling_type == -1
            || (p.rope_scaling_type == 0 && data.rope_train_scale == 1.0))
        || !(if is_encoder { -1..=4 } else { -1..=3 }).contains(&p.pooling_type)
        || !(if is_encoder { -1..=1 } else { -1..=0 }).contains(&p.attention_type)
        || ![-1, 0, 1].contains(&p.flash_attn_type)
    {
        return Err("only default decoder, model-provided RoPE, no decoder classifier, causal attention and defined AUTO/DISABLED/ENABLED flash modes are supported".into());
    }
    if !(p.rope_freq_base == 0.0 || p.rope_freq_base == data.rope_base)
        || !(p.rope_freq_scale == 0.0 || p.rope_freq_scale == data.rope_train_scale)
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
        data.context_length()? as u32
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
    // to the same CPU as the model layer. AUTO therefore resolves to
    // enabled for these admitted CPU decoders with F32 or F16 cache.
    let decoder_pooling = if is_encoder {
        Pooling::None
    } else if p.pooling_type == -1 {
        loaded.default_embedding_pooling().unwrap_or(Pooling::None)
    } else {
        encoder::pooling(p.pooling_type)?
    };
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
        let runtime = NativeContext::new_with_profile(
            data.runtime()?,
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
            profile,
        )
        .map_err(|e| e.to_string())?;

        let total = runtime.context_tokens() as u32;
        let per_sequence = runtime.context_tokens_per_sequence() as u32;
        (
            ContextRuntime::Decoder(Box::new(runtime)),
            total,
            per_sequence,
        )
    };
    Ok(Box::into_raw(Box::new(ContextHandle {
        lease,
        training: None,
        sampling: unsafe {
            sampler::backend::Sampling::new(&p, data.vocab.tokenizer.vocabulary_size(), is_encoder)?
        },
        perf: perf::Performance::new(data.load_started, data.load_elapsed, p.no_perf != 0),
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
        decoder_pooling,
        decoder_sequences: BTreeMap::new(),
        abort: p.abort_callback,
        abort_data: p.abort_callback_data,
        logits: Vec::new(),
        embeddings: Vec::new(),
        output_ids: if is_encoder {
            vec![None; n_batch as usize]
        } else {
            Vec::new()
        },
        output_count: 0,
    })))
}
ffi!(llama_rust_4a32c88f_context_default_params()->crate::LlamaContextParams4a32c88f,crate::LlamaContextParams4a32c88f::default(),{Ok(crate::LlamaContextParams4a32c88f::default())});
ffi!(
    llama_rust_4a32c88f_init_from_model(
        model: *mut ModelHandle,
        params: crate::LlamaContextParams4a32c88f,
    ) -> *mut ContextHandle,
    ptr::null_mut(),
    {
        unsafe {
            create(
                model,
                params.into(),
                llama_model_runtime::NativeProfile::Upstream4a32c88f,
            )
        }
    }
);
ffi!(
    llama_init_from_model(
        model: *mut ModelHandle,
        params: LlamaContextParams,
    ) -> *mut ContextHandle,
    ptr::null_mut(),
    { unsafe { create(model, params, Default::default()) } }
);
ffi!(
    llama_new_context_with_model(
        model: *mut ModelHandle,
        params: LlamaContextParams,
    ) -> *mut ContextHandle,
    ptr::null_mut(),
    { unsafe { create(model, params, Default::default()) } }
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
            ContextRuntime::Decoder(_) => encoder::pooling_id(context.decoder_pooling),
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
                Err("non-causal attention is not implemented for this decoder".into())
            }
            ContextRuntime::Decoder(_) => Ok(()),
            ContextRuntime::Encoder(runtime) => {
                runtime.causal = causal;
                Ok(())
            }
        }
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
    // Execution is synchronous, but token/time accounting follows the queued
    // public ABI until a transfer or explicit synchronization drains the work.
    unsafe { reference_mut(context)? }.perf.sync();
    Ok(())
});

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
            if id < 0 || id as usize >= c.decoder()?.sequence_id_limit() {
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
    let n = runtime_batch.len();
    let started = monotonic_time_us();
    let abort = c.abort;
    let abort_data = c.abort_data;
    c.sampling.prepare(runtime_batch)?;
    let ContextRuntime::Decoder(decoder) = &mut c.runtime else {
        return Err("cannot decode on an encoder context".into());
    };
    let pooling = if c.embeddings_enabled {
        c.decoder_pooling
    } else {
        Pooling::None
    };
    let outputs = decoder.decode_batch_with_pooling(
        runtime_batch,
        pooling,
        || abort.is_some_and(|callback| unsafe { callback(abort_data) }),
        |outputs| {
            c.sampling
                .execute(runtime_batch, outputs)
                .map_err(Error::Unsupported)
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
    let mut logits = Vec::new();
    let mut embeddings = Vec::new();
    let mut output_ids = vec![None; n];
    let mut output_count = 0;
    for output in outputs.rows {
        if let Some(row) = output.logits {
            output_ids[output.batch_index] = Some(output_count);
            output_count += 1;
            logits.extend(row);
            if pooling == Pooling::None
                && let Some(row) = output.embedding
            {
                embeddings.extend(row);
            }
        }
    }
    c.logits = logits;
    c.embeddings = embeddings;
    // Pending borrowed sequence outputs, not this batch's embedding flag,
    // determine the synchronization point. Do not drain rejected batches.
    c.perf
        .before_output_clear(!c.decoder_sequences.is_empty(), started);
    c.decoder_sequences = outputs.sequences;
    c.output_ids = output_ids;
    c.output_count = output_count;
    c.perf.queue(n, started);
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
            .ok_or_else(|| "batch token did not request an output or index is out of range".into())
    }
}
ffi!(
    llama_get_logits(context: *mut ContextHandle) -> *mut f32,
    ptr::null_mut(),
    {
        let c = unsafe { reference_mut(context)? };
        c.perf.sync();
        if let ContextRuntime::Encoder(encoder) = &mut c.runtime {
            return Ok(encoder.logits_pointer());
        }
        Ok(if c.logits.is_empty() {
            ptr::null_mut()
        } else {
            c.logits.as_mut_ptr()
        })
    }
);
ffi!(
    llama_get_logits_ith(context: *mut ContextHandle, index: i32) -> *mut f32,
    ptr::null_mut(),
    {
        let c = unsafe { reference_mut(context)? };
        c.perf.sync();
        let row = output_index(c, index)?;
        if let ContextRuntime::Encoder(encoder) = &mut c.runtime {
            return encoder.logits_row_pointer(row);
        }
        if let Some(s) = c.sampling.row_mut(row) {
            return Ok(s.logits.as_mut_ptr());
        }
        let offset = row
            .checked_mul(c.model_handle.data.vocab.tokenizer.vocabulary_size())
            .ok_or("logit offset overflow")?;
        if offset >= c.logits.len() {
            return Err("logits are unavailable".into());
        }
        Ok(unsafe { c.logits.as_mut_ptr().add(offset) })
    }
);
ffi!(
    llama_get_embeddings(context: *mut ContextHandle) -> *mut f32,
    ptr::null_mut(),
    {
        let c = unsafe { reference_mut(context)? };
        c.perf.sync();
        if let ContextRuntime::Encoder(encoder) = &mut c.runtime {
            return Ok(encoder.embeddings_pointer());
        }
        Ok(if c.embeddings.is_empty() {
            ptr::null_mut()
        } else {
            c.embeddings.as_mut_ptr()
        })
    }
);
ffi!(
    llama_get_embeddings_ith(context: *mut ContextHandle, index: i32) -> *mut f32,
    ptr::null_mut(),
    {
        let c = unsafe { reference_mut(context)? };
        c.perf.sync();
        let row = output_index(c, index)?;
        if let ContextRuntime::Encoder(encoder) = &mut c.runtime {
            return encoder.embeddings_row_pointer(row);
        }
        let offset = row
            .checked_mul(c.model_handle.data.width as usize)
            .ok_or("embedding offset overflow")?;
        if offset >= c.embeddings.len() {
            return Err("embeddings were not enabled".into());
        }
        Ok(unsafe { c.embeddings.as_mut_ptr().add(offset) })
    }
);

pub(crate) enum SamplingInput {
    Selected(i32),
    Candidates(Vec<LlamaTokenData>),
}

fn sampled_row(c: &mut ContextHandle, index: i32) -> Result<usize> {
    c.perf.sync();
    c.decoder()?;
    output_index(c, index)
}

pub(crate) unsafe fn sampling_values(
    context: *mut ContextHandle,
    index: i32,
) -> Result<SamplingInput> {
    let c = unsafe { reference_mut(context)? };
    let row = sampled_row(c, index)?;
    if let Some(s) = c.sampling.row(row) {
        if let Some(id) = s.token {
            return Ok(SamplingInput::Selected(id));
        }
        return Ok(SamplingInput::Candidates(s.candidates()));
    }
    // NONE decoders still have a nonzero output width, though they have
    // no text table. Use the same nominal size as llama_vocab_n_tokens.
    let width = c.model_handle.data.vocab.tokenizer.vocabulary_size();
    let offset = row
        .checked_mul(width)
        .ok_or("sampling logit offset overflow")?;
    let end = offset
        .checked_add(width)
        .ok_or("sampling logit length overflow")?;
    let logits = c
        .logits
        .get(offset..end)
        .ok_or("requested logits are unavailable")?;
    Ok(SamplingInput::Candidates(
        logits
            .iter()
            .enumerate()
            .map(|(i, &logit)| LlamaTokenData {
                id: i as i32,
                logit,
                p: 0.0,
            })
            .collect(),
    ))
}

ffi!(
    llama_set_sampler(context: *mut ContextHandle, seq_id: i32, sampler: *mut LlamaSampler) -> bool,
    false,
    {
        let c = unsafe { reference_mut(context)? };
        c.decoder()?;
        if unsafe { c.sampling.set(seq_id, sampler)? } {
            c.decoder_mut()?.invalidate_execution_graph();
        }
        Ok(true)
    }
);

macro_rules! sampled {
    ($name:ident, $ret:ty, $fallback:expr, |$c:ident,$row:ident| $f:expr) => {
        ffi!(
            $name(context: *mut ContextHandle, index: i32) -> $ret,
            $fallback,
            {
                let $c = unsafe { reference_mut(context)? };
                let $row = sampled_row($c, index)?;
                Ok($f)
            }
        );
    };
}
sampled!(llama_get_sampled_token_ith, i32, -1, |c, row| c
    .sampling
    .row(row)
    .and_then(|s| s.token)
    .unwrap_or(-1));
sampled!(
    llama_get_sampled_logits_ith,
    *mut f32,
    ptr::null_mut(),
    |c, row| c
        .sampling
        .row_mut(row)
        .map_or(ptr::null_mut(), |s| s.logits.as_mut_ptr())
);
sampled!(llama_get_sampled_logits_count_ith, u32, 0, |c, row| c
    .sampling
    .row(row)
    .map_or(c.model_handle.data.vocab.tokenizer.vocabulary_size(), |s| s
        .logits
        .len())
    as u32);
sampled!(
    llama_get_sampled_probs_ith,
    *mut f32,
    ptr::null_mut(),
    |c, row| c
        .sampling
        .row_mut(row)
        .filter(|s| !s.probs.is_empty())
        .map_or(ptr::null_mut(), |s| s.probs.as_mut_ptr())
);
sampled!(llama_get_sampled_probs_count_ith, u32, 0, |c, row| c
    .sampling
    .row(row)
    .map_or(0, |s| s.probs.len())
    as u32);
sampled!(
    llama_get_sampled_candidates_ith,
    *mut i32,
    ptr::null_mut(),
    |c, row| c.sampling.candidate_pointer(row)?
);
sampled!(llama_get_sampled_candidates_count_ith, u32, 0, |c, row| c
    .sampling
    .row(row)
    .map_or(0, |s| s.ids.len())
    as u32);

impl ContextHandle {
    pub(crate) fn training_schedule(
        &self,
    ) -> Result<llama_model_runtime::llama::training::Schedule> {
        let data = &self.model_handle.data;
        if !data.dense_f32 || data.architecture != "llama" || data.save_profile.is_none() {
            return Err("training requires a saveable all-F32 Llama checkpoint".into());
        }
        let runtime = self.decoder()?;
        let exec = runtime.execution_options();
        if self.n_seq_max != 1
            || self.embeddings_enabled
            || self.abort.is_some()
            || self.sampling.has_attachments()
            || exec.threads != 1
            || exec.threads_batch != 1
            || runtime.has_adapters()
        {
            return Err("training requires one sequence, single-worker settings and no adapters, abort, sampler or embeddings".into());
        }
        let n = self.n_ctx;
        let b = self.n_batch.min(n);
        let u = self.n_ubatch.min(b);
        if u != n && runtime.cache_types() != (NativeKvType::F32, NativeKvType::F32) {
            return Err("split training requires F32 KV caches".into());
        }
        Ok(llama_model_runtime::llama::training::Schedule {
            context: n as usize,
            batch: b as usize,
            microbatch: u as usize,
        })
    }

    pub(crate) fn install_training_weights(&mut self) -> Result<()> {
        let training = self.training.as_ref().ok_or("missing training state")?;
        let ContextRuntime::Decoder(runtime) = &mut self.runtime else {
            return Err("decoder required for training".into());
        };
        runtime
            .install_trained_llama(&training.trainer)
            .map_err(|e| e.to_string())?;
        self.state_snapshots.clear();
        self.decoder_sequences.clear();
        self.logits.clear();
        self.embeddings.clear();
        self.sampling.discard_rows();
        self.output_ids.clear();
        self.output_count = 0;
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
            self.model_handle.data.vocab.tokenizer.vocabulary_size(),
            self.model_handle.data.width as usize,
            self.embeddings_enabled,
        )
    }
}
