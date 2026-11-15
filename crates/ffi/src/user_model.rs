//! Model-owned tensor descriptors for the frozen user initialization callback.
//!
//! The callback may retain tensor/data pointers until the model and its contexts
//! are released. Payload writes must finish before another API call reads the
//! model. Descriptor mutation and concurrent foreign writes are outside this
//! interface's admitted domain. No Rust reference into a payload escapes here.

use crate::ggml_storage::{CpuBuffer, align_offset};
use crate::{GgmlTensor, GgufContext, LlamaModelParams, ModelHandle, Result, boolean, ffi};
use llama_gguf::context::MetadataContext;
use llama_gguf::tensor::TensorGeometry;
use llama_gguf::{GgufSet, Limits, RawTensorDescriptor, RawValue, Value, write_raw_header};
use llama_inference::{LoadOptions, Model};
use llama_quant::DType;
use llama_tokenizer::Tokenizer;
use std::cell::UnsafeCell;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{c_char, c_void};
use std::ptr;
use std::sync::{Arc, Mutex};

pub type ModelSetTensorData = Option<unsafe extern "C" fn(*mut GgmlTensor, *mut c_void)>;

pub(crate) struct UserSnapshot {
    pub(crate) model: Arc<Model>,
    pub(crate) save: Result<Arc<crate::model_save::SaveState>>,
}

struct Revision {
    payload: Vec<u8>,
    train_context: i32,
    snapshot: Arc<UserSnapshot>,
}

struct TensorPlan {
    name: String,
    geometry: TensorGeometry,
    dimensions: Vec<u64>,
    offset: usize,
}

struct TensorSlot {
    plan: TensorPlan,
    descriptor: Box<UnsafeCell<GgmlTensor>>,
    expected: GgmlTensor,
}

struct Arena {
    tensors: Vec<TensorSlot>,
    buffer: Arc<CpuBuffer>,
}

// SAFETY: the arena owns every descriptor and payload allocation. Safe methods
// only expose raw pointers. Foreign mutation already requires an unsafe C/Rust
// call and must exclude API readers; internal snapshot publication is locked.
unsafe impl Send for Arena {}
// SAFETY: descriptor/payload reads require the same external synchronization;
// immutable plans and allocation ownership can be shared across contexts.
unsafe impl Sync for Arena {}

pub(crate) struct UserModel {
    metadata: GgufSet,
    arena: Arena,
    revision: Mutex<Revision>,
}

fn reserve<T>(values: &mut Vec<T>, additional: usize) -> Result<()> {
    values
        .try_reserve_exact(additional)
        .map_err(|_| "user model allocation failed".into())
}

fn header_bytes(metadata: &[(&[u8], &RawValue)]) -> Result<Vec<u8>> {
    let limits = Limits::default();
    let layout = write_raw_header(&mut std::io::sink(), metadata, &[], &limits)
        .map_err(|e| e.to_string())?;
    let size = usize::try_from(layout.file_bytes).map_err(|_| "metadata header size overflow")?;
    let mut bytes = Vec::new();
    reserve(&mut bytes, size)?;
    write_raw_header(&mut bytes, metadata, &[], &limits).map_err(|e| e.to_string())?;
    Ok(bytes)
}

fn own_metadata(source: &MetadataContext) -> Result<GgufSet> {
    let mut entries = Vec::new();
    reserve(&mut entries, source.entries().len())?;
    for entry in source.entries() {
        let key = entry.key_c_bytes();
        entries.push((&key[..key.len() - 1], entry.value()));
    }
    // Read exactly the owned bytes. No temporary file or source path is used.
    GgufSet::from_bytes(header_bytes(&entries)?).map_err(|e| e.to_string())
}

fn integer(metadata: &BTreeMap<String, Value>, key: &str, default: Option<i64>) -> Result<i64> {
    match metadata.get(key) {
        Some(Value::U32(value)) => Ok(i64::from(*value)),
        Some(_) => Err(format!("model metadata must have GGUF UINT32 type: {key}")),
        None => default.ok_or_else(|| format!("missing required metadata: {key}")),
    }
}

fn positive(metadata: &BTreeMap<String, Value>, key: &str, default: Option<i64>) -> Result<i64> {
    let value = integer(metadata, key, default)?;
    if value <= 0 {
        return Err(format!("user model requires a positive dimension: {key}"));
    }
    Ok(value)
}

fn plan_llama(source: &MetadataContext, metadata: &GgufSet) -> Result<Vec<TensorPlan>> {
    let m = metadata.metadata();
    let width = positive(m, "llama.embedding_length", None)?;
    let layers = positive(m, "llama.block_count", None)?;
    if layers > 512 {
        return Err("user model layer count exceeds frozen LLAMA_MAX_LAYERS (512)".into());
    }
    let heads = positive(m, "llama.attention.head_count", None)?;
    let kv_heads = positive(m, "llama.attention.head_count_kv", Some(heads))?;
    let feed_forward = positive(m, "llama.feed_forward_length", None)?;
    i32::try_from(positive(m, "llama.context_length", None)?)
        .map_err(|_| "training context exceeds the public integer range")?;
    let epsilon = match m.get("llama.attention.layer_norm_rms_epsilon") {
        Some(Value::F32(value)) => *value,
        _ => return Err("RMS normalization epsilon must have GGUF FLOAT32 type".into()),
    };
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err("RMS normalization epsilon must be finite and positive".into());
    }
    if integer(m, "llama.expert_count", Some(0))? != 0 {
        return Err("user initialization of expert Llama models is not implemented".into());
    }
    if width % heads != 0 || heads % kv_heads != 0 {
        return Err("user model has incompatible attention dimensions".into());
    }
    let head_dim = width / heads;
    let key_dim = positive(m, "llama.attention.key_length", Some(head_dim))?;
    let value_dim = positive(m, "llama.attention.value_length", Some(head_dim))?;
    let rotary = positive(m, "llama.rope.dimension_count", Some(key_dim))?;
    if key_dim != head_dim || value_dim != head_dim || rotary != head_dim || rotary % 2 != 0 {
        return Err("user Llama requires equal full even rotary/head dimensions".into());
    }
    if m.get("llama.rope.scaling.type").and_then(Value::as_str) == Some("longrope") {
        return Err("user Llama longrope tensor factors are not implemented".into());
    }
    let kv_width = key_dim
        .checked_mul(kv_heads)
        .ok_or("user model KV width overflow")?;
    let tokenizer = Tokenizer::from_metadata(m).map_err(|e| e.to_string())?;
    let vocabulary =
        i64::try_from(tokenizer.vocabulary_size()).map_err(|_| "vocabulary dimension overflow")?;
    if vocabulary == 0 {
        return Err("user model has no vocabulary".into());
    }
    let count = usize::try_from(layers)
        .ok()
        .and_then(|n| n.checked_mul(31))
        .and_then(|n| n.checked_add(5))
        .ok_or("user tensor count overflow")?;
    if count > Limits::default().max_tensors {
        return Err("user tensor count exceeds the model limit".into());
    }
    let mut plans = Vec::new();
    reserve(&mut plans, count)?;
    let mut bytes = 0usize;
    let max_bytes = LoadOptions::default().max_decoded_weight_bytes;
    let mut decoded_bytes = 0usize;
    let mut add = |name: String, shape: &[i64]| -> Result<()> {
        if name.len() >= 64 || !(1..=4).contains(&shape.len()) {
            return Err("user tensor name or rank exceeds its public layout".into());
        }
        let dtype = match source.find_tensor(name.as_bytes()) {
            Some(index) => source.tensor(index).map_err(|e| e.to_string())?.dtype(),
            None => DType::F32,
        };
        // These are the independently captured CPU encodings. Packed/block
        // initialization remains an explicit boundary, not an implicit cast.
        if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
            return Err(format!(
                "unsupported user tensor encoding for {name}: {dtype:?}"
            ));
        }
        let mut dimensions = [1i64; 4];
        dimensions[..shape.len()].copy_from_slice(shape);
        let geometry = TensorGeometry::contiguous(dtype, dimensions).map_err(|e| e.to_string())?;
        let values = shape.iter().try_fold(1usize, |total, &n| {
            usize::try_from(n)
                .ok()
                .filter(|&v| v > 0)
                .and_then(|n| total.checked_mul(n))
                .ok_or("user tensor dimension overflow")
        })?;
        decoded_bytes = values
            .checked_mul(4)
            .and_then(|n| decoded_bytes.checked_add(n))
            .ok_or("decoded user tensor budget overflow")?;
        let offset = align_offset(bytes)?;
        bytes = offset
            .checked_add(geometry.bytes())
            .ok_or("user tensor allocation overflow")?;
        if decoded_bytes > max_bytes || bytes > max_bytes {
            return Err("user model exceeds the 2 GiB tensor budget".into());
        }
        plans.push(TensorPlan {
            name,
            geometry,
            dimensions: shape.iter().map(|&n| n as u64).collect(),
            offset,
        });
        Ok(())
    };
    add("token_embd.weight".into(), &[width, vocabulary])?;
    add("output_norm.weight".into(), &[width])?;
    add("output.weight".into(), &[width, vocabulary])?;
    for layer in 0..layers {
        let name = |role: &str| format!("blk.{layer}.{role}");
        add(name("attn_norm.weight"), &[width])?;
        add(name("attn_q.weight"), &[width, width])?;
        add(name("attn_k.weight"), &[width, kv_width])?;
        add(name("attn_v.weight"), &[width, kv_width])?;
        add(name("attn_q.bias"), &[width])?;
        add(name("attn_k.bias"), &[kv_width])?;
        add(name("attn_v.bias"), &[kv_width])?;
        add(name("attn_output.weight"), &[width, width])?;
        add(name("attn_output.bias"), &[width])?;
        add(name("ffn_norm.weight"), &[width])?;
        // Original virtual creation owns a separate descriptor for every layer.
        add("rope_freqs.weight".into(), &[rotary / 2])?;
        add(name("ffn_gate.weight"), &[width, feed_forward])?;
        add(name("ffn_down.weight"), &[feed_forward, width])?;
        add(name("ffn_up.weight"), &[width, feed_forward])?;
        add(name("ffn_gate.bias"), &[feed_forward])?;
        add(name("ffn_down.bias"), &[width])?;
        add(name("ffn_up.bias"), &[feed_forward])?;
    }
    for layer in 0..layers {
        for suffix in ["scale", "input_scale"] {
            for role in [
                "attn_q",
                "attn_k",
                "attn_v",
                "attn_output",
                "ffn_gate",
                "ffn_down",
                "ffn_up",
            ] {
                add(format!("blk.{layer}.{role}.{suffix}"), &[1])?;
            }
        }
    }
    // Unlike the per-layer scales, virtual output scales require a metadata
    // tensor entry in the frozen model loader.
    for name in ["output.scale", "output.input_scale"] {
        if source.find_tensor(name.as_bytes()).is_some() {
            add(name.into(), &[1])?;
        }
    }
    Ok(plans)
}

impl Arena {
    fn new(plans: Vec<TensorPlan>) -> Result<Self> {
        let bytes = align_offset(plans.last().map_or(Ok(0), |p| {
            p.offset
                .checked_add(p.geometry.bytes())
                .ok_or("user model allocation overflow")
        })?)?;
        let buffer = CpuBuffer::allocate(bytes, LoadOptions::default().max_decoded_weight_bytes)?;
        let mut tensors = Vec::new();
        reserve(&mut tensors, plans.len())?;
        for plan in plans {
            let mut descriptor = GgmlTensor {
                type_: plan.geometry.dtype().id() as i32,
                ne: *plan.geometry.dimensions(),
                nb: *plan.geometry.strides(),
                ..GgmlTensor::default()
            };
            for (destination, &byte) in descriptor.name.iter_mut().zip(plan.name.as_bytes()) {
                *destination = byte as c_char;
            }
            CpuBuffer::bind_tensor(&buffer, &mut descriptor, plan.offset)?;
            tensors.push(TensorSlot {
                plan,
                expected: descriptor,
                descriptor: Box::new(UnsafeCell::new(descriptor)),
            });
        }
        Ok(Self { tensors, buffer })
    }

    fn validate_descriptors(&self) -> Result<()> {
        for slot in &self.tensors {
            // SAFETY: this model operation excludes foreign descriptor writers.
            let mut actual = unsafe { slot.descriptor.get().read() };
            // ggml_set_param legitimately marks a model leaf as trainable.
            // No other descriptor metadata changes during model optimization.
            actual.flags &= !4;
            let mut expected = slot.expected;
            expected.flags &= !4;
            if actual != expected {
                return Err(format!(
                    "user callback changed owned tensor descriptor: {}",
                    slot.plan.name
                ));
            }
        }
        Ok(())
    }

    fn files(&self, metadata: &GgufSet, payload: &[u8], train_context: i32) -> Result<GgufSet> {
        if payload.len() != self.buffer.len() || train_context <= 0 {
            return Err("invalid user model snapshot extent or training context".into());
        }
        let context_value = RawValue::U32(train_context as u32);
        let mut entries = Vec::new();
        reserve(&mut entries, metadata.raw_metadata().len())?;
        for key in metadata.raw_metadata_order() {
            let value = if key == b"llama.context_length" {
                &context_value
            } else {
                metadata
                    .raw_metadata()
                    .get(key)
                    .ok_or("missing owned metadata entry")?
            };
            entries.push((key, value));
        }
        let mut unique = Vec::new();
        reserve(&mut unique, self.tensors.len())?;
        let mut seen = BTreeMap::<&str, &TensorPlan>::new();
        for slot in &self.tensors {
            let plan = &slot.plan;
            if let Some(first) = seen.get(plan.name.as_str()) {
                if plan.name != "rope_freqs.weight"
                    || plan.geometry != first.geometry
                    || payload[plan.offset..plan.offset + plan.geometry.bytes()]
                        != payload[first.offset..first.offset + first.geometry.bytes()]
                {
                    return Err(
                        "per-layer user RoPE factors require separate runtime support".into(),
                    );
                }
                continue;
            }
            seen.insert(&plan.name, plan);
            unique.push(plan);
        }
        let descriptors: Vec<_> = unique
            .iter()
            .map(|plan| RawTensorDescriptor {
                name: plan.name.as_bytes(),
                dimensions: &plan.dimensions,
                dtype: plan.geometry.dtype(),
            })
            .collect();
        let limits = Limits::default();
        let layout = write_raw_header(&mut std::io::sink(), &entries, &descriptors, &limits)
            .map_err(|e| e.to_string())?;
        let size =
            usize::try_from(layout.file_bytes).map_err(|_| "user model wire size overflow")?;
        if size > LoadOptions::default().max_decoded_weight_bytes {
            return Err("user model wire image exceeds the 2 GiB storage budget".into());
        }
        let mut bytes = Vec::new();
        reserve(&mut bytes, size)?;
        write_raw_header(&mut bytes, &entries, &descriptors, &limits).map_err(|e| e.to_string())?;
        bytes.resize(size, 0);
        for (index, plan) in unique.iter().enumerate() {
            let offset = layout
                .data_offset
                .checked_add(layout.tensor_offsets[index])
                .and_then(|n| usize::try_from(n).ok())
                .ok_or("user model wire offset overflow")?;
            let length = plan.geometry.bytes();
            let destination = bytes
                .get_mut(
                    offset
                        ..offset
                            .checked_add(length)
                            .ok_or("user model wire span overflow")?,
                )
                .ok_or("user model wire span exceeds its layout")?;
            destination.copy_from_slice(&payload[plan.offset..plan.offset + length]);
        }
        GgufSet::from_bytes(bytes).map_err(|e| e.to_string())
    }
}

impl UserModel {
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "Consumed by the separately integrated training API."
        )
    )]
    pub(crate) fn from_loaded(
        mut files: GgufSet,
        model: Arc<Model>,
        save: Arc<crate::model_save::SaveState>,
        train_context: i32,
    ) -> Result<Self> {
        if files
            .metadata()
            .get("general.architecture")
            .and_then(Value::as_str)
            != Some("llama")
        {
            return Err("mutable model storage currently supports dense Llama".into());
        }
        let entries: Vec<_> = files
            .raw_metadata_order()
            .map(|key| {
                files
                    .raw_metadata()
                    .get(key)
                    .map(|value| (key, value))
                    .ok_or("missing owned metadata entry")
            })
            .collect::<std::result::Result<_, _>>()?;
        let metadata = GgufSet::from_bytes(header_bytes(&entries)?).map_err(|e| e.to_string())?;
        let mut plans = Vec::new();
        reserve(&mut plans, files.tensors().len())?;
        let mut bytes = 0usize;
        for tensor in files.tensors() {
            if !matches!(tensor.dtype, DType::F32 | DType::F16 | DType::BF16) {
                return Err(format!(
                    "mutable model storage does not admit {:?} tensors",
                    tensor.dtype
                ));
            }
            if tensor.name.len() >= 64 || !(1..=4).contains(&tensor.dimensions.len()) {
                return Err("mutable model tensor exceeds the public descriptor layout".into());
            }
            let mut dimensions = [1i64; 4];
            for (destination, &source) in dimensions.iter_mut().zip(&tensor.dimensions) {
                *destination = i64::try_from(source)
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or("mutable model tensor has an invalid dimension")?;
            }
            let geometry =
                TensorGeometry::contiguous(tensor.dtype, dimensions).map_err(|e| e.to_string())?;
            if geometry.bytes() as u64 != tensor.byte_len {
                return Err("mutable model tensor payload/geometry mismatch".into());
            }
            let offset = align_offset(bytes)?;
            bytes = offset
                .checked_add(geometry.bytes())
                .ok_or("mutable model allocation overflow")?;
            if bytes > LoadOptions::default().max_decoded_weight_bytes {
                return Err("mutable model exceeds the 2 GiB storage budget".into());
            }
            plans.push(TensorPlan {
                name: tensor.name.clone(),
                geometry,
                dimensions: tensor.dimensions.clone(),
                offset,
            });
        }
        let arena = Arena::new(plans)?;
        for slot in &arena.tensors {
            let bytes = files
                .read_tensor(&slot.plan.name)
                .map_err(|e| e.to_string())?;
            // SAFETY: this newly allocated arena has not been published.
            unsafe { arena.buffer.write(slot.plan.offset, &bytes)? };
        }
        let payload = unsafe { arena.buffer.snapshot()? };
        Ok(Self {
            metadata,
            arena,
            revision: Mutex::new(Revision {
                payload,
                train_context,
                snapshot: Arc::new(UserSnapshot {
                    model,
                    save: Ok(save),
                }),
            }),
        })
    }

    /// Stable descriptor addresses, usable by the optimizer without holding the
    /// revision mutex across a foreign parameter-filter or progress callback.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "Consumed by the separately integrated training API."
        )
    )]
    pub(crate) fn tensor_pointers(&self) -> impl ExactSizeIterator<Item = *mut GgmlTensor> + '_ {
        self.arena.tensors.iter().map(|slot| slot.descriptor.get())
    }

    pub(crate) fn snapshot(&self, train_context: i32) -> Result<Arc<UserSnapshot>> {
        let mut current = self
            .revision
            .lock()
            .map_err(|_| "user model revision lock poisoned")?;
        self.arena.validate_descriptors()?;
        // SAFETY: C API calls exclude unsynchronized retained-pointer writes.
        if current.train_context == train_context
            && unsafe { self.arena.buffer.equals(&current.payload)? }
        {
            return Ok(current.snapshot.clone());
        }
        // Build the full replacement before changing the accepted revision. A
        // failed foreign mutation cannot cause later calls to use stale weights.
        let payload = unsafe { self.arena.buffer.snapshot()? };
        let mut files = self.arena.files(&self.metadata, &payload, train_context)?;
        let tokenizer = Tokenizer::from_metadata(files.metadata()).map_err(|e| e.to_string())?;
        let save = crate::model_save::SaveState::capture(&mut files, &tokenizer, "llama", false)
            .map(Arc::new);
        let model = Model::load_from_gguf(
            files,
            &LoadOptions {
                context_length: usize::try_from(train_context)
                    .map_err(|_| "invalid training context")?,
                ..LoadOptions::default()
            },
        )
        .map_err(|e| e.to_string())?;
        let snapshot = Arc::new(UserSnapshot {
            model: Arc::new(model),
            save,
        });
        *current = Revision {
            payload,
            train_context,
            snapshot: snapshot.clone(),
        };
        Ok(snapshot)
    }
}

fn validate_params(params: &LlamaModelParams) -> Result<bool> {
    let vocab_only = boolean(params.vocab_only)?;
    boolean(params.no_alloc)?;
    boolean(params.no_host)?;
    boolean(params.check_tensors)?;
    boolean(params.load_mtp)?;
    if params.n_gpu_layers > 0
        || !params.devices.is_null()
        || !params.tensor_buft_overrides.is_null()
        || !params.tensor_split.is_null()
    {
        return Err("user initialization currently supports the CPU buffer domain".into());
    }
    if !params.kv_overrides.is_null() {
        return Err("user initialization metadata overrides are not implemented".into());
    }
    if !(0..=2).contains(&params.split_mode) {
        return Err("invalid model split mode".into());
    }
    Ok(vocab_only)
}

unsafe fn initialize(
    metadata: *mut GgufContext,
    callback: ModelSetTensorData,
    userdata: *mut c_void,
    mut params: LlamaModelParams,
) -> Result<*mut ModelHandle> {
    let source = unsafe { crate::reference(metadata)? }.metadata();
    let owned = own_metadata(source)?;
    let architecture = owned
        .metadata()
        .get("general.architecture")
        .and_then(Value::as_str)
        .ok_or("missing model architecture")?;
    let vocab_only = validate_params(&params)?;
    params.load_mode = 0;
    params.use_extra_bufts = 0;
    // The virtual path does not invoke the supplied progress callback.
    if vocab_only {
        return unsafe { crate::model::load_user_set(owned, params, true) };
    }
    if architecture != "llama" {
        return Err(format!(
            "user initialization of {architecture} tensors is not implemented"
        ));
    }
    let plans = plan_llama(source, &owned)?;
    if params.no_alloc != 0 {
        let names: BTreeSet<_> = plans.into_iter().map(|plan| plan.name).collect();
        let pointer = unsafe { crate::model::load_user_set(owned, params, false)? };
        let mut handle = unsafe { Box::from_raw(pointer) };
        Arc::get_mut(&mut handle.data)
            .ok_or("unexpected shared new model owner")?
            .tensor_names = names;
        return Ok(Box::into_raw(handle));
    }
    let callback = callback.ok_or("user tensor initialization callback is null")?;
    let arena = Arena::new(plans)?;
    for slot in &arena.tensors {
        // No model lock or borrowed descriptor reference crosses foreign code.
        unsafe { callback(slot.descriptor.get(), userdata) };
    }
    arena.validate_descriptors()?;
    let train_context = i32::try_from(positive(owned.metadata(), "llama.context_length", None)?)
        .map_err(|_| "training context exceeds the public integer range")?;
    let payload = unsafe { arena.buffer.snapshot()? };
    let files = arena.files(&owned, &payload, train_context)?;
    let pointer = unsafe { crate::model::load_user_set(files, params, false)? };
    let mut handle = unsafe { Box::from_raw(pointer) };
    let data = Arc::get_mut(&mut handle.data).ok_or("unexpected shared new model owner")?;
    let model = data
        .model
        .take()
        .ok_or("new user model has no execution owner")?;
    let save = std::mem::replace(
        &mut data.save,
        Err("user model saver belongs to its current revision".into()),
    );
    let snapshot = Arc::new(UserSnapshot { model, save });
    data.user_model
        .set(Arc::new(UserModel {
            metadata: owned,
            arena,
            revision: Mutex::new(Revision {
                payload,
                train_context,
                snapshot,
            }),
        }))
        .map_err(|_| "new user model already has a tensor owner")?;
    Ok(Box::into_raw(handle))
}

ffi!(
    llama_model_init_from_user(
        metadata: *mut GgufContext,
        set_tensor_data: ModelSetTensorData,
        set_tensor_data_ud: *mut c_void,
        params: LlamaModelParams,
    ) -> *mut ModelHandle,
    ptr::null_mut(),
    { unsafe { initialize(metadata, set_tensor_data, set_tensor_data_ud, params) } }
);

#[cfg(test)]
#[path = "user_model_tests.rs"]
mod tests;
