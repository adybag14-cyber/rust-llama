//! Native, owned-model implementation of frozen llama_model_save_to_file.
//!
//! Metadata is reconstructed when the model is loaded. Matrix payloads stream
//! from immutable runtime weights. Only vector encodings otherwise discarded by
//! the runtime (and optional RoPE data) need a small additional owned capture.
//! Saving never reopens the input model, including models loaded from FILE/splits.
use crate::{ModelHandle, Result, ffi};
use llama_gguf::{GgufSet, Limits, RawTensorDescriptor, TensorInfo, write_tool_header};
use llama_model_runtime::{
    BertModel, LlamaModel, Matrix, Qwen2Model, Qwen2Qkv, Qwen3Model, Qwen3Qkv,
};
use llama_quant::DType;
use std::{
    collections::BTreeMap,
    ffi::{CStr, c_char},
    fs::{self, File, OpenOptions},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};
mod metadata;

const MAX_RETAINED_VECTOR_BYTES: u64 = 32 * 1024 * 1024;
pub(crate) struct SaveState {
    metadata: metadata::Metadata,
    extra: BTreeMap<String, Extra>,
}
struct Extra {
    info: TensorInfo,
    bytes: Vec<u8>,
}

impl SaveState {
    pub(crate) fn capture(
        files: &mut GgufSet,
        tokenizer: &llama_tokenizer::Tokenizer,
        arch: &str,
        vocab_only: bool,
    ) -> Result<Self> {
        if vocab_only {
            return Err(
                "frozen model saver has no vocabulary-only domain (its hparam getter aborts)"
                    .into(),
            );
        }
        if !matches!(arch, "llama" | "bert" | "qwen2" | "qwen3") {
            return Err(
                "model saver currently supports loaded dense Llama, BERT, Qwen2 and Qwen3 models"
                    .into(),
            );
        }
        let metadata = metadata::build(files, tokenizer, arch)?;
        let descriptors: Vec<_> = files
            .tensors()
            .iter()
            .filter(|t| {
                t.name == "rope_freqs.weight"
                    || (arch == "llama"
                        && (t.name.ends_with(".scale") || t.name.ends_with(".input_scale")))
                    || (t.dtype != DType::F32
                        && (t.name.ends_with(".bias") || t.name.ends_with("_norm.weight")))
            })
            .cloned()
            .collect();
        let retained = descriptors.iter().try_fold(0u64, |sum, t| {
            sum.checked_add(t.byte_len)
                .ok_or("model saver retained vector byte overflow")
        })?;
        if retained > MAX_RETAINED_VECTOR_BYTES {
            return Err("model saver retained vector encodings exceed 32 MiB".into());
        }
        let mut extra = BTreeMap::new();
        for mut info in descriptors {
            // GGML tensors remove trailing unit dimensions at serialization.
            // The runtime accepts those equivalent source descriptor shapes.
            while info.dimensions.len() > 1 && info.dimensions.last() == Some(&1) {
                info.dimensions.pop();
            }
            let mut bytes = files.read_tensor(&info.name).map_err(|e| e.to_string())?;
            if files.tensor_endian(&info.name) == Some(llama_gguf::Endian::Big) {
                let word = match info.dtype.id() {
                    0 | 26 => 4,
                    1 | 25 | 30 => 2,
                    27 | 28 => 8,
                    24 | 43 => 1,
                    _ => {
                        return Err("model saver cannot normalize big-endian packed vectors".into());
                    }
                };
                for chunk in bytes.chunks_exact_mut(word) {
                    chunk.reverse();
                }
            }
            extra.insert(info.name.clone(), Extra { info, bytes });
        }
        let state = Self { metadata, extra };
        // Preflight all metadata against the same bounded writer used at save.
        state.write_header(&mut std::io::sink(), &[])?;
        Ok(state)
    }
    fn write_header(
        &self,
        out: &mut impl Write,
        tensors: &[TensorView<'_>],
    ) -> Result<llama_gguf::WriteLayout> {
        let metadata: Vec<_> = self
            .metadata
            .iter()
            .map(|(key, value)| (key.as_slice(), value))
            .collect();
        let descriptors: Vec<_> = tensors
            .iter()
            .map(|t| RawTensorDescriptor {
                name: t.name.as_bytes(),
                dimensions: &t.dimensions,
                dtype: t.dtype,
            })
            .collect();
        write_tool_header(out, &metadata, &descriptors, &Limits::default())
            .map_err(|e| e.to_string())
    }
    pub(crate) fn save_runtime(
        &self,
        runtime: &llama_inference::Model,
        architecture: &str,
        path: &Path,
    ) -> Result<()> {
        let mut tensors = Tensors {
            state: self,
            values: Vec::new(),
        };
        // Arc owners outlive every borrowed payload until publication finishes.
        if architecture == "llama" {
            let owner = runtime.runtime_model().map_err(|e| e.to_string())?;
            let llama_model_runtime::Model::Llama(model) = owner.as_ref() else {
                return Err("model saver architecture/runtime mismatch".into());
            };
            tensors.llama(model);
            self.publish(path, &tensors.values)
        } else if architecture == "bert" {
            let owner = runtime.bert_model().map_err(|e| e.to_string())?;
            tensors.bert(&owner);
            self.publish(path, &tensors.values)
        } else if architecture == "qwen2" {
            let owner = runtime.runtime_model().map_err(|e| e.to_string())?;
            let llama_model_runtime::Model::Qwen2(model) = owner.as_ref() else {
                return Err("model saver architecture/runtime mismatch".into());
            };
            tensors.qwen2(model);
            self.publish(path, &tensors.values)
        } else if architecture == "qwen3" {
            let owner = runtime.runtime_model().map_err(|e| e.to_string())?;
            let llama_model_runtime::Model::Qwen3(model) = owner.as_ref() else {
                return Err("model saver architecture/runtime mismatch".into());
            };
            tensors.qwen3(model);
            self.publish(path, &tensors.values)
        } else {
            Err("unsupported model saver architecture".into())
        }
    }

    /// Copy owned runtime weights into a bounded anonymous GGUF image when a
    /// loaded model first enters mutable training. No source file is reopened.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "Consumed by the separately integrated training API."
        )
    )]
    pub(crate) fn owned_gguf(
        &self,
        runtime: &llama_inference::Model,
        architecture: &str,
    ) -> Result<GgufSet> {
        if architecture != "llama" {
            return Err("mutable training storage currently supports dense Llama".into());
        }
        let owner = runtime.runtime_model().map_err(|e| e.to_string())?;
        let llama_model_runtime::Model::Llama(model) = owner.as_ref() else {
            return Err("training storage architecture/runtime mismatch".into());
        };
        let mut tensors = Tensors {
            state: self,
            values: Vec::new(),
        };
        tensors.llama(model);
        let layout = self.write_header(&mut std::io::sink(), &tensors.values)?;
        let size =
            usize::try_from(layout.file_bytes).map_err(|_| "training image size overflow")?;
        if size > llama_inference::LoadOptions::default().max_decoded_weight_bytes {
            return Err("training image exceeds the 2 GiB storage budget".into());
        }
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(size)
            .map_err(|_| "training image allocation failed")?;
        self.write_header(&mut bytes, &tensors.values)?;
        bytes.resize(size, 0);
        for (index, tensor) in tensors.values.iter().enumerate() {
            let start = layout
                .data_offset
                .checked_add(layout.tensor_offsets[index])
                .and_then(|n| usize::try_from(n).ok())
                .ok_or("training image offset overflow")?;
            let length = usize::try_from(layout.tensor_bytes[index])
                .map_err(|_| "training tensor size overflow")?;
            let target = bytes
                .get_mut(
                    start
                        ..start
                            .checked_add(length)
                            .ok_or("training image extent overflow")?,
                )
                .ok_or("training image extent exceeds its allocation")?;
            match tensor.payload {
                Payload::Bytes(source) if source.len() == target.len() => {
                    target.copy_from_slice(source)
                }
                Payload::F32(source) if source.len().checked_mul(4) == Some(target.len()) => {
                    for (destination, value) in target.as_chunks_mut::<4>().0.iter_mut().zip(source)
                    {
                        destination.copy_from_slice(&value.to_le_bytes());
                    }
                }
                _ => return Err("training tensor payload/geometry mismatch".into()),
            }
        }
        GgufSet::from_bytes(bytes).map_err(|e| e.to_string())
    }

    fn publish(&self, destination: &Path, tensors: &[TensorView<'_>]) -> Result<()> {
        // Layout/size errors must precede any destination or staging side effects.
        let layout = self.write_header(&mut std::io::sink(), tensors)?;
        for (t, bytes) in tensors.iter().zip(&layout.tensor_bytes) {
            let actual = match t.payload {
                Payload::Bytes(v) => v.len() as u64,
                Payload::F32(v) => (v.len() as u64)
                    .checked_mul(4)
                    .ok_or("model saver byte overflow")?,
            };
            if *bytes != actual {
                return Err(format!("model saver tensor {} payload mismatch", t.name));
            }
        }
        let permissions = match fs::symlink_metadata(destination) {
            Ok(info) => {
                if !info.file_type().is_file() {
                    return Err("saved model destination must be a regular file, not a symlink/device/directory".into());
                }
                // Atomic replacement should not turn a read-only destination
                // into a successful save that the original fopen would reject.
                OpenOptions::new()
                    .write(true)
                    .open(destination)
                    .map_err(|e| format!("open saved model destination: {e}"))?;
                Some(info.permissions())
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return Err(format!("inspect saved model destination: {e}")),
        };
        let (mut stage, file) = Stage::create(destination)?;
        if let Some(permissions) = permissions {
            file.set_permissions(permissions)
                .map_err(|e| e.to_string())?;
        }
        {
            let mut out = BufWriter::with_capacity(64 * 1024, &file);
            self.write_header(&mut out, tensors)?;
            for (tensor, &bytes) in tensors.iter().zip(&layout.tensor_bytes) {
                match tensor.payload {
                    Payload::Bytes(values) => out.write_all(values).map_err(|e| e.to_string())?,
                    Payload::F32(values) => {
                        let mut buffer = [0u8; 16 * 1024];
                        for chunk in values.chunks(buffer.len() / 4) {
                            for (slot, value) in buffer.as_chunks_mut::<4>().0.iter_mut().zip(chunk)
                            {
                                slot.copy_from_slice(&value.to_le_bytes());
                            }
                            out.write_all(&buffer[..chunk.len() * 4])
                                .map_err(|e| e.to_string())?;
                        }
                    }
                }
                let pad = ((32 - bytes % 32) % 32) as usize;
                out.write_all(&[0u8; 32][..pad])
                    .map_err(|e| e.to_string())?;
            }
            out.flush().map_err(|e| e.to_string())?;
        }
        file.sync_all().map_err(|e| e.to_string())?;
        if file.metadata().map_err(|e| e.to_string())?.len() != layout.file_bytes {
            return Err("model saver completed file length mismatch".into());
        }
        drop(file);
        // All inputs are owned; replacing the original path or an alias cannot
        // invalidate an in-flight payload. Atomic replacement also preserves an
        // existing destination when encoding or I/O fails before this point.
        fs::rename(&stage.path, destination).map_err(|e| format!("publish saved model: {e}"))?;
        stage.published = true;
        Ok(())
    }
}
#[derive(Clone, Copy)]
enum Payload<'a> {
    F32(&'a [f32]),
    Bytes(&'a [u8]),
}
struct TensorView<'a> {
    name: String,
    dimensions: Vec<u64>,
    dtype: DType,
    payload: Payload<'a>,
}
struct Tensors<'a> {
    state: &'a SaveState,
    values: Vec<TensorView<'a>>,
}
impl<'a> Tensors<'a> {
    fn matrix(&mut self, name: &str, matrix: &'a Matrix) {
        let (dtype, payload) = match matrix.packed_bytes() {
            Some((dtype, bytes)) => (dtype, Payload::Bytes(bytes)),
            None => (DType::F32, Payload::F32(matrix.values())),
        };
        self.values.push(TensorView {
            name: name.into(),
            dimensions: vec![matrix.cols() as u64, matrix.rows() as u64],
            dtype,
            payload,
        });
    }
    fn vector(&mut self, name: &str, values: &'a [f32]) {
        if let Some(extra) = self.state.extra.get(name) {
            self.values.push(TensorView {
                name: name.into(),
                dimensions: extra.info.dimensions.clone(),
                dtype: extra.info.dtype,
                payload: Payload::Bytes(&extra.bytes),
            });
        } else {
            self.values.push(TensorView {
                name: name.into(),
                dimensions: vec![values.len() as u64],
                dtype: DType::F32,
                payload: Payload::F32(values),
            });
        }
    }
    fn bias(&mut self, name: &str, values: &'a Option<Vec<f32>>) {
        if let Some(values) = values {
            self.vector(name, values);
        }
    }
    fn retained(&mut self, name: &str) {
        if let Some(extra) = self.state.extra.get(name) {
            self.values.push(TensorView {
                name: extra.info.name.clone(),
                dimensions: extra.info.dimensions.clone(),
                dtype: extra.info.dtype,
                payload: Payload::Bytes(&extra.bytes),
            });
        }
    }
    fn llama(&mut self, model: &'a LlamaModel) {
        let w = model.weights();
        if w.output.is_some() {
            self.matrix("token_embd.weight", &w.token_embedding);
        }
        self.vector("output_norm.weight", &w.output_norm);
        if let Some(output) = &w.output {
            self.matrix("output.weight", output);
        } else {
            self.matrix("token_embd.weight", &w.token_embedding);
        }
        self.retained("output.scale");
        self.retained("output.input_scale");
        for (i, layer) in w.layers.iter().enumerate() {
            let key = |suffix: &str| format!("blk.{i}.{suffix}");
            // Order is the frozen llama_layer struct, not input file order.
            self.vector(&key("attn_norm.weight"), &layer.attention_norm);
            self.matrix(&key("attn_q.weight"), &layer.query);
            self.matrix(&key("attn_k.weight"), &layer.key);
            self.matrix(&key("attn_v.weight"), &layer.value);
            self.matrix(&key("attn_output.weight"), &layer.attention_output);
            self.bias(&key("attn_q.bias"), &layer.query_bias);
            self.bias(&key("attn_k.bias"), &layer.key_bias);
            self.bias(&key("attn_v.bias"), &layer.value_bias);
            self.bias(&key("attn_output.bias"), &layer.attention_output_bias);
            self.vector(&key("ffn_norm.weight"), &layer.feed_forward_norm);
            self.matrix(&key("ffn_gate.weight"), &layer.gate);
            self.matrix(&key("ffn_down.weight"), &layer.down);
            self.matrix(&key("ffn_up.weight"), &layer.up);
            self.bias(&key("ffn_gate.bias"), &layer.gate_bias);
            self.bias(&key("ffn_down.bias"), &layer.down_bias);
            self.bias(&key("ffn_up.bias"), &layer.up_bias);
            if i == 0
                && let Some(extra) = self.state.extra.get("rope_freqs.weight")
            {
                self.values.push(TensorView {
                    name: extra.info.name.clone(),
                    dimensions: extra.info.dimensions.clone(),
                    dtype: extra.info.dtype,
                    payload: Payload::Bytes(&extra.bytes),
                });
            }
            // Frozen llama_layer places all output scales after RoPE, followed
            // by input scales. Its FFN field order is gate, up, down here.
            for suffix in ["scale", "input_scale"] {
                for tensor in [
                    "attn_q",
                    "attn_k",
                    "attn_v",
                    "attn_output",
                    "ffn_gate",
                    "ffn_up",
                    "ffn_down",
                ] {
                    self.retained(&key(&format!("{tensor}.{suffix}")));
                }
            }
        }
    }
    fn qwen2(&mut self, model: &'a Qwen2Model) {
        let w = model.weights();
        if w.output.is_some() {
            self.matrix("token_embd.weight", &w.token_embedding);
        }
        self.vector("output_norm.weight", &w.output_norm);
        if let Some(output) = &w.output {
            self.matrix("output.weight", output);
        } else {
            self.matrix("token_embd.weight", &w.token_embedding);
        }
        self.bias("output.bias", &w.output_bias);
        for (i, layer) in w.layers.iter().enumerate() {
            let key = |suffix: &str| format!("blk.{i}.{suffix}");
            self.vector(&key("attn_norm.weight"), &layer.attention_norm);
            match &layer.qkv {
                Qwen2Qkv::Separate {
                    query,
                    key: k,
                    value,
                    query_bias,
                    key_bias,
                    value_bias,
                } => {
                    self.matrix(&key("attn_q.weight"), query);
                    self.matrix(&key("attn_k.weight"), k);
                    self.matrix(&key("attn_v.weight"), value);
                    self.matrix(&key("attn_output.weight"), &layer.attention_output);
                    self.bias(&key("attn_q.bias"), query_bias);
                    self.bias(&key("attn_k.bias"), key_bias);
                    self.bias(&key("attn_v.bias"), value_bias);
                }
                Qwen2Qkv::Fused {
                    projection,
                    bias,
                    query_bias,
                    key_bias,
                    value_bias,
                } => {
                    // Frozen llama_layer places wo before wqkv, even though
                    // the Qwen loader creates the fused projection first.
                    self.matrix(&key("attn_output.weight"), &layer.attention_output);
                    self.matrix(&key("attn_qkv.weight"), projection);
                    self.bias(&key("attn_q.bias"), query_bias);
                    self.bias(&key("attn_k.bias"), key_bias);
                    self.bias(&key("attn_v.bias"), value_bias);
                    self.bias(&key("attn_qkv.bias"), bias);
                }
            }
            self.vector(&key("ffn_norm.weight"), &layer.feed_forward_norm);
            self.matrix(&key("ffn_gate.weight"), &layer.gate);
            self.matrix(&key("ffn_down.weight"), &layer.down);
            self.matrix(&key("ffn_up.weight"), &layer.up);
        }
    }
    fn qwen3(&mut self, model: &'a Qwen3Model) {
        let w = model.weights();
        if w.output.is_some() {
            self.matrix("token_embd.weight", &w.token_embedding);
        }
        self.vector("output_norm.weight", &w.output_norm);
        if let Some(output) = &w.output {
            self.matrix("output.weight", output);
        } else {
            self.matrix("token_embd.weight", &w.token_embedding);
        }
        for (i, layer) in w.layers.iter().enumerate() {
            let key = |suffix: &str| format!("blk.{i}.{suffix}");
            self.vector(&key("attn_norm.weight"), &layer.attention_norm);
            // The physical struct orders learned Q/K norms before attention
            // projections; their widths are independent of embedding width.
            self.vector(&key("attn_q_norm.weight"), &layer.query_norm);
            self.vector(&key("attn_k_norm.weight"), &layer.key_norm);
            match &layer.qkv {
                Qwen3Qkv::Separate {
                    query,
                    key: k,
                    value,
                    query_bias,
                    key_bias,
                    value_bias,
                } => {
                    self.matrix(&key("attn_q.weight"), query);
                    self.matrix(&key("attn_k.weight"), k);
                    self.matrix(&key("attn_v.weight"), value);
                    self.matrix(&key("attn_output.weight"), &layer.attention_output);
                    self.bias(&key("attn_q.bias"), query_bias);
                    self.bias(&key("attn_k.bias"), key_bias);
                    self.bias(&key("attn_v.bias"), value_bias);
                }
                Qwen3Qkv::Fused {
                    projection,
                    bias,
                    query_bias,
                    key_bias,
                    value_bias,
                } => {
                    self.matrix(&key("attn_output.weight"), &layer.attention_output);
                    self.matrix(&key("attn_qkv.weight"), projection);
                    self.bias(&key("attn_q.bias"), query_bias);
                    self.bias(&key("attn_k.bias"), key_bias);
                    self.bias(&key("attn_v.bias"), value_bias);
                    self.bias(&key("attn_qkv.bias"), bias);
                }
            }
            self.vector(&key("ffn_norm.weight"), &layer.feed_forward_norm);
            self.matrix(&key("ffn_gate.weight"), &layer.gate);
            self.matrix(&key("ffn_down.weight"), &layer.down);
            self.matrix(&key("ffn_up.weight"), &layer.up);
        }
    }
    fn bert(&mut self, model: &'a BertModel) {
        let w = model.weights();
        // Frozen saver omits tok_embd when output == nullptr, including BERT.
        // Preserve that measured upstream behavior instead of inventing bytes.
        if let Some(types) = &w.token_type_embedding {
            self.matrix("token_types.weight", types);
        }
        self.matrix("position_embd.weight", &w.position_embedding);
        self.vector("token_embd_norm.weight", &w.embedding_norm);
        self.vector("token_embd_norm.bias", &w.embedding_norm_bias);
        let cls = model.classifier();
        if let Some(dense) = &cls.dense {
            self.matrix("cls.weight", dense);
        }
        self.bias("cls.bias", &cls.dense_bias);
        if let Some(output) = &cls.output {
            self.matrix("cls.output.weight", output);
        }
        self.bias("cls.output.bias", &cls.output_bias);
        for (i, layer) in w.layers.iter().enumerate() {
            let key = |suffix: &str| format!("blk.{i}.{suffix}");
            self.vector(&key("attn_output_norm.weight"), &layer.attention_norm);
            self.vector(&key("attn_output_norm.bias"), &layer.attention_norm_bias);
            self.matrix(&key("attn_q.weight"), &layer.query);
            self.matrix(&key("attn_k.weight"), &layer.key);
            self.matrix(&key("attn_v.weight"), &layer.value);
            self.matrix(&key("attn_output.weight"), &layer.attention_output);
            self.bias(&key("attn_q.bias"), &layer.query_bias);
            self.bias(&key("attn_k.bias"), &layer.key_bias);
            self.bias(&key("attn_v.bias"), &layer.value_bias);
            self.bias(&key("attn_output.bias"), &layer.attention_output_bias);
            self.vector(&key("layer_output_norm.weight"), &layer.output_norm);
            self.vector(&key("layer_output_norm.bias"), &layer.output_norm_bias);
            self.matrix(&key("ffn_down.weight"), &layer.down);
            self.matrix(&key("ffn_up.weight"), &layer.up);
            self.bias(&key("ffn_down.bias"), &layer.down_bias);
            self.bias(&key("ffn_up.bias"), &layer.up_bias);
        }
    }
}
struct Stage {
    path: PathBuf,
    published: bool,
}
impl Stage {
    fn create(destination: &Path) -> Result<(Self, File)> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        if destination.file_name().is_none() {
            return Err("saved model destination must name a file".into());
        }
        let parent = destination
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        for _ in 0..64 {
            let path = parent.join(format!(
                ".llama-save-{}-{}.tmp",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            match OpenOptions::new().write(true).create_new(true).open(&path) {
                Ok(file) => {
                    return Ok((
                        Self {
                            path,
                            published: false,
                        },
                        file,
                    ));
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(e) => return Err(format!("create saved model staging file: {e}")),
            }
        }
        Err("model saver exhausted staging file names".into())
    }
}
impl Drop for Stage {
    fn drop(&mut self) {
        if !self.published {
            let _ = fs::remove_file(&self.path);
        }
    }
}

ffi!(
    llama_model_save_to_file(model: *const ModelHandle, path: *const c_char) -> (),
    (),
    {
        let model = unsafe { crate::reference(model)? };
        if path.is_null() {
            return Err("null saved model path".into());
        }
        let bytes = unsafe { CStr::from_ptr(path) }.to_bytes();
        #[cfg(unix)]
        let path = {
            use std::os::unix::ffi::OsStrExt;
            Path::new(std::ffi::OsStr::from_bytes(bytes))
        };
        #[cfg(not(unix))]
        let path =
            Path::new(std::str::from_utf8(bytes).map_err(|_| "saved model path is not UTF-8")?);
        if let Some(user) = model.data.user_model.get() {
            let snapshot = user.snapshot(model.data.train_context())?;
            let state = snapshot.save.as_ref().map_err(Clone::clone)?;
            state.save_runtime(&snapshot.model, &model.data.architecture, path)
        } else {
            let state = model.data.save.as_ref().map_err(Clone::clone)?;
            let runtime = model.data.current_model()?;
            state.save_runtime(&runtime, &model.data.architecture, path)
        }
    }
);

#[cfg(test)]
mod tests;
