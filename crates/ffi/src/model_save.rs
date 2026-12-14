//! Versioned model_saver profiles for dense Llama. Rebuild metadata from the
//! loaded model and stream the actual owned tensors; never reopen its source.
use crate::model::ModelData;
use crate::*;
use llama_gguf::{GgufSet, Limits, TensorDescriptor, Value};
use llama_model_runtime::{LlamaModel, Matrix, Model};
use llama_quant::DType;
use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

mod metadata;

/// The C export writes the current pinned profile. The frozen spelling is
/// available to replay historical files (it drops model-specific YaRN tuning).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SaveDialect {
    /// Original source snapshot in ledger/baseline-files.tsv.
    Frozen,
    /// ggml-org/llama.cpp commit 4a32c88f.
    Upstream4a32c88f,
}
impl ModelHandle {
    /// Serialize a loaded dense Llama model to an atomically published GGUF.
    pub fn save_gguf_as(
        &self,
        path: &Path,
        dialect: SaveDialect,
    ) -> std::result::Result<(), String> {
        save(&self.data, path, dialect, Destination::Replace)
    }
}

// Model loading already materializes the weights and vocabulary. Only keep the
// small subset of saver inputs not represented by the CPU execution graph.
pub(crate) struct Profile {
    vector_types: BTreeMap<String, DType>,
    name: String,
    pre: String,
    remove_extra_ws: bool,
    scaling: String,
    original_ctx: Option<u32>,
    attn_factor: f32,
    finetuned: bool,
    ext_factor: f32,
    yarn_attn_factor: f32,
    beta_fast: f32,
    beta_slow: f32,
}

impl Profile {
    pub(crate) fn capture(files: &GgufSet) -> Option<Self> {
        let m = files.metadata();
        if !matches!(m.get("tokenizer.ggml.model")?.as_str()?, "llama" | "gpt2")
            || m.contains_key("tokenizer.ggml.precompiled_charsmap")
            || m.keys().any(|k| k.starts_with("general.tensor_extra."))
            || files.tensors().len() > 16384
            // The original saver here has no projection-scale payload path.
            // Do not silently emit a different model.
            || files.tensors().iter().any(|t| t.name.ends_with(".scale") || t.name.ends_with(".input_scale"))
        {
            return None;
        }
        let mut vector_types = BTreeMap::new();
        for tensor in files.tensors() {
            if tensor.name.len() > 128 {
                return None;
            }
            if tensor.dimensions.iter().skip(1).all(|&x| x == 1) {
                if !matches!(tensor.dtype, DType::F32 | DType::F16 | DType::BF16) {
                    return None;
                }
                vector_types.insert(tensor.name.clone(), tensor.dtype);
            }
        }
        let text = |key: &str, default: &str| {
            let value = m.get(key).and_then(Value::as_str).unwrap_or(default);
            (value.len() <= 1 << 20).then(|| value.to_owned())
        };
        let number = |key: &str, default: f32| {
            m.get(key)
                .and_then(Value::as_f64)
                .map_or(default, |v| v as f32)
        };
        let boolean = |key: &str| m.get(key).and_then(Value::as_bool).unwrap_or(false);
        Some(Self {
            vector_types,
            name: text("general.name", "")?,
            pre: text("tokenizer.ggml.pre", "")?,
            remove_extra_ws: boolean("tokenizer.ggml.remove_extra_whitespaces"),
            scaling: text("llama.rope.scaling.type", "linear")?,
            original_ctx: m
                .get("llama.rope.scaling.original_context_length")
                .and_then(Value::as_u64)
                .and_then(|n| n.try_into().ok()),
            attn_factor: number("llama.rope.scaling.attn_factor", 1.0),
            finetuned: boolean("llama.rope.scaling.finetuned"),
            ext_factor: number("llama.rope.scaling.yarn_ext_factor", -1.0),
            yarn_attn_factor: number("llama.rope.scaling.yarn_attn_factor", 1.0),
            beta_fast: number("llama.rope.scaling.yarn_beta_fast", 32.0),
            beta_slow: number("llama.rope.scaling.yarn_beta_slow", 1.0),
        })
    }
}

enum Payload<'a> {
    Packed(&'a [u8]),
    Float(&'a [f32]),
}
struct Tensor<'a> {
    name: String,
    shape: [u64; 2],
    dtype: DType,
    payload: Payload<'a>,
}
impl<'a> Tensor<'a> {
    fn matrix(name: impl Into<String>, m: &'a Matrix) -> Self {
        Self {
            name: name.into(),
            shape: [m.cols() as u64, m.rows() as u64],
            dtype: m.storage_dtype(),
            payload: m
                .packed_bytes()
                .map_or_else(|| Payload::Float(m.values()), Payload::Packed),
        }
    }
    fn descriptor(&self) -> TensorDescriptor<'_> {
        TensorDescriptor {
            name: &self.name,
            dimensions: if self.shape[1] == 1 {
                &self.shape[..1]
            } else {
                &self.shape
            },
            dtype: self.dtype,
        }
    }
    fn write(&self, w: &mut impl Write, bytes: u64) -> io::Result<()> {
        match self.payload {
            Payload::Packed(data) => {
                if data.len() as u64 != bytes {
                    return Err(io::Error::other("incorrect packed tensor size"));
                }
                w.write_all(data)
            }
            Payload::Float(data) => {
                let width = match self.dtype {
                    DType::F32 => 4,
                    DType::F16 | DType::BF16 => 2,
                    _ => return Err(io::Error::other("unsupported vector storage")),
                };
                if data.len() as u64 * width != bytes {
                    return Err(io::Error::other("incorrect float tensor size"));
                }
                let mut scratch = [0; 16384];
                for chunk in data.chunks(scratch.len() / width as usize) {
                    let encoded = &mut scratch[..chunk.len() * width as usize];
                    for (dst, &x) in encoded.chunks_exact_mut(width as usize).zip(chunk) {
                        match self.dtype {
                            DType::F32 => dst.copy_from_slice(&x.to_le_bytes()),
                            DType::F16 => {
                                dst.copy_from_slice(&llama_quant::f32_to_f16(x).to_le_bytes())
                            }
                            DType::BF16 => {
                                dst.copy_from_slice(&llama_quant::f32_to_bf16(x).to_le_bytes())
                            }
                            _ => unreachable!(),
                        }
                    }
                    w.write_all(encoded)?;
                }
                Ok(())
            }
        }
    }
}

fn tensors<'a>(model: &'a LlamaModel, profile: &Profile) -> Result<Vec<Tensor<'a>>> {
    let vector = |name: String, v: &'a [f32]| -> Result<Tensor<'a>> {
        let dtype = *profile
            .vector_types
            .get(&name)
            .ok_or_else(|| format!("missing original storage for {name}"))?;
        Ok(Tensor {
            name,
            shape: [v.len() as u64, 1],
            dtype,
            payload: Payload::Float(v),
        })
    };
    let weights = model.weights();
    let mut list = Vec::new();
    // In a tied model, native add_tensor omits the first occurrence of
    // token_embd.weight and writes it once in the output slot instead.
    if weights.output.is_some() {
        list.push(Tensor::matrix(
            "token_embd.weight",
            &weights.token_embedding,
        ));
    }
    list.push(vector("output_norm.weight".into(), &weights.output_norm)?);
    if let Some(output) = &weights.output {
        list.push(Tensor::matrix("output.weight", output));
    } else {
        list.push(Tensor::matrix(
            "token_embd.weight",
            &weights.token_embedding,
        ));
    }
    for (i, l) in weights.layers.iter().enumerate() {
        let name = |key: &str| format!("blk.{i}.{key}");
        list.push(vector(name("attn_norm.weight"), &l.attention_norm)?);
        for (key, weight) in [
            ("attn_q.weight", &l.query),
            ("attn_k.weight", &l.key),
            ("attn_v.weight", &l.value),
            ("attn_output.weight", &l.attention_output),
        ] {
            list.push(Tensor::matrix(name(key), weight));
        }
        for (key, bias) in [
            ("attn_q.bias", &l.query_bias),
            ("attn_k.bias", &l.key_bias),
            ("attn_v.bias", &l.value_bias),
            ("attn_output.bias", &l.attention_output_bias),
        ] {
            if let Some(v) = bias {
                list.push(vector(name(key), v)?);
            }
        }
        list.push(vector(name("ffn_norm.weight"), &l.feed_forward_norm)?);
        for (key, weight) in [
            ("ffn_gate.weight", &l.gate),
            ("ffn_down.weight", &l.down),
            ("ffn_up.weight", &l.up),
        ] {
            list.push(Tensor::matrix(name(key), weight));
        }
        for (key, bias) in [
            ("ffn_gate.bias", &l.gate_bias),
            ("ffn_down.bias", &l.down_bias),
            ("ffn_up.bias", &l.up_bias),
        ] {
            if let Some(v) = bias {
                list.push(vector(name(key), v)?);
            }
        }
        if i == 0 && !model.rope_factors().is_empty() {
            list.push(vector("rope_freqs.weight".into(), model.rope_factors())?);
        }
    }
    Ok(list)
}

struct Temp(Option<PathBuf>);
impl Drop for Temp {
    fn drop(&mut self) {
        if let Some(path) = &self.0 {
            let _ = fs::remove_file(path);
        }
    }
}

#[derive(Clone, Copy)]
enum Destination {
    Replace,
    CreateNew,
}

fn publish(
    path: &Path,
    destination: Destination,
    encode: impl FnOnce(&mut BufWriter<&mut fs::File>) -> Result<u64>,
) -> Result<()> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let parent = parent.canonicalize().map_err(|e| e.to_string())?;
    let target = parent.join(path.file_name().ok_or("missing output filename")?);
    for _ in 0..64 {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp = parent.join(format!(".llama-save-{}-{n}.tmp", std::process::id()));
        if tmp == target {
            continue;
        }
        let mut file = match OpenOptions::new().create_new(true).write(true).open(&tmp) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.to_string()),
        };
        let mut guard = Temp(Some(tmp));
        let bytes = {
            let mut out = BufWriter::with_capacity(65536, &mut file);
            let expected = encode(&mut out)?;
            out.flush().map_err(|e| e.to_string())?;
            expected
        };
        if file.metadata().map_err(|e| e.to_string())?.len() != bytes {
            return Err("incorrect GGUF output size".into());
        }
        file.sync_all().map_err(|e| e.to_string())?;
        drop(file);
        let tmp = guard.0.as_ref().expect("created model-save path");
        match destination {
            Destination::Replace => {
                fs::rename(tmp, &target).map_err(|e| e.to_string())?;
                guard.0 = None;
            }
            Destination::CreateNew => {
                // The CLI never overwrites files, even if a competing process
                // creates the target during training. A preflight existence
                // test alone cannot guarantee that. Temp drops the extra name.
                fs::hard_link(tmp, &target)
                    .map_err(|e| format!("could not publish a new GGUF via hard link: {e}"))?;
            }
        }
        return Ok(());
    }
    Err("model-save temporary name limit".into())
}

pub(crate) fn save_new(data: &ModelData, path: &Path) -> Result<()> {
    save(
        data,
        path,
        SaveDialect::Upstream4a32c88f,
        Destination::CreateNew,
    )
}

fn save(
    data: &ModelData,
    path: &Path,
    dialect: SaveDialect,
    destination: Destination,
) -> Result<()> {
    let profile = data
        .save_profile
        .as_ref()
        .ok_or("model save requires dense Llama with the supported SentencePiece or BPE profile")?;
    let runtime = data.runtime()?;
    let Model::Llama(llama) = runtime.as_ref() else {
        return Err("dense Llama model required for save".into());
    };
    let fields = metadata::build(data, llama, profile, dialect)?;
    let pairs: Vec<_> = fields.iter().map(|(k, v)| (*k, v)).collect();
    let items = tensors(llama, profile)?;
    let descriptions: Vec<_> = items.iter().map(Tensor::descriptor).collect();
    publish(path, destination, |w| {
        let layout = llama_gguf::write_header(w, &pairs, &descriptions, &Limits::default())
            .map_err(|e| e.to_string())?;
        for (item, &bytes) in items.iter().zip(&layout.tensor_bytes) {
            item.write(w, bytes).map_err(|e| e.to_string())?;
            let padding = (layout.alignment as u64 - bytes % layout.alignment as u64)
                % layout.alignment as u64;
            io::copy(&mut io::Read::take(io::repeat(0), padding), w).map_err(|e| e.to_string())?;
        }
        Ok(layout.file_bytes)
    })
}

ffi!(
    llama_model_save_to_file(model: *const ModelHandle, path: *const c_char) -> (),
    (),
    {
        let model = unsafe { reference(model)? };
        let path = Path::new(unsafe { c_string(path)? });
        model.save_gguf_as(path, SaveDialect::Upstream4a32c88f)
    }
);

#[cfg(test)]
mod tests;
