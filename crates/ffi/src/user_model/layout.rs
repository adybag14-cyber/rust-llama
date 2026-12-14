//! Virtual (no weight file) construction in frozen models/llama.cpp order.
//! All positive optional dimensions are materialized, not only the tensors
//! listed by the metadata image. A descriptor in the input overrides type,
//! never the dimensions inferred from model hyperparameters.
use super::callback::{SetTensorData, Staging};
use super::metadata::{Metadata, limits};
use crate::Result;
use llama_gguf::{GgufSet, RawTensorDescriptor, RawValue, ShardLimits, write_raw_header};
use llama_quant::DType;
use std::ffi::c_void;

const MAX_IMAGE: u64 = 256 * 1024 * 1024;
const MAX_SCRATCH: u64 = 128 * 1024 * 1024;

struct Slot {
    name: String,
    shape: Vec<u64>,
    dtype: DType,
}
#[derive(Default)]
pub(super) struct Layout {
    slots: Vec<Slot>,
    // The frozen virtual loader emits one shared-name rope tensor per layer.
    // Call each one and require identical factors for the shared CPU plan.
    calls: Vec<usize>,
    rope: Option<usize>,
}
impl Layout {
    fn push(&mut self, meta: &Metadata, name: String, shape: &[u64]) -> Result<()> {
        if name == "rope_freqs.weight" {
            if let Some(slot) = self.rope {
                self.calls.push(slot);
                return Ok(());
            }
            self.rope = Some(self.slots.len());
        }
        let dtype = meta.dtype(&name);
        let supported = match shape.len() {
            1 => dtype == DType::F32,
            2 => matches!(
                dtype,
                DType::F32 | DType::F16 | DType::BF16 | DType::Q4_0 | DType::Q8_0
            ),
            _ => false,
        };
        if !supported {
            return Err(format!("unsupported virtual tensor {name} type {dtype:?}"));
        }
        self.calls.push(self.slots.len());
        self.slots.push(Slot {
            name,
            shape: shape.to_vec(),
            dtype,
        });
        Ok(())
    }
    pub(super) fn llama(meta: &Metadata) -> Result<Self> {
        let uint = |key: &str, default: Option<u64>| -> Result<u64> {
            match meta.value(key) {
                Some(RawValue::U32(n)) => Ok(u64::from(*n)),
                None => default.ok_or_else(|| format!("missing {key}")),
                _ => Err(format!("expected UINT32 {key}")),
            }
        };
        let width = uint("llama.embedding_length", None)?;
        let layers = uint("llama.block_count", None)?;
        let heads = uint("llama.attention.head_count", None)?;
        let kv = uint("llama.attention.head_count_kv", Some(heads))?;
        let ff = uint("llama.feed_forward_length", None)?;
        let ctx = uint("llama.context_length", None)?;
        let tokens = meta
            .value("tokenizer.ggml.tokens")
            .and_then(RawValue::as_array)
            .map(|v| v.len() as u64);
        let vocab = uint("llama.vocab_size", tokens)?;
        if !(1..=256).contains(&layers)
            || [width, heads, kv, ff, ctx, vocab]
                .into_iter()
                .any(|n| n == 0 || n > i32::MAX as u64)
            || !width.is_multiple_of(heads)
            || !heads.is_multiple_of(kv)
            || tokens.is_some_and(|n| n != vocab)
        {
            return Err("invalid virtual Llama dimensions or vocabulary size".into());
        }
        let dim = width / heads;
        let grouped = dim * kv;
        if !dim.is_multiple_of(2)
            || uint("llama.rope.dimension_count", Some(dim))? != dim
            || uint("llama.attention.key_length", Some(dim))? != dim
            || uint("llama.attention.value_length", Some(dim))? != dim
            || uint("llama.expert_count", Some(0))? != 0
            || uint("llama.expert_used_count", Some(0))? != 0
            || uint("llama.attention.sliding_window", Some(0))? != 0
            || meta
                .value("llama.rope.scaling.type")
                .is_some_and(|x| x.as_c_string() == Some(b"longrope"))
        {
            return Err(
                "virtual model requires standard dense Llama attention and rotary dimensions"
                    .into(),
            );
        }
        if !matches!(meta.value("llama.attention.layer_norm_rms_epsilon"),Some(RawValue::F32(e)) if e.is_finite() && *e>0.0)
        {
            return Err("missing or invalid Llama RMS epsilon".into());
        }
        let mut m = Self::default();
        m.push(meta, "token_embd.weight".into(), &[width, vocab])?;
        m.push(meta, "output_norm.weight".into(), &[width])?;
        m.push(meta, "output.weight".into(), &[width, vocab])?;
        for i in 0..layers {
            let name = |s: &str| format!("blk.{i}.{s}");
            m.push(meta, name("attn_norm.weight"), &[width])?;
            for (part, out) in [("q", width), ("k", grouped), ("v", grouped)] {
                m.push(meta, name(&format!("attn_{part}.weight")), &[width, out])?;
            }
            for (part, out) in [("q", width), ("k", grouped), ("v", grouped)] {
                m.push(meta, name(&format!("attn_{part}.bias")), &[out])?;
            }
            m.push(meta, name("attn_output.weight"), &[width, width])?;
            m.push(meta, name("attn_output.bias"), &[width])?;
            m.push(meta, name("ffn_norm.weight"), &[width])?;
            m.push(meta, "rope_freqs.weight".into(), &[dim / 2])?;
            for (part, input, out) in [("gate", width, ff), ("down", ff, width), ("up", width, ff)]
            {
                m.push(meta, name(&format!("ffn_{part}.weight")), &[input, out])?;
            }
            for (part, out) in [("gate", ff), ("down", width), ("up", ff)] {
                m.push(meta, name(&format!("ffn_{part}.bias")), &[out])?;
            }
        }
        for i in 0..layers {
            for suffix in ["scale", "input_scale"] {
                for part in [
                    "attn_q",
                    "attn_k",
                    "attn_v",
                    "attn_output",
                    "ffn_gate",
                    "ffn_down",
                    "ffn_up",
                ] {
                    m.push(meta, format!("blk.{i}.{part}.{suffix}"), &[1])?;
                }
            }
        }
        Ok(m)
    }

    pub(super) unsafe fn materialize(
        &self,
        meta: &Metadata,
        set: Option<SetTensorData>,
        user: *mut c_void,
    ) -> Result<GgufSet> {
        let metadata = meta.fields();
        let descriptors = self
            .slots
            .iter()
            .map(|s| RawTensorDescriptor {
                name: s.name.as_bytes(),
                dimensions: &s.shape,
                dtype: s.dtype,
            })
            .collect::<Vec<_>>();
        let limits = limits();
        let layout = write_raw_header(&mut std::io::sink(), &metadata, &descriptors, &limits)
            .map_err(|e| e.to_string())?;
        let max = layout
            .tensor_bytes
            .iter()
            .copied()
            .max()
            .unwrap_or_default();
        if layout.file_bytes > MAX_IMAGE || max > MAX_SCRATCH {
            return Err("virtual GGUF exceeds 256 MiB image or 128 MiB tensor limit".into());
        }
        let mut image = Vec::new();
        image
            .try_reserve_exact(layout.file_bytes as usize)
            .map_err(|_| "virtual GGUF image allocation")?;
        let written = write_raw_header(&mut image, &metadata, &descriptors, &limits)
            .map_err(|e| e.to_string())?;
        if written != layout || image.len() != layout.data_offset as usize {
            return Err("virtual GGUF layout changed after preflight".into());
        }
        image.resize(layout.file_bytes as usize, 0);
        if !self.calls.is_empty() {
            let mut staging =
                Staging::new(max as usize, set.ok_or("missing tensor callback")?, user)?;
            let mut rope_seen = false;
            for &i in &self.calls {
                let s = &self.slots[i];
                let start = (layout.data_offset + layout.tensor_offsets[i]) as usize;
                let n = layout.tensor_bytes[i] as usize;
                let out = &mut image[start..start + n];
                // SAFETY: set and user are valid for the synchronous call.
                let value = unsafe { staging.fill(&s.name, s.dtype, &s.shape, n)? };
                if self.rope == Some(i) && rope_seen {
                    if out != value {
                        return Err("per-layer virtual rotary factors differ".into());
                    }
                } else {
                    out.copy_from_slice(value);
                    rope_seen |= self.rope == Some(i);
                }
            }
        }
        GgufSet::from_bytes(
            image,
            ShardLimits {
                gguf: limits,
                ..Default::default()
            },
        )
        .map_err(|e| e.to_string())
    }
}
