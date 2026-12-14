//! Pure Mamba-2 checkpoint geometry. Unlike Mamba-1, B and C are
//! convolution channels and the A/D coefficients are one value per head.
use crate::{
    Error, Limits, OutputType, Result,
    config::Config,
    tensors::Tensor,
    util::{Metadata, f32_value, object, optional_text, present, truth, u32_value},
};
use llama_gguf::RawValue;
use std::io::Cursor;

pub(crate) struct Geometry {
    width: u32,
    inner: u32,
    kernel: u32,
    state: u32,
    heads: u32,
    groups: u32,
    channels: u32,
    projection: u32,
    layers: u32,
    epsilon: f32,
}

impl Geometry {
    pub(crate) fn read(config: &Config) -> Result<Self> {
        if let Some(v) = present(config.get("ssm_cfg")?) {
            let cfg = object(v)?;
            if !cfg.is_empty()
                && (cfg.len() != 1 || optional_text(cfg.get("layer"))? != Some("Mamba2"))
            {
                return Err(Error::Unsupported("overridden Mamba-2 SSM configuration"));
            }
        }
        for name in [
            "attn_layer_idx",
            "attn_cfg",
            "d_intermediate",
            "use_bias",
            "num_attention_heads",
            "num_local_experts",
        ] {
            if config.get(name)?.is_some_and(truth) {
                return Err(Error::Unsupported("hybrid or biased Mamba-2 checkpoint"));
            }
        }
        if present(config.get("rms_norm")?).is_some_and(|v| !truth(v))
            || present(config.get("use_conv_bias")?).is_some_and(|v| !truth(v))
            || optional_text(config.get("hidden_act")?)?.is_some_and(|v| v != "silu")
        {
            return Err(Error::Unsupported(
                "Mamba-2 activation, convolution or normalization variant",
            ));
        }
        let field = |keys: &[&str], default: u32| -> Result<u32> {
            let n = present(config.find(keys)?)
                .map(u32_value)
                .transpose()?
                .unwrap_or(default);
            if n == 0 {
                return Err(Error::Invalid("zero Mamba-2 dimension"));
            }
            Ok(n)
        };
        let width = field(&["hidden_size", "d_model", "dim"], 0)?;
        let expansion = field(&["mamba_expand", "expand"], 2)?;
        let expected = width
            .checked_mul(expansion)
            .ok_or(Error::Limit("Mamba-2 expansion"))?;
        let inner = field(&["mamba_d_ssm", "intermediate_size", "d_inner"], expected)?;
        let head_size = field(&["mamba_d_head", "head_dim"], 64)?;
        let groups = field(&["n_groups"], 1)?;
        if expected != inner
            || !inner.is_multiple_of(head_size)
            || !(inner / head_size).is_multiple_of(groups)
        {
            return Err(Error::Invalid(
                "inconsistent Mamba-2 expansion, heads or groups",
            ));
        }
        let heads = inner / head_size;
        if field(&["num_heads"], heads)? != heads {
            return Err(Error::Invalid("inconsistent Mamba-2 head count"));
        }
        let kernel = field(&["conv_kernel", "d_conv"], 4)?;
        let state = field(&["state_size", "d_state"], 128)?;
        let channels = state
            .checked_mul(groups)
            .and_then(|n| n.checked_mul(2))
            .and_then(|n| n.checked_add(inner))
            .ok_or(Error::Limit("Mamba-2 convolution"))?;
        let projection = channels
            .checked_add(inner)
            .and_then(|n| n.checked_add(heads))
            .ok_or(Error::Limit("Mamba-2 input projection"))?;
        let layers = u32::try_from(config.layers).map_err(|_| Error::Limit("Mamba-2 layers"))?;
        let epsilon = present(config.find(&["layer_norm_epsilon", "rms_norm_eps"])?)
            .map(f32_value)
            .transpose()?
            .unwrap_or(1e-5);
        if layers == 0 || !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(Error::Invalid(
                "invalid Mamba-2 layers or normalization epsilon",
            ));
        }
        Ok(Self {
            width,
            inner,
            kernel,
            state,
            heads,
            groups,
            channels,
            projection,
            layers,
            epsilon,
        })
    }

    pub(crate) fn metadata(&self, out: &mut Metadata, output: OutputType) -> Result<()> {
        for (key, value) in [
            ("mamba2.context_length", 1 << 20),
            ("mamba2.embedding_length", self.width),
            ("mamba2.feed_forward_length", 0),
            ("mamba2.attention.head_count", 0),
            ("mamba2.block_count", self.layers),
            ("mamba2.ssm.conv_kernel", self.kernel),
            ("mamba2.ssm.inner_size", self.inner),
            ("mamba2.ssm.state_size", self.state),
            ("mamba2.ssm.time_step_rank", self.heads),
            ("mamba2.ssm.group_count", self.groups),
        ] {
            out.uint(key, value)?;
        }
        out.float("mamba2.attention.layer_norm_rms_epsilon", self.epsilon)?;
        out.uint(
            "general.file_type",
            output
                .file_type()
                .ok_or(Error::Invalid("unresolved Mamba-2 type"))?,
        )
    }

    /// Plan shapes are still in the checkpoint's row-major order. These
    /// changes are views only: no payload is reordered or reinterpreted.
    pub(crate) fn reshape(&self, raw: &str, shape: &mut Vec<u64>) -> Result<()> {
        if raw.ends_with(".mixer.A_log") || raw.ends_with(".mixer.D") {
            if shape.as_slice() != [u64::from(self.heads)] {
                return Err(Error::Invalid("Mamba-2 per-head vector"));
            }
            crate::reserve(shape, 1, "Mamba-2 coefficient dimension")?;
            shape.push(1);
        } else if raw.ends_with(".mixer.norm.weight") {
            if shape.as_slice() != [u64::from(self.inner)] {
                return Err(Error::Invalid("Mamba-2 gated normalization width"));
            }
            crate::reserve(shape, 1, "Mamba-2 group dimension")?;
            shape[0] = u64::from(self.groups);
            shape.push(u64::from(self.inner / self.groups));
        }
        Ok(())
    }

    /// Mapping bounds the block number and rejects duplicate destinations.
    /// Together with the count, checking every slot here ensures no layer,
    /// norm, embedding or required bias can be missing.
    pub(crate) fn validate(&self, tensors: &[Tensor], vocab: usize) -> Result<()> {
        let mut head = false;
        for t in tensors {
            let shape = t.shape.as_slice();
            let good = match t.name.as_str() {
                "token_embd.weight" => shape == [vocab as u64, self.width.into()],
                "output.weight" => {
                    head = true;
                    shape == [vocab as u64, self.width.into()]
                }
                "output_norm.weight" => shape == [self.width as u64],
                _ => {
                    let Some((_, suffix)) =
                        t.name.strip_prefix("blk.").and_then(|s| s.split_once('.'))
                    else {
                        return Err(Error::Invalid("unknown Mamba-2 output tensor"));
                    };
                    match suffix {
                        "attn_norm.weight" => shape == [self.width as u64],
                        "ssm_in.weight" => shape == [self.projection as u64, self.width as u64],
                        "ssm_conv1d.weight" => shape == [self.channels as u64, self.kernel as u64],
                        "ssm_conv1d.bias" => shape == [self.channels as u64],
                        "ssm_dt.bias" => shape == [self.heads as u64],
                        "ssm_a" | "ssm_d" => shape == [self.heads as u64, 1],
                        "ssm_norm.weight" => {
                            shape == [self.groups as u64, (self.inner / self.groups) as u64]
                        }
                        "ssm_out.weight" => shape == [self.width as u64, self.inner as u64],
                        _ => false,
                    }
                }
            };
            if !good {
                return Err(Error::Invalid(
                    "Mamba-2 projection, bias or state dimensions",
                ));
            }
        }
        let count = (self.layers as usize)
            .checked_mul(9)
            .and_then(|n| n.checked_add(2 + usize::from(head)))
            .ok_or(Error::Limit("Mamba-2 tensor count"))?;
        if tensors.len() != count {
            return Err(Error::Invalid("incomplete Mamba-2 checkpoint"));
        }
        Ok(())
    }
}

/// The reference uses its packaged tokenizer when no BPE/SPM sidecar
/// exists. Require an explicit, locally supplied copy of that exact file.
pub(crate) fn neox_vocab(
    raw: &[u8],
    config: &Config,
    out: &mut Metadata,
    limits: &Limits,
) -> Result<()> {
    if raw.len() != 1_771_431
        || llama_conformance::digest::sha256(raw)
            != "ae593a7f9b8bb174ed4f5019e41530463e4dac7aa06e42dee8aa650d2bdac53d"
    {
        return Err(Error::Invalid(
            "unrecognized GPT-NeoX GGUF vocabulary sidecar",
        ));
    }
    let n = crate::mamba::padded_vocabulary(config, limits.max_vocabulary)?;
    let mut vocab = llama_gguf::RawGguf::read(Cursor::new(raw), limits.gguf.clone())?.metadata;
    out.string("tokenizer.ggml.model", "gpt2")?;
    out.string("tokenizer.ggml.pre", "mpt")?;
    for key in [
        "tokenizer.ggml.tokens",
        "tokenizer.ggml.token_type",
        "tokenizer.ggml.merges",
        "tokenizer.ggml.bos_token_id",
        "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.unknown_token_id",
    ] {
        let mut val = vocab
            .remove(key.as_bytes())
            .ok_or(Error::Invalid("missing GPT-NeoX vocabulary key"))?;
        if matches!(key, "tokenizer.ggml.tokens" | "tokenizer.ggml.token_type") {
            let RawValue::Array { values, .. } = &mut val else {
                return Err(Error::Invalid("invalid vocabulary array"));
            };
            if values.len() < n {
                return Err(Error::Limit("GPT-NeoX vocabulary size"));
            }
            values.truncate(n);
        }
        out.put(key, val)?;
    }
    Ok(())
}
