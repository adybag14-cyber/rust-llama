//! Text-only Gemma HF profiles. Tensor symbols and field ordering correspond
//! to upstream conversion/gemma.py and gguf-py/gguf/tensor_mapping.py.
use crate::{
    Error, OutputType, Result,
    codec::WorkingType,
    config::{Architecture, Config},
    frozen::TensorName,
    util::{Metadata, integer, present, truth, u32_value},
};

const fn layer(key: &'static str, canonical: &'static str, kind: &'static str) -> TensorName {
    TensorName {
        key,
        canonical,
        kind,
        block: true,
    }
}

macro_rules! mappings {
    ($($other:expr),+ $(,)?) => {
        &[
            TensorName {key:"model.embed_tokens",canonical:"token_embd",kind:"TOKEN_EMBD",block:false},
            TensorName {key:"model.norm",canonical:"output_norm",kind:"OUTPUT_NORM",block:false},
            layer("model.layers.{bid}.input_layernorm","blk.{bid}.attn_norm","ATTN_NORM"),
            layer("model.layers.{bid}.self_attn.q_proj","blk.{bid}.attn_q","ATTN_Q"),
            layer("model.layers.{bid}.self_attn.k_proj","blk.{bid}.attn_k","ATTN_K"),
            layer("model.layers.{bid}.self_attn.v_proj","blk.{bid}.attn_v","ATTN_V"),
            layer("model.layers.{bid}.self_attn.o_proj","blk.{bid}.attn_output","ATTN_OUT"),
            layer("model.layers.{bid}.mlp.gate_proj","blk.{bid}.ffn_gate","FFN_GATE"),
            layer("model.layers.{bid}.mlp.up_proj","blk.{bid}.ffn_up","FFN_UP"),
            layer("model.layers.{bid}.mlp.down_proj","blk.{bid}.ffn_down","FFN_DOWN"),
            $($other),+
        ]
    };
}
const POST_ATTENTION: TensorName = layer(
    "model.layers.{bid}.post_attention_layernorm",
    "blk.{bid}.post_attention_norm",
    "ATTN_POST_NORM",
);
const PRE_FFN: TensorName = layer(
    "model.layers.{bid}.pre_feedforward_layernorm",
    "blk.{bid}.ffn_norm",
    "FFN_NORM",
);
const POST_FFN: TensorName = layer(
    "model.layers.{bid}.post_feedforward_layernorm",
    "blk.{bid}.post_ffw_norm",
    "FFN_POST_NORM",
);
pub(crate) const GEMMA: &[TensorName] = mappings!(layer(
    "model.layers.{bid}.post_attention_layernorm",
    "blk.{bid}.ffn_norm",
    "FFN_NORM"
));
pub(crate) const GEMMA2: &[TensorName] = mappings!(POST_ATTENTION, PRE_FFN, POST_FFN);
pub(crate) const GEMMA3: &[TensorName] = mappings!(
    POST_ATTENTION,
    PRE_FFN,
    POST_FFN,
    TensorName {
        key: "lm_head",
        canonical: "output",
        kind: "OUTPUT",
        block: false
    },
    layer(
        "model.layers.{bid}.self_attn.q_norm",
        "blk.{bid}.attn_q_norm",
        "ATTN_Q_NORM"
    ),
    layer(
        "model.layers.{bid}.self_attn.k_norm",
        "blk.{bid}.attn_k_norm",
        "ATTN_K_NORM"
    )
);

pub(crate) fn metadata(config: &Config, out: &mut Metadata, output: OutputType) -> Result<()> {
    let key = |suffix: &str| format!("{}.{suffix}", config.family.name());
    let required = |name| config.required(&[name]);
    let rope = config.rope()?;
    if config.family == Architecture::Gemma3 {
        // Common block/geometry/RoPE fields have already been emitted. The
        // subclass updates existing entries in place, never reordering them.
        for (suffix, field, default) in [
            ("context_length", "max_position_embeddings", 131072),
            ("attention.head_count", "num_attention_heads", 8),
        ] {
            if config.get(field)?.is_none() {
                out.uint(&key(suffix), default)?;
            }
        }
        if config.get("rms_norm_eps")?.is_none() {
            out.float(&key("attention.layer_norm_rms_epsilon"), 1e-6)?;
        }
        if config.get("head_dim")?.is_none() {
            out.uint(&key("attention.key_length"), 256)?;
            out.uint(&key("attention.value_length"), 256)?;
        }
        if present(rope.full("rope_theta")?).is_none() {
            out.float(&key("rope.freq_base"), 1_000_000.0)?;
        }
        if present(config.get("attn_logit_softcapping")?).is_some() {
            return Err(Error::Unsupported("Gemma 3 has no attention logit cap"));
        }
        if let Some(cap) = config.get("final_logit_softcapping")?.filter(|v| truth(v)) {
            out.json_float(&key("final_logit_softcapping"), cap)?;
        }
        if present(config.get("sliding_window_pattern")?)
            .map(integer)
            .transpose()?
            != Some(1)
        {
            out.json_uint(
                &key("attention.sliding_window"),
                required("sliding_window")?,
            )?;
        }
        if config.get("num_key_value_heads")?.is_none() {
            out.uint(&key("attention.head_count_kv"), 4)?;
        }
        return Ok(());
    }
    out.json_uint(&key("context_length"), required("max_position_embeddings")?)?;
    out.json_uint(&key("embedding_length"), required("hidden_size")?)?;
    out.uint(
        &key("block_count"),
        u32::try_from(config.layers).map_err(|_| Error::Limit("Gemma layers"))?,
    )?;
    out.json_uint(&key("feed_forward_length"), required("intermediate_size")?)?;
    out.json_uint(
        &key("attention.head_count"),
        required("num_attention_heads")?,
    )?;
    out.json_uint(
        &key("attention.head_count_kv"),
        config.required(&["num_key_value_heads", "num_attention_heads"])?,
    )?;
    out.json_float(
        &key("attention.layer_norm_rms_epsilon"),
        required("rms_norm_eps")?,
    )?;
    out.json_uint(&key("attention.key_length"), required("head_dim")?)?;
    out.json_uint(&key("attention.value_length"), required("head_dim")?)?;
    out.uint(
        "general.file_type",
        output
            .file_type()
            .ok_or(Error::Invalid("unresolved auto type"))?,
    )?;
    if let Some(value) = present(rope.full("rope_theta")?) {
        out.json_float(&key("rope.freq_base"), value)?;
    }
    if config.family == Architecture::Gemma2 {
        for suffix in ["attn_logit_softcapping", "final_logit_softcapping"] {
            out.json_float(&key(suffix), required(suffix)?)?;
        }
        out.json_uint(
            &key("attention.sliding_window"),
            required("sliding_window")?,
        )?;
    }
    Ok(())
}

/// Gemma 3 clips padding rows before computing output size/parameter count.
/// For SentencePiece, the writer uses the configured vocabulary bound.
pub(crate) fn embedding_bytes(config: &Config, shape: &mut [u64], bytes: usize) -> Result<usize> {
    let [rows, _] = shape else {
        return Err(Error::Invalid("Gemma 3 token embedding must have rank two"));
    };
    let target = u64::from(u32_value(
        config.required(&["vocab_size_per_layer_input", "vocab_size"])?,
    )?);
    if target == 0 || *rows < target {
        return Err(Error::Invalid(
            "Gemma 3 embedding is shorter than its vocabulary",
        ));
    }
    let n = usize::try_from(*rows).map_err(|_| Error::Limit("embedding rows"))?;
    if !bytes.is_multiple_of(n) {
        return Err(Error::Invalid("partial embedding row"));
    }
    *rows = target;
    (bytes / n)
        .checked_mul(target as usize)
        .ok_or(Error::Limit("Gemma 3 embedding size"))
}

/// The source converter adds one in the *working* precision before the
/// ordinary norm output policy promotes it to F32. BF16 is already promoted.
pub(crate) fn shift_norm(data: &mut [u8], kind: WorkingType) -> Result<()> {
    match kind {
        WorkingType::F16 => {
            for word in data.as_chunks_mut::<2>().0 {
                let x = llama_quant::f16_to_f32(u16::from_le_bytes(*word));
                if !x.is_finite() {
                    return Err(Error::Invalid("nonfinite Gemma norm"));
                }
                *word = llama_quant::f32_to_f16(x + 1.0).to_le_bytes();
            }
        }
        WorkingType::F32 => {
            for word in data.as_chunks_mut::<4>().0 {
                let x = f32::from_le_bytes(*word);
                if !x.is_finite() {
                    return Err(Error::Invalid("nonfinite Gemma norm"));
                }
                *word = (x + 1.0).to_le_bytes();
            }
        }
    }
    Ok(())
}
