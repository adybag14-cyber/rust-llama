//! Frozen Mamba-1 configuration and builtin vocabulary behavior.
//! Numerical A_log conversion is kept separate from these format rules.
use crate::config::{Config, floor_div};
use crate::util::{JsonBudget, Metadata, integer, real, text, truth};
use crate::{Error, Limits, OutputType, Result};
use llama_checkpoint::{Object, Value as Json};
use llama_gguf::RawValue;
use std::io::Cursor;

fn architecture(root: &Object) -> Option<&str> {
    root.get("architectures")?
        .as_array()?
        .first()
        .and_then(|v| text(v).ok())
}

pub(crate) fn raw_configuration(root: &Object) -> bool {
    let admitted = |value| matches!(value, Some("MambaForCausalLM" | "MambaLMHeadModel"));
    admitted(architecture(root))
        || root
            .get("text_config")
            .and_then(Json::as_object)
            .is_some_and(|nested| admitted(architecture(nested)))
}

/// AutoTokenizer may independently resolve MambaConfig even though the model
/// converter explicitly bypasses it. Its only Mamba arithmetic constructs the
/// intermediate width and, for "auto", a ceiling of hidden_size / 16.
pub(crate) fn valid_tokenizer_config(root: &Object) -> bool {
    let hidden = root.get("hidden_size").map(real).unwrap_or(Ok(768.0));
    let expand = root.get("expand").map(real).unwrap_or(Ok(2.0));
    matches!((hidden, expand), (Ok(h), Ok(e)) if h.is_finite() && (h * e).is_finite())
}

pub(crate) fn rounded_vocabulary(config: &Config, budget: &mut JsonBudget) -> Result<Json> {
    let size = integer(config.required(&["vocab_size"])?)?;
    // A present null does not select the default. Python bools are integers.
    let multiple = config
        .get("pad_vocab_size_multiple")?
        .map(integer)
        .transpose()?
        .unwrap_or(8);
    let divisor = multiple
        .checked_neg()
        .ok_or(Error::Limit("Mamba vocabulary divisor"))?;
    let rounded = floor_div(size, divisor)?
        .checked_neg()
        .and_then(|n| n.checked_mul(multiple))
        .ok_or(Error::Limit("Mamba rounded vocabulary"))?;
    budget.parse(rounded.to_string().as_bytes())
}

pub(crate) fn metadata(config: &Config, out: &mut Metadata, output: OutputType) -> Result<()> {
    if matches!(
        config.get("model_type")?.map(text),
        Some(Ok("falcon_mamba"))
    ) {
        return Err(Error::Unsupported(
            "FalconMamba conversion is a separate architecture contract",
        ));
    }
    let hidden = integer(config.required(&["hidden_size", "d_model"])?)?;
    let expanded = hidden
        .checked_mul(2)
        .ok_or(Error::Limit("Mamba inner dimension"))?;
    let inner = config
        .find(&["intermediate_size", "d_inner"])?
        .filter(|v| truth(v))
        .map(integer)
        .transpose()?
        .unwrap_or(expanded);
    if inner != expanded {
        return Err(Error::Invalid("Mamba requires an expansion factor of two"));
    }
    let dimension = |names: &[&str], default| -> Result<u32> {
        let value = config
            .find(names)?
            .filter(|v| truth(v))
            .map(integer)
            .transpose()?
            .unwrap_or(default);
        u32::try_from(value).map_err(|_| Error::Invalid("Mamba UINT32 dimension"))
    };
    let rank = floor_div(hidden, -16)?
        .checked_neg()
        .ok_or(Error::Limit("Mamba time-step rank"))?;
    out.uint("mamba.context_length", 1 << 20)?;
    out.uint(
        "mamba.embedding_length",
        u32::try_from(hidden).map_err(|_| Error::Invalid("Mamba embedding dimension"))?,
    )?;
    out.uint("mamba.feed_forward_length", 0)?;
    out.uint("mamba.attention.head_count", 0)?;
    out.uint(
        "mamba.block_count",
        u32::try_from(config.layers).map_err(|_| Error::Limit("Mamba layers"))?,
    )?;
    out.uint(
        "mamba.ssm.conv_kernel",
        dimension(&["conv_kernel", "d_conv"], 4)?,
    )?;
    out.uint(
        "mamba.ssm.inner_size",
        u32::try_from(inner).map_err(|_| Error::Invalid("Mamba inner dimension"))?,
    )?;
    out.uint(
        "mamba.ssm.state_size",
        dimension(&["state_size", "d_state"], 16)?,
    )?;
    out.uint(
        "mamba.ssm.time_step_rank",
        dimension(&["time_step_rank", "dt_rank"], rank)?,
    )?;
    if let Some(value) = config
        .find(&["layer_norm_epsilon", "rms_norm_eps"])?
        .filter(|v| truth(v))
    {
        out.json_float("mamba.attention.layer_norm_rms_epsilon", value)?;
    } else {
        out.float("mamba.attention.layer_norm_rms_epsilon", 1.0e-5)?;
    }
    out.boolean("mamba.ssm.dt_b_c_rms", false)?;
    out.uint(
        "general.file_type",
        output
            .file_type()
            .ok_or(Error::Invalid("unresolved output type"))?,
    )
}

/// The unmodified frozen asset is data, not an implementation or runtime.
/// Preserve the original field order and Python's signed list slicing.
pub(crate) fn builtin_vocab(config: &Config, out: &mut Metadata, limits: &Limits) -> Result<()> {
    let bytes = include_bytes!("data/ggml-vocab-gpt-neox.gguf");
    let mut asset = llama_gguf::RawGguf::read(Cursor::new(bytes), limits.gguf.clone())?;
    let size = integer(config.required(&["vocab_size"])?)?;
    for key in [
        "tokenizer.ggml.model",
        "tokenizer.ggml.pre",
        "tokenizer.ggml.tokens",
        "tokenizer.ggml.token_type",
        "tokenizer.ggml.merges",
        "tokenizer.ggml.bos_token_id",
        "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.unknown_token_id",
        "tokenizer.ggml.padding_token_id",
        "tokenizer.ggml.add_bos_token",
        "tokenizer.ggml.add_eos_token",
    ] {
        let value = asset.metadata.remove(key.as_bytes());
        let Some(mut value) = value else {
            if key == "tokenizer.ggml.pre" {
                out.string(key, "mpt")?;
            } else if matches!(
                key,
                "tokenizer.ggml.model"
                    | "tokenizer.ggml.tokens"
                    | "tokenizer.ggml.token_type"
                    | "tokenizer.ggml.merges"
            ) {
                return Err(Error::Invalid("incomplete builtin GPT-NeoX vocabulary"));
            }
            continue;
        };
        if let RawValue::Array { values, .. } = &mut value {
            if matches!(key, "tokenizer.ggml.tokens" | "tokenizer.ggml.token_type") {
                let bound = if size < 0 {
                    (values.len() as i128 + i128::from(size)).max(0) as usize
                } else {
                    usize::try_from(size)
                        .unwrap_or(usize::MAX)
                        .min(values.len())
                };
                if bound > limits.max_vocabulary {
                    return Err(Error::Limit("builtin Mamba vocabulary"));
                }
                values.truncate(bound);
            }
            if values.is_empty() {
                continue;
            }
        }
        if matches!(&value, RawValue::String(value) if value.is_empty()) {
            continue;
        }
        out.put(key, value)?;
    }
    Ok(())
}
