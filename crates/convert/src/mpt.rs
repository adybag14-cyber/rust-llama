//! Frozen MPT metadata and normalized attention configuration.
//! Source identities and attribution are recorded in MPT_NOTICES.md.
use crate::config::Config;
use crate::util::{Metadata, integer, object, present, text, truth};
use crate::{Error, Result};
use llama_checkpoint::{Object, Value as Json};

/// MptAttentionConfig validates only this enumerated string. Unknown attention
/// kwargs are discarded by its constructor; the raw-config fallback keeps them.
pub(crate) fn valid_auto_config(root: &Object) -> bool {
    match present(root.get("attn_config")) {
        Some(Json::Object(attention)) => attention.get("attn_type").is_none_or(|value| {
            matches!(
                text(value),
                Ok("multihead_attention" | "multiquery_attention")
            )
        }),
        None => true,
        // PretrainedConfig initialization recursively sets _attn_implementation
        // on each sub-config. Scalar/list values cannot receive that attribute.
        // Failure selects raw configuration before nested text config merging.
        Some(_) => false,
    }
}

fn head_count(out: &mut Metadata, key: &str, value: &Json) -> Result<()> {
    // The frozen sequence writer drops an empty mapping before its type check.
    if matches!(value, Json::Object(values) if values.entries().next().is_none()) {
        Ok(())
    } else {
        crate::bloom::head_count(out, key, value)
    }
}

pub(crate) fn metadata(config: &Config, out: &mut Metadata) -> Result<()> {
    out.json_uint("mpt.context_length", config.required(&["max_seq_len"])?)?;
    let hidden = config.required(&["d_model"])?;
    out.json_uint("mpt.embedding_length", hidden)?;
    out.uint(
        "mpt.block_count",
        u32::try_from(config.layers).map_err(|_| Error::Limit("MPT layer count"))?,
    )?;
    let feed_forward = integer(hidden)?
        .checked_mul(4)
        .and_then(|value| u32::try_from(value).ok())
        .ok_or(Error::Invalid("MPT feed-forward dimension"))?;
    // MPT's subclass ignores expansion_ratio and fixes the GGUF width at 4*d_model.
    out.uint("mpt.feed_forward_length", feed_forward)?;
    head_count(
        out,
        "mpt.attention.head_count",
        config.required(&["n_heads"])?,
    )?;
    if let Some(value) = config.mpt_attention("kv_n_heads")?.filter(|v| truth(v)) {
        head_count(out, "mpt.attention.head_count_kv", value)?;
    }
    out.float("mpt.attention.layer_norm_epsilon", 1e-5)?;
    let clip = config
        .mpt_attention("clip_qkv")?
        .ok_or(Error::Invalid("MPT clip_qkv is absent"))?;
    if !matches!(clip, Json::Null) {
        out.json_float("mpt.attention.clamp_kqv", clip)?;
    }
    let alibi = config
        .mpt_attention("alibi")?
        .ok_or(Error::Invalid("MPT alibi is absent"))?;
    if truth(alibi) {
        out.json_float(
            "mpt.attention.max_alibi_bias",
            config
                .mpt_attention("alibi_bias_max")?
                .ok_or(Error::Invalid("MPT alibi_bias_max is absent"))?,
        )?;
    } else {
        out.float("mpt.attention.max_alibi_bias", 0.0)?;
    }
    // Unlike the common TextModel and several sibling classes, the frozen
    // MPT subclass does not emit general.file_type.
    Ok(())
}

/// Resolve attention fields after MptConfig normalization. A nested text
/// configuration is merged by ModelBase afterwards and bypasses normalization.
pub(crate) fn attention<'a>(
    raw: Option<&'a Json>,
    defaults: Option<&'a Json>,
    key: &str,
) -> Result<Option<&'a Json>> {
    let Some(defaults) = defaults else {
        return Ok(object(raw.ok_or(Error::Invalid("MPT attn_config is absent"))?)?.get(key));
    };
    let defaults = object(defaults)?;
    let Some(raw) = present(raw) else {
        return Ok(defaults.get(key));
    };
    let raw = object(raw)?;
    // These are the explicit MptAttentionConfig constructor arguments.
    // It calls super().__init__() without forwarding **kwargs.
    if matches!(
        key,
        "attn_type"
            | "attn_pdrop"
            | "attn_impl"
            | "clip_qkv"
            | "softmax_scale"
            | "prefix_lm"
            | "qk_ln"
            | "attn_uses_sequence_id"
            | "alibi"
            | "alibi_bias_max"
    ) {
        Ok(raw.get(key).or_else(|| defaults.get(key)))
    } else {
        Ok(None)
    }
}
