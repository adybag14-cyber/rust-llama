//! Frozen Gemma and Gemma2 configuration, metadata and RMSNorm conversion.
//! See GEMMA_NOTICES.md for the independently captured source identities.
use crate::codec::{SourceProfile, WorkingType};
use crate::config::{Architecture, Config};
use crate::util::{Metadata, integer, present, text};
use crate::{Error, OutputType, Result};
use llama_checkpoint::{Object, Value as Json};
/// The frozen dimension writers delegate noninteger values to the same
/// homogeneous sequence serializer used by the BLOOM/Falcon/StarCoder paths.
/// Its add_array call additionally drops an empty mapping before type checks.
fn dimension(out: &mut Metadata, key: &str, value: &Json) -> Result<()> {
    if matches!(value, Json::Object(values) if values.entries().next().is_none()) {
        Ok(())
    } else {
        crate::bloom::head_count(out, key, value)
    }
}

/// The Gemma constructors do not validate head division or rotary settings.
/// Gemma2 alone constructs and validates its optional attention-layer list.
/// Failure here selects the frozen converter's raw-config fallback.
pub(crate) fn valid_auto_config(root: &Object, second: bool) -> bool {
    if !second {
        return true;
    }
    let layers = root.get("num_hidden_layers");
    let Some(types) = present(root.get("layer_types")) else {
        return layers.map(integer).unwrap_or(Ok(26)).is_ok_and(|n| n >= 0);
    };
    let allowed = |name: &str| {
        matches!(
            name,
            "full_attention" | "sliding_attention" | "chunked_attention" | "linear_attention"
        )
    };
    let count = match types {
        Json::Array(values) if values.iter().all(|v| text(v).is_ok_and(allowed)) => values.len(),
        Json::Object(values)
            if values
                .entries()
                .all(|(name, _)| name.as_str().is_some_and(allowed)) =>
        {
            values.entries().count()
        }
        Json::Text(value) if value.as_str() == Some("") => 0,
        _ => return false,
    };
    if matches!(layers, Some(Json::Null)) {
        return true;
    }
    // Python compares numeric values, admitting an integral float only when a
    // caller supplied layer_types avoids its range(num_hidden_layers) call.
    match layers {
        None => count == 26,
        Some(value) => crate::util::real(value).is_ok_and(|n| n == count as f64),
    }
}

pub(crate) fn metadata(config: &Config, out: &mut Metadata, output: OutputType) -> Result<()> {
    let family = config.family.name();
    let key = |suffix: &str| format!("{family}.{suffix}");
    out.json_uint(
        &key("context_length"),
        config.required(&["max_position_embeddings"])?,
    )?;
    out.json_uint(&key("embedding_length"), config.required(&["hidden_size"])?)?;
    out.uint(
        &key("block_count"),
        u32::try_from(config.layers).map_err(|_| Error::Limit("Gemma layer count"))?,
    )?;
    dimension(
        out,
        &key("feed_forward_length"),
        config.required(&["intermediate_size"])?,
    )?;
    let heads = config.required(&["num_attention_heads"])?;
    dimension(out, &key("attention.head_count"), heads)?;
    // Presence matters: an explicit null does not fall back to query heads.
    dimension(
        out,
        &key("attention.head_count_kv"),
        config.get("num_key_value_heads")?.unwrap_or(heads),
    )?;
    out.json_float(
        &key("attention.layer_norm_rms_epsilon"),
        config.required(&["rms_norm_eps"])?,
    )?;
    let dim = config.required(&["head_dim"])?;
    out.json_uint(&key("attention.key_length"), dim)?;
    out.json_uint(&key("attention.value_length"), dim)?;
    out.uint(
        "general.file_type",
        output
            .file_type()
            .ok_or(Error::Invalid("unresolved output type"))?,
    )?;
    if config.family == Architecture::Gemma2 {
        out.json_float(
            &key("attn_logit_softcapping"),
            config.required(&["attn_logit_softcapping"])?,
        )?;
        out.json_float(
            &key("final_logit_softcapping"),
            config.required(&["final_logit_softcapping"])?,
        )?;
        out.json_uint(
            &key("attention.sliding_window"),
            config.required(&["sliding_window"])?,
        )?;
    }
    Ok(())
}

/// PyTorch evaluates the subclass's `data_torch + 1` after converting source
/// types other than F16/F32 to F32. Retained F16 tensors round to F16 here,
/// before the output rule promotes norm weights to F32.
pub(crate) fn shift_norm(
    prepared: &mut [u8],
    work: WorkingType,
    profile: SourceProfile,
) -> Result<()> {
    if !prepared.len().is_multiple_of(work.bytes()) {
        return Err(Error::Invalid("Gemma norm scalar alignment"));
    }
    if profile == SourceProfile::PortableFinite {
        for scalar in prepared.chunks_exact(work.bytes()) {
            let nonfinite = match work {
                WorkingType::F16 => {
                    u16::from_le_bytes(scalar.try_into().unwrap()) & 0x7fff > 0x7c00
                }
                WorkingType::F32 => {
                    u32::from_le_bytes(scalar.try_into().unwrap()) & 0x7fff_ffff > 0x7f80_0000
                }
            };
            if nonfinite {
                return Err(Error::Unsupported(
                    "unverified Gemma NaN arithmetic profile",
                ));
            }
        }
    }
    match work {
        WorkingType::F16 => {
            for scalar in prepared.as_chunks_mut::<2>().0 {
                let bits = u16::from_le_bytes(*scalar);
                let result = if bits & 0x7fff > 0x7c00 {
                    bits | 0x0200
                } else {
                    llama_quant::f32_to_f16(llama_quant::f16_to_f32(bits) + 1.0)
                };
                *scalar = result.to_le_bytes();
            }
        }
        WorkingType::F32 => {
            for scalar in prepared.as_chunks_mut::<4>().0 {
                let bits = u32::from_le_bytes(*scalar);
                // Preserve measured source NaN sign and payload while quieting
                // signaling inputs explicitly, independent of optimization.
                let result = if bits & 0x7fff_ffff > 0x7f80_0000 {
                    bits | 0x0040_0000
                } else {
                    (f32::from_bits(bits) + 1.0).to_bits()
                };
                *scalar = result.to_le_bytes();
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn portable_norm_rejects_nan_before_mutation() {
        for (work, original) in [
            (WorkingType::F16, vec![0x00, 0x3c, 0x01, 0x7c]),
            (
                WorkingType::F32,
                vec![0x00, 0x00, 0x80, 0x3f, 0x01, 0x00, 0x80, 0x7f],
            ),
        ] {
            let mut values = original.clone();
            assert!(shift_norm(&mut values, work, SourceProfile::PortableFinite).is_err());
            assert_eq!(values, original);
        }
    }
}
