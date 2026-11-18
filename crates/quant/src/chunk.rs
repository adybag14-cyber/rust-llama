//! The frozen model-quantization chunk dispatch, distinct from row reference
//! codecs and CPU activation conversion tables.
use crate::{DType, QuantError};

/// Whether the frozen ggml_quantize_chunk switch has an encoder arm.
/// Numeric representability and importance-weight checks still apply.
pub const fn supports_quantization_chunk(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::Q1_0
            | DType::Q2_0
            | DType::Q4_0
            | DType::Q4_1
            | DType::Q5_0
            | DType::Q5_1
            | DType::Q8_0
            | DType::MXFP4
            | DType::NVFP4
            | DType::F8_E4M3
            | DType::Q2_K
            | DType::Q3_K
            | DType::Q4_K
            | DType::Q5_K
            | DType::Q6_K
            | DType::TQ1_0
            | DType::TQ2_0
            | DType::IQ2_XXS
            | DType::IQ2_XS
            | DType::IQ3_XXS
            | DType::IQ3_S
            | DType::IQ2_S
            | DType::IQ1_S
            | DType::IQ1_M
            | DType::IQ4_NL
            | DType::IQ4_XS
            | DType::F16
            | DType::BF16
            | DType::F32
    )
}

/// Whether an admitted chunk type reads a non-null importance row. This is
/// separate from the three formats for which importance is required.
pub const fn quantization_chunk_uses_importance(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::Q4_0
            | DType::Q4_1
            | DType::Q5_0
            | DType::Q5_1
            | DType::Q2_K
            | DType::Q3_K
            | DType::Q4_K
            | DType::Q5_K
            | DType::Q6_K
            | DType::IQ2_XXS
            | DType::IQ2_XS
            | DType::IQ3_XXS
            | DType::IQ3_S
            | DType::IQ2_S
            | DType::IQ1_S
            | DType::IQ1_M
            | DType::IQ4_NL
            | DType::IQ4_XS
    )
}

/// Encode one complete source row with ggml_quantize_chunk semantics.
/// Callers processing several rows reuse the same importance slice for each.
/// Ignored importance is not validated. IQ4_NL's NULL-importance chunk path
/// uses the original refined ntry=7 search; the separate unweighted reference
/// row codec deliberately retains its ntry=-1 behavior. IQ1 chunk fitting uses
/// the measured host's native equal-key ordering; reference-row APIs retain the
/// existing UCRT reference policy.
pub fn quantize_chunk_row(
    dtype: DType,
    values: &[f32],
    importance: Option<&[f32]>,
) -> Result<Vec<u8>, QuantError> {
    if !supports_quantization_chunk(dtype) {
        return Err(QuantError::UnsupportedChunkQuantization(dtype));
    }
    let importance = importance.filter(|_| quantization_chunk_uses_importance(dtype));
    if matches!(dtype, DType::IQ1_S | DType::IQ1_M) {
        return crate::encode_iq1::encode_chunk(dtype, values, importance);
    }
    if let Some(weights) = importance {
        crate::quantize_with_weights(dtype, values, weights)
    } else if dtype == DType::IQ4_NL {
        crate::encode_iq4::encode_chunk_unweighted(values)
    } else {
        crate::quantize(dtype, values)
    }
}
