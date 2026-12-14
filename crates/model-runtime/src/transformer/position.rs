//! Non-rotary position policies and MPT-specific per-layer inputs.
use super::{DenseConfig, Error, Family, Fingerprint, Matrix, Norm, Result, math};
use Family::*;

/// Optional MPT inputs. Q and K are normalized over their whole projections,
/// before writing K to the cache. This is not per-head RMS normalization.
#[derive(Debug, Clone, Default)]
pub struct MptLayer {
    pub qk_norm: Option<(Norm, Norm)>,
    /// GGUF blk.N.ffn.act.scales: divide post-GELU activations, not weights.
    pub activation_divisors: Option<Vec<f32>>,
}

/// Absolute position tables and ALiBi can occur together in MPT.
/// Refact's bias is a graph constant, not a metadata parameter.
#[derive(Debug, Clone, Default)]
pub struct PositionInputs {
    pub embedding: Option<Matrix>,
    pub max_alibi_bias: f32,
    pub mpt_layers: Vec<MptLayer>,
}

impl PositionInputs {
    pub(super) fn validate(&self, kind: Family, config: &DenseConfig, layers: usize) -> Result<()> {
        if let Some(table) = &self.embedding {
            if !matches!(kind, StarCoder | Mpt)
                || table.cols() != config.width
                || table.rows() < config.max_context
            {
                return Err(Error::Shape("wrong absolute position table".into()));
            }
        } else if kind == StarCoder {
            return Err(Error::Shape(
                "StarCoder requires position embeddings".into(),
            ));
        }
        if !self.max_alibi_bias.is_finite()
            || self.max_alibi_bias < 0.
            || self.max_alibi_bias != 0. && !matches!(kind, Mpt | Jais)
        {
            return Err(Error::InvalidConfig("invalid ALiBi maximum bias".into()));
        }
        if !self.mpt_layers.is_empty() && (kind != Mpt || self.mpt_layers.len() != layers) {
            return Err(Error::Shape(
                "MPT input count does not match layer count".into(),
            ));
        }
        for layer in &self.mpt_layers {
            if let Some((query, key)) = &layer.qk_norm {
                if config.kv_heads != config.heads {
                    return Err(Error::Unsupported(
                        "MPT Q/K normalization requires full-width K".into(),
                    ));
                }
                query.validate(kind, config.width)?;
                key.validate(kind, config.width)?;
            }
            if let Some(divisors) = &layer.activation_divisors {
                math::vector(divisors, config.feed_forward, "MPT activation divisors")?;
                if divisors.iter().any(|&v| v <= 0.) {
                    return Err(Error::InvalidConfig(
                        "MPT activation divisors must be positive".into(),
                    ));
                }
            }
        }
        Ok(())
    }

    pub(super) fn fingerprint(&self, h: &mut Fingerprint) {
        h.bytes(b"position-inputs-v1");
        h.floats(&[self.max_alibi_bias]);
        h.usize(usize::from(self.embedding.is_some()));
        if let Some(embedding) = &self.embedding {
            h.matrix(embedding);
        }
        h.usize(self.mpt_layers.len());
        for layer in &self.mpt_layers {
            h.usize(usize::from(layer.qk_norm.is_some()));
            if let Some((query, key)) = &layer.qk_norm {
                query.hash(h);
                key.hash(h);
            }
            h.usize(usize::from(layer.activation_divisors.is_some()));
            if let Some(values) = &layer.activation_divisors {
                h.floats(values);
            }
        }
    }
}
