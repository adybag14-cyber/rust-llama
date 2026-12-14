//! Full-head NeoX projections shared by dense decoder graphs.
//! Head width can be independent of the embedding width divided by head count.
use crate::{AdapterSet, Error, Fingerprint, Matrix, Result, check_epsilon, check_positive, math};

#[derive(Debug, Clone)]
pub struct DenseConfig {
    pub vocabulary: usize,
    pub width: usize,
    pub feed_forward: usize,
    pub heads: usize,
    /// Key/value width per head; independent of embedding width divided by heads.
    pub head_dim: usize,
    pub kv_heads: usize,
    pub max_context: usize,
    pub rms_epsilon: f32,
    pub rope_base: f32,
}
impl DenseConfig {
    pub fn validate(&self) -> Result<()> {
        check_positive(&[
            ("vocabulary", self.vocabulary),
            ("width", self.width),
            ("feed_forward", self.feed_forward),
            ("heads", self.heads),
            ("head_dim", self.head_dim),
            ("kv_heads", self.kv_heads),
            ("max_context", self.max_context),
        ])?;
        check_epsilon(self.rms_epsilon)?;
        if !self.head_dim()?.is_multiple_of(2) {
            return Err(Error::InvalidConfig(
                "dense attention full-head NeoX RoPE requires an even head dimension".into(),
            ));
        }
        if !self.rope_base.is_finite() || self.rope_base <= 0.0 {
            return Err(Error::InvalidConfig(
                "RoPE base must be finite and positive".into(),
            ));
        }
        self.kv_width()?
            .checked_mul(self.max_context)
            .ok_or_else(|| Error::InvalidConfig("dense attention KV size overflow".into()))?;
        self.qkv_width()?
            .checked_mul(std::mem::size_of::<f32>())
            .filter(|bytes| *bytes <= isize::MAX as usize)
            .ok_or_else(|| {
                Error::InvalidConfig("dense attention projection byte size overflow".into())
            })?;
        Ok(())
    }
    pub fn head_dim(&self) -> Result<usize> {
        check_positive(&[("head_dim", self.head_dim)])?;
        Ok(self.head_dim)
    }
    pub fn query_width(&self) -> Result<usize> {
        check_positive(&[("heads", self.heads)])?;
        self.heads
            .checked_mul(self.head_dim()?)
            .ok_or_else(|| Error::InvalidConfig("dense attention query width overflow".into()))
    }
    pub fn kv_width(&self) -> Result<usize> {
        check_positive(&[("heads", self.heads), ("kv_heads", self.kv_heads)])?;
        if !self.heads.is_multiple_of(self.kv_heads) {
            return Err(Error::InvalidConfig(
                "dense attention heads must divide evenly into KV groups".into(),
            ));
        }
        self.kv_heads
            .checked_mul(self.head_dim()?)
            .ok_or_else(|| Error::InvalidConfig("dense attention KV width overflow".into()))
    }
    pub fn qkv_width(&self) -> Result<usize> {
        let query = self.query_width()?;
        self.kv_width()?
            .checked_mul(2)
            .and_then(|n| n.checked_add(query))
            .ok_or_else(|| Error::InvalidConfig("dense attention QKV size overflow".into()))
    }
}

#[derive(Debug, Clone)]
pub enum DenseQkv {
    Separate {
        query: Matrix,
        key: Matrix,
        value: Matrix,
        query_bias: Option<Vec<f32>>,
        key_bias: Option<Vec<f32>>,
        value_bias: Option<Vec<f32>>,
    },
    /// The original loader prefers a fused bias when present. Separate biases
    /// are applied only when the fused bias is absent and all three exist.
    Fused {
        projection: Matrix,
        bias: Option<Vec<f32>>,
        query_bias: Option<Vec<f32>>,
        key_bias: Option<Vec<f32>>,
        value_bias: Option<Vec<f32>>,
    },
}
impl DenseQkv {
    pub(crate) fn validate(&self, c: &DenseConfig) -> Result<()> {
        let kv = c.kv_width()?;
        let (q_bias, k_bias, v_bias) = match self {
            Self::Separate {
                query,
                key,
                value,
                query_bias,
                key_bias,
                value_bias,
            } => {
                query.shape(c.query_width()?, c.width, "dense attention query")?;
                key.shape(kv, c.width, "dense attention key")?;
                value.shape(kv, c.width, "dense attention value")?;
                (query_bias, key_bias, value_bias)
            }
            Self::Fused {
                projection,
                bias,
                query_bias,
                key_bias,
                value_bias,
            } => {
                projection.shape(c.qkv_width()?, c.width, "dense attention fused QKV")?;
                math::optional_bias(bias, c.qkv_width()?, "dense attention fused QKV bias")?;
                if bias.is_some()
                    && (query_bias.is_some() || key_bias.is_some() || value_bias.is_some())
                {
                    return Err(Error::InvalidConfig(
                        "dense attention fused and separate QKV biases cannot both be active"
                            .into(),
                    ));
                }
                (query_bias, key_bias, value_bias)
            }
        };
        math::optional_bias(q_bias, c.query_width()?, "dense attention query bias")?;
        math::optional_bias(k_bias, kv, "dense attention key bias")?;
        math::optional_bias(v_bias, kv, "dense attention value bias")?;
        Ok(())
    }
    pub(crate) fn project(
        &self,
        c: &DenseConfig,
        index: usize,
        input: &[f32],
        adapters: &AdapterSet,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let (mut q, mut k, mut v, q_bias, k_bias, v_bias, apply_separate_bias) = match self {
            Self::Separate {
                query,
                key,
                value,
                query_bias,
                key_bias,
                value_bias,
            } => (
                adapters.multiply(&format!("blk.{index}.attn_q.weight"), query, input)?,
                adapters.multiply(&format!("blk.{index}.attn_k.weight"), key, input)?,
                adapters.multiply(&format!("blk.{index}.attn_v.weight"), value, input)?,
                query_bias,
                key_bias,
                value_bias,
                true,
            ),
            Self::Fused {
                projection,
                bias,
                query_bias,
                key_bias,
                value_bias,
            } => {
                let mut qkv = adapters.multiply(
                    &format!("blk.{index}.attn_qkv.weight"),
                    projection,
                    input,
                )?;
                math::bias(&mut qkv, bias);
                let kv = c.kv_width()?;
                let query_width = c.query_width()?;
                (
                    qkv[..query_width].to_vec(),
                    qkv[query_width..query_width + kv].to_vec(),
                    qkv[query_width + kv..].to_vec(),
                    query_bias,
                    key_bias,
                    value_bias,
                    query_bias.is_some() && key_bias.is_some() && value_bias.is_some(),
                )
            }
        };
        // The source fused graph enables separate Q/K/V biases as one group.
        // Its separate-projection graph applies each optional bias independently.
        if apply_separate_bias {
            math::bias(&mut q, q_bias);
            math::bias(&mut k, k_bias);
            math::bias(&mut v, v_bias);
        }
        Ok((q, k, v))
    }
    pub(crate) fn weight(&self, name: &str) -> Option<&Matrix> {
        match (self, name) {
            (Self::Separate { query, .. }, "attn_q.weight") => Some(query),
            (Self::Separate { key, .. }, "attn_k.weight") => Some(key),
            (Self::Separate { value, .. }, "attn_v.weight") => Some(value),
            (Self::Fused { projection, .. }, "attn_qkv.weight") => Some(projection),
            _ => None,
        }
    }
    pub(crate) fn fingerprint(&self, hash: &mut Fingerprint) {
        let (biases, matrices) = match self {
            Self::Separate {
                query,
                key,
                value,
                query_bias,
                key_bias,
                value_bias,
            } => {
                hash.bytes(b"separate");
                (
                    vec![query_bias, key_bias, value_bias],
                    vec![query, key, value],
                )
            }
            Self::Fused {
                projection,
                bias,
                query_bias,
                key_bias,
                value_bias,
            } => {
                hash.bytes(b"fused");
                (
                    vec![bias, query_bias, key_bias, value_bias],
                    vec![projection],
                )
            }
        };
        for matrix in matrices {
            hash.matrix(matrix);
        }
        for bias in biases {
            hash.usize(usize::from(bias.is_some()));
            if let Some(bias) = bias {
                hash.floats(bias);
            }
        }
    }
}

/// Q/K are shaped [head_dim, heads, token] by the frozen build_qkv graph.
/// Normalize each contiguous head row with the same learned vector.
pub(crate) fn normalize_heads(
    values: &mut [f32],
    weights: &[f32],
    head_dim: usize,
    epsilon: f32,
) -> Result<()> {
    if head_dim == 0 || !values.len().is_multiple_of(head_dim) {
        return Err(Error::Shape(
            "dense attention head normalization shape".into(),
        ));
    }
    for head in values.chunks_mut(head_dim) {
        let normalized = math::rms_norm(head, weights, epsilon)?;
        head.copy_from_slice(&normalized);
    }
    Ok(())
}
