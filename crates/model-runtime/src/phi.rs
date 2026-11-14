//! Shared Phi attention projection and source-resolved NeoX rotary parameters.
use crate::{AdapterSet, Error, Fingerprint, Matrix, Result, check_epsilon, check_positive, math};

/// Resolved rotary parameters. Long/short factor selection belongs to model
/// loading because the frozen graph chooses using its padded context capacity.
#[derive(Debug, Clone)]
pub struct PhiRope {
    pub dimensions: usize,
    pub base: f32,
    pub frequency_scale: f32,
    pub attention_factor: f32,
    pub original_context: usize,
    pub yarn: bool,
    pub factors: Option<Vec<f32>>,
}
impl PhiRope {
    fn validate(&self, head: usize) -> Result<()> {
        if self.dimensions == 0 {
            return Err(Error::Unsupported(
                "Phi without rotary positions triggers an unbound source graph input".into(),
            ));
        }
        if !head.is_multiple_of(2) {
            return Err(Error::Unsupported(
                "Phi native rotary heads require an even width".into(),
            ));
        }
        if self.dimensions > head || !self.dimensions.is_multiple_of(2) {
            return Err(Error::InvalidConfig(
                "Phi rotary dimensions must be positive, even and at most the head width".into(),
            ));
        }
        if !self.base.is_finite()
            || self.base <= 0.0
            || !self.frequency_scale.is_finite()
            || !self.attention_factor.is_finite()
        {
            return Err(Error::InvalidConfig(
                "Phi rotary parameters must be finite with a positive base".into(),
            ));
        }
        if self.yarn
            && (self.base <= 1.0
                || self.frequency_scale <= 0.0
                || self.original_context == 0
                || self.original_context > i32::MAX as usize)
        {
            return Err(Error::InvalidConfig("Phi YaRN requires base > 1, positive frequency scale and an original context in 1..=i32::MAX".into()));
        }
        if let Some(factors) = &self.factors {
            if self.dimensions != head {
                return Err(Error::Unsupported("Phi partial rotary factors: the source cache reads factors through the complete head width".into()));
            }
            if factors.len() != self.dimensions / 2
                || factors.iter().any(|v| !v.is_finite() || *v == 0.0)
            {
                return Err(Error::InvalidConfig(
                    "Phi rotary factors must have the exact half-width and finite nonzero values"
                        .into(),
                ));
            }
        }
        Ok(())
    }
    pub(crate) fn apply(&self, values: &mut [f32], head_dim: usize, position: usize) -> Result<()> {
        let scale = self.base.powf(-2.0 / self.dimensions as f32);
        let mut amplitude = self.attention_factor;
        let (low, high) = if self.yarn {
            let factor = 1.0 / self.frequency_scale;
            let log = factor.ln();
            let gain = if factor <= 1.0 { 1.0 } else { 0.1 * log + 1.0 };
            // Preserve the context's cancellation and the kernel's subsequent
            // reapplication as separate F32 operations, including metadata gain.
            let context_amplitude = gain * (1.0 / (1.0 + 0.1 * log));
            amplitude = context_amplitude * self.attention_factor;
            amplitude *= 1.0 + 0.1 * log;
            let correction = |rotations: f32| {
                self.dimensions as f32
                    * (self.original_context as f32 / (rotations * 2.0 * std::f32::consts::PI)).ln()
                    / (2.0 * self.base.ln())
            };
            (
                correction(32.0).floor().max(0.0),
                correction(1.0).ceil().min(self.dimensions as f32 - 1.0),
            )
        } else {
            (0.0, 0.0)
        };
        for head in values.chunks_exact_mut(head_dim) {
            let (left, right) = head[..self.dimensions].split_at_mut(self.dimensions / 2);
            let mut theta = position as f32;
            for (index, (left, right)) in left.iter_mut().zip(right).enumerate() {
                let extrapolated = theta / self.factors.as_ref().map_or(1.0, |v| v[index]);
                let interpolated = self.frequency_scale * extrapolated;
                let angle = if self.yarn {
                    let ramp =
                        1.0 - ((index as f32 - low) / (high - low).max(0.001)).clamp(0.0, 1.0);
                    interpolated * (1.0 - ramp) + extrapolated * ramp
                } else {
                    interpolated
                };
                let (sin, cos) = angle.sin_cos();
                let (sin, cos) = (sin * amplitude, cos * amplitude);
                let (x, y) = (*left, *right);
                *left = x * cos - y * sin;
                *right = x * sin + y * cos;
                theta *= scale;
            }
        }
        math::finite(values, "Phi rotary output")
    }
    fn fingerprint(&self, hash: &mut Fingerprint) {
        hash.usize(self.dimensions);
        hash.usize(self.original_context);
        hash.usize(usize::from(self.yarn));
        hash.floats(&[self.base, self.frequency_scale, self.attention_factor]);
        hash.usize(usize::from(self.factors.is_some()));
        if let Some(factors) = &self.factors {
            hash.floats(factors);
        }
    }
}

#[derive(Debug, Clone)]
pub struct PhiConfig {
    pub vocabulary: usize,
    pub width: usize,
    pub feed_forward: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub max_context: usize,
    pub norm_epsilon: f32,
    pub rope: PhiRope,
}
impl PhiConfig {
    pub fn validate(&self) -> Result<()> {
        check_positive(&[
            ("vocabulary", self.vocabulary),
            ("width", self.width),
            ("feed_forward", self.feed_forward),
            ("heads", self.heads),
            ("kv_heads", self.kv_heads),
            ("max_context", self.max_context),
        ])?;
        check_epsilon(self.norm_epsilon)?;
        if self.max_context > i32::MAX as usize {
            return Err(Error::InvalidConfig(
                "Phi context exceeds native signed positions".into(),
            ));
        }
        self.rope.validate(self.head_dim()?)?;
        self.kv_width()?
            .checked_mul(self.max_context)
            .ok_or_else(|| Error::InvalidConfig("Phi KV size overflow".into()))?;
        self.feed_forward
            .checked_mul(2)
            .ok_or_else(|| Error::InvalidConfig("Phi fused FFN width overflow".into()))?;
        self.qkv_width()?;
        Ok(())
    }
    pub fn head_dim(&self) -> Result<usize> {
        crate::checked_head_dimension(self.width, self.heads)
    }
    pub fn kv_width(&self) -> Result<usize> {
        crate::checked_kv_width(self.width, self.heads, self.kv_heads)
    }
    pub fn qkv_width(&self) -> Result<usize> {
        self.kv_width()?
            .checked_mul(2)
            .and_then(|n| n.checked_add(self.width))
            .ok_or_else(|| Error::InvalidConfig("Phi QKV size overflow".into()))
    }
    pub(crate) fn fingerprint(&self, hash: &mut Fingerprint) {
        for n in [
            self.vocabulary,
            self.width,
            self.feed_forward,
            self.heads,
            self.kv_heads,
            self.max_context,
        ] {
            hash.usize(n);
        }
        hash.floats(&[self.norm_epsilon]);
        self.rope.fingerprint(hash);
    }
}
#[derive(Debug, Clone)]
pub enum PhiQkv {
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
impl PhiQkv {
    pub(crate) fn validate(&self, c: &PhiConfig) -> Result<()> {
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
                query.shape(c.width, c.width, "Phi query")?;
                key.shape(kv, c.width, "Phi key")?;
                value.shape(kv, c.width, "Phi value")?;
                (query_bias, key_bias, value_bias)
            }
            Self::Fused {
                projection,
                bias,
                query_bias,
                key_bias,
                value_bias,
            } => {
                projection.shape(c.qkv_width()?, c.width, "Phi fused QKV")?;
                math::optional_bias(bias, c.qkv_width()?, "Phi fused QKV bias")?;
                if bias.is_some()
                    && (query_bias.is_some() || key_bias.is_some() || value_bias.is_some())
                {
                    return Err(Error::InvalidConfig(
                        "Phi fused and separate QKV biases cannot both be active".into(),
                    ));
                }
                (query_bias, key_bias, value_bias)
            }
        };
        math::optional_bias(q_bias, c.width, "Phi query bias")?;
        math::optional_bias(k_bias, kv, "Phi key bias")?;
        math::optional_bias(v_bias, kv, "Phi value bias")?;
        Ok(())
    }
    pub(crate) fn project(
        &self,
        c: &PhiConfig,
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
                (
                    qkv[..c.width].to_vec(),
                    qkv[c.width..c.width + kv].to_vec(),
                    qkv[c.width + kv..].to_vec(),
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

pub(crate) fn check_step(
    c: &PhiConfig,
    count: usize,
    hidden: &[f32],
    position: usize,
    cache: &[crate::llama::KvLayer],
) -> Result<()> {
    if position >= c.max_context {
        return Err(Error::ContextFull {
            maximum: c.max_context,
        });
    }
    math::vector(hidden, c.width, "Phi input embedding")?;
    let expected = position
        .checked_mul(c.kv_width()?)
        .ok_or_else(|| Error::InvalidState("Phi cache length overflow".into()))?;
    if cache.len() != count
        || cache
            .iter()
            .any(|v| v.keys.len() != expected || v.values.len() != expected)
    {
        return Err(Error::InvalidState(
            "Phi cache shape/position mismatch".into(),
        ));
    }
    Ok(())
}
