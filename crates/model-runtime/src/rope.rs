//! GGUF rotary scaling shared by strict text decoders and Llama native KV shifts.
//! GGML MIT, copyright (c) 2023-2026 The ggml authors.
//! YaRN equations: MIT, copyright (c) 2023 Jeffrey Quesnelle and Bowen Peng.
use crate::{Error, Fingerprint, Result};

/// Training metadata, not a request to grow a context or allocate more KV.
/// Frequencies use the reciprocal of the GGUF factor. "none" disables that
/// scale on full-context layers even when the training factor is recorded.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RopeMode {
    None,
    #[default]
    Linear,
    Yarn,
}

#[derive(Clone, Copy, Debug)]
pub struct RopeScaling {
    pub mode: RopeMode,
    pub factor: f32,
    pub attention_factor: f32,
    /// None uses the architecture's training context, not the runtime limit.
    pub original_context: Option<usize>,
    /// None means 1 for YaRN and 0 for other modes.
    pub extension_factor: Option<f32>,
    pub yarn_attention_factor: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
}

impl Default for RopeScaling {
    fn default() -> Self {
        Self {
            mode: RopeMode::Linear,
            factor: 1.0,
            attention_factor: 1.0,
            original_context: None,
            extension_factor: None,
            yarn_attention_factor: 1.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct RopePlan {
    dimensions: usize,
    theta_step: f32,
    train_scale: f32,
    scale: f32,
    // Read-only provenance. The kernel uses magnitude below; capture the
    // separately rounded context gain before the CPU multiplier.
    pub(crate) original_context: usize,
    pub(crate) yarn: bool,
    pub(crate) metadata_gain: f32,
    pub(crate) context_magnitude: f32,
    magnitude: f32,
    extension: f32,
    ramp: [f32; 2],
    factors: Vec<f32>,
    // Only present for overrides whose interpretation changed post-freeze.
    archive: Option<Box<RopePlan>>,
}

#[derive(Clone, Copy)]
pub(crate) enum LayerScale {
    Global,
    /// Non-unit legacy OLMo YaRN attn_factor already includes model gain.
    Olmo2,
    /// Mistral3 divides the model gain by get_mscale(factor, mscale_all_dim).
    Mistral3(f32),
    /// Gemma 2 uses the training scale even for a NONE global override.
    Training,
    /// Gemma 3 SWA defaults to unity regardless of the global factor.
    Unity,
}

fn positive(x: f32) -> bool {
    x.is_finite() && x > 0.0
}

impl RopeScaling {
    pub(crate) fn plan(
        self,
        dimensions: usize,
        base: f32,
        max_context: usize,
        layer: LayerScale,
        factors: Vec<f32>,
    ) -> Result<RopePlan> {
        let invalid = || Error::InvalidConfig("invalid RoPE scale, gain or YaRN parameters".into());
        let original = self.original_context.unwrap_or(max_context);
        let ext = self
            .extension_factor
            .unwrap_or(if self.mode == RopeMode::Yarn {
                1.0
            } else {
                0.0
            });
        // The frozen OLMo2 linear path also accepts a finite reversed
        // progression. Keep every other family and logarithmic extension
        // positive, and retain the reciprocal and magnitude checks below.
        let reversed = matches!(layer, LayerScale::Olmo2)
            && self.mode == RopeMode::Linear
            && ext == 0.0
            && self.factor < 0.0;
        if dimensions == 0
            || !dimensions.is_multiple_of(2)
            || !positive(base)
            || ![
                self.attention_factor,
                self.yarn_attention_factor,
                self.beta_fast,
                self.beta_slow,
            ]
            .into_iter()
            .all(positive)
            || !self.factor.is_finite()
            || (!reversed && self.factor < 0.0)
            || !(0.0..=1.0).contains(&ext)
            || original == 0
            || (ext != 0.0 && (original > i32::MAX as usize || base <= 1.0))
        {
            return Err(invalid());
        }
        if !factors.is_empty()
            && (factors.len() != dimensions / 2
                || factors
                    .iter()
                    .any(|&f| !positive(f) || !positive(f.recip())))
        {
            return Err(Error::InvalidConfig(
                "RoPE needs one finite positive frequency factor per rotary pair".into(),
            ));
        }
        let train_scale = if self.factor == 0.0 {
            1.0
        } else {
            self.factor.recip()
        };
        let global = if self.mode == RopeMode::None {
            1.0
        } else {
            train_scale
        };
        let scale = match layer {
            LayerScale::Global | LayerScale::Olmo2 | LayerScale::Mistral3(_) => global,
            LayerScale::Training => train_scale,
            LayerScale::Unity => 1.0,
        };
        let mut ramp = [0.0; 2];
        let context_magnitude;
        let mut magnitude = self.yarn_attention_factor;
        if ext != 0.0 {
            // Match the separate model, context and CPU-kernel rounding steps.
            // SWA's scale can differ from that used for global cancellation.
            let gain = |scale: f32| 1.0 + 0.1 * scale.recip().ln();
            let correction = |beta: f32| {
                dimensions as f32 * (original as f32 / (beta * 2.0 * std::f32::consts::PI)).ln()
                    / (2.0 * base.ln())
            };
            let (low, high) = (correction(self.beta_fast), correction(self.beta_slow));
            if !low.is_finite()
                || !high.is_finite()
                || !positive(gain(global))
                || !positive(gain(scale))
            {
                return Err(invalid());
            }
            ramp = [
                low.floor().max(0.0),
                high.ceil().min((dimensions - 1) as f32),
            ];
            magnitude = if global.recip() <= 1.0
                || (matches!(layer, LayerScale::Olmo2)
                    && self.mode == RopeMode::Yarn
                    && self.attention_factor != 1.)
            {
                1.0
            } else {
                gain(global)
            };
            if let LayerScale::Mistral3(mscale) = layer
                && global.recip() > 1.0
            {
                // Keep the source expression's order: the following
                // context cancellation and CPU re-application round again.
                magnitude /= 0.1 * mscale * global.recip().ln() + 1.0;
            }
            magnitude *= gain(global).recip();
            magnitude *= self.attention_factor;
            context_magnitude = magnitude;
            magnitude *= gain(scale);
        } else {
            magnitude *= self.attention_factor;
            context_magnitude = magnitude;
        }
        let theta_step = base.powf(-2.0 / dimensions as f32);
        let valid_scale = |s: f32| if reversed { positive(-s) } else { positive(s) };
        if !valid_scale(train_scale)
            || !valid_scale(scale)
            || !positive(magnitude)
            || !positive(theta_step)
        {
            return Err(invalid());
        }
        // The archive defined these four metadata keys, but its model
        // loader did not read them. OLMo 2 also predates the legacy gain
        // exception. Build a fallback only where the two dialects can differ.
        let archive = if self.extension_factor.is_some()
            || self.yarn_attention_factor != 1.
            || self.beta_fast != 32.
            || self.beta_slow != 1.
            || (matches!(layer, LayerScale::Olmo2)
                && self.mode == RopeMode::Yarn
                && self.attention_factor != 1.)
        {
            let old = Self {
                mode: self.mode,
                factor: self.factor,
                attention_factor: self.attention_factor,
                original_context: self.original_context,
                ..Self::default()
            };
            let layer = if matches!(layer, LayerScale::Olmo2) && self.mode == RopeMode::Yarn {
                LayerScale::Global
            } else {
                layer
            };
            Some(Box::new(old.plan(
                dimensions,
                base,
                max_context,
                layer,
                factors.clone(),
            )?))
        } else {
            None
        };
        Ok(RopePlan {
            archive,
            dimensions,
            theta_step,
            train_scale,
            scale,
            original_context: original,
            yarn: self.mode == RopeMode::Yarn,
            metadata_gain: self.attention_factor,
            context_magnitude,
            magnitude,
            extension: ext,
            ramp,
            factors,
        })
    }
}

pub(crate) struct Angles(pub(crate) Vec<(f32, f32)>);

impl RopePlan {
    pub(crate) fn archived(&self) -> &Self {
        self.archive.as_deref().unwrap_or(self)
    }

    pub(crate) fn factors(&self) -> &[f32] {
        &self.factors
    }
    pub(crate) fn train_scale(&self) -> f32 {
        self.train_scale
    }
    pub(crate) fn frequency_scale(&self) -> f32 {
        self.scale
    }
    pub(crate) fn unit_magnitude(&self) -> bool {
        self.magnitude == 1.0
    }
    pub(crate) fn fingerprint(&self, hash: &mut Fingerprint) {
        // Keep an explicit all-ones tensor for lossless saving; only the
        // state fingerprint treats it as the equivalent implicit identity.
        let factors = if self.factors.iter().all(|&x| x == 1.) {
            &[][..]
        } else {
            &self.factors[..]
        };
        if self.scale == 1.0 && self.unit_magnitude() && self.extension == 0.0 && factors.is_empty()
        {
            return; // Preserve the original unscaled state identity.
        }
        hash.bytes(b"rotary-plan-v1");
        hash.floats(&[
            self.scale,
            self.magnitude,
            self.extension,
            self.ramp[0],
            self.ramp[1],
        ]);
        hash.floats(factors);
    }
    /// One cache per token / layer class, shared across Q, K and every head.
    pub(crate) fn at(&self, position: f32) -> Result<Angles> {
        let count = self.dimensions / 2;
        let mut pairs = Vec::new();
        pairs
            .try_reserve_exact(count)
            .map_err(|_| Error::InvalidConfig("RoPE cache allocation failed".into()))?;
        let mut theta = position;
        let [low, high] = self.ramp;
        for i in 0..count {
            let extrapolated = theta / self.factors.get(i).copied().unwrap_or(1.0);
            let mut angle = self.scale * extrapolated;
            if self.extension != 0.0 {
                let y = (i as f32 - low) / (high - low).max(0.001);
                let mix = (1.0 - y.clamp(0.0, 1.0)) * self.extension;
                angle = angle * (1.0 - mix) + extrapolated * mix;
            }
            if !angle.is_finite() {
                return Err(Error::NonFinite("RoPE angle".into()));
            }
            let (sin, cos) = angle.sin_cos();
            pairs.push((sin * self.magnitude, cos * self.magnitude));
            theta *= self.theta_step;
        }
        Ok(Angles(pairs))
    }
}

impl Angles {
    pub(crate) fn adjacent(&self, values: &mut [f32]) {
        for head in values.chunks_exact_mut(2 * self.0.len()) {
            for (pair, &(sin, cos)) in head.as_chunks_mut::<2>().0.iter_mut().zip(&self.0) {
                let [x, y] = *pair;
                *pair = [x * cos - y * sin, x * sin + y * cos];
            }
        }
    }
    pub(crate) fn neox(&self, values: &mut [f32], head_dim: usize) {
        for head in values.chunks_exact_mut(head_dim) {
            // GPT-NeoX can rotate only a prefix. Do not touch its remaining tail.
            let (left, right) = head[..self.0.len() * 2].split_at_mut(self.0.len());
            for ((left, right), &(sin, cos)) in left.iter_mut().zip(right).zip(&self.0) {
                let (x, y) = (*left, *right);
                *left = x * cos - y * sin;
                *right = x * sin + y * cos;
            }
        }
    }
}

#[cfg(test)]
mod olmo2_scales {
    use super::*;

    #[test]
    fn reversed_linear_olmo2_is_not_a_general_scale_override() {
        let plan = |factor, mode, layer, extension_factor| {
            RopeScaling {
                factor,
                mode,
                extension_factor,
                ..RopeScaling::default()
            }
            .plan(8, 10_000., 64, layer, Vec::new())
        };
        use LayerScale::*;
        use RopeMode::{Linear, Yarn};
        let p = plan(-2., Linear, Olmo2, Option::None).unwrap();
        assert_eq!(p.frequency_scale().to_bits(), (-0.5f32).to_bits());
        for layer in [Global, Training, Unity, Mistral3(1.)] {
            assert!(plan(-2., Linear, layer, Option::None).is_err());
        }
        assert!(plan(-2., Yarn, Olmo2, Option::None).is_err());
        assert!(plan(-2., Linear, Olmo2, Some(0.25)).is_err());
        for factor in [f32::from_bits(0x8000_0001), f32::NEG_INFINITY, f32::NAN] {
            assert!(plan(factor, Linear, Olmo2, Option::None).is_err());
        }
    }
}
