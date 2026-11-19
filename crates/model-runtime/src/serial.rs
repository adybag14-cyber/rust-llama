//! Closed serial-decoder cohort from nine frozen `src/models/*.cpp` graphs.
//!
//! Each family retains its own normalization, FFN, rotary and ownership
//! contract. Only MiniCPM literally aliases Granite's original graph. This
//! module supplies the ordinary owned attention path; it does not enable the
//! separate native-context, device, expert or multimodal execution contracts.
use crate::llama::{KvLayer, LayerProjection};
use crate::{
    AdapterSet, Error, Fingerprint, Matrix, PhiConfig, PhiQkv, PhiRope, Result, check_positive,
    math,
};
use llama_tensor::{Graph, Op, RopeExtMode, RopeExtOptions, Tensor, TensorError, UnaryOp};

/// Frozen architecture identities, not an open transformer configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum SerialFamily {
    Xverse = 65,
    InternLM2 = 48,
    Exaone = 97,
    SmolLM3 = 127,
    Granite = 104,
    MiniCPM = 49,
    Arcee = 117,
    Orion = 47,
    CodeShell = 46,
}
impl SerialFamily {
    pub fn name(self) -> &'static str {
        match self {
            Self::Xverse => "xverse",
            Self::InternLM2 => "internlm2",
            Self::Exaone => "exaone",
            Self::SmolLM3 => "smollm3",
            Self::Granite => "granite",
            Self::MiniCPM => "minicpm",
            Self::Arcee => "arcee",
            Self::Orion => "orion",
            Self::CodeShell => "codeshell",
        }
    }
    pub fn architecture_index(self) -> usize {
        self as usize
    }
    fn permits_factors(self) -> bool {
        matches!(
            self,
            Self::Exaone | Self::Granite | Self::MiniCPM | Self::Arcee
        )
    }
    fn has_architectural_scales(self) -> bool {
        matches!(self, Self::Granite | Self::MiniCPM)
    }
}

/// Common source-resolved rotary metadata. Factors have one owner in weights.
#[derive(Debug, Clone)]
pub struct SerialRope {
    pub dimensions: usize,
    pub base: f32,
    pub frequency_scale: f32,
    /// Metadata gain, before the source context's YaRN cancellation.
    pub attention_factor: f32,
    pub original_context: usize,
    pub yarn: bool,
}
impl SerialRope {
    fn projection_rope(&self) -> PhiRope {
        PhiRope {
            dimensions: self.dimensions,
            base: self.base,
            frequency_scale: self.frequency_scale,
            attention_factor: self.attention_factor,
            original_context: self.original_context,
            yarn: self.yarn,
            factors: None,
        }
    }
    fn options(&self, mode: RopeExtMode) -> RopeExtOptions {
        let mut options = RopeExtOptions::new(self.dimensions, mode);
        options.context_original = self.original_context;
        options.frequency_base = self.base;
        options.frequency_scale = self.frequency_scale;
        options.attention_factor = self.attention_factor;
        options.beta_fast = 32.0;
        options.beta_slow = 1.0;
        if self.yarn {
            // Do not cancel these operations algebraically. The original
            // context first rounds mscale * reciprocal to F32, multiplies the
            // metadata gain, and the rotary kernel later reapplies its gain.
            let factor = 1.0 / self.frequency_scale;
            let log = factor.ln();
            let gain = if factor <= 1.0 { 1.0 } else { 0.1 * log + 1.0 };
            let context_amplitude = gain * (1.0 / (1.0 + 0.1 * log));
            options.attention_factor = context_amplitude * self.attention_factor;
            options.extension_factor = 1.0;
        }
        options
    }
}

/// Resolved source values. Zero embedding/residual means no SCALE operation.
#[derive(Debug, Clone, Copy)]
pub struct SerialScales {
    pub embedding: f32,
    pub residual: f32,
    /// The graph rounds `1.0f / logit` before multiplying output logits.
    pub logit: f32,
}

#[derive(Debug, Clone)]
pub struct SerialConfig {
    pub family: SerialFamily,
    pub vocabulary: usize,
    pub width: usize,
    pub feed_forward: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub max_context: usize,
    pub norm_epsilon: f32,
    pub rope: SerialRope,
    /// Only Granite accepts a global false value. SmolLM3's skips are derived.
    pub rope_enabled: bool,
    /// Only Granite's frozen loader reads this key. Zero is resolved to None.
    pub attention_scale: Option<f32>,
    /// Required for Granite/MiniCPM; absent for every other family.
    pub scales: Option<SerialScales>,
}
impl SerialConfig {
    pub fn validate(&self) -> Result<()> {
        self.projection_config().validate()?;
        let head = self.head_dim()?;
        if self.rope.dimensions != head {
            return Err(Error::Unsupported(format!(
                "{} requires equal K/V dimensions and full-head rotary geometry",
                self.family.name(),
            )));
        }
        if [head, self.heads, self.kv_heads, self.rope.original_context]
            .into_iter()
            .any(|value| value > i32::MAX as usize)
        {
            return Err(Error::InvalidConfig(
                "serial rotary geometry and original context must fit signed I32".into(),
            ));
        }
        let rotary = self.rope.options(RopeExtMode::Normal);
        if !rotary.attention_factor.is_finite()
            || (self.rope.yarn
                && !(rotary.attention_factor
                    * (1.0 + 0.1 * (1.0 / self.rope.frequency_scale).ln()))
                .is_finite())
        {
            return Err(Error::InvalidConfig(
                "serial resolved rotary gains must be finite".into(),
            ));
        }
        if !self.rope_enabled && self.family != SerialFamily::Granite {
            return Err(Error::InvalidConfig(format!(
                "{} does not have Granite's global rotary switch",
                self.family.name(),
            )));
        }
        if let Some(scale) = self.attention_scale {
            if self.family != SerialFamily::Granite {
                return Err(Error::InvalidConfig(format!(
                    "{} does not load an attention-scale override",
                    self.family.name(),
                )));
            }
            if !scale.is_finite() || scale == 0.0 {
                return Err(Error::InvalidConfig(
                    "explicit serial attention scale must be finite and nonzero".into(),
                ));
            }
        }
        if self.scales.is_some() != self.family.has_architectural_scales() {
            return Err(Error::InvalidConfig(format!(
                "{} architectural scale ownership does not match its graph",
                self.family.name(),
            )));
        }
        if let Some(scales) = self.scales
            && (!scales.embedding.is_finite()
                || !scales.residual.is_finite()
                || !scales.logit.is_finite()
                || scales.logit == 0.0
                || !(1.0f32 / scales.logit).is_finite())
        {
            return Err(Error::InvalidConfig(
                "serial scales and the separate F32 logit reciprocal must be finite".into(),
            ));
        }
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
            .and_then(|value| value.checked_add(self.width))
            .ok_or_else(|| Error::InvalidConfig("serial QKV width overflow".into()))
    }
    fn projection_config(&self) -> PhiConfig {
        PhiConfig {
            vocabulary: self.vocabulary,
            width: self.width,
            feed_forward: self.feed_forward,
            heads: self.heads,
            kv_heads: self.kv_heads,
            max_context: self.max_context,
            norm_epsilon: self.norm_epsilon,
            rope: self.rope.projection_rope(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NormKind {
    Rms,
    Affine,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FfnKind {
    SwiGlu,
    ReluSquared,
    Gelu,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RotaryPattern {
    EveryLayer,
    SkipEveryFourth,
    Disabled,
}
#[derive(Debug, Clone)]
struct SerialPolicy {
    norm: NormKind,
    ffn: FfnKind,
    rotary_mode: RopeExtMode,
    rotary_pattern: RotaryPattern,
    attention_scale: f32,
    embedding_scale: Option<f32>,
    residual_scale: Option<f32>,
    logit_scale: Option<f32>,
}
impl SerialPolicy {
    fn resolve(config: &SerialConfig) -> Result<Self> {
        // Explicit arms keep source identity visible even where operation
        // choices match. Callers cannot manufacture an arbitrary policy.
        let (norm, ffn, rotary_mode, rotary_pattern) = match config.family {
            SerialFamily::Xverse => (
                NormKind::Rms,
                FfnKind::SwiGlu,
                RopeExtMode::Normal,
                RotaryPattern::EveryLayer,
            ),
            SerialFamily::InternLM2 => (
                NormKind::Rms,
                FfnKind::SwiGlu,
                RopeExtMode::Normal,
                RotaryPattern::EveryLayer,
            ),
            SerialFamily::Exaone => (
                NormKind::Rms,
                FfnKind::SwiGlu,
                RopeExtMode::NeoX,
                RotaryPattern::EveryLayer,
            ),
            SerialFamily::SmolLM3 => (
                NormKind::Rms,
                FfnKind::SwiGlu,
                RopeExtMode::Normal,
                RotaryPattern::SkipEveryFourth,
            ),
            SerialFamily::Granite => (
                NormKind::Rms,
                FfnKind::SwiGlu,
                RopeExtMode::Normal,
                if config.rope_enabled {
                    RotaryPattern::EveryLayer
                } else {
                    RotaryPattern::Disabled
                },
            ),
            SerialFamily::MiniCPM => (
                NormKind::Rms,
                FfnKind::SwiGlu,
                RopeExtMode::Normal,
                RotaryPattern::EveryLayer,
            ),
            SerialFamily::Arcee => (
                NormKind::Rms,
                FfnKind::ReluSquared,
                RopeExtMode::Normal,
                RotaryPattern::EveryLayer,
            ),
            SerialFamily::Orion => (
                NormKind::Affine,
                FfnKind::SwiGlu,
                RopeExtMode::NeoX,
                RotaryPattern::EveryLayer,
            ),
            SerialFamily::CodeShell => (
                NormKind::Affine,
                FfnKind::Gelu,
                RopeExtMode::NeoX,
                RotaryPattern::EveryLayer,
            ),
        };
        let active = |scale: f32| (scale != 0.0).then_some(scale);
        Ok(Self {
            norm,
            ffn,
            rotary_mode,
            rotary_pattern,
            attention_scale: config
                .attention_scale
                .unwrap_or((config.head_dim()? as f32).sqrt().recip()),
            embedding_scale: config.scales.and_then(|scales| active(scales.embedding)),
            residual_scale: config.scales.and_then(|scales| active(scales.residual)),
            logit_scale: config.scales.map(|scales| 1.0f32 / scales.logit),
        })
    }
    fn rotates(&self, index: usize) -> bool {
        match self.rotary_pattern {
            RotaryPattern::EveryLayer => true,
            RotaryPattern::SkipEveryFourth => index % 4 != 3,
            RotaryPattern::Disabled => false,
        }
    }
}

/// Actual norm weight ownership; an absent bias is never a synthesized ADD.
#[derive(Debug, Clone)]
pub enum SerialNorm {
    Rms { weight: Vec<f32> },
    Affine { weight: Vec<f32>, bias: Vec<f32> },
}
impl SerialNorm {
    fn validate(&self, width: usize, kind: NormKind) -> Result<()> {
        match (self, kind) {
            (Self::Rms { weight }, NormKind::Rms) => {
                math::vector(weight, width, "serial RMS weights")
            }
            (Self::Affine { weight, bias }, NormKind::Affine) => {
                math::vector(weight, width, "serial LayerNorm weights")?;
                math::vector(bias, width, "serial LayerNorm bias")
            }
            _ => Err(Error::InvalidConfig(
                "serial normalization does not match family".into(),
            )),
        }
    }
    fn apply(&self, input: &[f32], epsilon: f32) -> Result<Vec<f32>> {
        match self {
            Self::Rms { weight } => math::rms_norm(input, weight, epsilon),
            Self::Affine { weight, bias } => math::layer_norm(input, weight, bias, epsilon),
        }
    }
    fn fingerprint(&self, hash: &mut Fingerprint) {
        match self {
            Self::Rms { weight } => {
                hash.bytes(b"rms");
                hash.floats(weight);
            }
            Self::Affine { weight, bias } => {
                hash.bytes(b"affine");
                hash.floats(weight);
                hash.floats(bias);
            }
        }
    }
}

#[derive(Debug, Clone)]
pub enum SerialFfn {
    SwiGlu {
        gate: Matrix,
        up: Matrix,
        down: Matrix,
        gate_bias: Option<Vec<f32>>,
        up_bias: Option<Vec<f32>>,
        down_bias: Option<Vec<f32>>,
    },
    ReluSquared {
        up: Matrix,
        down: Matrix,
    },
    Gelu {
        up: Matrix,
        down: Matrix,
        up_bias: Vec<f32>,
        down_bias: Vec<f32>,
    },
}
impl SerialFfn {
    fn validate(&self, config: &SerialConfig, kind: FfnKind) -> Result<()> {
        let (up, down) = match (self, kind) {
            (
                Self::SwiGlu {
                    gate,
                    up,
                    down,
                    gate_bias,
                    up_bias,
                    down_bias,
                },
                FfnKind::SwiGlu,
            ) => {
                gate.shape(config.feed_forward, config.width, "serial FFN gate")?;
                if !config.family.has_architectural_scales()
                    && (gate_bias.is_some() || up_bias.is_some() || down_bias.is_some())
                {
                    return Err(Error::InvalidConfig(format!(
                        "{} does not create FFN biases",
                        config.family.name(),
                    )));
                }
                math::optional_bias(gate_bias, config.feed_forward, "serial FFN gate bias")?;
                math::optional_bias(up_bias, config.feed_forward, "serial FFN up bias")?;
                math::optional_bias(down_bias, config.width, "serial FFN down bias")?;
                (up, down)
            }
            (Self::ReluSquared { up, down }, FfnKind::ReluSquared) => (up, down),
            (
                Self::Gelu {
                    up,
                    down,
                    up_bias,
                    down_bias,
                },
                FfnKind::Gelu,
            ) => {
                math::vector(up_bias, config.feed_forward, "CodeShell FFN up bias")?;
                math::vector(down_bias, config.width, "CodeShell FFN down bias")?;
                (up, down)
            }
            _ => {
                return Err(Error::InvalidConfig(
                    "serial FFN does not match family".into(),
                ));
            }
        };
        up.shape(config.feed_forward, config.width, "serial FFN up")?;
        down.shape(config.width, config.feed_forward, "serial FFN down")
    }
    fn apply(&self, index: usize, input: &[f32], adapters: &AdapterSet) -> Result<Vec<f32>> {
        let up_name = format!("blk.{index}.ffn_up.weight");
        let down_name = format!("blk.{index}.ffn_down.weight");
        match self {
            Self::SwiGlu {
                gate,
                up,
                down,
                gate_bias,
                up_bias,
                down_bias,
            } => {
                // build_ffn constructs up first, then the parallel gate. Its
                // split SwiGLU activates gate and multiplies by the up row.
                let mut up = adapters.multiply(&up_name, up, input)?;
                math::bias(&mut up, up_bias);
                let mut gate =
                    adapters.multiply(&format!("blk.{index}.ffn_gate.weight"), gate, input)?;
                math::bias(&mut gate, gate_bias);
                math::native_rows::silu_f32_in_place(&mut gate);
                for (value, up) in gate.iter_mut().zip(up) {
                    *value *= up;
                }
                let mut output = adapters.multiply(&down_name, down, &gate)?;
                math::bias(&mut output, down_bias);
                math::finite(&output, "serial SwiGLU output")?;
                Ok(output)
            }
            Self::ReluSquared { up, down } => {
                let up = adapters.multiply(&up_name, up, input)?;
                let activated = relu_squared(&up)?;
                adapters.multiply(&down_name, down, &activated)
            }
            Self::Gelu {
                up,
                down,
                up_bias,
                down_bias,
            } => {
                let mut up = adapters.multiply(&up_name, up, input)?;
                math::add(&mut up, up_bias);
                up.iter_mut().for_each(|value| *value = math::gelu(*value));
                let mut output = adapters.multiply(&down_name, down, &up)?;
                math::add(&mut output, down_bias);
                math::finite(&output, "CodeShell GELU output")?;
                Ok(output)
            }
        }
    }
    fn weight(&self, field: &str) -> Option<&Matrix> {
        match (self, field) {
            (Self::SwiGlu { gate, .. }, "ffn_gate.weight") => Some(gate),
            (
                Self::SwiGlu { up, .. } | Self::ReluSquared { up, .. } | Self::Gelu { up, .. },
                "ffn_up.weight",
            ) => Some(up),
            (
                Self::SwiGlu { down, .. }
                | Self::ReluSquared { down, .. }
                | Self::Gelu { down, .. },
                "ffn_down.weight",
            ) => Some(down),
            _ => None,
        }
    }
    fn fingerprint(&self, hash: &mut Fingerprint) -> Result<()> {
        match self {
            Self::SwiGlu {
                gate,
                up,
                down,
                gate_bias,
                up_bias,
                down_bias,
            } => {
                hash.bytes(b"swiglu-parallel");
                hash.try_matrix(gate)?;
                hash.try_matrix(up)?;
                hash.try_matrix(down)?;
                optional_floats(hash, gate_bias.as_deref());
                optional_floats(hash, up_bias.as_deref());
                optional_floats(hash, down_bias.as_deref());
            }
            Self::ReluSquared { up, down } => {
                hash.bytes(b"relu-square-sequential");
                hash.try_matrix(up)?;
                hash.try_matrix(down)?;
            }
            Self::Gelu {
                up,
                down,
                up_bias,
                down_bias,
            } => {
                hash.bytes(b"gelu-table-sequential");
                hash.try_matrix(up)?;
                hash.try_matrix(down)?;
                hash.floats(up_bias);
                hash.floats(down_bias);
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct SerialLayer {
    pub attention_norm: SerialNorm,
    pub qkv: PhiQkv,
    pub attention_output: Matrix,
    pub attention_output_bias: Option<Vec<f32>>,
    pub feed_forward_norm: SerialNorm,
    pub feed_forward: SerialFfn,
}
impl SerialLayer {
    fn validate(
        &self,
        config: &SerialConfig,
        projection: &PhiConfig,
        policy: &SerialPolicy,
    ) -> Result<()> {
        self.attention_norm.validate(config.width, policy.norm)?;
        self.feed_forward_norm.validate(config.width, policy.norm)?;
        self.qkv.validate(projection)?;
        self.attention_output
            .shape(config.width, config.width, "serial attention output")?;
        match config.family {
            SerialFamily::CodeShell if self.attention_output_bias.is_none() => {
                return Err(Error::InvalidConfig(
                    "CodeShell requires attention output bias".into(),
                ));
            }
            SerialFamily::CodeShell | SerialFamily::Granite | SerialFamily::MiniCPM => {}
            _ if self.attention_output_bias.is_some() => {
                return Err(Error::InvalidConfig(format!(
                    "{} does not create attention output bias",
                    config.family.name(),
                )));
            }
            _ => {}
        }
        math::optional_bias(
            &self.attention_output_bias,
            config.width,
            "serial attention output bias",
        )?;
        self.feed_forward.validate(config, policy.ffn)
    }
}

/// A tied vocabulary has one physical matrix and preserves its original name.
#[derive(Debug, Clone)]
pub enum SerialVocabulary {
    Independent {
        token_embedding: Matrix,
        output: Matrix,
    },
    OutputFromEmbedding {
        token_embedding: Matrix,
    },
    EmbeddingFromOutput {
        output: Matrix,
    },
}
impl SerialVocabulary {
    fn validate(&self, config: &SerialConfig) -> Result<()> {
        let allowed = matches!(
            (config.family, self),
            (_, Self::Independent { .. })
                | (SerialFamily::CodeShell, Self::EmbeddingFromOutput { .. })
                | (
                    SerialFamily::Exaone
                        | SerialFamily::SmolLM3
                        | SerialFamily::Granite
                        | SerialFamily::MiniCPM
                        | SerialFamily::Arcee,
                    Self::OutputFromEmbedding { .. },
                )
        );
        if !allowed {
            return Err(Error::InvalidConfig(format!(
                "{} vocabulary tie direction does not match the source loader",
                config.family.name(),
            )));
        }
        self.embedding()
            .shape(config.vocabulary, config.width, "serial token embedding")?;
        self.output()
            .shape(config.vocabulary, config.width, "serial output")
    }
    fn embedding(&self) -> &Matrix {
        match self {
            Self::Independent {
                token_embedding, ..
            }
            | Self::OutputFromEmbedding { token_embedding } => token_embedding,
            Self::EmbeddingFromOutput { output } => output,
        }
    }
    fn output(&self) -> &Matrix {
        match self {
            Self::Independent { output, .. } | Self::EmbeddingFromOutput { output } => output,
            Self::OutputFromEmbedding { token_embedding } => token_embedding,
        }
    }
    fn output_name(&self) -> &'static str {
        match self {
            Self::OutputFromEmbedding { .. } => "token_embd.weight",
            _ => "output.weight",
        }
    }
    fn tied(&self) -> bool {
        !matches!(self, Self::Independent { .. })
    }
    fn weight(&self, name: &str) -> Option<&Matrix> {
        match (self, name) {
            (
                Self::Independent {
                    token_embedding, ..
                }
                | Self::OutputFromEmbedding { token_embedding },
                "token_embd.weight",
            ) => Some(token_embedding),
            (
                Self::Independent { output, .. } | Self::EmbeddingFromOutput { output },
                "output.weight",
            ) => Some(output),
            _ => None,
        }
    }
    fn fingerprint(&self, hash: &mut Fingerprint) -> Result<()> {
        match self {
            Self::Independent {
                token_embedding,
                output,
            } => {
                hash.bytes(b"independent:token_embd.weight");
                hash.try_matrix(token_embedding)?;
                hash.bytes(b"output.weight");
                hash.try_matrix(output)?;
            }
            Self::OutputFromEmbedding { token_embedding } => {
                hash.bytes(b"output-from:token_embd.weight");
                hash.try_matrix(token_embedding)?;
            }
            Self::EmbeddingFromOutput { output } => {
                hash.bytes(b"embedding-from:output.weight");
                hash.try_matrix(output)?;
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct SerialWeights {
    pub vocabulary: SerialVocabulary,
    pub layers: Vec<SerialLayer>,
    pub output_norm: SerialNorm,
    /// Shared original `rope_freqs.weight`; never copied into each layer.
    pub rope_factors: Option<Vec<f32>>,
}

#[derive(Debug, Clone)]
pub struct SerialModel {
    config: SerialConfig,
    weights: SerialWeights,
    policy: SerialPolicy,
    projection: PhiConfig,
    fingerprint: u64,
}
impl SerialModel {
    pub fn new(config: SerialConfig, weights: SerialWeights) -> Result<Self> {
        config.validate()?;
        check_positive(&[("serial layers", weights.layers.len())])?;
        weights.vocabulary.validate(&config)?;
        let policy = SerialPolicy::resolve(&config)?;
        let projection = config.projection_config();
        weights.output_norm.validate(config.width, policy.norm)?;
        if let Some(factors) = &weights.rope_factors {
            if !config.family.permits_factors() {
                return Err(Error::InvalidConfig(format!(
                    "{} does not create rotary factor tensors",
                    config.family.name(),
                )));
            }
            math::vector(factors, config.rope.dimensions / 2, "serial rotary factors")?;
            if factors.contains(&0.0) {
                return Err(Error::InvalidConfig(
                    "serial rotary factors must be nonzero".into(),
                ));
            }
        }
        for layer in &weights.layers {
            layer.validate(&config, &projection, &policy)?;
        }
        let mut model = Self {
            config,
            weights,
            policy,
            projection,
            fingerprint: 0,
        };
        model.fingerprint = model.calculate_fingerprint()?;
        Ok(model)
    }
    pub fn config(&self) -> &SerialConfig {
        &self.config
    }
    pub fn weights(&self) -> &SerialWeights {
        &self.weights
    }
    pub fn family(&self) -> SerialFamily {
        self.config.family
    }
    pub fn layer_count(&self) -> usize {
        self.weights.layers.len()
    }
    pub fn fingerprint(&self) -> u64 {
        self.fingerprint
    }
    pub fn weight(&self, name: &str) -> Option<&Matrix> {
        if matches!(name, "token_embd.weight" | "output.weight") {
            return self.weights.vocabulary.weight(name);
        }
        let (index, field) = name.strip_prefix("blk.")?.split_once('.')?;
        let parsed = index.parse::<usize>().ok()?;
        if parsed.to_string() != index {
            return None;
        }
        let layer = self.weights.layers.get(parsed)?;
        layer
            .qkv
            .weight(field)
            .or_else(|| {
                if field == "attn_output.weight" {
                    Some(&layer.attention_output)
                } else {
                    None
                }
            })
            .or_else(|| layer.feed_forward.weight(field))
    }
    pub(crate) fn validate_lora_target(&self, target: &str) -> Result<()> {
        if self.weights.vocabulary.tied() && matches!(target, "token_embd.weight" | "output.weight")
        {
            return Err(Error::InvalidAdapter(
                "serial tied vocabulary LoRA requires separately captured source-specific layouts"
                    .into(),
            ));
        }
        Ok(())
    }
    pub(crate) fn embedding(&self, token: u32) -> Result<Vec<f32>> {
        if token as usize >= self.config.vocabulary {
            return Err(Error::InvalidToken {
                token,
                vocabulary: self.config.vocabulary,
            });
        }
        self.weights
            .vocabulary
            .embedding()
            .row_owned(token as usize)
    }
    pub(crate) fn step(
        &self,
        mut hidden: Vec<f32>,
        position: usize,
        cache: &mut [KvLayer],
        adapters: &AdapterSet,
        cancel: &mut impl FnMut() -> bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        crate::phi::check_step(
            &self.projection,
            self.layer_count(),
            &hidden,
            position,
            cache,
        )?;
        // Context already applied token embedding LoRA. The source dense
        // embedding SCALE also applies to caller-supplied raw embeddings.
        scale(&mut hidden, self.policy.embedding_scale);
        math::finite(&hidden, "serial scaled input")?;
        let c = &self.config;
        let head = c.head_dim()?;
        for (index, kv) in cache.iter_mut().enumerate() {
            if cancel() {
                return Err(Error::Cancelled);
            }
            let projected = self.project_layer(index, &hidden, position, adapters)?;
            // Context preflights and owns capacities for the complete batch.
            // Any later error drops that staged state without publishing it.
            kv.keys.extend(projected.key);
            kv.values.extend(projected.value);
            let attention = math::attention(
                &projected.query,
                &kv.keys,
                &kv.values,
                c.heads,
                c.kv_heads,
                head,
                self.policy.attention_scale,
            )?;
            hidden = self.finish_layer(index, hidden, &attention, adapters)?;
        }
        if cancel() {
            return Err(Error::Cancelled);
        }
        self.finish_hidden(&hidden, adapters)
    }
    pub(crate) fn project_layer(
        &self,
        index: usize,
        hidden: &[f32],
        position: usize,
        adapters: &AdapterSet,
    ) -> Result<LayerProjection> {
        let layer =
            self.weights.layers.get(index).ok_or_else(|| {
                Error::InvalidState("serial projection layer outside model".into())
            })?;
        let norm = layer
            .attention_norm
            .apply(hidden, self.config.norm_epsilon)?;
        let (query, key, value) = layer
            .qkv
            .project(&self.projection, index, &norm, adapters)?;
        let query = self.rotary_projection(index, &query, position)?;
        let key = self.rotary_projection(index, &key, position)?;
        Ok(LayerProjection { query, key, value })
    }
    /// The actual maintained adapter used by both Q and K. Original helper
    /// fixtures must call this method, not a parallel test-only rotary formula.
    pub(crate) fn rotary_projection(
        &self,
        index: usize,
        values: &[f32],
        position: usize,
    ) -> Result<Vec<f32>> {
        if index >= self.layer_count() {
            return Err(Error::InvalidState(
                "serial rotary layer outside model".into(),
            ));
        }
        let head = self.config.head_dim()?;
        if values.is_empty() || !values.len().is_multiple_of(head) {
            return Err(Error::Shape(
                "serial rotary row does not contain complete heads".into(),
            ));
        }
        math::finite(values, "serial rotary input")?;
        let position = i32::try_from(position)
            .map_err(|_| Error::InvalidState("serial rotary position exceeds i32".into()))?;
        if !self.policy.rotates(index) {
            return copy_row(values);
        }
        let mut graph = Graph::new();
        let input = graph.input(
            Tensor::from_f32([head, values.len() / head, 1, 1], values).map_err(tensor_error)?,
        );
        let positions =
            graph.input(Tensor::from_i32([1, 1, 1, 1], &[position]).map_err(tensor_error)?);
        let options = self.config.rope.options(self.policy.rotary_mode);
        let output = if let Some(factors) = &self.weights.rope_factors {
            let factors = graph
                .input(Tensor::from_f32([factors.len(), 1, 1, 1], factors).map_err(tensor_error)?);
            graph.op(
                Op::RopeExt {
                    options,
                    with_factors: true,
                },
                &[input, positions, factors],
            )
        } else {
            graph.op(
                Op::RopeExt {
                    options,
                    with_factors: false,
                },
                &[input, positions],
            )
        }
        .map_err(tensor_error)?;
        let values = graph
            .evaluate(output)
            .map_err(tensor_error)?
            .to_f32()
            .map_err(tensor_error)?;
        math::finite(&values, "serial rotary output")?;
        Ok(values)
    }
    fn finish_layer(
        &self,
        index: usize,
        hidden: Vec<f32>,
        attention: &[f32],
        adapters: &AdapterSet,
    ) -> Result<Vec<f32>> {
        let layer = self
            .weights
            .layers
            .get(index)
            .ok_or_else(|| Error::InvalidState("serial finish layer outside model".into()))?;
        let mut branch = adapters.multiply(
            &format!("blk.{index}.attn_output.weight"),
            &layer.attention_output,
            attention,
        )?;
        math::bias(&mut branch, &layer.attention_output_bias);
        scale(&mut branch, self.policy.residual_scale);
        // Preserve source operand order: branch + saved input at both sites.
        math::add(&mut branch, &hidden);
        math::finite(&branch, "serial attention residual")?;
        let ffn_input = branch;
        let normalized = layer
            .feed_forward_norm
            .apply(&ffn_input, self.config.norm_epsilon)?;
        let mut output = layer.feed_forward.apply(index, &normalized, adapters)?;
        scale(&mut output, self.policy.residual_scale);
        math::add(&mut output, &ffn_input);
        adapters.control(index, &mut output);
        math::finite(&output, "serial layer output")?;
        Ok(output)
    }
    fn finish_hidden(&self, hidden: &[f32], adapters: &AdapterSet) -> Result<(Vec<f32>, Vec<f32>)> {
        let embedding = self
            .weights
            .output_norm
            .apply(hidden, self.config.norm_epsilon)?;
        let vocabulary = &self.weights.vocabulary;
        let mut logits =
            adapters.multiply(vocabulary.output_name(), vocabulary.output(), &embedding)?;
        // A separate F32-rounded reciprocal multiply after the output matrix.
        scale(&mut logits, self.policy.logit_scale);
        math::finite(&logits, "serial logits")?;
        Ok((embedding, logits))
    }
    fn calculate_fingerprint(&self) -> Result<u64> {
        let c = &self.config;
        let mut hash = Fingerprint::new();
        hash.bytes(b"serial-nine-family-v1");
        hash.usize(c.family.architecture_index());
        hash.bytes(c.family.name().as_bytes());
        self.projection.fingerprint(&mut hash);
        hash.usize(self.layer_count());
        hash.usize(usize::from(c.rope_enabled));
        optional_float(&mut hash, c.attention_scale);
        hash.usize(usize::from(c.scales.is_some()));
        if let Some(scales) = c.scales {
            hash.floats(&[scales.embedding, scales.residual, scales.logit]);
        }
        hash.usize(self.policy.norm as usize);
        hash.usize(self.policy.ffn as usize);
        hash.usize(self.policy.rotary_mode as usize);
        hash.usize(self.policy.rotary_pattern as usize);
        hash.floats(&[self.policy.attention_scale]);
        optional_float(&mut hash, self.policy.embedding_scale);
        optional_float(&mut hash, self.policy.residual_scale);
        optional_float(&mut hash, self.policy.logit_scale);
        self.weights.vocabulary.fingerprint(&mut hash)?;
        self.weights.output_norm.fingerprint(&mut hash);
        hash.bytes(b"rope_freqs.weight");
        optional_floats(&mut hash, self.weights.rope_factors.as_deref());
        for (index, layer) in self.weights.layers.iter().enumerate() {
            hash.usize(index);
            hash.usize(usize::from(self.policy.rotates(index)));
            layer.attention_norm.fingerprint(&mut hash);
            qkv_fingerprint(&layer.qkv, &mut hash)?;
            hash.bytes(b"attn_output.weight");
            hash.try_matrix(&layer.attention_output)?;
            optional_floats(&mut hash, layer.attention_output_bias.as_deref());
            layer.feed_forward_norm.fingerprint(&mut hash);
            layer.feed_forward.fingerprint(&mut hash)?;
        }
        Ok(hash.finish())
    }
}

fn scale(values: &mut [f32], factor: Option<f32>) {
    if let Some(factor) = factor {
        for value in values {
            *value *= factor;
        }
    }
}
fn copy_row(values: &[f32]) -> Result<Vec<f32>> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(values.len())
        .map_err(|_| Error::InvalidState("serial row allocation failed".into()))?;
    result.extend_from_slice(values);
    Ok(result)
}
fn relu_squared(values: &[f32]) -> Result<Vec<f32>> {
    // The original graph has RELU followed by SQR, not a fused approximation.
    let mut graph = Graph::new();
    let input =
        graph.input(Tensor::from_f32([values.len(), 1, 1, 1], values).map_err(tensor_error)?);
    let relu = graph
        .op(Op::Unary(UnaryOp::RELU), &[input])
        .map_err(tensor_error)?;
    let square = graph.op(Op::Square, &[relu]).map_err(tensor_error)?;
    let output = graph
        .evaluate(square)
        .map_err(tensor_error)?
        .to_f32()
        .map_err(tensor_error)?;
    math::finite(&output, "Arcee ReLU-squared output")?;
    Ok(output)
}
fn tensor_error(error: TensorError) -> Error {
    match error {
        TensorError::Cancelled => Error::Cancelled,
        TensorError::Unsupported(message) => Error::Unsupported(message.into()),
        other => Error::InvalidState(format!("serial tensor graph: {other}")),
    }
}
fn optional_float(hash: &mut Fingerprint, value: Option<f32>) {
    hash.usize(usize::from(value.is_some()));
    if let Some(value) = value {
        hash.floats(&[value]);
    }
}
fn optional_floats(hash: &mut Fingerprint, values: Option<&[f32]>) {
    hash.usize(usize::from(values.is_some()));
    if let Some(values) = values {
        hash.floats(values);
    }
}
fn qkv_fingerprint(qkv: &PhiQkv, hash: &mut Fingerprint) -> Result<()> {
    // Same ownership as PhiQkv, but stream compact rows rather than filling a
    // whole decoded cache just to fingerprint a large model. Ignored partial
    // fused bias groups remain owned and participate in model/state identity.
    let biases = match qkv {
        PhiQkv::Separate {
            query,
            key,
            value,
            query_bias,
            key_bias,
            value_bias,
        } => {
            hash.bytes(b"split:attn_q.weight");
            hash.try_matrix(query)?;
            hash.bytes(b"attn_k.weight");
            hash.try_matrix(key)?;
            hash.bytes(b"attn_v.weight");
            hash.try_matrix(value)?;
            [
                None,
                query_bias.as_deref(),
                key_bias.as_deref(),
                value_bias.as_deref(),
            ]
        }
        PhiQkv::Fused {
            projection,
            bias,
            query_bias,
            key_bias,
            value_bias,
        } => {
            hash.bytes(b"fused:attn_qkv.weight");
            hash.try_matrix(projection)?;
            [
                bias.as_deref(),
                query_bias.as_deref(),
                key_bias.as_deref(),
                value_bias.as_deref(),
            ]
        }
    };
    for bias in biases {
        optional_floats(hash, bias);
    }
    Ok(())
}

#[cfg(test)]
mod tests;
