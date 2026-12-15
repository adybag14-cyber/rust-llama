//! Dense causal decoders sharing the frozen QKV, attention and FFN primitives.
//! The per-family differences are ordering and layout, not architecture aliases.
//! In particular Phi scales queries *before* the dot, StableLM can omit the
//! second normalization, OLMo 2 normalizes the projected branches, and original
//! Qwen reports twice its actual FFN intermediate width in GGUF.
use crate::{
    AdapterSet, DenseConfig, DenseQkv, Error, Fingerprint, Matrix, Result, RopeScaling,
    SlidingWindow,
    llama::KvLayer,
    math, registry,
    rope::{LayerScale, RopePlan},
};

mod position;
pub use position::{MptLayer, PositionInputs};

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Family {
    Phi2,
    Phi3,
    StarCoder2,
    StableLm,
    InternLm2,
    Qwen,
    Exaone,
    Plamo,
    SmolLm3,
    Olmo,
    Olmo2,
    Baichuan,
    Granite,
    MiniCpm,
    Mistral3,
    Orion,
    Nemotron,
    Arcee,
    MainCoder,
    SeedOss,
    Xverse,
    Falcon,
    CodeShell,
    Jais2,
    Deci,
    StarCoder,
    Refact,
    Mpt,
    Jais,
}
use Family::*;

impl Family {
    pub const ALL: [Self; 29] = [
        Phi2, Phi3, StarCoder2, StableLm, InternLm2, Qwen, Exaone, Plamo, SmolLm3, Olmo, Olmo2,
        Baichuan, Granite, MiniCpm, Mistral3, Orion, Nemotron, Arcee, MainCoder, SeedOss, Xverse,
        Falcon, CodeShell, Jais2, Deci, StarCoder, Refact, Mpt, Jais,
    ];
    pub fn name(self) -> &'static str {
        match self {
            Phi2 => "phi2",
            Phi3 => "phi3",
            StarCoder2 => "starcoder2",
            StableLm => "stablelm",
            InternLm2 => "internlm2",
            Qwen => "qwen",
            Exaone => "exaone",
            Plamo => "plamo",
            SmolLm3 => "smollm3",
            Olmo => "olmo",
            Olmo2 => "olmo2",
            Baichuan => "baichuan",
            Granite => "granite",
            MiniCpm => "minicpm",
            Mistral3 => "mistral3",
            Orion => "orion",
            Nemotron => "nemotron",
            Arcee => "arcee",
            MainCoder => "maincoder",
            SeedOss => "seed_oss",
            Xverse => "xverse",
            Falcon => "falcon",
            CodeShell => "codeshell",
            Jais2 => "jais2",
            Deci => "deci",
            StarCoder => "starcoder",
            Refact => "refact",
            Mpt => "mpt",
            Jais => "jais",
        }
    }
    pub fn uses_layer_norm(self) -> bool {
        matches!(
            self,
            Phi2 | StarCoder2
                | StableLm
                | Olmo
                | Orion
                | Nemotron
                | Falcon
                | CodeShell
                | Jais2
                | StarCoder
                | Mpt
                | Jais
        )
    }
    pub fn gelu(self) -> bool {
        matches!(
            self,
            Phi2 | StarCoder2 | CodeShell | Falcon | StarCoder | Mpt
        )
    }
    /// Mandatory output-projection and feed-forward biases. This cannot be
    /// inferred from the FFN activation (Falcon and Jais2 are opposites).
    pub fn requires_bias(self) -> bool {
        matches!(
            self,
            Phi2 | StarCoder2 | CodeShell | Jais2 | StarCoder | Jais
        )
    }
    pub fn can_tie(self) -> bool {
        matches!(
            self,
            Phi3 | StarCoder2
                | StarCoder
                | Mpt
                | Refact
                | Falcon
                | CodeShell
                | Jais2
                | Deci
                | Exaone
                | SmolLm3
                | Olmo
                | Granite
                | MiniCpm
                | Mistral3
                | Arcee
                | MainCoder
                | SeedOss
        )
    }
    pub fn gated(self) -> bool {
        !self.gelu() && !self.relu_squared() && self != Phi3
    }
    pub fn partial_rope(self) -> bool {
        matches!(self, Phi2 | Phi3 | StableLm | Nemotron)
    }
    pub fn single_norm(self) -> bool {
        matches!(self, Phi2 | Plamo)
    }
    pub fn variable_head_width(self) -> bool {
        matches!(
            self,
            Granite
                | MiniCpm
                | Mistral3
                | Arcee
                | MainCoder
                | SeedOss
                | Nemotron
                | Deci
                | Jais2
                | Refact
        )
    }
    pub fn optional_bias(self) -> bool {
        matches!(self, Granite | MiniCpm | Mistral3 | Nemotron | Deci | Mpt)
    }
    pub fn frequency_factors(self) -> bool {
        matches!(self, Exaone | Granite | MiniCpm | Mistral3 | Arcee | Deci)
    }
    fn relu_squared(self) -> bool {
        matches!(self, Nemotron | Arcee | Jais2)
    }
    pub fn uses_rotary_layout(self) -> bool {
        !matches!(self, StarCoder | Mpt | Refact | Jais)
    }
    /// Equivalent of llama_model_rope_type for this dense family.
    /// This classifies the layout, even when the graph disables rotation.
    pub fn rope_type(self) -> i32 {
        if !self.uses_rotary_layout() {
            -1
        } else if self.adjacent() {
            0
        } else {
            2
        }
    }

    pub(crate) fn adjacent(self) -> bool {
        matches!(
            self,
            InternLm2
                | SmolLm3
                | Olmo
                | Baichuan
                | Granite
                | MiniCpm
                | Mistral3
                | Arcee
                | MainCoder
                | Xverse
                | Deci
        )
    }
}

/// Additional graph inputs for scaled dense decoders. None preserves the
/// source architecture's default; zero is an explicit no-scaling override
/// for embedding/residual and selects head_dim^-0.5 for attention.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Modifiers {
    pub embedding_scale: Option<f32>,
    pub residual_scale: Option<f32>,
    pub logit_divisor: Option<f32>,
    pub attention_scale: Option<f32>,
    pub disable_rotary: bool,
    pub temperature_scale: Option<f32>,
    pub yarn_log_multiplier: Option<f32>,
    pub gate_biases: Vec<Option<Vec<f32>>>,
}

#[derive(Clone, Debug, Default)]
struct Resolved {
    embedding: f32,
    residual: f32,
    logit_multiplier: f32,
    attention: f32,
    rotate: bool,
    temperature: Option<(f32, usize)>,
    gate_biases: Vec<Option<Vec<f32>>>,
}

impl Modifiers {
    fn resolve(
        self,
        family: Family,
        c: &DenseConfig,
        layers: usize,
        original: usize,
    ) -> Result<Resolved> {
        if family == Jais
            && (self.gate_biases.len() != layers || self.gate_biases.iter().any(Option::is_none))
        {
            return Err(Error::Shape(
                "Jais requires a gate bias on every block".into(),
            ));
        }
        let legacy = family == MiniCpm;
        let scaled = legacy || family == Granite;
        if (!scaled
            && (self.embedding_scale.is_some()
                || self.residual_scale.is_some()
                || self.logit_divisor.is_some()))
            || (family != Granite && (self.attention_scale.is_some() || self.disable_rotary))
            || (family != Mistral3
                && (self.temperature_scale.is_some() || self.yarn_log_multiplier.is_some()))
            || self
                .yarn_log_multiplier
                .is_some_and(|m| !m.is_finite() || m < 0.)
            || (!self.gate_biases.is_empty()
                && (!matches!(family, Granite | MiniCpm | Mistral3 | Deci | Jais)
                    || self.gate_biases.len() != layers))
        {
            return Err(Error::InvalidConfig(
                "decoder modifiers do not match family or layer count".into(),
            ));
        }
        for gate in &self.gate_biases {
            math::optional_bias(gate, c.feed_forward, "gate bias")?;
        }
        let embedding = self
            .embedding_scale
            .unwrap_or(if legacy { 12.0 } else { 0.0 });
        let residual = self.residual_scale.unwrap_or(if legacy {
            1.4 / (layers as f32).sqrt()
        } else {
            0.0
        });
        let divisor = match self.logit_divisor {
            Some(v) => v,
            None if legacy => 256.0 / c.width as f32,
            None if family == Granite => {
                return Err(Error::InvalidConfig("Granite requires logit_scale".into()));
            }
            None => 1.0,
        };
        let attention = if family == Jais {
            // Original Jais divides by the head dimension, NOT its square root.
            (c.head_dim as f32).recip()
        } else {
            self.attention_scale
                .filter(|&x| x != 0.0)
                .unwrap_or_else(|| (c.head_dim as f32).sqrt().recip())
        };
        let temp = self.temperature_scale.unwrap_or_default();
        if ![
            embedding,
            residual,
            divisor,
            divisor.recip(),
            attention,
            temp,
        ]
        .into_iter()
        .all(f32::is_finite)
            || (temp != 0.0 && original == 0)
        {
            return Err(Error::InvalidConfig(
                "nonfinite graph multiplier or invalid denominator".into(),
            ));
        }
        Ok(Resolved {
            embedding,
            residual,
            logit_multiplier: divisor.recip(),
            attention,
            rotate: !self.disable_rotary,
            temperature: (temp != 0.0).then_some((temp, original)),
            gate_biases: self.gate_biases,
        })
    }
}

impl Resolved {
    fn fingerprint(&self, h: &mut Fingerprint) {
        h.bytes(b"scaled-decoder-v1");
        h.floats(&[
            self.embedding,
            self.residual,
            self.logit_multiplier,
            self.attention,
        ]);
        h.usize(usize::from(self.rotate));
        let (scale, period) = self.temperature.unwrap_or_default();
        h.floats(&[scale]);
        h.usize(period);
        h.usize(self.gate_biases.len());
        for layer in &self.gate_biases {
            h.usize(usize::from(layer.is_some()));
            if let Some(bias) = layer {
                h.floats(bias);
            }
        }
    }
    fn gate_bias(&self, index: usize) -> Option<&[f32]> {
        self.gate_biases.get(index).and_then(Option::as_deref)
    }
}

fn scale_branch(values: &mut [f32], factor: f32) {
    if factor != 0.0 {
        for value in values {
            *value *= factor;
        }
    }
}

#[derive(Clone, Debug)]
pub struct Policy {
    pub family: Family,
    pub rotary_dimensions: usize,
    pub clamp_qkv: Option<f32>,
    pub sliding: Option<SlidingWindow>,
}

#[derive(Clone, Debug)]
pub enum Norm {
    Rms(Vec<f32>),
    Layer { weight: Vec<f32>, bias: Vec<f32> },
    Unweighted,
}

impl Norm {
    fn validate(&self, kind: Family, width: usize) -> Result<()> {
        match self {
            Self::Rms(w) if !kind.uses_layer_norm() => math::vector(w, width, "RMS scale"),
            Self::Layer { weight, bias } if kind.uses_layer_norm() && kind != Olmo => {
                math::vector(weight, width, "normalization scale")?;
                math::vector(bias, width, "normalization bias")
            }
            Self::Unweighted if kind == Olmo => Ok(()),
            _ => Err(Error::InvalidConfig("normalization family mismatch".into())),
        }
    }
    fn apply(&self, input: &[f32], epsilon: f32) -> Result<Vec<f32>> {
        match self {
            Self::Rms(w) => math::rms_norm(input, w, epsilon),
            Self::Layer { weight, bias } => math::layer_norm(input, weight, bias, epsilon),
            Self::Unweighted => math::layer_norm_bare(input, epsilon),
        }
    }
    fn hash(&self, h: &mut Fingerprint) {
        match self {
            Self::Rms(w) => {
                h.bytes(b"rms");
                h.floats(w);
            }
            Self::Layer { weight, bias } => {
                h.bytes(b"layer");
                h.floats(weight);
                h.floats(bias);
            }
            Self::Unweighted => h.bytes(b"bare"),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Linear {
    pub weight: Matrix,
    pub bias: Option<Vec<f32>>,
}
impl Linear {
    fn validate(&self, rows: usize, cols: usize, biased: bool) -> Result<()> {
        self.weight.shape(rows, cols, "decoder projection")?;
        if biased != self.bias.is_some() {
            return Err(Error::Shape("incorrect projection bias".into()));
        }
        math::optional_bias(&self.bias, rows, "decoder bias")
    }
    fn apply(&self, a: &AdapterSet, name: &str, input: &[f32]) -> Result<Vec<f32>> {
        let mut result = a.multiply(name, &self.weight, input)?;
        math::bias(&mut result, &self.bias);
        Ok(result)
    }
    fn hash(&self, h: &mut Fingerprint) {
        h.matrix(&self.weight);
        h.usize(self.bias.is_some() as usize);
        if let Some(b) = &self.bias {
            h.floats(b);
        }
    }
}

#[derive(Clone, Debug)]
pub struct Block {
    pub attention_norm: Norm,
    pub qkv: DenseQkv,
    pub query_norm: Option<Vec<f32>>,
    pub key_norm: Option<Vec<f32>>,
    pub attention_output: Linear,
    pub ffn_norm: Option<Norm>,
    pub gate: Option<Matrix>,
    pub up: Linear,
    pub down: Linear,
}
impl Block {
    fn validate(&self, c: &DenseConfig, kind: Family) -> Result<()> {
        self.attention_norm.validate(kind, c.width)?;
        self.qkv.validate(c)?;
        if kind == Falcon
            && !matches!(
                self.qkv,
                DenseQkv::Fused {
                    bias: None,
                    query_bias: None,
                    key_bias: None,
                    value_bias: None,
                    ..
                }
            )
        {
            return Err(Error::Shape("Falcon requires bias-free fused QKV".into()));
        }
        if matches!(kind, Mpt | StarCoder | Jais)
            && !matches!(&self.qkv, DenseQkv::Fused { bias, query_bias: None, key_bias: None, value_bias: None, .. } if kind == Mpt || bias.is_some())
        {
            return Err(Error::Shape("incorrect fused QKV or bias layout".into()));
        }
        if kind == Qwen && !matches!(self.qkv, DenseQkv::Fused { bias: Some(_), .. }) {
            return Err(Error::Shape(
                "original Qwen requires a biased fused QKV".into(),
            ));
        }
        for (weights, width) in [(&self.query_norm, c.width), (&self.key_norm, c.kv_width()?)] {
            match weights {
                Some(w) if kind == MainCoder => {
                    math::vector(w, c.head_dim, "post-rotary query/key normalization")?;
                }
                Some(w) if matches!(kind, StableLm | Olmo2) => {
                    math::vector(w, width, "query/key normalization")?
                }
                None if !matches!(kind, Olmo2 | MainCoder) => {}
                _ => return Err(Error::Shape("incorrect query/key normalization".into())),
            }
        }
        // MainCoder shifts reuse the cached (post-normalization) K.
        // Singular gains cannot be undone around that rotation.
        if kind == MainCoder
            && self
                .key_norm
                .as_ref()
                .is_some_and(|w| w.iter().any(|gain| !gain.recip().is_finite()))
        {
            return Err(Error::InvalidConfig(
                "non-invertible post-rotary K gain".into(),
            ));
        }
        let biased = |linear: &Linear| {
            kind.requires_bias() || (kind.optional_bias() && linear.bias.is_some())
        };
        self.attention_output.validate(
            c.width,
            c.query_width()?,
            biased(&self.attention_output),
        )?;
        match &self.ffn_norm {
            Some(norm) if !kind.single_norm() => norm.validate(kind, c.width)?,
            None if kind.single_norm() || matches!(kind, StableLm | Falcon) => {}
            _ => {
                return Err(Error::InvalidConfig(
                    "incorrect FFN normalization policy".into(),
                ));
            }
        }
        if self.gate.is_some() != kind.gated() {
            return Err(Error::Shape("incorrect FFN gate".into()));
        }
        if let Some(gate) = &self.gate {
            gate.shape(c.feed_forward, c.width, "gate")?;
        }
        let up = if kind == Phi3 {
            c.feed_forward
                .checked_mul(2)
                .ok_or_else(|| Error::Shape("Phi-3 FFN width overflow".into()))?
        } else {
            c.feed_forward
        };
        self.up.validate(up, c.width, biased(&self.up))?;
        self.down
            .validate(c.width, c.feed_forward, biased(&self.down))
    }

    fn ffn(
        &self,
        input: &[f32],
        index: usize,
        a: &AdapterSet,
        kind: Family,
        gate_bias: Option<&[f32]>,
        activation_divisors: Option<&[f32]>,
    ) -> Result<Vec<f32>> {
        let mut up = self
            .up
            .apply(a, &format!("blk.{index}.ffn_up.weight"), input)?;
        if kind.gelu() {
            for x in &mut up {
                *x = math::gelu(*x);
            }
            if let Some(divisors) = activation_divisors {
                for (x, divisor) in up.iter_mut().zip(divisors) {
                    *x /= *divisor;
                }
            }
        } else if kind.relu_squared() {
            for x in &mut up {
                let active = x.max(0.0);
                *x = active * active;
            }
        } else {
            let mut gate = if let Some(projection) = &self.gate {
                a.multiply(&format!("blk.{index}.ffn_gate.weight"), projection, input)?
            } else {
                // Phi-3 stores [gate, up] as a single matrix.
                let half = up.len() / 2;
                let tail = up.split_off(half);
                std::mem::replace(&mut up, tail)
            };
            if let Some(bias) = gate_bias {
                math::add(&mut gate, bias);
            }
            math::native_rows::silu_f32_in_place(&mut gate);
            for (u, g) in up.iter_mut().zip(gate) {
                *u *= g;
            }
        }
        self.down
            .apply(a, &format!("blk.{index}.ffn_down.weight"), &up)
    }
}

#[derive(Clone, Debug)]
pub struct Weights {
    pub token_embedding: Matrix,
    pub output_norm: Norm,
    pub output: Option<Linear>,
    pub layers: Vec<Block>,
}

/// Stage trace for a projected Q/K row. This is not attention output.
/// Parameters are from the loaded model, never supplied by an oracle.
#[derive(Debug)]
pub struct RotaryProjection<'a> {
    pub values: Vec<f32>,
    pub enabled: bool,
    pub mode: i32,
    pub frequency_scale: f32,
    pub metadata_gain: f32,
    pub context_gain: f32,
    pub original_context: usize,
    pub yarn: bool,
    pub factors: &'a [f32],
}

/// Borrowed global OLMo2 rotary plan and optional sliding-layer mask.
/// These are read-only resolved settings, not alternate inference options.
#[derive(Debug)]
pub struct Olmo2Profile<'a> {
    pub sliding_window: usize,
    pub sliding_layers: &'a [bool],
    pub frequency_scale: f32,
    pub attention_factor: f32,
    pub original_context: usize,
    pub dimensions: usize,
    pub base: f32,
    pub yarn: bool,
    pub factors: &'a [f32],
}

#[derive(Clone, Debug)]
pub struct Transformer {
    config: DenseConfig,
    pub(crate) policy: Policy,
    weights: Weights,
    modifiers: Resolved,
    positions: PositionInputs,
    pub(crate) rope: RopePlan,
    pub(crate) local: Option<RopePlan>,
    // The strict executor chooses at model load. Native contexts may use a
    // different padded per-sequence length while sharing immutable weights.
    alternate: Option<(usize, bool, RopePlan)>,
    fingerprint: u64,
}

impl Transformer {
    pub fn new(
        config: DenseConfig,
        policy: Policy,
        weights: Weights,
        scaling: RopeScaling,
        factors: Vec<f32>,
    ) -> Result<Self> {
        Self::new_with_alternate(config, policy, weights, scaling, factors, None)
    }
    /// Additional Phi-3, Granite, MiniCPM or Mistral3 LongRoPE divisors: (original sequence length,
    /// alternate is the long plan, alternate per-pair frequencies).
    pub fn new_with_alternate(
        config: DenseConfig,
        policy: Policy,
        weights: Weights,
        scaling: RopeScaling,
        factors: Vec<f32>,
        alternate: Option<(usize, bool, Vec<f32>)>,
    ) -> Result<Self> {
        Self::new_with_modifiers(
            config,
            policy,
            weights,
            scaling,
            factors,
            alternate,
            Modifiers::default(),
        )
    }
    pub fn new_with_modifiers(
        config: DenseConfig,
        policy: Policy,
        weights: Weights,
        scaling: RopeScaling,
        factors: Vec<f32>,
        alternate: Option<(usize, bool, Vec<f32>)>,
        modifiers: Modifiers,
    ) -> Result<Self> {
        Self::build(
            config,
            policy,
            weights,
            scaling,
            factors,
            alternate,
            (modifiers, PositionInputs::default()),
        )
    }

    /// Non-rotary families use learned positions, ALiBi or both, never
    /// a scaled rotary plan. Existing rotary constructors remain unchanged.
    pub fn new_with_positions(
        config: DenseConfig,
        policy: Policy,
        weights: Weights,
        modifiers: Modifiers,
        positions: PositionInputs,
    ) -> Result<Self> {
        if policy.family.uses_rotary_layout() {
            return Err(Error::InvalidConfig(
                "position inputs supplied to a rotary family".into(),
            ));
        }
        Self::build(
            config,
            policy,
            weights,
            RopeScaling::default(),
            Vec::new(),
            None,
            (modifiers, positions),
        )
    }

    fn build(
        config: DenseConfig,
        policy: Policy,
        weights: Weights,
        scaling: RopeScaling,
        factors: Vec<f32>,
        alternate: Option<(usize, bool, Vec<f32>)>,
        (modifiers, positions): (Modifiers, PositionInputs),
    ) -> Result<Self> {
        config.validate()?;
        let c = &config;
        let kind = policy.family;
        let layers = weights.layers.len();
        let rot = policy.rotary_dimensions;
        if !(1..=512).contains(&layers)
            || (!kind.variable_head_width() && c.query_width()? != c.width)
            || (kind == Qwen && c.heads != c.kv_heads)
            || rot == 0
            || !rot.is_multiple_of(2)
            || rot > c.head_dim
            || (!kind.partial_rope() && rot != c.head_dim)
            || policy
                .clamp_qkv
                .is_some_and(|x| !matches!(kind, Olmo | Mpt) || !x.is_finite() || x <= 0.0)
            || (!factors.is_empty() && kind != Phi3 && !kind.frequency_factors())
        {
            return Err(Error::InvalidConfig(
                "invalid decoder or rotary layout".into(),
            ));
        }
        positions.validate(kind, c, layers)?;
        weights
            .token_embedding
            .shape(c.vocabulary, c.width, "token embedding")?;
        weights.output_norm.validate(kind, c.width)?;
        if let Some(out) = &weights.output {
            out.validate(c.vocabulary, c.width, kind == Phi2)?;
        } else if !kind.can_tie() {
            return Err(Error::Shape("missing output projection".into()));
        }
        for layer in &weights.layers {
            layer.validate(c, kind)?;
        }
        let mscale = modifiers.yarn_log_multiplier.unwrap_or_default();
        let modifiers = modifiers.resolve(
            kind,
            c,
            layers,
            scaling.original_context.unwrap_or(c.max_context),
        )?;
        let rope = scaling.plan(
            rot,
            c.rope_base,
            c.max_context,
            if kind == Olmo2 {
                LayerScale::Olmo2
            } else if kind == Mistral3 {
                LayerScale::Mistral3(mscale)
            } else {
                LayerScale::Global
            },
            factors,
        )?;
        let local = if let Some(window) = &policy.sliding {
            if kind != Olmo2 || window.local.len() != layers || window.size == 0 {
                return Err(Error::InvalidConfig("invalid OLMo 2 sliding mask".into()));
            }
            Some(RopeScaling::default().plan(
                rot,
                window.rope_base,
                c.max_context,
                LayerScale::Unity,
                Vec::new(),
            )?)
        } else {
            None
        };
        let alternate = if let Some((threshold, long, other)) = alternate {
            if !matches!(kind, Phi3 | Granite | MiniCpm | Mistral3 | Deci) || threshold == 0 {
                return Err(Error::InvalidConfig("invalid LongRoPE alternate".into()));
            }
            Some((
                threshold,
                long,
                scaling.plan(rot, c.rope_base, c.max_context, LayerScale::Global, other)?,
            ))
        } else {
            None
        };
        let mut result = Self {
            alternate,
            modifiers,
            positions,
            config,
            policy,
            weights,
            rope,
            local,
            fingerprint: 0,
        };
        result.fingerprint = result.hash();
        Ok(result)
    }
    pub(crate) fn native_rope(&self, capacity: usize) -> &RopePlan {
        if let Some((threshold, long, plan)) = &self.alternate
            && (capacity > *threshold) == *long
        {
            plan
        } else {
            &self.rope
        }
    }
    pub(crate) fn rotates(&self, index: usize) -> bool {
        match self.policy.family {
            SmolLm3 => !(index + 1).is_multiple_of(4),
            Baichuan => self.layer_count() == 32,
            Granite => self.modifiers.rotate,
            kind => kind.uses_rotary_layout(),
        }
    }
    fn rotate_row(&self, index: usize, angles: &crate::rope::Angles, row: &mut [f32]) {
        if self.rotates(index) {
            if self.policy.family.adjacent() {
                angles.adjacent(row);
            } else {
                angles.neox(row, self.config.head_dim);
            }
        }
    }

    /// Replay the rotary stage of a serial decoder on complete projected
    /// heads, without a cache or position reset. This diagnostic accepts
    /// the original signed-32-bit position domain, not a cache address.
    pub fn trace_serial_rotary(
        &self,
        index: usize,
        values: &[f32],
        position: usize,
    ) -> Result<RotaryProjection<'_>> {
        if index >= self.layer_count() {
            return Err(Error::InvalidState(
                "serial rotary layer outside model".into(),
            ));
        }
        if !matches!(
            self.policy.family,
            Xverse | InternLm2 | Exaone | SmolLm3 | Granite | MiniCpm | Arcee | Orion | CodeShell
        ) {
            return Err(Error::InvalidConfig("not a serial rotary family".into()));
        }
        let head = self.config.head_dim;
        if values.is_empty() || !values.len().is_multiple_of(head) {
            return Err(Error::Shape(
                "serial rotary projection requires complete heads".into(),
            ));
        }
        math::finite(values, "serial rotary input")?;
        let position = i32::try_from(position)
            .map_err(|_| Error::InvalidState("serial rotary position exceeds i32".into()))?;
        let plan = &self.rope;
        let mut row = values.to_vec();
        self.rotate_row(index, &plan.at(position as f32)?, &mut row);
        math::finite(&row, "serial rotary result")?;
        Ok(RotaryProjection {
            values: row,
            enabled: self.rotates(index),
            mode: self.policy.family.rope_type(),
            frequency_scale: plan.frequency_scale(),
            metadata_gain: plan.metadata_gain,
            context_gain: plan.context_magnitude,
            original_context: plan.original_context,
            yarn: plan.yarn,
            factors: plan.factors(),
        })
    }

    pub(crate) fn alibi_max(&self) -> f32 {
        match self.policy.family {
            Baichuan if self.layer_count() == 40 => 8.,
            Refact => 8.,
            _ => self.positions.max_alibi_bias,
        }
    }
    pub(crate) fn prepare_input(&self, values: &mut [f32], position: usize) -> Result<()> {
        if let Some(table) = &self.positions.embedding {
            math::add(values, &table.read_row(position)?);
            math::finite(values, "decoder positional input")?;
        }
        if self.modifiers.embedding != 0.0 {
            scale_branch(values, self.modifiers.embedding);
            math::finite(values, "decoder scaled input")?;
        }
        Ok(())
    }
    pub(crate) fn attention_scale(&self) -> f32 {
        self.modifiers.attention
    }
    pub(crate) fn key_shift_gain(&self, index: usize) -> Option<&[f32]> {
        if self.policy.family == MainCoder {
            self.weights.layers[index].key_norm.as_deref()
        } else {
            None
        }
    }
    /// Read-only learned OLMo2 scales at one layer, in the order query,
    /// key, post-attention, post-FFN, then final model output. The Q/K rows
    /// span their complete projections, not a single head. Other families
    /// and out-of-range layer indices have no entry here.
    pub fn olmo2_rms_rows(&self, index: usize) -> Option<[&[f32]; 5]> {
        if self.policy.family != Olmo2 {
            return None;
        }
        let layer = self.weights.layers.get(index)?;
        let Norm::Rms(attention) = &layer.attention_norm else {
            return None;
        };
        let Norm::Rms(ffn) = layer.ffn_norm.as_ref()? else {
            return None;
        };
        let Norm::Rms(output) = &self.weights.output_norm else {
            return None;
        };
        Some([
            layer.query_norm.as_deref()?,
            layer.key_norm.as_deref()?,
            attention,
            ffn,
            output,
        ])
    }

    /// Inspect the global rotary plan. Local-layer attention may differ.
    pub fn olmo2_profile(&self) -> Option<Olmo2Profile<'_>> {
        if self.policy.family != Olmo2 {
            return None;
        }
        let w = self.policy.sliding.as_ref();
        Some(Olmo2Profile {
            sliding_window: w.map_or(0, |v| v.size),
            sliding_layers: w.map_or(&[], |v| v.local.as_slice()),
            frequency_scale: self.rope.frequency_scale(),
            attention_factor: self.rope.metadata_gain,
            original_context: self.rope.original_context,
            dimensions: self.policy.rotary_dimensions,
            base: self.config.rope_base,
            yarn: self.rope.yarn,
            factors: self.rope.factors(),
        })
    }

    pub fn architecture(&self) -> &'static registry::Architecture {
        registry::by_name(self.policy.family.name()).expect("registered transformer family")
    }
    pub fn config(&self) -> &DenseConfig {
        &self.config
    }
    pub fn layer_count(&self) -> usize {
        self.weights.layers.len()
    }
    pub fn fingerprint(&self) -> u64 {
        self.fingerprint
    }
    pub fn weight(&self, name: &str) -> Option<&Matrix> {
        match name {
            "token_embd.weight" => return Some(&self.weights.token_embedding),
            "position_embd.weight" => return self.positions.embedding.as_ref(),
            "output.weight" => {
                return Some(
                    self.weights
                        .output
                        .as_ref()
                        .map_or(&self.weights.token_embedding, |o| &o.weight),
                );
            }
            _ => {}
        }
        let (index, field) = name.strip_prefix("blk.")?.split_once('.')?;
        let parsed = index.parse::<usize>().ok()?;
        if parsed.to_string() != index {
            return None;
        }
        let layer = self.weights.layers.get(parsed)?;
        layer.qkv.weight(field).or(match field {
            "attn_output.weight" => Some(&layer.attention_output.weight),
            "ffn_gate.weight" => layer.gate.as_ref(),
            "ffn_up.weight" => Some(&layer.up.weight),
            "ffn_down.weight" => Some(&layer.down.weight),
            _ => None,
        })
    }
    pub(crate) fn embedding(&self, token: u32) -> Result<Vec<f32>> {
        if token as usize >= self.config.vocabulary {
            return Err(Error::InvalidToken {
                token,
                vocabulary: self.config.vocabulary,
            });
        }
        self.weights.token_embedding.read_row(token as usize)
    }

    fn hash(&self) -> u64 {
        let mut h = Fingerprint::new();
        let c = &self.config;
        h.bytes(b"dense-decoder-v1");
        h.bytes(self.policy.family.name().as_bytes());
        if matches!(self.policy.family, Granite | MiniCpm | Mistral3 | Deci) {
            self.modifiers.fingerprint(&mut h);
        } else if !self.policy.family.uses_rotary_layout() {
            self.modifiers.fingerprint(&mut h);
            self.positions.fingerprint(&mut h);
        }
        for n in [
            c.width,
            c.feed_forward,
            c.vocabulary,
            c.heads,
            c.kv_heads,
            c.head_dim,
            c.max_context,
            self.layer_count(),
            self.policy.rotary_dimensions,
        ] {
            h.usize(n);
        }
        h.floats(&[
            c.rms_epsilon,
            c.rope_base,
            self.policy.clamp_qkv.unwrap_or_default(),
        ]);
        self.rope.fingerprint(&mut h);
        if let Some((threshold, long, plan)) = &self.alternate {
            h.bytes(b"phi3-alternate");
            h.usize(*threshold);
            h.usize(usize::from(*long));
            plan.fingerprint(&mut h);
        }
        if let Some(s) = &self.policy.sliding {
            h.usize(s.size);
            h.floats(&[s.rope_base]);
            for &b in &s.local {
                h.usize(b as usize);
            }
        } else {
            h.usize(0);
        }
        if let Some(local) = &self.local {
            local.fingerprint(&mut h);
        }
        h.matrix(&self.weights.token_embedding);
        self.weights.output_norm.hash(&mut h);
        if let Some(out) = &self.weights.output {
            h.bytes(b"separate");
            out.hash(&mut h);
        } else {
            h.bytes(b"tied");
        }
        for l in &self.weights.layers {
            l.attention_norm.hash(&mut h);
            l.qkv.fingerprint(&mut h);
            for w in [&l.query_norm, &l.key_norm] {
                h.usize(w.is_some() as usize);
                if let Some(w) = w {
                    h.floats(w);
                }
            }
            l.attention_output.hash(&mut h);
            if let Some(n) = &l.ffn_norm {
                n.hash(&mut h);
            } else {
                h.bytes(b"parallel");
            }
            if let Some(g) = &l.gate {
                h.matrix(g);
            }
            l.up.hash(&mut h);
            l.down.hash(&mut h);
        }
        h.finish()
    }

    pub(crate) fn step(
        &self,
        mut hidden: Vec<f32>,
        position: usize,
        cache: &mut [KvLayer],
        adapters: &AdapterSet,
        cancel: &mut impl FnMut() -> bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let c = &self.config;
        let kind = self.policy.family;
        self.prepare_input(&mut hidden, position)?;
        let previous = c
            .kv_width()?
            .checked_mul(position)
            .ok_or_else(|| Error::InvalidState("decoder cache overflow".into()))?;
        if cache.len() != self.layer_count()
            || cache
                .iter()
                .any(|kv| kv.keys.len() != previous || kv.values.len() != previous)
        {
            return Err(Error::InvalidState(
                "decoder cache row count mismatch".into(),
            ));
        }
        let layout = math::AttentionLayout::contiguous_padded(
            position
                .checked_add(1)
                .ok_or_else(|| Error::InvalidState("decoder position overflow".into()))?,
        )?;
        let global = self.rope.at(position as f32)?;
        let local = self
            .local
            .as_ref()
            .map(|plan| plan.at(position as f32))
            .transpose()?;
        let scale = self.attention_scale();
        for (index, kv) in cache.iter_mut().enumerate() {
            if cancel() {
                return Err(Error::Cancelled);
            }
            let window = self
                .policy
                .sliding
                .as_ref()
                .filter(|mask| mask.local[index]);
            let angles = if window.is_some() {
                local.as_ref().unwrap_or(&global)
            } else {
                &global
            };
            let pre_scale = matches!(kind, Phi2 | Phi3);
            let crate::llama::LayerProjection {
                query: q,
                key: k,
                value: v,
            } = self.project_layer(index, &hidden, angles, position as f32, adapters)?;
            kv.keys.extend(k);
            kv.values.extend(v);
            let attention = if self.alibi_max() > 0. {
                crate::bloom::alibi_attention(
                    &q,
                    &kv.keys,
                    &kv.values,
                    c.heads,
                    c.kv_heads,
                    c.head_dim,
                    crate::bloom::Alibi {
                        scale,
                        max_bias: self.alibi_max(),
                    },
                )?
            } else {
                math::attention_with_policy(
                    &q,
                    &kv.keys,
                    &kv.values,
                    c.heads,
                    c.kv_heads,
                    c.head_dim,
                    if pre_scale { 1.0 } else { scale },
                    layout,
                    math::AttentionPolicy {
                        window: window.map(|w| w.size),
                        ..Default::default()
                    },
                )?
            };
            hidden = self.finish_layer(index, hidden, &attention, adapters)?;
        }
        self.finish_hidden(&hidden, adapters)
    }

    pub(crate) fn project_layer(
        &self,
        index: usize,
        hidden: &[f32],
        angles: &crate::rope::Angles,
        position: f32,
        adapters: &AdapterSet,
    ) -> Result<crate::llama::LayerProjection> {
        let c = self.config();
        let eps = c.rms_epsilon;
        let kind = self.policy.family;
        let layer = &self.weights.layers[index];
        let scale = (c.head_dim as f32).sqrt().recip();
        let input = if kind == Olmo2 {
            hidden.to_vec()
        } else {
            layer.attention_norm.apply(hidden, eps)?
        };
        let (mut q, mut k, mut v) = layer.qkv.project(c, index, &input, adapters)?;
        if let Some(clamp) = self.policy.clamp_qkv {
            for x in q.iter_mut().chain(&mut k).chain(&mut v) {
                *x = x.clamp(-clamp, clamp);
            }
        }
        if let Some((query, key)) = self
            .positions
            .mpt_layers
            .get(index)
            .and_then(|block| block.qk_norm.as_ref())
        {
            q = query.apply(&q, eps)?;
            k = key.apply(&k, eps)?;
        }
        for (row, weights) in [(&mut q, &layer.query_norm), (&mut k, &layer.key_norm)] {
            if let Some(weights) = weights
                && kind != MainCoder
            {
                if kind == Olmo2 {
                    // One RMS over the entire projection, NOT over individual heads.
                    *row = math::rms_norm(row, weights, eps)?;
                } else {
                    for (head, w) in row
                        .chunks_exact_mut(c.head_dim)
                        .zip(weights.chunks_exact(c.head_dim))
                    {
                        let norm = math::layer_norm_bare(head, eps)?;
                        for ((x, n), gain) in head.iter_mut().zip(norm).zip(w) {
                            *x = n * gain;
                        }
                    }
                }
            }
        }
        self.rotate_row(index, angles, &mut q);
        self.rotate_row(index, angles, &mut k);
        // MainCoder learns one gain per head component *after* RoPE,
        // unlike OLMo 2 (whole projection) or StableLM (per-head LN).
        if kind == MainCoder {
            for (row, gain) in [(&mut q, &layer.query_norm), (&mut k, &layer.key_norm)] {
                crate::dense::normalize_heads(
                    row,
                    gain.as_deref()
                        .ok_or_else(|| Error::Shape("missing post-rotary gain".into()))?,
                    c.head_dim,
                    eps,
                )?;
            }
        }
        if let Some((slope, original)) = self.modifiers.temperature {
            // Source floors a binary32 quotient then uses double log.
            let bucket = (position / original as f32).floor();
            let gain = ((f64::from(bucket) + 1.0).ln() * f64::from(slope) + 1.0) as f32;
            for x in &mut q {
                *x *= gain;
            }
            math::finite(&q, "position-scaled query")?;
        }
        let pre_scale = matches!(kind, Phi2 | Phi3);
        if pre_scale {
            for x in &mut q {
                *x *= scale;
            }
        }
        Ok(crate::llama::LayerProjection {
            query: q,
            key: k,
            value: v,
        })
    }
    pub(crate) fn finish_layer(
        &self,
        index: usize,
        mut hidden: Vec<f32>,
        attention: &[f32],
        adapters: &AdapterSet,
    ) -> Result<Vec<f32>> {
        let c = self.config();
        let eps = c.rms_epsilon;
        let kind = self.policy.family;
        let layer = &self.weights.layers[index];
        let mut projected = layer.attention_output.apply(
            adapters,
            &format!("blk.{index}.attn_output.weight"),
            attention,
        )?;
        let ffn = |input: &[f32]| {
            layer.ffn(
                input,
                index,
                adapters,
                kind,
                self.modifiers.gate_bias(index),
                self.positions
                    .mpt_layers
                    .get(index)
                    .and_then(|block| block.activation_divisors.as_deref()),
            )
        };
        if kind.single_norm() || kind == Falcon {
            // The dual-norm Falcon variant applies two different norms to
            // the original residual. Neither one sees the attention result.
            let input = layer
                .ffn_norm
                .as_ref()
                .unwrap_or(&layer.attention_norm)
                .apply(&hidden, eps)?;
            // Parentheses matter here: Phi-2, Falcon and PLaMo add the branches
            // together first, unlike StableLM with a parallel residual.
            math::add(&mut projected, &ffn(&input)?);
            math::add(&mut hidden, &projected);
        } else if kind == Olmo2 {
            math::add(&mut hidden, &layer.attention_norm.apply(&projected, eps)?);
            let ffn = ffn(&hidden)?;
            let post = layer
                .ffn_norm
                .as_ref()
                .ok_or_else(|| Error::InvalidConfig("missing post FFN norm".into()))?;
            math::add(&mut hidden, &post.apply(&ffn, eps)?);
        } else {
            scale_branch(&mut projected, self.modifiers.residual);
            let ffn_input = if let Some(norm) = &layer.ffn_norm {
                math::add(&mut hidden, &projected);
                norm.apply(&hidden, eps)?
            } else {
                let input = layer.attention_norm.apply(&hidden, eps)?;
                math::add(&mut hidden, &projected);
                input
            };
            let mut branch = ffn(&ffn_input)?;
            scale_branch(&mut branch, self.modifiers.residual);
            math::add(&mut hidden, &branch);
        }
        adapters.control(index, &mut hidden);
        math::finite(&hidden, "decoder layer output")?;
        Ok(hidden)
    }
    pub(crate) fn finish_hidden(
        &self,
        hidden: &[f32],
        adapters: &AdapterSet,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let eps = self.config.rms_epsilon;
        let embedding = self.weights.output_norm.apply(hidden, eps)?;
        let mut logits = if let Some(output) = &self.weights.output {
            output.apply(adapters, "output.weight", &embedding)?
        } else {
            adapters.multiply("output.weight", &self.weights.token_embedding, &embedding)?
        };
        if self.modifiers.logit_multiplier != 1.0 {
            for x in &mut logits {
                *x *= self.modifiers.logit_multiplier;
            }
        }
        math::finite(&logits, "decoder logits")?;
        Ok((embedding, logits))
    }
}

#[cfg(all(
    test,
    target_arch = "x86_64",
    any(
        all(target_os = "windows", target_env = "msvc"),
        all(target_os = "linux", target_env = "gnu")
    )
))]
#[path = "olmo_normalization_tests.rs"]
mod olmo_normalization_tests;

#[cfg(all(
    test,
    target_arch = "x86_64",
    any(
        all(target_os = "windows", target_env = "msvc"),
        all(target_os = "linux", target_env = "gnu")
    )
))]
#[path = "olmo2_normalization_tests.rs"]
mod olmo2_normalization_tests;
