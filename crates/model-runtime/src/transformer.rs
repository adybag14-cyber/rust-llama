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
}
use Family::*;

impl Family {
    pub const ALL: [Self; 12] = [
        Phi2, Phi3, StarCoder2, StableLm, InternLm2, Qwen, Exaone, Plamo, SmolLm3, Olmo, Olmo2,
        Baichuan,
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
        }
    }
    pub fn uses_layer_norm(self) -> bool {
        matches!(self, Phi2 | StarCoder2 | StableLm | Olmo)
    }
    pub fn gelu(self) -> bool {
        matches!(self, Phi2 | StarCoder2)
    }
    pub fn can_tie(self) -> bool {
        matches!(self, Phi3 | StarCoder2 | Exaone | SmolLm3 | Olmo)
    }
    pub fn gated(self) -> bool {
        !self.gelu() && self != Phi3
    }
    pub fn partial_rope(self) -> bool {
        matches!(self, Phi2 | Phi3 | StableLm)
    }
    pub fn single_norm(self) -> bool {
        matches!(self, Phi2 | Plamo)
    }
    pub(crate) fn adjacent(self) -> bool {
        matches!(self, InternLm2 | SmolLm3 | Olmo | Baichuan)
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
        if kind == Qwen && !matches!(self.qkv, DenseQkv::Fused { bias: Some(_), .. }) {
            return Err(Error::Shape(
                "original Qwen requires a biased fused QKV".into(),
            ));
        }
        for (weights, width) in [(&self.query_norm, c.width), (&self.key_norm, c.kv_width()?)] {
            match weights {
                Some(w) if matches!(kind, StableLm | Olmo2) => {
                    math::vector(w, width, "query/key normalization")?
                }
                None if kind != Olmo2 => {}
                _ => return Err(Error::Shape("incorrect query/key normalization".into())),
            }
        }
        self.attention_output
            .validate(c.width, c.width, kind.gelu())?;
        match &self.ffn_norm {
            Some(norm) if !kind.single_norm() => norm.validate(kind, c.width)?,
            None if kind.single_norm() || kind == StableLm => {}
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
        self.up.validate(up, c.width, kind.gelu())?;
        self.down.validate(c.width, c.feed_forward, kind.gelu())
    }

    fn ffn(&self, input: &[f32], index: usize, a: &AdapterSet, kind: Family) -> Result<Vec<f32>> {
        let mut up = self
            .up
            .apply(a, &format!("blk.{index}.ffn_up.weight"), input)?;
        if kind.gelu() {
            for x in &mut up {
                *x = math::gelu(*x);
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

#[derive(Clone, Debug)]
pub struct Transformer {
    config: DenseConfig,
    pub(crate) policy: Policy,
    weights: Weights,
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
    /// Additional Phi-3 LongRoPE divisors: (original sequence length,
    /// alternate is the long plan, alternate per-pair frequencies).
    pub fn new_with_alternate(
        config: DenseConfig,
        policy: Policy,
        weights: Weights,
        scaling: RopeScaling,
        factors: Vec<f32>,
        alternate: Option<(usize, bool, Vec<f32>)>,
    ) -> Result<Self> {
        config.validate()?;
        let c = &config;
        let kind = policy.family;
        let layers = weights.layers.len();
        let rot = policy.rotary_dimensions;
        if !(1..=512).contains(&layers)
            || c.query_width()? != c.width
            || (kind == Qwen && c.heads != c.kv_heads)
            || rot == 0
            || !rot.is_multiple_of(2)
            || rot > c.head_dim
            || (!kind.partial_rope() && rot != c.head_dim)
            || policy
                .clamp_qkv
                .is_some_and(|x| kind != Olmo || !x.is_finite() || x <= 0.0)
            || (!factors.is_empty() && !matches!(kind, Phi3 | Exaone))
        {
            return Err(Error::InvalidConfig(
                "invalid decoder or rotary layout".into(),
            ));
        }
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
        let rope = scaling.plan(
            rot,
            c.rope_base,
            c.max_context,
            if kind == Olmo2 {
                LayerScale::Olmo2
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
            if kind != Phi3 || threshold == 0 {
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
            _ => true,
        }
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
        Ok(self.weights.token_embedding.row(token as usize)?.to_vec())
    }

    fn hash(&self) -> u64 {
        let mut h = Fingerprint::new();
        let c = &self.config;
        h.bytes(b"dense-decoder-v1");
        h.bytes(self.policy.family.name().as_bytes());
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
        let scale = (c.head_dim as f32).sqrt().recip();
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
            } = self.project_layer(index, &hidden, angles, adapters)?;
            kv.keys.extend(k);
            kv.values.extend(v);
            let attention = if kind == Baichuan && self.layer_count() == 40 {
                crate::bloom::alibi_attention(
                    &q, &kv.keys, &kv.values, c.heads, c.kv_heads, c.head_dim, scale,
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
        for (row, weights) in [(&mut q, &layer.query_norm), (&mut k, &layer.key_norm)] {
            if let Some(weights) = weights {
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
        let rotate = self.rotates(index);
        if rotate {
            if kind.adjacent() {
                angles.adjacent(&mut q);
                angles.adjacent(&mut k);
            } else {
                angles.neox(&mut q, c.head_dim);
                angles.neox(&mut k, c.head_dim);
            }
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
        if kind.single_norm() {
            let input = layer.attention_norm.apply(&hidden, eps)?;
            // Parentheses matter here: Phi-2 and PLaMo add the branches
            // together first, unlike StableLM with a parallel residual.
            math::add(&mut projected, &layer.ffn(&input, index, adapters, kind)?);
            math::add(&mut hidden, &projected);
        } else if kind == Olmo2 {
            math::add(&mut hidden, &layer.attention_norm.apply(&projected, eps)?);
            let ffn = layer.ffn(&hidden, index, adapters, kind)?;
            let post = layer
                .ffn_norm
                .as_ref()
                .ok_or_else(|| Error::InvalidConfig("missing post FFN norm".into()))?;
            math::add(&mut hidden, &post.apply(&ffn, eps)?);
        } else {
            let ffn_input = if let Some(norm) = &layer.ffn_norm {
                math::add(&mut hidden, &projected);
                norm.apply(&hidden, eps)?
            } else {
                let input = layer.attention_norm.apply(&hidden, eps)?;
                math::add(&mut hidden, &projected);
                input
            };
            math::add(&mut hidden, &layer.ffn(&ffn_input, index, adapters, kind)?);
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
        let logits = if let Some(output) = &self.weights.output {
            output.apply(adapters, "output.weight", &embedding)?
        } else {
            adapters.multiply("output.weight", &self.weights.token_embedding, &embedding)?
        };
        math::finite(&logits, "decoder logits")?;
        Ok((embedding, logits))
    }
}
