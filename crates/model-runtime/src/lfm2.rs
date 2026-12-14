//! LiquidAI's causal LFM2/LFM2-MoE text graphs. Short convolutions and
//! full layers use different memory, but participate in one transaction.
use crate::{
    AdapterSet, Error, Expert, Fingerprint, Matrix, Result, RopeScaling,
    context::HybridLayer,
    dense::{DenseConfig, DenseQkv, normalize_heads},
    llama::KvLayer,
    mamba::RecurrentLayer,
    math, moe, registry,
    rope::{Angles, LayerScale, RopePlan},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gating {
    Softmax,
    Sigmoid,
}

#[derive(Debug, Clone, Copy)]
pub struct Routing {
    pub dense_layers: usize,
    pub experts: usize,
    pub used: usize,
    pub hidden: usize,
    pub gating: Gating,
}

#[derive(Debug, Clone)]
pub struct Lfm2Config {
    pub dense: DenseConfig,
    pub kernel: usize,
    pub routing: Option<Routing>,
}

impl Lfm2Config {
    pub fn architecture(&self) -> &'static registry::Architecture {
        &registry::ARCHITECTURES[if self.routing.is_some() { 130 } else { 129 }]
    }
    pub fn validate(&self) -> Result<()> {
        let d = &self.dense;
        d.validate()?;
        if d.query_width()? != d.width || self.kernel < 2 {
            return Err(Error::InvalidConfig(
                "LFM2 requires a full-width query and at least two convolution taps".into(),
            ));
        }
        for columns in [self.kernel, 3] {
            d.width
                .checked_mul(columns)
                .and_then(|n| n.checked_mul(4))
                .filter(|&n| n <= isize::MAX as usize)
                .ok_or_else(|| Error::InvalidConfig("LFM2 convolution size overflow".into()))?;
        }
        if let Some(r) = self.routing
            && (r.experts == 0
                || r.experts > 1024
                || r.used == 0
                || r.used > r.experts
                || r.hidden == 0)
        {
            return Err(Error::InvalidConfig("invalid LFM2 expert routing".into()));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct Attention {
    pub qkv: DenseQkv,
    pub query_norm: Vec<f32>,
    pub key_norm: Vec<f32>,
    pub output: Matrix,
}

#[derive(Debug, Clone)]
pub struct ShortConv {
    pub input: Matrix,
    pub kernel: Matrix,
    pub output: Matrix,
}

#[derive(Debug, Clone)]
pub enum Mixer {
    Full(Box<Attention>),
    Conv(Box<ShortConv>),
}

#[derive(Debug, Clone)]
pub enum FeedForward {
    Dense(Expert),
    Routed {
        router: Matrix,
        selection_bias: Vec<f32>,
        experts: Vec<Expert>,
    },
}

#[derive(Debug, Clone)]
pub struct Lfm2Layer {
    pub input_norm: Vec<f32>,
    pub mixer: Mixer,
    pub post_norm: Vec<f32>,
    pub ffn: FeedForward,
}
impl Lfm2Layer {
    fn validate(&self, c: &Lfm2Config, index: usize) -> Result<()> {
        let d = &c.dense;
        let w = d.width;
        math::vector(&self.input_norm, w, "LFM2 operator norm")?;
        math::vector(&self.post_norm, w, "LFM2 FFN norm")?;
        match &self.mixer {
            Mixer::Full(m) => {
                m.qkv.validate(d)?;
                math::vector(&m.query_norm, d.head_dim, "LFM2 query norm")?;
                math::vector(&m.key_norm, d.head_dim, "LFM2 key norm")?;
                m.output.shape(w, w, "LFM2 attention output")?;
            }
            Mixer::Conv(m) => {
                m.input.shape(3 * w, w, "LFM2 BCX")?;
                m.kernel.shape(w, c.kernel, "LFM2 convolution")?;
                m.output.shape(w, w, "LFM2 convolution output")?;
            }
        }
        match (&self.ffn, c.routing.filter(|r| index >= r.dense_layers)) {
            (FeedForward::Dense(e), None) => e.validate(w, d.feed_forward)?,
            (
                FeedForward::Routed {
                    router,
                    selection_bias,
                    experts,
                },
                Some(r),
            ) if experts.len() == r.experts => {
                router.shape(r.experts, w, "LFM2 router")?;
                math::vector(selection_bias, r.experts, "LFM2 selection bias")?;
                for e in experts {
                    e.validate(w, r.hidden)?;
                }
            }
            _ => return Err(Error::InvalidConfig("LFM2 expert layout".into())),
        }
        Ok(())
    }

    fn weight(&self, name: &str) -> Option<&Matrix> {
        match (&self.mixer, name) {
            (Mixer::Full(m), "attn_output.weight") => return Some(&m.output),
            (Mixer::Full(m), key) if key.starts_with("attn_") => return m.qkv.weight(key),
            (Mixer::Conv(m), "shortconv.in_proj.weight") => return Some(&m.input),
            (Mixer::Conv(m), "shortconv.out_proj.weight") => return Some(&m.output),
            _ => {}
        }
        match (&self.ffn, name) {
            (FeedForward::Dense(e), "ffn_gate.weight") => Some(&e.gate),
            (FeedForward::Dense(e), "ffn_up.weight") => Some(&e.up),
            (FeedForward::Dense(e), "ffn_down.weight") => Some(&e.down),
            (FeedForward::Routed { router, .. }, "ffn_gate_inp.weight") => Some(router),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Lfm2Weights {
    pub token_embedding: Matrix,
    pub output_norm: Vec<f32>,
    pub output: Option<Matrix>,
    pub layers: Vec<Lfm2Layer>,
}

#[derive(Debug, Clone)]
pub struct Lfm2Model {
    config: Lfm2Config,
    weights: Lfm2Weights,
    pub(crate) rope: RopePlan,
    full_count: usize,
    fingerprint: u64,
}

impl Lfm2Model {
    pub fn new(config: Lfm2Config, weights: Lfm2Weights) -> Result<Self> {
        config.validate()?;
        let d = &config.dense;
        weights
            .token_embedding
            .shape(d.vocabulary, d.width, "LFM2 token embedding")?;
        math::vector(&weights.output_norm, d.width, "LFM2 final norm")?;
        if let Some(out) = &weights.output {
            out.shape(d.vocabulary, d.width, "LFM2 output")?;
        }
        let mut full_count = 0;
        for (i, l) in weights.layers.iter().enumerate() {
            l.validate(&config, i)?;
            full_count += usize::from(matches!(l.mixer, Mixer::Full(_)));
        }
        if full_count == 0
            || full_count == weights.layers.len()
            || config
                .routing
                .is_some_and(|r| r.dense_layers >= weights.layers.len())
        {
            return Err(Error::InvalidConfig(
                "LFM2 requires mixed layers and matching expert layout".into(),
            ));
        }
        let rope = RopeScaling::default().plan(
            d.head_dim,
            d.rope_base,
            d.max_context,
            LayerScale::Global,
            Vec::new(),
        )?;
        let mut m = Self {
            config,
            weights,
            rope,
            full_count,
            fingerprint: 0,
        };
        m.fingerprint = m.calculate_fingerprint();
        Ok(m)
    }
    pub fn config(&self) -> &Lfm2Config {
        &self.config
    }
    pub fn weights(&self) -> &Lfm2Weights {
        &self.weights
    }
    pub fn layer_count(&self) -> usize {
        self.weights.layers.len()
    }
    pub fn full_layer_count(&self) -> usize {
        self.full_count
    }
    pub fn fingerprint(&self) -> u64 {
        self.fingerprint
    }
    fn output(&self) -> &Matrix {
        self.weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embedding)
    }
    pub fn weight(&self, name: &str) -> Option<&Matrix> {
        if name == "output.weight" {
            return Some(self.output());
        }
        let (raw, suffix) = name.strip_prefix("blk.")?.split_once('.')?;
        let i = raw.parse::<usize>().ok()?;
        if i.to_string() != raw {
            return None;
        }
        self.weights.layers.get(i)?.weight(suffix)
    }
    pub(crate) fn embedding(&self, token: u32) -> Result<Vec<f32>> {
        let vocabulary = self.config.dense.vocabulary;
        if token as usize >= vocabulary {
            return Err(Error::InvalidToken { token, vocabulary });
        }
        self.weights.token_embedding.read_row(token as usize)
    }

    pub(crate) fn step(
        &self,
        mut hidden: Vec<f32>,
        position: usize,
        cache: &mut [HybridLayer],
        adapters: &AdapterSet,
        cancel: &mut impl FnMut() -> bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let d = &self.config.dense;
        let angles = self.rope.at(position as f32)?;
        let bad = || Error::InvalidState("LFM2 hybrid cache layout".into());
        if cache.len() != self.layer_count() {
            return Err(bad());
        }
        let (full, conv) = cache.split_at_mut(self.full_count);
        let mut full = full.iter_mut();
        let mut conv = conv.iter_mut();
        for (index, l) in self.weights.layers.iter().enumerate() {
            if cancel() {
                return Err(Error::Cancelled);
            }
            let ops = LayerOps {
                config: &self.config,
                index,
                adapters,
            };
            let x = math::rms_norm(&hidden, &l.input_norm, d.rms_epsilon)?;
            let mixed = match &l.mixer {
                Mixer::Full(a) => {
                    let Some(HybridLayer::Full(kv)) = full.next() else {
                        return Err(bad());
                    };
                    ops.attention(a, &x, kv, &angles)?
                }
                Mixer::Conv(m) => {
                    let Some(HybridLayer::Delta(memory)) = conv.next() else {
                        return Err(bad());
                    };
                    ops.convolution(m, &x, memory)?
                }
            };
            math::add(&mut hidden, &mixed);
            let x = math::rms_norm(&hidden, &l.post_norm, d.rms_epsilon)?;
            math::add(&mut hidden, &ops.feed_forward(&l.ffn, &x, cancel)?);
            adapters.control(index, &mut hidden);
            math::finite(&hidden, "LFM2 layer output")?;
        }
        let embedding = math::rms_norm(&hidden, &self.weights.output_norm, d.rms_epsilon)?;
        let logits = adapters.multiply("output.weight", self.output(), &embedding)?;
        math::finite(&logits, "LFM2 logits")?;
        Ok((embedding, logits))
    }

    fn calculate_fingerprint(&self) -> u64 {
        let mut h = Fingerprint::new();
        h.bytes(self.config.architecture().name.as_bytes());
        let d = &self.config.dense;
        self.rope.fingerprint(&mut h);
        for n in [
            d.vocabulary,
            d.width,
            d.feed_forward,
            d.heads,
            d.head_dim,
            d.kv_heads,
            d.max_context,
            self.config.kernel,
            self.layer_count(),
        ] {
            h.usize(n);
        }
        h.floats(&[d.rms_epsilon, d.rope_base]);
        if let Some(r) = self.config.routing {
            for n in [
                r.dense_layers,
                r.experts,
                r.used,
                r.hidden,
                usize::from(r.gating == Gating::Sigmoid),
            ] {
                h.usize(n);
            }
        }
        h.matrix(&self.weights.token_embedding);
        h.floats(&self.weights.output_norm);
        h.usize(usize::from(self.weights.output.is_some()));
        if let Some(w) = &self.weights.output {
            h.matrix(w);
        }
        for l in &self.weights.layers {
            h.floats(&l.input_norm);
            match &l.mixer {
                Mixer::Full(a) => {
                    h.bytes(b"full");
                    a.qkv.fingerprint(&mut h);
                    h.floats(&a.query_norm);
                    h.floats(&a.key_norm);
                    h.matrix(&a.output);
                }
                Mixer::Conv(m) => {
                    h.bytes(b"shortconv");
                    h.matrix(&m.input);
                    h.matrix(&m.kernel);
                    h.matrix(&m.output);
                }
            }
            h.floats(&l.post_norm);
            match &l.ffn {
                FeedForward::Dense(e) => e.fingerprint(&mut h),
                FeedForward::Routed {
                    router,
                    selection_bias,
                    experts,
                } => {
                    h.matrix(router);
                    h.floats(selection_bias);
                    for e in experts {
                        e.fingerprint(&mut h);
                    }
                }
            }
        }
        h.finish()
    }
}

struct LayerOps<'a> {
    config: &'a Lfm2Config,
    index: usize,
    adapters: &'a AdapterSet,
}

impl LayerOps<'_> {
    fn mm(&self, name: &str, w: &Matrix, x: &[f32]) -> Result<Vec<f32>> {
        self.adapters
            .multiply(&format!("blk.{}.{name}.weight", self.index), w, x)
    }

    fn attention(
        &self,
        m: &Attention,
        x: &[f32],
        kv: &mut KvLayer,
        angles: &Angles,
    ) -> Result<Vec<f32>> {
        let d = &self.config.dense;
        let n = d.head_dim;
        let (mut q, mut k, v) = m.qkv.project(d, self.index, x, self.adapters)?;
        normalize_heads(&mut q, &m.query_norm, n, d.rms_epsilon)?;
        normalize_heads(&mut k, &m.key_norm, n, d.rms_epsilon)?;
        angles.neox(&mut q, n);
        angles.neox(&mut k, n);
        kv.keys.extend(k);
        kv.values.extend(v);
        let attended = math::attention(
            &q,
            &kv.keys,
            &kv.values,
            d.heads,
            d.kv_heads,
            n,
            (n as f32).sqrt().recip(),
        )?;
        self.mm("attn_output", &m.output, &attended)
    }

    fn convolution(
        &self,
        m: &ShortConv,
        x: &[f32],
        memory: &mut RecurrentLayer,
    ) -> Result<Vec<f32>> {
        let width = self.config.dense.width;
        let prior = self.config.kernel - 1;
        if memory.convolution.len() != width * prior || !memory.ssm.is_empty() {
            return Err(Error::InvalidState(
                "LFM2 finite impulse response memory".into(),
            ));
        }
        let bcx = self.mm("shortconv.in_proj", &m.input, x)?;
        let (b, cx) = bcx.split_at(width);
        let (c, x) = cx.split_at(width);
        // The cache holds the *unconvolved* B*x samples oldest first.
        // C gates the sum, not the sample committed to the next step.
        let mut y = Vec::with_capacity(width);
        for (ch, old) in memory.convolution.chunks_exact_mut(prior).enumerate() {
            let coeffs = m.kernel.row(ch)?;
            let sample = b[ch] * x[ch];
            let sum = old
                .iter()
                .zip(coeffs)
                .fold(0.0f32, |sum, (&a, &k)| sum + a * k)
                + sample * coeffs[prior];
            old.rotate_left(1);
            old[prior - 1] = sample;
            y.push(c[ch] * sum);
        }
        self.mm("shortconv.out_proj", &m.output, &y)
    }

    fn feed_forward(
        &self,
        ffn: &FeedForward,
        x: &[f32],
        cancel: &mut impl FnMut() -> bool,
    ) -> Result<Vec<f32>> {
        match ffn {
            FeedForward::Dense(e) => {
                let mut gate = self.mm("ffn_gate", &e.gate, x)?;
                let up = self.mm("ffn_up", &e.up, x)?;
                math::native_rows::silu_f32_in_place(&mut gate);
                for (g, u) in gate.iter_mut().zip(up) {
                    *g *= u;
                }
                self.mm("ffn_down", &e.down, &gate)
            }
            FeedForward::Routed {
                router,
                selection_bias,
                experts,
            } => {
                let r = self
                    .config
                    .routing
                    .ok_or_else(|| Error::InvalidConfig("missing LFM2 routing".into()))?;
                let logits = self.mm("ffn_gate_inp", router, x)?;
                let selected = r.select(logits, selection_bias)?;
                moe::combine_selected(selected, experts, x, cancel)
            }
        }
    }
}

impl Routing {
    fn select(self, mut probabilities: Vec<f32>, bias: &[f32]) -> Result<Vec<(usize, f32)>> {
        math::finite(&probabilities, "LFM2 routing logits")?;
        match self.gating {
            Gating::Softmax => math::softmax(&mut probabilities)?,
            Gating::Sigmoid => {
                for x in &mut probabilities {
                    *x = 1.0 / (1.0 + (-*x).exp());
                }
            }
        }
        // Correction biases only decide *which* experts get a token.
        // Weights always come from the uncorrected activation.
        let mut scores = probabilities.clone();
        math::add(&mut scores, bias);
        math::finite(&scores, "LFM2 expert scores")?;
        let mut choices: Vec<_> = probabilities.into_iter().enumerate().collect();
        choices.sort_unstable_by(|(i, _), (j, _)| scores[*j].total_cmp(&scores[*i]).then(i.cmp(j)));
        choices.truncate(self.used);
        moe::normalize_selected(&mut choices);
        Ok(choices)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bias_selects_without_becoming_a_weight() {
        let r = Routing {
            dense_layers: 1,
            experts: 3,
            used: 2,
            hidden: 4,
            gating: Gating::Sigmoid,
        };
        let picked = r.select(vec![0.0, 1.0, 0.0], &[0.0, -1.0, 1.0]).unwrap();
        assert_eq!(picked, [(2, 0.5), (0, 0.5)]);
        let tiny = r
            .select(vec![-200.0, 1.0, -200.0], &[0.0, -2.0, 1.0])
            .unwrap();
        assert_eq!(tiny, [(2, 0.0), (0, 0.0)]);
    }
}
