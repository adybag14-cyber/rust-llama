//! Dense text-only Qwen3.5. The full-attention and gated-delta blocks
//! share a residual stream but own different kinds of persistent state.
use crate::{
    AdapterSet, Error, Fingerprint, Matrix, Qwen3Config, Result, RopeScaling, check_positive,
    context::HybridLayer,
    dense::normalize_heads,
    llama::KvLayer,
    mamba::{RecurrentLayer, SsmMath},
    math,
    rope::{Angles, LayerScale, RopePlan},
};

#[derive(Debug, Clone)]
pub struct Qwen35Config {
    pub dense: Qwen3Config,
    pub rotary_width: usize,
    pub kernel: usize,
    pub state_size: usize,
    pub key_heads: usize,
    pub value_heads: usize,
    pub inner: usize,
}

fn overflow() -> Error {
    Error::InvalidConfig("Qwen3.5 dimension overflow".into())
}

impl Qwen35Config {
    pub fn validate(&self) -> Result<()> {
        self.dense.validate()?;
        check_positive(&[
            ("rotary dimensions", self.rotary_width),
            ("conv kernel", self.kernel),
            ("delta head width", self.state_size),
            ("delta key heads", self.key_heads),
            ("delta value heads", self.value_heads),
            ("delta inner width", self.inner),
        ])?;
        if !self.rotary_width.is_multiple_of(2) || self.rotary_width > self.dense.head_dim {
            return Err(Error::InvalidConfig("Qwen3.5 rotary prefix".into()));
        }
        if !self.value_heads.is_multiple_of(self.key_heads)
            || self.value_heads.checked_mul(self.state_size) != Some(self.inner)
        {
            return Err(Error::InvalidConfig(
                "Qwen3.5 grouped delta dimensions".into(),
            ));
        }
        for (rows, cols) in [
            (self.gated_query_width()?, self.dense.width),
            (self.channels()?, self.dense.width),
            (self.channels()?, self.kernel),
            (self.inner, self.state_size),
            (self.inner, self.dense.width),
            (self.dense.kv_width()?, self.dense.max_context),
        ] {
            rows.checked_mul(cols)
                .and_then(|n| n.checked_mul(size_of::<f32>()))
                .filter(|&n| n <= isize::MAX as usize)
                .ok_or_else(overflow)?;
        }
        Ok(())
    }
    pub fn gated_query_width(&self) -> Result<usize> {
        self.dense
            .query_width()?
            .checked_mul(2)
            .ok_or_else(overflow)
    }
    pub fn channels(&self) -> Result<usize> {
        self.state_size
            .checked_mul(self.key_heads)
            .and_then(|n| n.checked_mul(2))
            .and_then(|n| n.checked_add(self.inner))
            .ok_or_else(overflow)
    }
}

#[derive(Debug, Clone)]
pub struct FullAttention {
    /// Per-head [query, gate] pairs, not two concatenated head groups.
    pub query_gate: Matrix,
    pub key: Matrix,
    pub value: Matrix,
    pub output: Matrix,
    pub query_norm: Vec<f32>,
    pub key_norm: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct DeltaAttention {
    /// Contiguous groups of all Q rows, then all K rows, then V rows.
    pub qkv: Matrix,
    pub gate: Matrix,
    pub convolution: Matrix,
    pub beta: Matrix,
    pub alpha: Matrix,
    pub dt_bias: Vec<f32>,
    pub a: Vec<f32>,
    pub norm: Vec<f32>,
    pub output: Matrix,
}

#[derive(Debug, Clone)]
pub enum Mixer {
    Full(FullAttention),
    Delta(DeltaAttention),
}

#[derive(Debug, Clone)]
pub struct Qwen35Layer {
    pub input_norm: Vec<f32>,
    pub mixer: Mixer,
    pub post_norm: Vec<f32>,
    pub gate: Matrix,
    pub up: Matrix,
    pub down: Matrix,
}

impl Qwen35Layer {
    fn validate(&self, c: &Qwen35Config) -> Result<()> {
        let d = &c.dense;
        math::vector(&self.input_norm, d.width, "attention norm")?;
        math::vector(&self.post_norm, d.width, "post-attention norm")?;
        self.gate.shape(d.feed_forward, d.width, "FFN gate")?;
        self.up.shape(d.feed_forward, d.width, "FFN up")?;
        self.down.shape(d.width, d.feed_forward, "FFN down")?;
        match &self.mixer {
            Mixer::Full(m) => {
                m.query_gate
                    .shape(c.gated_query_width()?, d.width, "gated Q")?;
                m.key.shape(d.kv_width()?, d.width, "K")?;
                m.value.shape(d.kv_width()?, d.width, "V")?;
                m.output
                    .shape(d.width, d.query_width()?, "attention output")?;
                math::vector(&m.query_norm, d.head_dim, "Q norm")?;
                math::vector(&m.key_norm, d.head_dim, "K norm")?;
            }
            Mixer::Delta(m) => {
                m.qkv.shape(c.channels()?, d.width, "delta QKV")?;
                m.gate.shape(c.inner, d.width, "delta gate")?;
                m.convolution
                    .shape(c.channels()?, c.kernel, "causal convolution")?;
                if m.convolution.storage_dtype() != llama_quant::DType::F32 {
                    return Err(Error::InvalidConfig(
                        "Qwen3.5 convolution requires F32".into(),
                    ));
                }
                m.beta.shape(c.value_heads, d.width, "delta beta")?;
                m.alpha.shape(c.value_heads, d.width, "delta alpha")?;
                m.output.shape(d.width, c.inner, "delta output")?;
                math::vector(&m.norm, c.state_size, "delta output norm")?;
                math::vector(&m.dt_bias, c.value_heads, "delta bias")?;
                math::vector(&m.a, c.value_heads, "delta A")?;
            }
        }
        Ok(())
    }
    fn weight(&self, key: &str) -> Option<&Matrix> {
        match key {
            "ffn_gate.weight" => Some(&self.gate),
            "ffn_up.weight" => Some(&self.up),
            "ffn_down.weight" => Some(&self.down),
            _ => match &self.mixer {
                Mixer::Full(m) => match key {
                    "attn_q.weight" => Some(&m.query_gate),
                    "attn_k.weight" => Some(&m.key),
                    "attn_v.weight" => Some(&m.value),
                    "attn_output.weight" => Some(&m.output),
                    _ => None,
                },
                Mixer::Delta(m) => match key {
                    "attn_qkv.weight" => Some(&m.qkv),
                    "attn_gate.weight" => Some(&m.gate),
                    "ssm_alpha.weight" => Some(&m.alpha),
                    "ssm_beta.weight" => Some(&m.beta),
                    "ssm_out.weight" => Some(&m.output),
                    _ => None,
                },
            },
        }
    }
}

#[derive(Debug, Clone)]
pub struct Qwen35Weights {
    pub token_embedding: Matrix,
    pub output_norm: Vec<f32>,
    pub output: Option<Matrix>,
    pub layers: Vec<Qwen35Layer>,
}

#[derive(Debug, Clone)]
pub struct Qwen35Model {
    config: Qwen35Config,
    weights: Qwen35Weights,
    pub(crate) rope: RopePlan,
    full_count: usize,
    fingerprint: u64,
}

impl Qwen35Model {
    pub fn new(config: Qwen35Config, weights: Qwen35Weights) -> Result<Self> {
        config.validate()?;
        let d = &config.dense;
        weights
            .token_embedding
            .shape(d.vocabulary, d.width, "token embedding")?;
        math::vector(&weights.output_norm, d.width, "output norm")?;
        if let Some(out) = &weights.output {
            out.shape(d.vocabulary, d.width, "output weight")?;
        }
        let mut full_count = 0;
        for l in &weights.layers {
            l.validate(&config)?;
            full_count += usize::from(matches!(l.mixer, Mixer::Full(_)));
        }
        if full_count == 0 || full_count == weights.layers.len() {
            return Err(Error::InvalidConfig(
                "Qwen3.5 requires both full and delta layers".into(),
            ));
        }
        let rope = RopeScaling::default().plan(
            config.rotary_width,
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
    pub fn config(&self) -> &Qwen35Config {
        &self.config
    }
    pub fn weights(&self) -> &Qwen35Weights {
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
        if token as usize >= self.config.dense.vocabulary {
            return Err(Error::InvalidToken {
                token,
                vocabulary: self.config.dense.vocabulary,
            });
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
        // For text IDs, t/h/w all carry the same position. Interleaving
        // those identical angles rotates just the NeoX prefix.
        let angles = self.rope.at(position as f32)?;
        let mismatch = || Error::InvalidState("Qwen3.5 hybrid cache layout".into());
        if cache.len() != self.layer_count() {
            return Err(mismatch());
        }
        let (full, recurrent) = cache.split_at_mut(self.full_count);
        let mut full = full.iter_mut();
        let mut recurrent = recurrent.iter_mut();
        for (i, layer) in self.weights.layers.iter().enumerate() {
            if cancel() {
                return Err(Error::Cancelled);
            }
            let x = math::rms_norm(&hidden, &layer.input_norm, d.rms_epsilon)?;
            let ops = LayerOps {
                config: &self.config,
                index: i,
                adapters,
            };
            let mixed = match &layer.mixer {
                Mixer::Full(m) => {
                    let Some(HybridLayer::Full(kv)) = full.next() else {
                        return Err(mismatch());
                    };
                    ops.full(m, &x, kv, &angles)?
                }
                Mixer::Delta(m) => {
                    let Some(HybridLayer::Delta(ssm)) = recurrent.next() else {
                        return Err(mismatch());
                    };
                    ops.delta(m, &x, ssm, cancel)?
                }
            };
            math::add(&mut hidden, &mixed);
            let x = math::rms_norm(&hidden, &layer.post_norm, d.rms_epsilon)?;
            let mut gate = ops.mm("ffn_gate", &layer.gate, &x)?;
            let up = ops.mm("ffn_up", &layer.up, &x)?;
            math::native_rows::silu_f32_in_place(&mut gate);
            for (g, u) in gate.iter_mut().zip(up) {
                *g *= u;
            }
            math::add(&mut hidden, &ops.mm("ffn_down", &layer.down, &gate)?);
            adapters.control(i, &mut hidden);
            math::finite(&hidden, "Qwen3.5 layer output")?;
        }
        let embedding = math::rms_norm(&hidden, &self.weights.output_norm, d.rms_epsilon)?;
        let logits = adapters.multiply("output.weight", self.output(), &embedding)?;
        math::finite(&logits, "Qwen3.5 logits")?;
        Ok((embedding, logits))
    }

    fn calculate_fingerprint(&self) -> u64 {
        let mut h = Fingerprint::new();
        h.bytes(b"qwen35-hybrid-text-v1");
        self.rope.fingerprint(&mut h);
        let c = &self.config;
        let d = &c.dense;
        for n in [
            d.vocabulary,
            d.width,
            d.feed_forward,
            d.heads,
            d.head_dim,
            d.kv_heads,
            d.max_context,
            c.rotary_width,
            c.kernel,
            c.state_size,
            c.key_heads,
            c.value_heads,
            c.inner,
            self.layer_count(),
        ] {
            h.usize(n);
        }
        h.floats(&[d.rms_epsilon, d.rope_base]);
        h.matrix(&self.weights.token_embedding);
        h.floats(&self.weights.output_norm);
        h.usize(usize::from(self.weights.output.is_some()));
        if let Some(out) = &self.weights.output {
            h.matrix(out);
        }
        for layer in &self.weights.layers {
            h.floats(&layer.input_norm);
            match &layer.mixer {
                Mixer::Full(m) => {
                    h.bytes(b"full");
                    for v in [&m.query_gate, &m.key, &m.value, &m.output] {
                        h.matrix(v);
                    }
                    h.floats(&m.query_norm);
                    h.floats(&m.key_norm);
                }
                Mixer::Delta(m) => {
                    h.bytes(b"delta");
                    for v in [
                        &m.qkv,
                        &m.gate,
                        &m.convolution,
                        &m.alpha,
                        &m.beta,
                        &m.output,
                    ] {
                        h.matrix(v);
                    }
                    h.floats(&m.dt_bias);
                    h.floats(&m.a);
                    h.floats(&m.norm);
                }
            }
            h.floats(&layer.post_norm);
            for v in [&layer.gate, &layer.up, &layer.down] {
                h.matrix(v);
            }
        }
        h.finish()
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// The fused CPU delta kernel rounds products before F64 accumulation.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| f64::from(x * y))
        .sum::<f64>() as f32
}

struct LayerOps<'a> {
    config: &'a Qwen35Config,
    index: usize,
    adapters: &'a AdapterSet,
}
impl LayerOps<'_> {
    fn mm(&self, name: &str, matrix: &Matrix, input: &[f32]) -> Result<Vec<f32>> {
        self.adapters
            .multiply(&format!("blk.{}.{name}.weight", self.index), matrix, input)
    }

    fn full(
        &self,
        m: &FullAttention,
        x: &[f32],
        kv: &mut KvLayer,
        angles: &Angles,
    ) -> Result<Vec<f32>> {
        let d = &self.config.dense;
        let qg = self.mm("attn_q", &m.query_gate, x)?;
        let mut k = self.mm("attn_k", &m.key, x)?;
        let v = self.mm("attn_v", &m.value, x)?;
        let mut q = Vec::with_capacity(qg.len() / 2);
        let mut gate = Vec::with_capacity(qg.len() / 2);
        for pair in qg.chunks_exact(2 * d.head_dim) {
            q.extend_from_slice(&pair[..d.head_dim]);
            gate.extend_from_slice(&pair[d.head_dim..]);
        }
        normalize_heads(&mut q, &m.query_norm, d.head_dim, d.rms_epsilon)?;
        normalize_heads(&mut k, &m.key_norm, d.head_dim, d.rms_epsilon)?;
        angles.neox(&mut q, d.head_dim);
        angles.neox(&mut k, d.head_dim);
        kv.keys.extend(k);
        kv.values.extend(v);
        let mut attention = math::attention(
            &q,
            &kv.keys,
            &kv.values,
            d.heads,
            d.kv_heads,
            d.head_dim,
            (d.head_dim as f32).sqrt().recip(),
        )?;
        for (v, g) in attention.iter_mut().zip(gate) {
            *v *= sigmoid(g);
        }
        self.mm("attn_output", &m.output, &attention)
    }

    fn delta(
        &self,
        m: &DeltaAttention,
        x: &[f32],
        memory: &mut RecurrentLayer,
        cancel: &mut impl FnMut() -> bool,
    ) -> Result<Vec<f32>> {
        let c = self.config;
        let width = c.state_size;
        let prior = c.kernel - 1;
        if memory.convolution.len() != c.channels()? * prior || memory.ssm.len() != c.inner * width
        {
            return Err(Error::InvalidState("Qwen3.5 delta storage".into()));
        }
        let mut qkv = self.mm("attn_qkv", &m.qkv, x)?;
        let mut z = self.mm("attn_gate", &m.gate, x)?;
        let alpha = self.mm("ssm_alpha", &m.alpha, x)?;
        let beta = self.mm("ssm_beta", &m.beta, x)?;
        for (channel, sample) in qkv.iter_mut().enumerate() {
            let old = &mut memory.convolution[channel * prior..(channel + 1) * prior];
            let kernel = m.convolution.row(channel)?;
            let sum = old
                .iter()
                .zip(kernel)
                .fold(0.0f32, |sum, (&a, &b)| sum + a * b)
                + *sample * kernel[prior];
            if prior != 0 {
                old.rotate_left(1);
                old[prior - 1] = *sample;
            }
            *sample = sum;
        }
        math::native_rows::silu_f32_in_place(&mut qkv);
        let (q, kv) = qkv.split_at_mut(width * c.key_heads);
        let (k, v) = kv.split_at_mut(width * c.key_heads);
        let scale = (width as f32).sqrt().recip();
        // GDN L2 normalization is two operations: RMS with eps/N,
        // then an explicit rounded scale by 1/sqrt(N).
        for chunk in q.chunks_exact_mut(width).chain(k.chunks_exact_mut(width)) {
            math::rms_normalize_unweighted(chunk, c.dense.rms_epsilon / width as f32)?;
            for value in chunk {
                *value *= scale;
            }
        }
        for (head, gate) in z.chunks_exact_mut(width).enumerate() {
            if cancel() {
                return Err(Error::Cancelled);
            }
            // The fused kernel repeats Q/K cyclically, not contiguously.
            let i = (head % c.key_heads) * width;
            let key = &k[i..i + width];
            let query = &q[i..i + width];
            let value = &mut v[head * width..(head + 1) * width];
            // This is the unary softplus operator (log1pf on both
            // references), not the frozen Mamba SSM-scan helper.
            let decay = (SsmMath::Log1p.softplus(alpha[head] + m.dt_bias[head]) * m.a[head]).exp();
            let learning = sigmoid(beta[head]);
            let state = &mut memory.ssm[head * width * width..(head + 1) * width * width];
            // Transposed state: each contiguous row predicts one output
            // component. There are no dependencies between different rows.
            for (row, vj) in state.chunks_exact_mut(width).zip(&mut *value) {
                for s in &mut *row {
                    *s *= decay;
                }
                let correction = (*vj - dot(row, key)) * learning;
                for (s, &ki) in row.iter_mut().zip(key) {
                    *s += ki * correction;
                }
                *vj = dot(row, query) * scale;
            }
            let norm = math::rms_norm(value, &m.norm, c.dense.rms_epsilon)?;
            math::native_rows::silu_f32_in_place(gate);
            for (g, n) in gate.iter_mut().zip(norm) {
                *g *= n;
            }
        }
        math::finite(&memory.ssm, "Qwen3.5 delta state")?;
        self.mm("ssm_out", &m.output, &z)
    }
}
