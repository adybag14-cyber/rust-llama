//! State-space duality decoder following llama.cpp mamba2.cpp and
//! mamba-base.cpp, with grouped B/C, per-head decay and a gated group norm.
use crate::mamba::{RecurrentLayer, SsmMath};
use crate::{AdapterSet, Error, Fingerprint, Matrix, Result, check_epsilon, check_positive, math};

#[derive(Debug, Clone)]
pub struct Mamba2Config {
    pub vocabulary: usize,
    pub width: usize,
    pub inner: usize,
    pub state_size: usize,
    pub convolution_width: usize,
    /// One input-dependent time step per head, not per channel.
    pub time_step_rank: usize,
    pub groups: usize,
    pub max_context: usize,
    pub rms_epsilon: f32,
}

fn overflow() -> Error {
    Error::InvalidConfig("Mamba-2 dimension overflow".into())
}

impl Mamba2Config {
    pub fn convolution_channels(&self) -> Result<usize> {
        self.groups
            .checked_mul(self.state_size)
            .and_then(|v| v.checked_mul(2))
            .and_then(|v| v.checked_add(self.inner))
            .ok_or_else(overflow)
    }
    pub fn projection_width(&self) -> Result<usize> {
        self.convolution_channels()?
            .checked_add(self.inner)
            .and_then(|v| v.checked_add(self.time_step_rank))
            .ok_or_else(overflow)
    }
    pub fn validate(&self) -> Result<()> {
        check_positive(&[
            ("vocabulary", self.vocabulary),
            ("width", self.width),
            ("inner", self.inner),
            ("state size", self.state_size),
            ("convolution width", self.convolution_width),
            ("heads", self.time_step_rank),
            ("groups", self.groups),
            ("maximum context", self.max_context),
        ])?;
        check_epsilon(self.rms_epsilon)?;
        if !self.inner.is_multiple_of(self.time_step_rank)
            || !self.time_step_rank.is_multiple_of(self.groups)
        {
            return Err(Error::InvalidConfig(
                "Mamba-2 needs whole channels per head and whole heads per group".into(),
            ));
        }
        for (rows, cols) in [
            (self.inner, self.state_size),
            (self.convolution_channels()?, self.convolution_width),
            (self.projection_width()?, self.width),
            (self.width, self.inner),
            (self.vocabulary, self.width),
        ] {
            let n = rows
                .checked_mul(cols)
                .and_then(|n| n.checked_mul(size_of::<f32>()))
                .ok_or_else(overflow)?;
            if n > isize::MAX as usize {
                return Err(overflow());
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct Mamba2Layer {
    pub norm: Vec<f32>,
    /// Projection rows are ordered z, x, grouped B, grouped C, dt.
    pub input: Matrix,
    pub convolution: Matrix,
    pub convolution_bias: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub a: Vec<f32>,
    pub d: Vec<f32>,
    pub group_norm: Vec<f32>,
    pub output: Matrix,
}
impl Mamba2Layer {
    fn validate(&self, c: &Mamba2Config) -> Result<()> {
        let channels = c.convolution_channels()?;
        self.input
            .shape(c.projection_width()?, c.width, "Mamba-2 input projection")?;
        self.convolution
            .shape(channels, c.convolution_width, "Mamba-2 convolution")?;
        if self.convolution.packed_bytes().is_some() {
            return Err(Error::Unsupported(
                "Mamba-2 convolution requires scalar F32".into(),
            ));
        }
        self.output
            .shape(c.width, c.inner, "Mamba-2 output projection")?;
        for (v, n, key) in [
            (&self.norm, c.width, "input norm"),
            (&self.convolution_bias, channels, "convolution bias"),
            (&self.dt_bias, c.time_step_rank, "dt bias"),
            (&self.a, c.time_step_rank, "per-head A"),
            (&self.d, c.time_step_rank, "per-head D"),
            (&self.group_norm, c.inner, "group norm"),
        ] {
            math::vector(v, n, key)?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct Mamba2Weights {
    pub token_embedding: Matrix,
    pub layers: Vec<Mamba2Layer>,
    pub output_norm: Vec<f32>,
    pub output: Option<Matrix>,
}

#[derive(Debug, Clone)]
pub struct Mamba2Model {
    config: Mamba2Config,
    weights: Mamba2Weights,
    math: SsmMath,
    fingerprint: u64,
}

impl Mamba2Model {
    pub fn new(config: Mamba2Config, weights: Mamba2Weights) -> Result<Self> {
        config.validate()?;
        check_positive(&[("layers", weights.layers.len())])?;
        weights.token_embedding.shape(
            config.vocabulary,
            config.width,
            "Mamba-2 token embedding",
        )?;
        math::vector(&weights.output_norm, config.width, "Mamba-2 output norm")?;
        if let Some(m) = &weights.output {
            m.shape(config.vocabulary, config.width, "Mamba-2 output")?;
        }
        for l in &weights.layers {
            l.validate(&config)?;
        }
        let mut model = Self {
            config,
            weights,
            math: SsmMath::Frozen,
            fingerprint: 0,
        };
        model.fingerprint = model.calculate_fingerprint();
        Ok(model)
    }
    pub fn config(&self) -> &Mamba2Config {
        &self.config
    }
    pub fn weights(&self) -> &Mamba2Weights {
        &self.weights
    }
    pub fn layer_count(&self) -> usize {
        self.weights.layers.len()
    }
    pub fn fingerprint(&self) -> u64 {
        self.fingerprint
    }
    pub fn set_ssm_math(&mut self, profile: SsmMath) {
        if self.math != profile {
            self.math = profile;
            self.fingerprint = self.calculate_fingerprint();
        }
    }
    fn output_weight(&self) -> &Matrix {
        self.weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embedding)
    }
    pub fn weight(&self, name: &str) -> Option<&Matrix> {
        if name == "output.weight" {
            return Some(self.output_weight());
        }
        let (index, field) = name.strip_prefix("blk.")?.split_once('.')?;
        let i = index.parse::<usize>().ok()?;
        if i.to_string() != index {
            return None;
        }
        let layer = self.weights.layers.get(i)?;
        match field {
            "ssm_in.weight" => Some(&layer.input),
            "ssm_out.weight" => Some(&layer.output),
            _ => None,
        }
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
    pub(crate) fn step(
        &self,
        mut hidden: Vec<f32>,
        state: &mut [RecurrentLayer],
        adapters: &AdapterSet,
        cancel: &mut impl FnMut() -> bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let c = &self.config;
        let channels = c.convolution_channels()?;
        let group_width = c.inner / c.groups;
        let channels_per_head = c.inner / c.time_step_rank;
        let heads_per_group = c.time_step_rank / c.groups;
        let prior = c.convolution_width - 1;
        if state.len() != self.layer_count() {
            return Err(Error::InvalidState("Mamba-2 layer count".into()));
        }
        for (i, (layer, memory)) in self.weights.layers.iter().zip(state).enumerate() {
            if cancel() {
                return Err(Error::Cancelled);
            }
            if memory.convolution.len() != channels * prior
                || memory.ssm.len() != c.inner * c.state_size
            {
                return Err(Error::InvalidState("Mamba-2 state dimensions".into()));
            }
            let normalized = math::rms_norm(&hidden, &layer.norm, c.rms_epsilon)?;
            let mut projection =
                adapters.multiply(&format!("blk.{i}.ssm_in.weight"), &layer.input, &normalized)?;
            let (gate, rest) = projection.split_at_mut(c.inner);
            let (xbc, dt) = rest.split_at_mut(channels);
            for (ch, sample) in xbc.iter_mut().enumerate() {
                let old = &mut memory.convolution[ch * prior..(ch + 1) * prior];
                let kernel = layer.convolution.row(ch)?;
                let mut sum = 0.0f32;
                for (&value, &weight) in old.iter().zip(kernel) {
                    sum += value * weight;
                }
                sum += *sample * kernel[prior];
                if prior > 0 {
                    old.rotate_left(1);
                    old[prior - 1] = *sample;
                }
                *sample = sum + layer.convolution_bias[ch];
            }
            math::native_rows::silu_f32_in_place(xbc);
            let (x, bc) = xbc.split_at(c.inner);
            let (b, readout) = bc.split_at(c.groups * c.state_size);
            // SWIGLU_SPLIT applies SiLU to z, separately per head. In
            // particular, a scalar tail must not spill into the next head.
            for (h, values) in gate.chunks_exact_mut(channels_per_head).enumerate() {
                math::native_rows::silu_f32_in_place(values);
                let delta = self.math.softplus(dt[h] + layer.dt_bias[h]);
                let decay = (delta * layer.a[h]).exp();
                let group = h / heads_per_group;
                for (j, value) in values.iter_mut().enumerate() {
                    let ch = h * channels_per_head + j;
                    let scaled = x[ch] * delta;
                    let range = ch * c.state_size..(ch + 1) * c.state_size;
                    let mut sum = 0.0f32;
                    for (s, item) in memory.ssm[range].iter_mut().enumerate() {
                        let q = group * c.state_size + s;
                        *item = *item * decay + b[q] * scaled;
                        sum += *item * readout[q];
                    }
                    *value *= sum + x[ch] * layer.d[h];
                }
            }
            for (group, scale) in gate
                .chunks_exact_mut(group_width)
                .zip(layer.group_norm.chunks_exact(group_width))
            {
                math::rms_normalize_unweighted(group, c.rms_epsilon)?;
                for (value, &weight) in group.iter_mut().zip(scale) {
                    *value *= weight;
                }
            }
            let output =
                adapters.multiply(&format!("blk.{i}.ssm_out.weight"), &layer.output, gate)?;
            math::add(&mut hidden, &output);
            adapters.control(i, &mut hidden);
            math::finite(&hidden, "Mamba-2 layer output")?;
            math::finite(&memory.ssm, "Mamba-2 recurrent state")?;
        }
        let embedding = math::rms_norm(&hidden, &self.weights.output_norm, c.rms_epsilon)?;
        let logits = adapters.multiply("output.weight", self.output_weight(), &embedding)?;
        Ok((embedding, logits))
    }
    fn calculate_fingerprint(&self) -> u64 {
        let mut hash = Fingerprint::new();
        hash.bytes(b"mamba2-f32-v1");
        let c = &self.config;
        for n in [
            c.vocabulary,
            c.width,
            c.inner,
            c.state_size,
            c.convolution_width,
            c.time_step_rank,
            c.groups,
            c.max_context,
            self.layer_count(),
            usize::from(self.weights.output.is_some()),
            usize::from(self.math == SsmMath::Log1p),
        ] {
            hash.usize(n);
        }
        hash.floats(&[c.rms_epsilon]);
        hash.matrix(&self.weights.token_embedding);
        hash.floats(&self.weights.output_norm);
        if let Some(m) = &self.weights.output {
            hash.matrix(m);
        }
        for l in &self.weights.layers {
            for m in [&l.input, &l.convolution, &l.output] {
                hash.matrix(m);
            }
            for v in [
                &l.norm,
                &l.convolution_bias,
                &l.dt_bias,
                &l.a,
                &l.d,
                &l.group_norm,
            ] {
                hash.floats(v);
            }
        }
        hash.finish()
    }
}
