//! Text decoder graphs for Gemma, Gemma 2 and Gemma 3.
//!
//! GGUF stores the effective RMS weights (the checkpoint's +1 shift has
//! already happened). Every layer retains its complete KV state for rewind;
//! local attention masks earlier positions without altering the state format.
use crate::{
    AdapterSet, DenseConfig, DenseQkv, Error, Fingerprint, Matrix, Result, check_positive,
    dense::normalize_heads, llama::KvLayer, math, registry,
};

#[derive(Debug, Clone)]
pub struct SlidingWindow {
    /// Number of visible rows including the current query.
    pub size: usize,
    /// One flag per layer; true means local, false means full-context.
    pub local: Vec<bool>,
    pub rope_base: f32,
}

#[derive(Debug, Clone)]
pub enum GemmaVariant {
    Gemma,
    Gemma2 {
        window: SlidingWindow,
        attention_cap: f32,
        final_cap: f32,
    },
    Gemma3 {
        window: Option<SlidingWindow>,
        final_cap: Option<f32>,
    },
}
impl GemmaVariant {
    pub(crate) fn window(&self) -> Option<&SlidingWindow> {
        match self {
            Self::Gemma => None,
            Self::Gemma2 { window, .. } => Some(window),
            Self::Gemma3 { window, .. } => window.as_ref(),
        }
    }
    pub(crate) fn caps(&self) -> (Option<f32>, Option<f32>) {
        match self {
            Self::Gemma => (None, None),
            Self::Gemma2 {
                attention_cap,
                final_cap,
                ..
            } => (Some(*attention_cap), Some(*final_cap)),
            Self::Gemma3 { final_cap, .. } => (None, *final_cap),
        }
    }
    pub fn architecture(&self) -> &'static registry::Architecture {
        &registry::ARCHITECTURES[match self {
            Self::Gemma => 51,
            Self::Gemma2 { .. } => 52,
            Self::Gemma3 { .. } => 53,
        }]
    }
    fn query_scale(&self, config: &DenseConfig, layers: usize) -> Result<f32> {
        if let Some(window) = self.window()
            && (window.size == 0
                || window.size > i32::MAX as usize
                || window.local.len() != layers
                || !window.rope_base.is_finite()
                || window.rope_base <= 0.0)
        {
            return Err(Error::InvalidConfig(
                "invalid Gemma sliding window, pattern length or local RoPE base".into(),
            ));
        }
        let (attn, output) = self.caps();
        for limit in [attn, output].into_iter().flatten() {
            if !limit.is_finite() || limit <= 0.0 || !limit.recip().is_finite() {
                return Err(Error::InvalidConfig("invalid Gemma soft cap".into()));
            }
        }
        // The two 27B variants scale by the model width per query head,
        // which differs from the key width recorded in GGUF.
        let scale_dim = match (self, layers) {
            (Self::Gemma2 { .. }, 46) | (Self::Gemma3 { .. }, 62) => {
                crate::checked_head_dimension(config.width, config.heads)?
            }
            _ => config.head_dim()?,
        };
        Ok((scale_dim as f32).sqrt().recip())
    }
}

#[derive(Debug, Clone)]
pub struct GemmaLayer {
    pub attention_norm: Vec<f32>,
    pub qkv: DenseQkv,
    /// Gemma 3 only: one learned RMS vector shared across each set of heads.
    pub query_key_norm: Option<(Vec<f32>, Vec<f32>)>,
    pub attention_output: Matrix,
    pub feed_forward_norm: Vec<f32>,
    pub gate: Matrix,
    pub up: Matrix,
    pub down: Matrix,
    /// Gemma 2/3: post-attention and post-FFN RMS weights before residuals.
    pub post_norm: Option<(Vec<f32>, Vec<f32>)>,
}
impl GemmaLayer {
    fn validate(&self, c: &DenseConfig, variant: &GemmaVariant) -> Result<()> {
        if self.query_key_norm.is_some() != matches!(variant, GemmaVariant::Gemma3 { .. })
            || self.post_norm.is_some() == matches!(variant, GemmaVariant::Gemma)
        {
            return Err(Error::InvalidConfig(
                "Gemma variant requires exact QK/post norm groups".into(),
            ));
        }
        math::vector(&self.attention_norm, c.width, "Gemma attention norm")?;
        math::vector(&self.feed_forward_norm, c.width, "Gemma FFN norm")?;
        if let Some((q, k)) = &self.query_key_norm {
            math::vector(q, c.head_dim, "Gemma query norm")?;
            math::vector(k, c.head_dim, "Gemma key norm")?;
        }
        if let Some((attention, ffn)) = &self.post_norm {
            math::vector(attention, c.width, "Gemma post-attention norm")?;
            math::vector(ffn, c.width, "Gemma post-FFN norm")?;
        }
        self.qkv.validate(c)?;
        self.attention_output
            .shape(c.width, c.query_width()?, "Gemma attention output")?;
        self.gate.shape(c.feed_forward, c.width, "Gemma gate")?;
        self.up
            .shape(c.feed_forward, c.width, "Gemma up projection")?;
        self.down
            .shape(c.width, c.feed_forward, "Gemma down projection")
    }
}

#[derive(Debug, Clone)]
pub struct GemmaWeights {
    pub token_embedding: Matrix,
    pub layers: Vec<GemmaLayer>,
    pub output_norm: Vec<f32>,
    /// Gemma 3 may supply a separate LM head; the earlier variants tie it.
    pub output: Option<Matrix>,
}
#[derive(Debug, Clone)]
pub struct GemmaModel {
    config: DenseConfig,
    variant: GemmaVariant,
    weights: GemmaWeights,
    query_scale: f32,
    pub(crate) rope: crate::rope::RopePlan,
    pub(crate) local_rope: Option<Box<crate::rope::RopePlan>>,
    fingerprint: u64,
}
impl GemmaModel {
    pub fn new(config: DenseConfig, variant: GemmaVariant, weights: GemmaWeights) -> Result<Self> {
        Self::new_with_rope(config, variant, weights, crate::RopeScaling::default())
    }
    pub fn new_with_rope(
        config: DenseConfig,
        variant: GemmaVariant,
        weights: GemmaWeights,
        scaling: crate::RopeScaling,
    ) -> Result<Self> {
        config.validate()?;
        check_positive(&[("layers", weights.layers.len())])?;
        let query_scale = variant.query_scale(&config, weights.layers.len())?;
        weights
            .token_embedding
            .shape(config.vocabulary, config.width, "Gemma token embedding")?;
        math::vector(&weights.output_norm, config.width, "Gemma output norm")?;
        if let Some(output) = &weights.output {
            if !matches!(variant, GemmaVariant::Gemma3 { .. }) {
                return Err(Error::InvalidConfig(
                    "Gemma 1/2 must use tied embeddings".into(),
                ));
            }
            output.shape(config.vocabulary, config.width, "Gemma output")?;
        }
        for layer in &weights.layers {
            layer.validate(&config, &variant)?;
        }
        let rope = scaling.plan(
            config.head_dim,
            config.rope_base,
            config.max_context,
            crate::rope::LayerScale::Global,
            Vec::new(),
        )?;
        let local_rope = variant
            .window()
            .map(|window| {
                let layer = if matches!(&variant, GemmaVariant::Gemma2 { .. }) {
                    crate::rope::LayerScale::Training
                } else {
                    crate::rope::LayerScale::Unity
                };
                scaling
                    .plan(
                        config.head_dim,
                        window.rope_base,
                        config.max_context,
                        layer,
                        Vec::new(),
                    )
                    .map(Box::new)
            })
            .transpose()?;
        let mut model = Self {
            rope,
            local_rope,
            config,
            variant,
            weights,
            query_scale,
            fingerprint: 0,
        };
        model.fingerprint = model.calculate_fingerprint();
        Ok(model)
    }
    pub fn config(&self) -> &DenseConfig {
        &self.config
    }
    pub fn variant(&self) -> &GemmaVariant {
        &self.variant
    }
    pub fn weights(&self) -> &GemmaWeights {
        &self.weights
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
                        .unwrap_or(&self.weights.token_embedding),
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
            "attn_output.weight" => Some(&layer.attention_output),
            "ffn_gate.weight" => Some(&layer.gate),
            "ffn_up.weight" => Some(&layer.up),
            "ffn_down.weight" => Some(&layer.down),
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
    pub(crate) fn step(
        &self,
        mut hidden: Vec<f32>,
        from_token: bool,
        position: usize,
        cache: &mut [KvLayer],
        adapters: &AdapterSet,
        cancel: &mut impl FnMut() -> bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let c = &self.config;
        self.prepare_input(&mut hidden, from_token)?;
        let (attention_cap, _) = self.variant.caps();
        let layout = math::AttentionLayout::contiguous_padded(
            position
                .checked_add(1)
                .ok_or_else(|| Error::InvalidState("Gemma row overflow".into()))?,
        )?;
        let previous = c
            .kv_width()?
            .checked_mul(position)
            .ok_or_else(|| Error::InvalidState("Gemma state size overflow".into()))?;
        if cache.len() != self.layer_count()
            || cache
                .iter()
                .any(|kv| kv.keys.len() != previous || kv.values.len() != previous)
        {
            return Err(Error::InvalidState(
                "Gemma KV rows do not match the sequence position".into(),
            ));
        }
        let angles = self.rope.at(position as f32)?;
        let local_angles = self
            .local_rope
            .as_ref()
            .map(|plan| plan.at(position as f32))
            .transpose()?;
        for (index, kv) in cache.iter_mut().enumerate() {
            if cancel() {
                return Err(Error::Cancelled);
            }
            let window = self.variant.window().filter(|window| window.local[index]);
            let angles = local_angles
                .as_ref()
                .filter(|_| window.is_some())
                .unwrap_or(&angles);
            let crate::llama::LayerProjection {
                query: q,
                key: k,
                value: v,
            } = self.project_layer(index, &hidden, angles, adapters)?;
            kv.keys.extend(k);
            kv.values.extend(v);
            let attention = math::attention_with_policy(
                &q,
                &kv.keys,
                &kv.values,
                c.heads,
                c.kv_heads,
                c.head_dim,
                1.0,
                layout,
                math::AttentionPolicy {
                    window: window.map(|x| x.size),
                    cap: attention_cap,
                    kv_stride: None,
                },
            )?;
            hidden = self.finish_layer(index, hidden, &attention, adapters)?;
        }
        self.finish_hidden(&hidden, adapters)
    }
    pub(crate) fn prepare_input(&self, hidden: &mut [f32], from_token: bool) -> Result<()> {
        let c = self.config();
        if from_token || !matches!(self.variant, GemmaVariant::Gemma3 { .. }) {
            let scale = (c.width as f32).sqrt();
            for x in hidden.iter_mut() {
                *x *= scale;
            }
            math::finite(hidden, "Gemma scaled input")?;
        }
        Ok(())
    }
    pub(crate) fn project_layer(
        &self,
        index: usize,
        hidden: &[f32],
        angles: &crate::rope::Angles,
        adapters: &AdapterSet,
    ) -> Result<crate::llama::LayerProjection> {
        let c = self.config();
        let layer = &self.weights.layers[index];
        let normalized = math::rms_norm(hidden, &layer.attention_norm, c.rms_epsilon)?;
        let (mut q, mut k, v) = layer.qkv.project(c, index, &normalized, adapters)?;
        if let Some((query, key)) = &layer.query_key_norm {
            normalize_heads(&mut q, query, c.head_dim, c.rms_epsilon)?;
            normalize_heads(&mut k, key, c.head_dim, c.rms_epsilon)?;
        }
        angles.neox(&mut q, c.head_dim);
        angles.neox(&mut k, c.head_dim);
        // Pre-scale Q before the dot product (and before soft-capping),
        // rather than scaling the completed logits inside softmax.
        for value in &mut q {
            *value *= self.query_scale;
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
        let layer = &self.weights.layers[index];
        let project = |name: &str, weight: &Matrix, input: &[f32]| {
            adapters.multiply(&format!("blk.{index}.{name}.weight"), weight, input)
        };
        let mut projected = project("attn_output", &layer.attention_output, attention)?;
        if let Some((post, _)) = &layer.post_norm {
            projected = math::rms_norm(&projected, post, c.rms_epsilon)?;
        }
        math::add(&mut hidden, &projected);
        let normalized = math::rms_norm(&hidden, &layer.feed_forward_norm, c.rms_epsilon)?;
        let mut gate = project("ffn_gate", &layer.gate, &normalized)?;
        let up = project("ffn_up", &layer.up, &normalized)?;
        for (gate, up) in gate.iter_mut().zip(up) {
            *gate = math::gelu(*gate) * up;
        }
        let mut ffn = project("ffn_down", &layer.down, &gate)?;
        if let Some((_, post)) = &layer.post_norm {
            ffn = math::rms_norm(&ffn, post, c.rms_epsilon)?;
        }
        math::add(&mut hidden, &ffn);
        adapters.control(index, &mut hidden);
        math::finite(&hidden, "Gemma layer output")?;
        Ok(hidden)
    }
    pub(crate) fn finish_hidden(
        &self,
        hidden: &[f32],
        adapters: &AdapterSet,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let c = self.config();
        let (_, final_cap) = self.variant.caps();
        let embedding = math::rms_norm(hidden, &self.weights.output_norm, c.rms_epsilon)?;
        let output = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embedding);
        let mut logits = adapters.multiply("output.weight", output, &embedding)?;
        if let Some(limit) = final_cap {
            for logit in &mut logits {
                *logit = (*logit * limit.recip()).tanh() * limit;
            }
        }
        math::finite(&logits, "Gemma logits")?;
        Ok((embedding, logits))
    }
    fn calculate_fingerprint(&self) -> u64 {
        let mut hash = Fingerprint::new();
        self.rope.fingerprint(&mut hash);
        if let Some(local) = &self.local_rope {
            local.fingerprint(&mut hash);
        }
        hash.bytes(b"gemma-causal-v1");
        let c = &self.config;
        for n in [
            self.variant.architecture().id as usize,
            c.vocabulary,
            c.width,
            c.feed_forward,
            c.heads,
            c.head_dim,
            c.kv_heads,
            c.max_context,
            self.layer_count(),
        ] {
            hash.usize(n);
        }
        let (attn, final_cap) = self.variant.caps();
        hash.floats(&[
            c.rms_epsilon,
            c.rope_base,
            attn.unwrap_or(0.0),
            final_cap.unwrap_or(0.0),
        ]);
        hash.usize(usize::from(self.variant.window().is_some()));
        if let Some(window) = self.variant.window() {
            hash.usize(window.size);
            hash.floats(&[window.rope_base]);
            for &local in &window.local {
                hash.usize(usize::from(local));
            }
        }
        hash.matrix(&self.weights.token_embedding);
        hash.floats(&self.weights.output_norm);
        hash.usize(usize::from(self.weights.output.is_some()));
        if let Some(output) = &self.weights.output {
            hash.matrix(output);
        }
        for layer in &self.weights.layers {
            hash.floats(&layer.attention_norm);
            layer.qkv.fingerprint(&mut hash);
            hash.floats(&layer.feed_forward_norm);
            for (first, second) in [&layer.query_key_norm, &layer.post_norm]
                .into_iter()
                .flatten()
            {
                hash.floats(first);
                hash.floats(second);
            }
            for matrix in [&layer.attention_output, &layer.gate, &layer.up, &layer.down] {
                hash.matrix(matrix);
            }
        }
        hash.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn config() -> DenseConfig {
        DenseConfig {
            vocabulary: 16,
            width: 12,
            feed_forward: 20,
            heads: 2,
            head_dim: 4,
            kv_heads: 1,
            max_context: 16,
            rms_epsilon: 1e-5,
            rope_base: 10000.0,
        }
    }

    #[test]
    fn width_per_query_head_is_selected_only_for_matching_27b_graphs() {
        let window = |layers| SlidingWindow {
            size: 4096,
            local: vec![true; layers],
            rope_base: 10000.0,
        };
        let g2 = |layers| GemmaVariant::Gemma2 {
            window: window(layers),
            attention_cap: 50.0,
            final_cap: 30.0,
        };
        let g3 = GemmaVariant::Gemma3 {
            window: None,
            final_cap: None,
        };
        let c = config();
        let by_width = 6f32.sqrt().recip();
        assert_eq!(g2(46).query_scale(&c, 46).unwrap(), by_width);
        assert_eq!(g2(42).query_scale(&c, 42).unwrap(), 0.5);
        assert_eq!(g3.query_scale(&c, 62).unwrap(), by_width);
        assert_eq!(g3.query_scale(&c, 46).unwrap(), 0.5);
        assert_eq!(GemmaVariant::Gemma.query_scale(&c, 46).unwrap(), 0.5);
        assert!(g2(2).query_scale(&c, 3).is_err());
    }
}
