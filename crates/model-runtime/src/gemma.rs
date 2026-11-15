//! Dense Gemma graph translated from the frozen src/models/gemma.cpp.
//! Scaled inputs, full-head NeoX RoPE, pre-dot Q scaling and gated GELU.
//! Gemma2 adds per-branch post norms, SWA masks and attention/logit soft-caps.
use crate::llama::{KvLayer, LayerProjection};
use crate::{AdapterSet, Error, Fingerprint, Matrix, Result, check_epsilon, check_positive, math};

#[derive(Debug, Clone)]
pub struct GemmaConfig {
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
    /// None selects the first Gemma graph; Some selects the Gemma2 graph.
    pub second_generation: Option<Gemma2Config>,
}

#[derive(Debug, Clone)]
pub struct Gemma2Config {
    pub sliding_window: usize,
    pub sliding_layers: Vec<bool>,
    pub sliding_rope_base: f32,
    pub attention_soft_cap: f32,
    pub final_soft_cap: f32,
}
impl GemmaConfig {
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
                "Gemma full-head NeoX RoPE requires an even head dimension".into(),
            ));
        }
        if !self.rope_base.is_finite() || self.rope_base <= 0.0 {
            return Err(Error::InvalidConfig(
                "RoPE base must be finite and positive".into(),
            ));
        }
        if let Some(g2) = &self.second_generation {
            check_positive(&[("Gemma2 sliding window", g2.sliding_window)])?;
            for value in [
                g2.sliding_rope_base,
                g2.attention_soft_cap,
                g2.final_soft_cap,
            ] {
                if !value.is_finite() || value <= 0.0 {
                    return Err(Error::InvalidConfig(
                        "Gemma2 RoPE base and soft caps must be finite and positive".into(),
                    ));
                }
            }
        }
        self.kv_width()?
            .checked_mul(self.max_context)
            .ok_or_else(|| Error::InvalidConfig("Gemma KV size overflow".into()))?;
        self.qkv_width()?
            .checked_mul(std::mem::size_of::<f32>())
            .filter(|bytes| *bytes <= isize::MAX as usize)
            .ok_or_else(|| Error::InvalidConfig("Gemma projection byte size overflow".into()))?;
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
            .ok_or_else(|| Error::InvalidConfig("Gemma query width overflow".into()))
    }
    pub fn kv_width(&self) -> Result<usize> {
        check_positive(&[("heads", self.heads), ("kv_heads", self.kv_heads)])?;
        if !self.heads.is_multiple_of(self.kv_heads) {
            return Err(Error::InvalidConfig(
                "Gemma attention heads must divide evenly into KV groups".into(),
            ));
        }
        self.kv_heads
            .checked_mul(self.head_dim()?)
            .ok_or_else(|| Error::InvalidConfig("Gemma KV width overflow".into()))
    }
    pub fn qkv_width(&self) -> Result<usize> {
        let query = self.query_width()?;
        self.kv_width()?
            .checked_mul(2)
            .and_then(|n| n.checked_add(query))
            .ok_or_else(|| Error::InvalidConfig("Gemma QKV size overflow".into()))
    }
}

#[derive(Debug, Clone)]
pub enum GemmaQkv {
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
impl GemmaQkv {
    fn validate(&self, c: &GemmaConfig) -> Result<()> {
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
                query.shape(c.query_width()?, c.width, "Gemma query")?;
                key.shape(kv, c.width, "Gemma key")?;
                value.shape(kv, c.width, "Gemma value")?;
                (query_bias, key_bias, value_bias)
            }
            Self::Fused {
                projection,
                bias,
                query_bias,
                key_bias,
                value_bias,
            } => {
                projection.shape(c.qkv_width()?, c.width, "Gemma fused QKV")?;
                math::optional_bias(bias, c.qkv_width()?, "Gemma fused QKV bias")?;
                if bias.is_some()
                    && (query_bias.is_some() || key_bias.is_some() || value_bias.is_some())
                {
                    return Err(Error::InvalidConfig(
                        "Gemma fused and separate QKV biases cannot both be active".into(),
                    ));
                }
                (query_bias, key_bias, value_bias)
            }
        };
        math::optional_bias(q_bias, c.query_width()?, "Gemma query bias")?;
        math::optional_bias(k_bias, kv, "Gemma key bias")?;
        math::optional_bias(v_bias, kv, "Gemma value bias")?;
        Ok(())
    }
    fn project(
        &self,
        c: &GemmaConfig,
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
    fn weight(&self, name: &str) -> Option<&Matrix> {
        match (self, name) {
            (Self::Separate { query, .. }, "attn_q.weight") => Some(query),
            (Self::Separate { key, .. }, "attn_k.weight") => Some(key),
            (Self::Separate { value, .. }, "attn_v.weight") => Some(value),
            (Self::Fused { projection, .. }, "attn_qkv.weight") => Some(projection),
            _ => None,
        }
    }
    fn fingerprint(&self, hash: &mut Fingerprint) -> Result<()> {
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
            hash.try_matrix(matrix)?;
        }
        for bias in biases {
            hash.usize(usize::from(bias.is_some()));
            if let Some(bias) = bias {
                hash.floats(bias);
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct GemmaLayer {
    pub attention_norm: Vec<f32>,
    pub qkv: GemmaQkv,
    pub attention_output: Matrix,
    pub attention_post_norm: Option<Vec<f32>>,
    pub feed_forward_norm: Vec<f32>,
    pub feed_forward_post_norm: Option<Vec<f32>>,
    pub gate: Matrix,
    pub up: Matrix,
    pub down: Matrix,
}
impl GemmaLayer {
    fn validate(&self, c: &GemmaConfig) -> Result<()> {
        math::vector(&self.attention_norm, c.width, "Gemma attention RMS weights")?;
        math::vector(&self.feed_forward_norm, c.width, "Gemma FFN RMS weights")?;
        self.qkv.validate(c)?;
        self.attention_output
            .shape(c.width, c.query_width()?, "Gemma attention output")?;
        for (name, norm) in [
            ("Gemma2 attention post norm", &self.attention_post_norm),
            ("Gemma2 FFN post norm", &self.feed_forward_post_norm),
        ] {
            match (c.second_generation.is_some(), norm) {
                (true, Some(weights)) => math::vector(weights, c.width, name)?,
                (false, None) => {}
                _ => {
                    return Err(Error::InvalidConfig(
                        "Gemma generation and post norm tensors disagree".into(),
                    ));
                }
            }
        }
        self.gate.shape(c.feed_forward, c.width, "Gemma FFN gate")?;
        self.up.shape(c.feed_forward, c.width, "Gemma FFN up")?;
        self.down.shape(c.width, c.feed_forward, "Gemma FFN down")?;
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct GemmaWeights {
    pub token_embedding: Matrix,
    pub layers: Vec<GemmaLayer>,
    pub output_norm: Vec<f32>,
}
#[derive(Debug, Clone)]
pub struct GemmaModel {
    config: GemmaConfig,
    weights: GemmaWeights,
    fingerprint: u64,
}
impl GemmaModel {
    pub fn new(config: GemmaConfig, weights: GemmaWeights) -> Result<Self> {
        config.validate()?;
        check_positive(&[("layers", weights.layers.len())])?;
        weights
            .token_embedding
            .shape(config.vocabulary, config.width, "Gemma token embedding")?;
        math::vector(&weights.output_norm, config.width, "Gemma output norm")?;
        for layer in &weights.layers {
            layer.validate(&config)?;
        }
        if let Some(g2) = &config.second_generation
            && (g2.sliding_layers.len() != weights.layers.len()
                || !g2.sliding_layers.iter().any(|&x| x))
        {
            return Err(Error::InvalidConfig(
                "Gemma2 sliding pattern must match layer count and include a sliding layer".into(),
            ));
        }
        let mut result = Self {
            config,
            weights,
            fingerprint: 0,
        };
        result.fingerprint = result.calculate_fingerprint()?;
        Ok(result)
    }
    pub fn config(&self) -> &GemmaConfig {
        &self.config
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
        if name == "output.weight" {
            return Some(&self.weights.token_embedding);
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
        self.weights.token_embedding.row_owned(token as usize)
    }
    pub(crate) fn prepare_input(&self, hidden: &mut [f32]) -> Result<()> {
        if hidden.len() != self.config.width {
            return Err(Error::InvalidState("Gemma input width".into()));
        }
        math::finite(hidden, "Gemma input")?;
        let scale = (self.config.width as f32).sqrt();
        for x in hidden {
            *x *= scale;
        }
        Ok(())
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
        if hidden.len() != c.width || cache.len() != self.layer_count() || position >= c.max_context
        {
            return Err(Error::InvalidState(
                "Gemma input/cache shape or position".into(),
            ));
        }
        math::finite(&hidden, "Gemma input")?;
        let expected = position
            .checked_mul(c.kv_width()?)
            .ok_or_else(|| Error::InvalidState("Gemma KV position overflow".into()))?;
        if cache
            .iter()
            .any(|kv| kv.keys.len() != expected || kv.values.len() != expected)
        {
            return Err(Error::InvalidState(
                "Gemma KV length does not match position".into(),
            ));
        }
        self.prepare_input(&mut hidden)?;
        for (index, kv) in cache.iter_mut().enumerate() {
            if cancel() {
                return Err(Error::Cancelled);
            }
            let projected = self.project_layer(index, &hidden, position, adapters)?;
            kv.keys.extend(projected.key);
            kv.values.extend(projected.value);
            let sliding = c
                .second_generation
                .as_ref()
                .filter(|g2| g2.sliding_layers[index]);
            let visible_start =
                sliding.map_or(0, |g2| (position + 1).saturating_sub(g2.sliding_window));
            let attention =
                gemma_attention(&projected.query, &kv.keys, &kv.values, c, visible_start)?;
            hidden = self.finish_layer(index, hidden, &attention, adapters)?;
        }
        self.finish_hidden(&hidden, adapters)
    }

    /// The same projection is used by sequential and native layer-wise batches.
    /// Position limits belong to the caller: the native C context can use positions
    /// beyond the training-context length without changing ordinary unscaled RoPE.
    pub(crate) fn project_layer(
        &self,
        index: usize,
        hidden: &[f32],
        position: usize,
        adapters: &AdapterSet,
    ) -> Result<LayerProjection> {
        let c = &self.config;
        let layer = self.weights.layers.get(index).ok_or_else(|| {
            Error::InvalidState("Gemma layer projection index is outside the model".into())
        })?;
        let head_dim = c.head_dim()?;
        let normalized = math::rms_norm(hidden, &layer.attention_norm, c.rms_epsilon)?;
        let (mut q, mut k, v) = layer.qkv.project(c, index, &normalized, adapters)?;
        let sliding = c
            .second_generation
            .as_ref()
            .filter(|g2| g2.sliding_layers[index]);
        let rope_base = sliding.map_or(c.rope_base, |g2| g2.sliding_rope_base);
        math::rope_neox(&mut q, head_dim, position, rope_base);
        math::rope_neox(&mut k, head_dim, position, rope_base);
        let scale_width = if c.second_generation.is_some() && self.layer_count() == 46 {
            c.width / c.heads
        } else {
            head_dim
        };
        if scale_width == 0 {
            return Err(Error::InvalidConfig(
                "Gemma2 attention scale width is zero".into(),
            ));
        }
        let scale = (scale_width as f32).sqrt().recip();
        for x in &mut q {
            *x *= scale;
        }
        Ok(LayerProjection {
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
        let c = &self.config;
        let layer = self.weights.layers.get(index).ok_or_else(|| {
            Error::InvalidState("Gemma layer output index is outside the model".into())
        })?;
        let mut projected = adapters.multiply(
            &format!("blk.{index}.attn_output.weight"),
            &layer.attention_output,
            attention,
        )?;
        if let Some(norm) = &layer.attention_post_norm {
            projected = math::rms_norm(&projected, norm, c.rms_epsilon)?;
        }
        math::add(&mut hidden, &projected);
        let normalized = math::rms_norm(&hidden, &layer.feed_forward_norm, c.rms_epsilon)?;
        let mut gate = adapters.multiply(
            &format!("blk.{index}.ffn_gate.weight"),
            &layer.gate,
            &normalized,
        )?;
        let up = adapters.multiply(
            &format!("blk.{index}.ffn_up.weight"),
            &layer.up,
            &normalized,
        )?;
        for x in &mut gate {
            *x = math::gelu(*x);
        }
        for (gate, up) in gate.iter_mut().zip(up) {
            *gate *= up;
        }
        let mut output =
            adapters.multiply(&format!("blk.{index}.ffn_down.weight"), &layer.down, &gate)?;
        if let Some(norm) = &layer.feed_forward_post_norm {
            output = math::rms_norm(&output, norm, c.rms_epsilon)?;
        }
        math::add(&mut hidden, &output);
        adapters.control(index, &mut hidden);
        math::finite(&hidden, "Gemma layer output")?;
        Ok(hidden)
    }

    pub(crate) fn finish_hidden(
        &self,
        hidden: &[f32],
        adapters: &AdapterSet,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let c = &self.config;
        let embedding = math::rms_norm(hidden, &self.weights.output_norm, c.rms_epsilon)?;
        let mut logits =
            adapters.multiply("output.weight", &self.weights.token_embedding, &embedding)?;
        if let Some(g2) = &c.second_generation {
            let inverse_cap = g2.final_soft_cap.recip();
            for x in &mut logits {
                *x = llama_quant::cpu_math::tanh_f32(*x * inverse_cap) * g2.final_soft_cap;
            }
        }
        math::finite(&logits, "Gemma logits")?;
        Ok((embedding, logits))
    }
    fn calculate_fingerprint(&self) -> Result<u64> {
        let mut hash = Fingerprint::new();
        hash.bytes(b"gemma-dense-neox-v1");
        let c = &self.config;
        for value in [
            c.vocabulary,
            c.width,
            c.feed_forward,
            c.heads,
            c.head_dim,
            c.kv_heads,
            c.max_context,
            self.layer_count(),
        ] {
            hash.usize(value);
        }
        hash.floats(&[c.rms_epsilon, c.rope_base]);
        hash.try_matrix(&self.weights.token_embedding)?;
        hash.floats(&self.weights.output_norm);
        hash.usize(usize::from(c.second_generation.is_some()));
        if let Some(g2) = &c.second_generation {
            hash.usize(g2.sliding_window);
            hash.floats(&[
                g2.sliding_rope_base,
                g2.attention_soft_cap,
                g2.final_soft_cap,
            ]);
            for &sliding in &g2.sliding_layers {
                hash.usize(usize::from(sliding));
            }
        }
        for layer in &self.weights.layers {
            hash.floats(&layer.attention_norm);
            layer.qkv.fingerprint(&mut hash)?;
            hash.floats(&layer.feed_forward_norm);
            for norm in [&layer.attention_post_norm, &layer.feed_forward_post_norm]
                .into_iter()
                .flatten()
            {
                hash.floats(norm);
            }
            for matrix in [&layer.attention_output, &layer.gate, &layer.up, &layer.down] {
                hash.try_matrix(matrix)?;
            }
        }
        Ok(hash.finish())
    }
}

/// Keep the frozen 256-column padded softmax row and original physical column
/// numbers even when an early key is outside the sliding window. Compacting the
/// row changes the GNU SIMD reduction order.
fn gemma_attention(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    config: &GemmaConfig,
    visible_start: usize,
) -> Result<Vec<f32>> {
    let kv_width = config.kv_width()?;
    let count = keys.len() / kv_width;
    if query.len() != config.query_width()?
        || keys.len() != values.len()
        || !keys.len().is_multiple_of(kv_width)
        || count == 0
        || visible_start >= count
    {
        return Err(Error::InvalidState("Gemma attention shape".into()));
    }
    let row_len = count
        .checked_add(255)
        .map(|n| n / 256 * 256)
        .ok_or_else(|| Error::InvalidState("Gemma attention padding overflow".into()))?;
    let mut scores = Vec::new();
    scores
        .try_reserve_exact(row_len)
        .map_err(|_| Error::InvalidState("Gemma attention row allocation failed".into()))?;
    scores.resize(row_len, f32::NEG_INFINITY);
    let mut output = Vec::new();
    output
        .try_reserve_exact(query.len())
        .map_err(|_| Error::InvalidState("Gemma attention output allocation failed".into()))?;
    output.resize(query.len(), 0.0f64);
    let head_dim = config.head_dim;
    for head in 0..config.heads {
        scores.fill(f32::NEG_INFINITY);
        let kv_head = head / (config.heads / config.kv_heads);
        let q = &query[head * head_dim..(head + 1) * head_dim];
        for (token, score) in scores
            .iter_mut()
            .enumerate()
            .take(count)
            .skip(visible_start)
        {
            let offset = token * kv_width + kv_head * head_dim;
            let dot = q
                .iter()
                .zip(&keys[offset..offset + head_dim])
                .map(|(a, b)| f64::from(a * b))
                .sum::<f64>() as f32;
            let value = if let Some(g2) = &config.second_generation {
                llama_quant::cpu_math::tanh_f32(dot * g2.attention_soft_cap.recip())
                    * g2.attention_soft_cap
            } else {
                dot
            };
            if !value.is_finite() {
                return Err(Error::NonFinite("Gemma attention score".into()));
            }
            *score = value;
        }
        math::softmax(&mut scores)?;
        for (token, &probability) in scores.iter().enumerate().take(count).skip(visible_start) {
            let offset = token * kv_width + kv_head * head_dim;
            for d in 0..head_dim {
                output[head * head_dim + d] += f64::from(probability * values[offset + d]);
            }
        }
    }
    let result: Vec<f32> = output.into_iter().map(|x| x as f32).collect();
    math::finite(&result, "Gemma attention result")?;
    Ok(result)
}
