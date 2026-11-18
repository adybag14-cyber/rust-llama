//! OLMo2 flat Q/K RMS normalization, NeoX RoPE and post-branch RMS graph.
//! Sliding layers retain the strict Context's full cache and apply the source
//! window mask at absolute columns. Physical ring-cache scheduling is separate.
use crate::llama::{KvLayer, LayerProjection};
use crate::{AdapterSet, Error, Fingerprint, Matrix, PhiConfig, PhiRope, Result, math};

/// OLMo2 uses the frozen shared separate/fused attention projection contract.
pub type Olmo2Qkv = crate::PhiQkv;

#[derive(Debug, Clone)]
pub struct Olmo2Config {
    pub vocabulary: usize,
    pub width: usize,
    pub feed_forward: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub max_context: usize,
    pub norm_epsilon: f32,
    /// Global full-layer parameters. Sliding layers override scaling and gain.
    pub rope: PhiRope,
    /// Zero disables SWA. A positive value is the number of visible causal rows.
    pub sliding_window: usize,
    /// One source-resolved SWA decision per layer; short metadata arrays use false.
    pub sliding_layers: Vec<bool>,
}

impl Olmo2Config {
    pub fn validate(&self) -> Result<()> {
        if self.rope.factors.is_some() {
            return Err(Error::Unsupported(
                "OLMo2 does not create rotary factor tensors".into(),
            ));
        }
        self.projection_config().validate()?;
        if self.rope.dimensions != self.head_dim()? {
            return Err(Error::Unsupported(
                "OLMo2 requires full-head NeoX rotary dimensions".into(),
            ));
        }
        if self.sliding_layers.is_empty() || self.sliding_layers.len() > 512 {
            return Err(Error::InvalidConfig("OLMo2 requires 1..=512 layers".into()));
        }
        if self.sliding_window > i32::MAX as usize {
            return Err(Error::InvalidConfig(
                "OLMo2 window exceeds the native signed mask width".into(),
            ));
        }
        let any_sliding = self.sliding_layers.iter().any(|&value| value);
        if (self.sliding_window > 0) != any_sliding {
            return Err(Error::InvalidConfig(
                "OLMo2 positive window requires an active sliding layer; zero window requires none"
                    .into(),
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
        self.projection_config().qkv_width()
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
            rope: self.rope.clone(),
        }
    }
    fn rope_for_layer(&self, index: usize) -> PhiRope {
        let mut rope = self.rope.clone();
        if self.sliding_layers[index] {
            // Frozen llama_model_olmo2::get_rope_params keeps the global base,
            // even when rope.freq_base_swa is present in the model metadata.
            rope.frequency_scale = 1.0;
            rope.attention_factor = 1.0;
            rope.yarn = false;
        }
        rope
    }
}

#[derive(Debug, Clone)]
pub struct Olmo2Layer {
    pub qkv: Olmo2Qkv,
    pub query_norm: Vec<f32>,
    pub key_norm: Vec<f32>,
    pub attention_output: Matrix,
    pub post_attention_norm: Vec<f32>,
    pub gate: Matrix,
    pub up: Matrix,
    pub down: Matrix,
    pub post_feed_forward_norm: Vec<f32>,
}
impl Olmo2Layer {
    fn validate(&self, config: &Olmo2Config) -> Result<()> {
        self.qkv.validate(&config.projection_config())?;
        math::vector(&self.query_norm, config.width, "OLMo2 flat query norm")?;
        math::vector(&self.key_norm, config.kv_width()?, "OLMo2 flat key norm")?;
        math::vector(
            &self.post_attention_norm,
            config.width,
            "OLMo2 attention branch norm",
        )?;
        math::vector(
            &self.post_feed_forward_norm,
            config.width,
            "OLMo2 FFN branch norm",
        )?;
        self.attention_output
            .shape(config.width, config.width, "OLMo2 attention output")?;
        self.gate
            .shape(config.feed_forward, config.width, "OLMo2 FFN gate")?;
        self.up
            .shape(config.feed_forward, config.width, "OLMo2 FFN up")?;
        self.down
            .shape(config.width, config.feed_forward, "OLMo2 FFN down")?;
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct Olmo2Weights {
    pub token_embedding: Matrix,
    pub layers: Vec<Olmo2Layer>,
    pub output_norm: Vec<f32>,
    pub output: Matrix,
}
#[derive(Debug, Clone)]
pub struct Olmo2Model {
    config: Olmo2Config,
    weights: Olmo2Weights,
    fingerprint: u64,
}
impl Olmo2Model {
    pub fn new(config: Olmo2Config, weights: Olmo2Weights) -> Result<Self> {
        config.validate()?;
        if weights.layers.len() != config.sliding_layers.len() {
            return Err(Error::InvalidConfig(
                "OLMo2 layer/window pattern length mismatch".into(),
            ));
        }
        weights
            .token_embedding
            .shape(config.vocabulary, config.width, "OLMo2 token embedding")?;
        weights
            .output
            .shape(config.vocabulary, config.width, "OLMo2 required output")?;
        math::vector(&weights.output_norm, config.width, "OLMo2 output norm")?;
        for layer in &weights.layers {
            layer.validate(&config)?;
        }
        let mut model = Self {
            config,
            weights,
            fingerprint: 0,
        };
        model.fingerprint = model.calculate_fingerprint();
        Ok(model)
    }
    pub fn config(&self) -> &Olmo2Config {
        &self.config
    }
    pub fn weights(&self) -> &Olmo2Weights {
        &self.weights
    }
    pub fn layer_count(&self) -> usize {
        self.weights.layers.len()
    }
    pub fn fingerprint(&self) -> u64 {
        self.fingerprint
    }
    pub fn weight(&self, name: &str) -> Option<&Matrix> {
        if name == "token_embd.weight" {
            return Some(&self.weights.token_embedding);
        }
        if name == "output.weight" {
            return Some(&self.weights.output);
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
        position: usize,
        cache: &mut [KvLayer],
        adapters: &AdapterSet,
        cancel: &mut impl FnMut() -> bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let c = &self.config;
        crate::phi::check_step(
            &c.projection_config(),
            self.layer_count(),
            &hidden,
            position,
            cache,
        )?;
        let head = c.head_dim()?;
        let scale = (head as f32).sqrt().recip();
        for (index, kv) in cache.iter_mut().enumerate() {
            if cancel() {
                return Err(Error::Cancelled);
            }
            let projected = self.project_layer(index, &hidden, position, adapters)?;
            kv.keys.extend(projected.key);
            kv.values.extend(projected.value);
            let attention = self.attention(index, position, &projected.query, kv, head, scale)?;
            hidden = self.finish_layer(index, hidden, &attention, adapters)?;
        }
        self.finish_hidden(&hidden, adapters)
    }
    fn attention(
        &self,
        index: usize,
        position: usize,
        query: &[f32],
        kv: &KvLayer,
        head: usize,
        scale: f32,
    ) -> Result<Vec<f32>> {
        let c = &self.config;
        if !c.sliding_layers[index] {
            return math::attention(
                query, &kv.keys, &kv.values, c.heads, c.kv_heads, head, scale,
            );
        }
        let count = position
            .checked_add(1)
            .ok_or_else(|| Error::InvalidState("OLMo2 position overflow".into()))?;
        let first = count.saturating_sub(c.sliding_window);
        let offset = first
            .checked_mul(c.kv_width()?)
            .ok_or_else(|| Error::InvalidState("OLMo2 window offset overflow".into()))?;
        let mut columns = Vec::new();
        columns
            .try_reserve_exact(count - first)
            .map_err(|_| Error::InvalidState("OLMo2 window columns allocation failed".into()))?;
        columns.extend(first..count);
        let layout = math::AttentionLayout {
            row_len: math::AttentionLayout::contiguous_padded(count)?.row_len,
            columns: Some(&columns),
        };
        math::attention_with_layout(
            query,
            &kv.keys[offset..],
            &kv.values[offset..],
            c.heads,
            c.kv_heads,
            head,
            scale,
            layout,
        )
    }
    pub(crate) fn project_layer(
        &self,
        index: usize,
        hidden: &[f32],
        position: usize,
        adapters: &AdapterSet,
    ) -> Result<LayerProjection> {
        let c = &self.config;
        let layer =
            self.weights.layers.get(index).ok_or_else(|| {
                Error::InvalidState("OLMo2 projection layer outside model".into())
            })?;
        // Source build_qkv(..., false) retains [whole Q/K width, tokens].
        // These learned RMS operations precede the head reshapes and RoPE.
        let (q, k, value) = layer
            .qkv
            .project(&c.projection_config(), index, hidden, adapters)?;
        let mut query = math::rms_norm(&q, &layer.query_norm, c.norm_epsilon)?;
        let mut key = math::rms_norm(&k, &layer.key_norm, c.norm_epsilon)?;
        let rope = c.rope_for_layer(index);
        rope.apply(&mut query, c.head_dim()?, position)?;
        rope.apply(&mut key, c.head_dim()?, position)?;
        Ok(LayerProjection { query, key, value })
    }
    pub(crate) fn finish_layer(
        &self,
        index: usize,
        mut hidden: Vec<f32>,
        attention: &[f32],
        adapters: &AdapterSet,
    ) -> Result<Vec<f32>> {
        let c = &self.config;
        let layer = self
            .weights
            .layers
            .get(index)
            .ok_or_else(|| Error::InvalidState("OLMo2 finish layer outside model".into()))?;
        let projected = adapters.multiply(
            &format!("blk.{index}.attn_output.weight"),
            &layer.attention_output,
            attention,
        )?;
        let attention_branch =
            math::rms_norm(&projected, &layer.post_attention_norm, c.norm_epsilon)?;
        math::add(&mut hidden, &attention_branch);
        let mut gate = adapters.multiply(
            &format!("blk.{index}.ffn_gate.weight"),
            &layer.gate,
            &hidden,
        )?;
        let up = adapters.multiply(&format!("blk.{index}.ffn_up.weight"), &layer.up, &hidden)?;
        math::native_rows::silu_f32_in_place(&mut gate);
        for (gate, up) in gate.iter_mut().zip(up) {
            *gate *= up;
        }
        let down =
            adapters.multiply(&format!("blk.{index}.ffn_down.weight"), &layer.down, &gate)?;
        let ffn_branch = math::rms_norm(&down, &layer.post_feed_forward_norm, c.norm_epsilon)?;
        math::add(&mut hidden, &ffn_branch);
        adapters.control(index, &mut hidden);
        math::finite(&hidden, "OLMo2 layer output")?;
        Ok(hidden)
    }
    pub(crate) fn finish_hidden(
        &self,
        hidden: &[f32],
        adapters: &AdapterSet,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let embedding =
            math::rms_norm(hidden, &self.weights.output_norm, self.config.norm_epsilon)?;
        let logits = adapters.multiply("output.weight", &self.weights.output, &embedding)?;
        math::finite(&logits, "OLMo2 logits")?;
        Ok((embedding, logits))
    }
    fn calculate_fingerprint(&self) -> u64 {
        let mut hash = Fingerprint::new();
        hash.bytes(b"olmo2-flat-qk-post-rms-neox-swa-v1");
        self.config.projection_config().fingerprint(&mut hash);
        hash.usize(self.layer_count());
        hash.usize(self.config.sliding_window);
        for &sliding in &self.config.sliding_layers {
            hash.usize(usize::from(sliding));
        }
        hash.matrix(&self.weights.token_embedding);
        hash.matrix(&self.weights.output);
        hash.floats(&self.weights.output_norm);
        for layer in &self.weights.layers {
            layer.qkv.fingerprint(&mut hash);
            for values in [
                &layer.query_norm,
                &layer.key_norm,
                &layer.post_attention_norm,
                &layer.post_feed_forward_norm,
            ] {
                hash.floats(values);
            }
            for matrix in [&layer.attention_output, &layer.gate, &layer.up, &layer.down] {
                hash.matrix(matrix);
            }
        }
        hash.finish()
    }
}

#[cfg(test)]
#[path = "olmo2_unit_tests.rs"]
mod tests;
