//! Dense Qwen3 graph translated from the frozen src/models/qwen3.cpp.
//! Independent attention width and learned per-head Q/K RMS precede full-head NeoX RoPE.
//! The bounded causal LM slice uses the frozen scalar CPU arithmetic profiles.
use crate::llama::KvLayer;
use crate::{AdapterSet, Error, Fingerprint, Matrix, Result, check_positive, math};

use crate::dense::normalize_heads;
pub use crate::dense::{DenseConfig as Qwen3Config, DenseQkv as Qwen3Qkv};

#[derive(Debug, Clone)]
pub struct Qwen3Layer {
    pub attention_norm: Vec<f32>,
    pub qkv: Qwen3Qkv,
    pub attention_output: Matrix,
    pub query_norm: Vec<f32>,
    pub key_norm: Vec<f32>,
    pub feed_forward_norm: Vec<f32>,
    pub gate: Matrix,
    pub up: Matrix,
    pub down: Matrix,
}
impl Qwen3Layer {
    fn validate(&self, c: &Qwen3Config) -> Result<()> {
        math::vector(&self.attention_norm, c.width, "Qwen3 attention RMS weights")?;
        math::vector(&self.feed_forward_norm, c.width, "Qwen3 FFN RMS weights")?;
        self.qkv.validate(c)?;
        self.attention_output
            .shape(c.width, c.query_width()?, "Qwen3 attention output")?;
        math::vector(
            &self.query_norm,
            c.head_dim()?,
            "Qwen3 per-head query RMS weights",
        )?;
        math::vector(
            &self.key_norm,
            c.head_dim()?,
            "Qwen3 per-head key RMS weights",
        )?;
        self.gate.shape(c.feed_forward, c.width, "Qwen3 FFN gate")?;
        self.up.shape(c.feed_forward, c.width, "Qwen3 FFN up")?;
        self.down.shape(c.width, c.feed_forward, "Qwen3 FFN down")?;
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct Qwen3Weights {
    pub token_embedding: Matrix,
    pub layers: Vec<Qwen3Layer>,
    pub output_norm: Vec<f32>,
    pub output: Option<Matrix>,
}
#[derive(Debug, Clone)]
pub struct Qwen3Model {
    config: Qwen3Config,
    weights: Qwen3Weights,
    pub(crate) rope: crate::rope::RopePlan,
    fingerprint: u64,
}
impl Qwen3Model {
    pub fn new(config: Qwen3Config, weights: Qwen3Weights) -> Result<Self> {
        Self::new_with_rope(config, weights, crate::RopeScaling::default())
    }
    pub fn new_with_rope(
        config: Qwen3Config,
        weights: Qwen3Weights,
        scaling: crate::RopeScaling,
    ) -> Result<Self> {
        config.validate()?;
        check_positive(&[("layers", weights.layers.len())])?;
        weights
            .token_embedding
            .shape(config.vocabulary, config.width, "Qwen3 token embedding")?;
        math::vector(&weights.output_norm, config.width, "Qwen3 output norm")?;
        if let Some(output) = &weights.output {
            output.shape(config.vocabulary, config.width, "Qwen3 output")?;
        }
        for layer in &weights.layers {
            layer.validate(&config)?;
        }
        let rope = scaling.plan(
            config.head_dim()?,
            config.rope_base,
            config.max_context,
            crate::rope::LayerScale::Global,
            Vec::new(),
        )?;
        let mut result = Self {
            rope,
            config,
            weights,
            fingerprint: 0,
        };
        result.fingerprint = result.calculate_fingerprint();
        Ok(result)
    }
    pub fn config(&self) -> &Qwen3Config {
        &self.config
    }
    pub fn weights(&self) -> &Qwen3Weights {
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
            return Some(
                self.weights
                    .output
                    .as_ref()
                    .unwrap_or(&self.weights.token_embedding),
            );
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
        let head_dim = c.head_dim()?;
        let scale = (head_dim as f32).sqrt().recip();
        let angles = self.rope.at(position as f32)?;
        for (index, kv) in cache.iter_mut().enumerate() {
            if cancel() {
                return Err(Error::Cancelled);
            }
            let crate::llama::LayerProjection {
                query: q,
                key: k,
                value: v,
            } = self.project_layer(index, &hidden, &angles, adapters)?;
            kv.keys.extend(k);
            kv.values.extend(v);
            let attention = math::attention(
                &q, &kv.keys, &kv.values, c.heads, c.kv_heads, head_dim, scale,
            )?;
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
        let layer = &self.weights.layers[index];
        let head_dim = c.head_dim()?;
        let normalized = math::rms_norm(hidden, &layer.attention_norm, c.rms_epsilon)?;
        let (mut q, mut k, v) = layer.qkv.project(c, index, &normalized, adapters)?;
        normalize_heads(&mut q, &layer.query_norm, head_dim, c.rms_epsilon)?;
        normalize_heads(&mut k, &layer.key_norm, head_dim, c.rms_epsilon)?;
        angles.neox(&mut q, head_dim);
        angles.neox(&mut k, head_dim);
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
        let projected = adapters.multiply(
            &format!("blk.{index}.attn_output.weight"),
            &layer.attention_output,
            attention,
        )?;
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
        math::native_rows::silu_f32_in_place(&mut gate);
        for (gate, up) in gate.iter_mut().zip(up) {
            *gate *= up;
        }
        let output =
            adapters.multiply(&format!("blk.{index}.ffn_down.weight"), &layer.down, &gate)?;
        math::add(&mut hidden, &output);
        adapters.control(index, &mut hidden);
        math::finite(&hidden, "Qwen3 layer output")?;
        Ok(hidden)
    }
    pub(crate) fn finish_hidden(
        &self,
        hidden: &[f32],
        adapters: &AdapterSet,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let c = self.config();
        let embedding = math::rms_norm(hidden, &self.weights.output_norm, c.rms_epsilon)?;
        let output = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embedding);
        let logits = adapters.multiply("output.weight", output, &embedding)?;
        math::finite(&logits, "Qwen3 logits")?;
        Ok((embedding, logits))
    }
    fn calculate_fingerprint(&self) -> u64 {
        let mut hash = Fingerprint::new();
        self.rope.fingerprint(&mut hash);
        hash.bytes(b"qwen3-dense-neox-v1");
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
        hash.matrix(&self.weights.token_embedding);
        hash.floats(&self.weights.output_norm);
        hash.usize(usize::from(self.weights.output.is_some()));
        if let Some(output) = &self.weights.output {
            hash.matrix(output);
        }
        for layer in &self.weights.layers {
            hash.floats(&layer.attention_norm);
            layer.qkv.fingerprint(&mut hash);
            hash.floats(&layer.query_norm);
            hash.floats(&layer.key_norm);
            hash.floats(&layer.feed_forward_norm);
            for matrix in [&layer.attention_output, &layer.gate, &layer.up, &layer.down] {
                hash.matrix(matrix);
            }
        }
        hash.finish()
    }
}
