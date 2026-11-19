//! Phi-3 graph from frozen src/models/phi3.cpp.
//! RMS normalization, Q pre-scaling and sequential fused gate/up SwiGLU.
use crate::llama::KvLayer;
use crate::phi::{PhiConfig, PhiQkv, check_step};
use crate::{AdapterSet, Error, Fingerprint, Matrix, Result, check_positive, math};
#[derive(Debug, Clone)]
pub struct Phi3Layer {
    pub attention_norm: Vec<f32>,
    pub qkv: PhiQkv,
    pub attention_output: Matrix,
    pub feed_forward_norm: Vec<f32>,
    /// First half is SiLU's argument, second half is its multiplicative input.
    pub up: Matrix,
    pub down: Matrix,
}
impl Phi3Layer {
    fn validate(&self, c: &PhiConfig) -> Result<()> {
        math::vector(&self.attention_norm, c.width, "Phi-3 attention norm")?;
        math::vector(&self.feed_forward_norm, c.width, "Phi-3 FFN norm")?;
        self.qkv.validate(c)?;
        self.attention_output
            .shape(c.width, c.width, "Phi-3 attention output")?;
        self.up.shape(
            c.feed_forward
                .checked_mul(2)
                .ok_or_else(|| Error::InvalidConfig("Phi-3 FFN size overflow".into()))?,
            c.width,
            "Phi-3 fused gate/up",
        )?;
        self.down.shape(c.width, c.feed_forward, "Phi-3 FFN down")?;
        Ok(())
    }
}
#[derive(Debug, Clone)]
pub struct Phi3Weights {
    pub token_embedding: Matrix,
    pub layers: Vec<Phi3Layer>,
    pub output_norm: Vec<f32>,
    pub output: Option<Matrix>,
}
#[derive(Debug, Clone)]
pub struct Phi3Model {
    config: PhiConfig,
    weights: Phi3Weights,
    fingerprint: u64,
}
impl Phi3Model {
    pub fn new(config: PhiConfig, weights: Phi3Weights) -> Result<Self> {
        config.validate()?;
        check_positive(&[("layers", weights.layers.len())])?;
        weights
            .token_embedding
            .shape(config.vocabulary, config.width, "Phi-3 token embedding")?;
        if let Some(output) = &weights.output {
            output.shape(config.vocabulary, config.width, "Phi-3 output")?;
        }
        math::vector(&weights.output_norm, config.width, "Phi-3 output norm")?;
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
    pub fn config(&self) -> &PhiConfig {
        &self.config
    }
    pub fn weights(&self) -> &Phi3Weights {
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
        check_step(c, self.layer_count(), &hidden, position, cache)?;
        let head = c.head_dim()?;
        let scale = (head as f32).sqrt().recip();
        for (index, (layer, kv)) in self.weights.layers.iter().zip(cache).enumerate() {
            if cancel() {
                return Err(Error::Cancelled);
            }
            let normalized = math::rms_norm(&hidden, &layer.attention_norm, c.norm_epsilon)?;
            let (mut q, mut k, v) = layer.qkv.project(c, index, &normalized, adapters)?;
            c.rope.apply(&mut q, head, position)?;
            c.rope.apply(&mut k, head, position)?;
            for value in &mut q {
                *value *= scale;
            }
            kv.keys.extend(k);
            kv.values.extend(v);
            let attention =
                math::attention(&q, &kv.keys, &kv.values, c.heads, c.kv_heads, head, 1.0)?;
            let mut projected = adapters.multiply(
                &format!("blk.{index}.attn_output.weight"),
                &layer.attention_output,
                &attention,
            )?;
            math::add(&mut projected, &hidden);
            hidden = projected;
            let normalized = math::rms_norm(&hidden, &layer.feed_forward_norm, c.norm_epsilon)?;
            let mut fused = adapters.multiply(
                &format!("blk.{index}.ffn_up.weight"),
                &layer.up,
                &normalized,
            )?;
            let (gate, up) = fused.split_at_mut(c.feed_forward);
            math::native_rows::silu_f32_in_place(gate);
            for (gate, up) in gate.iter_mut().zip(up) {
                *gate *= *up;
            }
            let output =
                adapters.multiply(&format!("blk.{index}.ffn_down.weight"), &layer.down, gate)?;
            math::add(&mut hidden, &output);
            adapters.control(index, &mut hidden);
            math::finite(&hidden, "Phi-3 layer output")?;
        }
        let embedding = math::rms_norm(&hidden, &self.weights.output_norm, c.norm_epsilon)?;
        let output = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embedding);
        let logits = adapters.multiply("output.weight", output, &embedding)?;
        math::finite(&logits, "Phi-3 logits")?;
        Ok((embedding, logits))
    }
    fn calculate_fingerprint(&self) -> u64 {
        let mut h = Fingerprint::new();
        h.bytes(b"phi3-rms-fused-swiglu-qscale-v1");
        self.config.fingerprint(&mut h);
        h.usize(self.layer_count());
        h.matrix(&self.weights.token_embedding);
        h.floats(&self.weights.output_norm);
        h.usize(usize::from(self.weights.output.is_some()));
        if let Some(output) = &self.weights.output {
            h.matrix(output);
        }
        for l in &self.weights.layers {
            h.floats(&l.attention_norm);
            h.floats(&l.feed_forward_norm);
            l.qkv.fingerprint(&mut h);
            for m in [&l.attention_output, &l.up, &l.down] {
                h.matrix(m);
            }
        }
        h.finish()
    }
}
