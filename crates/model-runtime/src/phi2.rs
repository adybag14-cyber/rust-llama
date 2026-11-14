//! Phi-2 graph from frozen src/models/phi2.cpp.
//! Q pre-scaling, parallel affine-normalized attention/GELU, biased output.
use crate::llama::KvLayer;
use crate::phi::{PhiConfig, PhiQkv, check_step};
use crate::{AdapterSet, Error, Fingerprint, Matrix, Result, check_positive, math};
#[derive(Debug, Clone)]
pub struct Phi2Layer {
    pub attention_norm: Vec<f32>,
    pub attention_norm_bias: Vec<f32>,
    pub qkv: PhiQkv,
    pub attention_output: Matrix,
    pub attention_output_bias: Vec<f32>,
    pub up: Matrix,
    pub up_bias: Vec<f32>,
    pub down: Matrix,
    pub down_bias: Vec<f32>,
}
impl Phi2Layer {
    fn validate(&self, c: &PhiConfig) -> Result<()> {
        for (name, value) in [
            ("Phi-2 attention norm", &self.attention_norm),
            ("Phi-2 attention norm bias", &self.attention_norm_bias),
            ("Phi-2 attention output bias", &self.attention_output_bias),
            ("Phi-2 FFN down bias", &self.down_bias),
        ] {
            math::vector(value, c.width, name)?;
        }
        math::vector(&self.up_bias, c.feed_forward, "Phi-2 FFN up bias")?;
        self.qkv.validate(c)?;
        self.attention_output
            .shape(c.width, c.width, "Phi-2 attention output")?;
        self.up.shape(c.feed_forward, c.width, "Phi-2 FFN up")?;
        self.down.shape(c.width, c.feed_forward, "Phi-2 FFN down")?;
        Ok(())
    }
}
#[derive(Debug, Clone)]
pub struct Phi2Weights {
    pub token_embedding: Matrix,
    pub layers: Vec<Phi2Layer>,
    pub output_norm: Vec<f32>,
    pub output_norm_bias: Vec<f32>,
    pub output: Matrix,
    pub output_bias: Vec<f32>,
}
#[derive(Debug, Clone)]
pub struct Phi2Model {
    config: PhiConfig,
    weights: Phi2Weights,
    fingerprint: u64,
}
impl Phi2Model {
    pub fn new(config: PhiConfig, weights: Phi2Weights) -> Result<Self> {
        config.validate()?;
        if config.rope.factors.is_some() {
            return Err(Error::Unsupported(
                "Phi-2 does not consume rotary factor tensors".into(),
            ));
        }
        check_positive(&[("layers", weights.layers.len())])?;
        weights
            .token_embedding
            .shape(config.vocabulary, config.width, "Phi-2 token embedding")?;
        weights
            .output
            .shape(config.vocabulary, config.width, "Phi-2 output")?;
        math::vector(&weights.output_norm, config.width, "Phi-2 output norm")?;
        math::vector(
            &weights.output_norm_bias,
            config.width,
            "Phi-2 output norm bias",
        )?;
        math::vector(&weights.output_bias, config.vocabulary, "Phi-2 output bias")?;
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
    pub fn weights(&self) -> &Phi2Weights {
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
            let normalized = math::layer_norm(
                &hidden,
                &layer.attention_norm,
                &layer.attention_norm_bias,
                c.norm_epsilon,
            )?;
            let (mut q, mut k, v) = layer.qkv.project(c, index, &normalized, adapters)?;
            c.rope.apply(&mut q, head, position)?;
            c.rope.apply(&mut k, head, position)?;
            // Source rounds each Q element after rotation, before the QK dot.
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
            math::add(&mut projected, &layer.attention_output_bias);
            // Feed-forward consumes the same normalized input as attention.
            let mut up = adapters.multiply(
                &format!("blk.{index}.ffn_up.weight"),
                &layer.up,
                &normalized,
            )?;
            math::add(&mut up, &layer.up_bias);
            for value in &mut up {
                *value = math::gelu(*value);
            }
            let mut output =
                adapters.multiply(&format!("blk.{index}.ffn_down.weight"), &layer.down, &up)?;
            math::add(&mut output, &layer.down_bias);
            // The frozen order is (attention + FFN) + residual.
            math::add(&mut projected, &output);
            math::add(&mut projected, &hidden);
            hidden = projected;
            adapters.control(index, &mut hidden);
            math::finite(&hidden, "Phi-2 layer output")?;
        }
        let embedding = math::layer_norm(
            &hidden,
            &self.weights.output_norm,
            &self.weights.output_norm_bias,
            c.norm_epsilon,
        )?;
        let mut logits = adapters.multiply("output.weight", &self.weights.output, &embedding)?;
        math::add(&mut logits, &self.weights.output_bias);
        math::finite(&logits, "Phi-2 logits")?;
        Ok((embedding, logits))
    }
    fn calculate_fingerprint(&self) -> u64 {
        let mut h = Fingerprint::new();
        h.bytes(b"phi2-parallel-affine-gelu-qscale-v1");
        self.config.fingerprint(&mut h);
        h.usize(self.layer_count());
        h.matrix(&self.weights.token_embedding);
        h.matrix(&self.weights.output);
        for v in [
            &self.weights.output_norm,
            &self.weights.output_norm_bias,
            &self.weights.output_bias,
        ] {
            h.floats(v);
        }
        for l in &self.weights.layers {
            l.qkv.fingerprint(&mut h);
            for v in [
                &l.attention_norm,
                &l.attention_norm_bias,
                &l.attention_output_bias,
                &l.up_bias,
                &l.down_bias,
            ] {
                h.floats(v);
            }
            for m in [&l.attention_output, &l.up, &l.down] {
                h.matrix(m);
            }
        }
        h.finish()
    }
}
