//! Shared model-specific arithmetic for the native dense physical-cache executor.
//! Gemma2 needs the original dual ISWA cache and is deliberately not admitted.
use crate::llama::LayerProjection;
use crate::{
    AdapterSet, Error, GemmaModel, LlamaModel, Model, MptModel, Qwen2Model, Qwen3Model, Result,
};

#[derive(Clone, Copy)]
pub(super) struct Config {
    pub width: usize,
    pub query_width: usize,
    pub kv_width: usize,
    pub head_dim: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub feed_forward: usize,
    pub vocabulary: usize,
    pub rope_base: f32,
    pub attention_scale: f32,
    pub neox: bool,
    pub rotary: bool,
    pub max_alibi_bias: f32,
}

#[derive(Clone, Copy)]
enum Kind<'a> {
    Llama(&'a LlamaModel),
    Gemma(&'a GemmaModel),
    Qwen2(&'a Qwen2Model),
    Qwen3(&'a Qwen3Model),
    Mpt(&'a MptModel),
}

#[derive(Clone, Copy)]
pub(super) struct NativeModel<'a> {
    kind: Kind<'a>,
    config: Config,
}
impl<'a> NativeModel<'a> {
    pub fn new(model: &'a Model) -> Result<Self> {
        let (kind, config) = match model {
            Model::Llama(model) => {
                let c = model.config();
                let head_dim = c.head_dim()?;
                (
                    Kind::Llama(model),
                    Config {
                        width: c.width,
                        query_width: c.width,
                        kv_width: c.kv_width()?,
                        head_dim,
                        heads: c.heads,
                        kv_heads: c.kv_heads,
                        feed_forward: c.feed_forward,
                        vocabulary: c.vocabulary,
                        rope_base: c.rope_base,
                        attention_scale: c
                            .attention_scale
                            .unwrap_or_else(|| (head_dim as f32).sqrt().recip()),
                        neox: false,
                        rotary: true,
                        max_alibi_bias: 0.0,
                    },
                )
            }
            Model::Gemma(model) if model.config().second_generation.is_none() => {
                let c = model.config();
                (
                    Kind::Gemma(model),
                    Config {
                        width: c.width,
                        query_width: c.query_width()?,
                        kv_width: c.kv_width()?,
                        head_dim: c.head_dim()?,
                        heads: c.heads,
                        kv_heads: c.kv_heads,
                        feed_forward: c.feed_forward,
                        vocabulary: c.vocabulary,
                        rope_base: c.rope_base,
                        // Gemma scales Q before dot products, in project_layer.
                        attention_scale: 1.0,
                        neox: true,
                        rotary: true,
                        max_alibi_bias: 0.0,
                    },
                )
            }
            Model::Qwen2(model) => {
                let c = model.config();
                let head_dim = c.head_dim()?;
                (
                    Kind::Qwen2(model),
                    Config {
                        width: c.width,
                        query_width: c.width,
                        kv_width: c.kv_width()?,
                        head_dim,
                        heads: c.heads,
                        kv_heads: c.kv_heads,
                        feed_forward: c.feed_forward,
                        vocabulary: c.vocabulary,
                        rope_base: c.rope_base,
                        attention_scale: (head_dim as f32).sqrt().recip(),
                        neox: true,
                        rotary: true,
                        max_alibi_bias: 0.0,
                    },
                )
            }
            Model::Qwen3(model) => {
                let c = model.config();
                let head_dim = c.head_dim()?;
                (
                    Kind::Qwen3(model),
                    Config {
                        width: c.width,
                        query_width: c.query_width()?,
                        kv_width: c.kv_width()?,
                        head_dim,
                        heads: c.heads,
                        kv_heads: c.kv_heads,
                        feed_forward: c.feed_forward,
                        vocabulary: c.vocabulary,
                        rope_base: c.rope_base,
                        attention_scale: (head_dim as f32).sqrt().recip(),
                        neox: true,
                        rotary: true,
                        max_alibi_bias: 0.0,
                    },
                )
            }
            Model::Mpt(model) => {
                let c = model.config();
                let head_dim = c.head_dim()?;
                (
                    Kind::Mpt(model),
                    Config {
                        width: c.width,
                        query_width: c.width,
                        kv_width: c.kv_width()?,
                        head_dim,
                        heads: c.heads,
                        kv_heads: c.kv_heads,
                        feed_forward: c.feed_forward,
                        vocabulary: c.vocabulary,
                        rope_base: 0.0,
                        attention_scale: (head_dim as f32).sqrt().recip(),
                        neox: false,
                        rotary: false,
                        max_alibi_bias: c.max_alibi_bias,
                    },
                )
            }
            Model::Gemma(_) => {
                return Err(Error::Unsupported(
                    "Gemma2 native context requires separate base/sliding ISWA caches".into(),
                ));
            }
            _ => return Err(Error::Unsupported(
                "native compatibility memory currently supports dense Llama, Gemma1, Qwen2, Qwen3 and MPT models only"
                    .into(),
            )),
        };
        Ok(Self { kind, config })
    }
    pub fn config(&self) -> &Config {
        &self.config
    }
    pub fn validate_reservation(
        &self,
        microbatch_tokens: usize,
        maximum_sequences: usize,
    ) -> Result<()> {
        if let Kind::Mpt(model) = self.kind
            && model.has_query_norm()
            && (microbatch_tokens != 1 || maximum_sequences != 1)
        {
            // The original fused QKV views cannot be reshaped for active Q/K
            // normalization with more than one reserved token. Its generation
            // graph reserves one token per sequence, independently of ubatch.
            return Err(Error::Unsupported(
                "MPT Q/K normalization requires one microbatch token and one sequence".into(),
            ));
        }
        Ok(())
    }
    pub fn layer_count(&self) -> usize {
        match self.kind {
            Kind::Llama(model) => model.layer_count(),
            Kind::Gemma(model) => model.layer_count(),
            Kind::Qwen2(model) => model.layer_count(),
            Kind::Qwen3(model) => model.layer_count(),
            Kind::Mpt(model) => model.layer_count(),
        }
    }
    pub fn embedding(&self, token: u32) -> Result<Vec<f32>> {
        match self.kind {
            Kind::Llama(model) => model.embedding(token),
            Kind::Gemma(model) => model.embedding(token),
            Kind::Qwen2(model) => model.embedding(token),
            Kind::Qwen3(model) => model.embedding(token),
            Kind::Mpt(model) => model.embedding(token),
        }
    }
    pub fn prepare_input(&self, hidden: &mut [f32], position: usize) -> Result<()> {
        match self.kind {
            Kind::Gemma(model) => model.prepare_input(hidden)?,
            Kind::Mpt(model) => model.prepare_input(hidden, position)?,
            _ => {}
        }
        Ok(())
    }
    pub fn project_layer(
        &self,
        index: usize,
        hidden: &[f32],
        position: usize,
        adapters: &AdapterSet,
    ) -> Result<LayerProjection> {
        match self.kind {
            Kind::Llama(model) => model.project_layer(index, hidden, position, adapters),
            Kind::Gemma(model) => model.project_layer(index, hidden, position, adapters),
            Kind::Qwen2(model) => model.project_layer(index, hidden, position, adapters),
            Kind::Qwen3(model) => model.project_layer(index, hidden, position, adapters),
            Kind::Mpt(model) => model.project_layer(index, hidden, adapters),
        }
    }
    pub fn finish_layer(
        &self,
        index: usize,
        hidden: Vec<f32>,
        attention: &[f32],
        adapters: &AdapterSet,
    ) -> Result<Vec<f32>> {
        match self.kind {
            Kind::Llama(model) => model.finish_layer(index, hidden, attention, adapters),
            Kind::Gemma(model) => model.finish_layer(index, hidden, attention, adapters),
            Kind::Qwen2(model) => model.finish_layer(index, hidden, attention, adapters),
            Kind::Qwen3(model) => model.finish_layer(index, hidden, attention, adapters),
            Kind::Mpt(model) => model.finish_layer(index, hidden, attention, adapters),
        }
    }
    pub fn finish_hidden(
        &self,
        hidden: &[f32],
        adapters: &AdapterSet,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        match self.kind {
            Kind::Llama(model) => model.finish_hidden(hidden, adapters),
            Kind::Gemma(model) => model.finish_hidden(hidden, adapters),
            Kind::Qwen2(model) => model.finish_hidden(hidden, adapters),
            Kind::Qwen3(model) => model.finish_hidden(hidden, adapters),
            Kind::Mpt(model) => model.finish_hidden(hidden, adapters),
        }
    }
}
