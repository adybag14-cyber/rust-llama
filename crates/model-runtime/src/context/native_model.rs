//! Shared graph boundary between the scalar and native cache executors.
//! A binding is a borrowed, already-validated model, never a second set of
//! weights. The native scheduler owns physical layout and microbatch order.
use super::invalid;
use crate::{
    AdapterSet, DenseConfig, Error, Model, Result, llama::LayerProjection, rope::RopePlan,
    transformer::Family,
};

#[derive(Clone, Copy)]
pub(super) struct Layer<'a> {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub scale: f32,
    pub window: Option<usize>,
    pub cap: Option<f32>,
    pub max_alibi_bias: f32,
    pub adjacent: bool,
    pub rotate: bool,
    pub post_rope_gain: Option<&'a [f32]>,
    pub rope: Option<&'a RopePlan>,
}

impl<'a> Layer<'a> {
    fn new(
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        rope: impl Into<Option<&'a RopePlan>>,
    ) -> Self {
        let rope = rope.into();
        Self {
            heads,
            kv_heads,
            head_dim,
            scale: (head_dim as f32).sqrt().recip(),
            window: None,
            cap: None,
            max_alibi_bias: 0.,
            adjacent: false,
            rotate: rope.is_some(),
            post_rope_gain: None,
            rope,
        }
    }
    fn dense(c: &DenseConfig, rope: &'a RopePlan) -> Self {
        Self::new(c.heads, c.kv_heads, c.head_dim, rope)
    }
    pub fn query_width(self) -> usize {
        self.heads * self.head_dim
    }
    pub fn kv_width(self) -> usize {
        self.kv_heads * self.head_dim
    }
    pub fn distance(self, position: i32, key: i32) -> Option<f32> {
        let gap = position.checked_sub(key)?;
        if gap < 0 || self.window.is_some_and(|n| gap as usize >= n) {
            return None;
        }
        Some(if self.max_alibi_bias > 0. {
            (-gap) as f32
        } else {
            0.
        })
    }
    pub fn mask_slope(self, head: usize) -> f32 {
        if self.max_alibi_bias > 0. {
            crate::bloom::alibi_slope(self.heads, head, self.max_alibi_bias)
        } else {
            1.
        }
    }
}

fn unsupported() -> Error {
    Error::Unsupported("native cache requires a supported causal transformer".into())
}

pub(super) fn layer(model: &Model, i: usize, capacity: usize) -> Result<Layer<'_>> {
    if i >= model.layer_count() {
        return Err(invalid("native layer index"));
    }
    let plan = match model {
        Model::Llama(m) => {
            let c = m.config();
            let mut spec = Layer::new(c.heads, c.kv_heads, c.head_dim()?, &m.rope);
            spec.scale = c.attention_scale.unwrap_or(spec.scale);
            spec.adjacent = true;
            spec
        }
        Model::Qwen2(m) => {
            let c = m.config();
            Layer::new(c.heads, c.kv_heads, c.head_dim()?, &m.rope)
        }
        Model::Qwen3(m) => Layer::dense(m.config(), &m.rope),
        Model::Moe(m) => {
            let mut spec = Layer::dense(m.config(), &m.rope);
            spec.adjacent = m.kind().adjacent();
            spec.scale = m.attention_scale();
            spec
        }
        Model::Transformer(m) => {
            let family = m.policy.family;
            let window = m.policy.sliding.as_ref().filter(|w| w.local[i]);
            let rope = m
                .local
                .as_ref()
                .filter(|_| window.is_some())
                .unwrap_or_else(|| m.native_rope(capacity));
            let mut spec = Layer::dense(m.config(), rope);
            spec.window = window.map(|w| w.size);
            spec.rotate = m.rotates(i);
            spec.adjacent = family.adjacent();
            spec.post_rope_gain = m.key_shift_gain(i);
            spec.scale = m.attention_scale();
            spec.max_alibi_bias = m.alibi_max();
            if matches!(family, Family::Phi2 | Family::Phi3) {
                spec.scale = 1.;
            }
            spec
        }
        Model::Gemma(m) => {
            let window = m.variant().window().filter(|w| w.local[i]);
            let rope = m
                .local_rope
                .as_deref()
                .filter(|_| window.is_some())
                .unwrap_or(&m.rope);
            let mut spec = Layer::dense(m.config(), rope);
            spec.scale = 1.;
            spec.window = window.map(|w| w.size);
            spec.cap = m.variant().caps().0;
            spec
        }
        Model::DomynEdge(m) => {
            let policy = m.policy();
            let local = policy.local[i];
            let mut spec = Layer::dense(
                &policy.layer(i)?,
                if local { &m.local_rope } else { &m.rope },
            );
            spec.window = local.then_some(policy.window);
            spec.rotate = policy.rotate[i];
            spec
        }
        Model::GptNeoX(m) => {
            let c = m.config();
            Layer::new(c.heads, c.kv_heads, c.head_dim()?, &m.rope)
        }
        Model::Gpt2(m) => {
            let c = m.config();
            Layer::new(c.heads, c.kv_heads, c.head_dim()?, None)
        }
        Model::Bloom(m) => {
            let c = m.config();
            let mut spec = Layer::new(c.heads, c.kv_heads, c.head_dim()?, None);
            spec.max_alibi_bias = 8.;
            spec
        }
        Model::Mamba(_)
        | Model::Mamba2(_)
        | Model::Qwen35(_)
        | Model::Lfm2(_)
        | Model::QwenVl(_) => {
            return Err(unsupported());
        }
    };
    Ok(plan)
}

/// Upper bounds across active layers, including the widest active local
/// attention and the larger of the routed and shared FFN branches.
pub(super) struct Geometry {
    pub query_width: usize,
    pub kv_width: usize,
    pub head_dim: usize,
    pub feed_forward: usize,
    pub experts: usize,
}
pub(super) fn geometry(model: &Model) -> Result<Geometry> {
    let mut experts = 0;
    let feed_forward = match model {
        Model::Llama(m) => m.config().feed_forward,
        Model::Qwen2(m) => m.config().feed_forward,
        Model::Qwen3(m) => m.config().feed_forward,
        Model::Moe(m) => {
            experts = m.routing().experts;
            m.config()
                .feed_forward
                .max(m.routing().shared_width.unwrap_or(0))
        }
        Model::Gemma(m) => m.config().feed_forward,
        Model::Transformer(m) => m.config().feed_forward,
        Model::DomynEdge(m) => m.config().feed_forward,
        Model::GptNeoX(m) => m.config().feed_forward,
        Model::Gpt2(m) => m.config().feed_forward,
        Model::Bloom(m) => m.config().feed_forward,
        Model::Mamba(_)
        | Model::Mamba2(_)
        | Model::Qwen35(_)
        | Model::Lfm2(_)
        | Model::QwenVl(_) => {
            return Err(unsupported());
        }
    };
    let first = layer(model, 0, model.max_context())?;
    let mut shape = Geometry {
        query_width: first.query_width(),
        kv_width: first.kv_width(),
        head_dim: first.head_dim,
        feed_forward,
        experts,
    };
    if matches!(model, Model::DomynEdge(_)) {
        for i in 1..model.layer_count() {
            let spec = layer(model, i, model.max_context())?;
            shape.query_width = shape.query_width.max(spec.query_width());
            shape.kv_width = shape.kv_width.max(spec.kv_width());
            shape.head_dim = shape.head_dim.max(spec.head_dim);
        }
    }
    Ok(shape)
}

pub(super) fn project(
    model: &Model,
    index: usize,
    input: &[f32],
    position: i32,
    capacity: usize,
    profile: super::NativeProfile,
    adapters: &AdapterSet,
) -> Result<LayerProjection> {
    if let Model::Gpt2(m) = model {
        return m.project_layer(index, input, adapters);
    }
    if let Model::Bloom(m) = model {
        return m.project_layer(index, input, adapters);
    }
    let angles = profile
        .rope(
            layer(model, index, capacity)?
                .rope
                .ok_or_else(|| invalid("missing rotary plan"))?,
        )
        .at(position as f32)?;
    match model {
        Model::Llama(m) => m.project_layer(index, input, &angles, adapters),
        Model::Qwen2(m) => m.project_layer(index, input, &angles, adapters),
        Model::Qwen3(m) => m.project_layer(index, input, &angles, adapters),
        Model::Moe(m) => m.project_layer(index, input, &angles, adapters),
        Model::Gemma(m) => m.project_layer(index, input, &angles, adapters),
        Model::Transformer(m) => m.project_layer(index, input, &angles, position as f32, adapters),
        Model::DomynEdge(m) => m.project_layer(index, input, &angles, adapters),
        Model::GptNeoX(m) => m.project_layer(index, input, &angles, adapters),
        _ => Err(unsupported()),
    }
}

pub(super) fn finish(
    model: &Model,
    index: usize,
    input: Vec<f32>,
    attention: &[f32],
    adapters: &AdapterSet,
    cancel: &mut impl FnMut() -> bool,
) -> Result<Vec<f32>> {
    match model {
        Model::Llama(m) => m.finish_layer(index, input, attention, adapters),
        Model::Qwen2(m) => m.finish_layer(index, input, attention, adapters),
        Model::Qwen3(m) => m.finish_layer(index, input, attention, adapters),
        Model::Moe(m) => m.finish_layer(index, input, attention, adapters, cancel),
        Model::Gemma(m) => m.finish_layer(index, input, attention, adapters),
        Model::Transformer(m) => m.finish_layer(index, input, attention, adapters),
        Model::DomynEdge(m) => m.finish_layer(index, input, attention, adapters),
        Model::GptNeoX(m) => m.finish_layer(index, input, attention, adapters),
        Model::Gpt2(m) => m.finish_layer(index, input, attention, adapters),
        Model::Bloom(m) => m.finish_layer(index, input, attention, adapters),
        Model::Mamba(_)
        | Model::Mamba2(_)
        | Model::Qwen35(_)
        | Model::Lfm2(_)
        | Model::QwenVl(_) => Err(unsupported()),
    }
}

pub(super) fn output(
    model: &Model,
    input: &[f32],
    adapters: &AdapterSet,
) -> Result<(Vec<f32>, Vec<f32>)> {
    match model {
        Model::Llama(m) => m.finish_hidden(input, adapters),
        Model::Qwen2(m) => m.finish_hidden(input, adapters),
        Model::Qwen3(m) => m.finish_hidden(input, adapters),
        Model::Moe(m) => m.finish_hidden(input, adapters),
        Model::Gemma(m) => m.finish_hidden(input, adapters),
        Model::Transformer(m) => m.finish_hidden(input, adapters),
        Model::DomynEdge(m) => m.finish_hidden(input, adapters),
        Model::GptNeoX(m) => m.finish_hidden(input, adapters),
        Model::Gpt2(m) => m.finish_hidden(input, adapters),
        Model::Bloom(m) => m.finish_hidden(input, adapters),
        Model::Mamba(_)
        | Model::Mamba2(_)
        | Model::Qwen35(_)
        | Model::Lfm2(_)
        | Model::QwenVl(_) => Err(unsupported()),
    }
}
