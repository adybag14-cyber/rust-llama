//! Domyn Edge text decoder (upstream 4a32c88f).
//!
//! Layer type, RoPE application and head geometry are independent choices.
//! Cache rows use the larger KV width, with a zero-padded, never-attended
//! suffix on narrower layers. This keeps the existing owned state format,
//! memory accounting, rollback, and prefix/fork operations intact.
use crate::{
    AdapterSet, DenseConfig, DenseQkv, Error, Fingerprint, Matrix, Result, RopeScaling,
    check_positive,
    dense::normalize_heads,
    llama::KvLayer,
    math,
    rope::{LayerScale, RopePlan},
};

#[derive(Debug, Clone)]
pub struct DomynEdgeConfig {
    pub global: DenseConfig,
    pub local_head_dim: usize,
    pub global_rotation: usize,
    pub local_rotation: usize,
    pub window: usize,
    pub local: Vec<bool>,
    pub rotate: Vec<bool>,
}
impl DomynEdgeConfig {
    pub fn validate(&self) -> Result<()> {
        check_positive(&[
            ("layers", self.local.len()),
            ("sliding window", self.window),
        ])?;
        if self.local.len() != self.rotate.len() {
            return Err(Error::InvalidConfig(
                "Domyn Edge pattern lengths differ".into(),
            ));
        }
        for (d, r) in [
            (self.global.head_dim, self.global_rotation),
            (self.local_head_dim, self.local_rotation),
        ] {
            let mut config = self.global.clone();
            config.head_dim = d;
            config.validate()?;
            if r == 0 || r > d || !r.is_multiple_of(2) {
                return Err(Error::InvalidConfig(
                    "Domyn Edge rotary width must be positive, even and fit each head".into(),
                ));
            }
        }
        Ok(())
    }
    pub fn layer(&self, index: usize) -> Result<DenseConfig> {
        let mut config = self.global.clone();
        if *self
            .local
            .get(index)
            .ok_or_else(|| Error::InvalidConfig("missing Domyn Edge layer policy".into()))?
        {
            config.head_dim = self.local_head_dim;
        }
        Ok(config)
    }
}

#[derive(Debug, Clone)]
pub struct DomynEdgeLayer {
    pub attention_norm: Vec<f32>,
    pub qkv: DenseQkv,
    pub key_norm: Vec<f32>,
    pub attention_output: Matrix,
    pub post_attention_norm: Vec<f32>,
    pub feed_forward_norm: Vec<f32>,
    pub gate: Matrix,
    pub up: Matrix,
    pub down: Matrix,
    pub post_ffn_norm: Vec<f32>,
}
impl DomynEdgeLayer {
    fn validate(&self, c: &DenseConfig) -> Result<()> {
        for (weights, name) in [
            (&self.attention_norm, "Domyn attention norm"),
            (&self.post_attention_norm, "Domyn post-attention norm"),
            (&self.feed_forward_norm, "Domyn FFN norm"),
            (&self.post_ffn_norm, "Domyn post-FFN norm"),
        ] {
            math::vector(weights, c.width, name)?;
        }
        math::vector(&self.key_norm, c.head_dim, "Domyn key norm")?;
        self.qkv.validate(c)?;
        self.attention_output
            .shape(c.width, c.query_width()?, "Domyn attention output")?;
        self.gate.shape(c.feed_forward, c.width, "Domyn gate")?;
        self.up.shape(c.feed_forward, c.width, "Domyn up")?;
        self.down.shape(c.width, c.feed_forward, "Domyn down")
    }
}

#[derive(Debug, Clone)]
pub struct DomynEdgeWeights {
    pub token_embedding: Matrix,
    pub layers: Vec<DomynEdgeLayer>,
    pub output_norm: Vec<f32>,
    pub output: Option<Matrix>,
}
#[derive(Debug, Clone)]
pub struct DomynEdgeModel {
    policy: DomynEdgeConfig,
    weights: DomynEdgeWeights,
    pub(crate) rope: RopePlan,
    pub(crate) local_rope: RopePlan,
    kv_stride: usize,
    fingerprint: u64,
}
impl DomynEdgeModel {
    pub fn new(
        policy: DomynEdgeConfig,
        weights: DomynEdgeWeights,
        scaling: RopeScaling,
    ) -> Result<Self> {
        policy.validate()?;
        let c = &policy.global;
        if weights.layers.len() != policy.local.len() {
            return Err(Error::InvalidConfig(
                "Domyn layer and policy counts differ".into(),
            ));
        }
        let mut kv_stride = 0;
        for (i, layer) in weights.layers.iter().enumerate() {
            let config = policy.layer(i)?;
            layer.validate(&config)?;
            kv_stride = kv_stride.max(config.kv_width()?);
        }
        weights
            .token_embedding
            .shape(c.vocabulary, c.width, "Domyn token embedding")?;
        math::vector(&weights.output_norm, c.width, "Domyn output norm")?;
        if let Some(output) = &weights.output {
            output.shape(c.vocabulary, c.width, "Domyn output")?;
        }
        // Unlike Gemma 3, SWA uses the global base *and* scale.
        let plan = |n| {
            scaling.plan(
                n,
                c.rope_base,
                c.max_context,
                LayerScale::Global,
                Vec::new(),
            )
        };
        let rope = plan(policy.global_rotation)?;
        let local_rope = plan(policy.local_rotation)?;
        let mut model = Self {
            policy,
            weights,
            rope,
            local_rope,
            kv_stride,
            fingerprint: 0,
        };
        model.fingerprint = model.calculate_fingerprint();
        Ok(model)
    }
    pub fn config(&self) -> &DenseConfig {
        &self.policy.global
    }
    pub fn policy(&self) -> &DomynEdgeConfig {
        &self.policy
    }
    pub fn weights(&self) -> &DomynEdgeWeights {
        &self.weights
    }
    pub fn layer_count(&self) -> usize {
        self.weights.layers.len()
    }
    pub fn kv_stride(&self) -> usize {
        self.kv_stride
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
        match name {
            "token_embd.weight" => return Some(&self.weights.token_embedding),
            "output.weight" => return Some(self.output()),
            _ => {}
        }
        let (id, field) = name.strip_prefix("blk.")?.split_once('.')?;
        let index = id.parse::<usize>().ok()?;
        if index.to_string() != id {
            return None;
        }
        let layer = self.weights.layers.get(index)?;
        layer.qkv.weight(field).or(match field {
            "attn_output.weight" => Some(&layer.attention_output),
            "ffn_gate.weight" => Some(&layer.gate),
            "ffn_up.weight" => Some(&layer.up),
            "ffn_down.weight" => Some(&layer.down),
            _ => None,
        })
    }
    pub(crate) fn embedding(&self, token: u32) -> Result<Vec<f32>> {
        if token as usize >= self.config().vocabulary {
            return Err(Error::InvalidToken {
                token,
                vocabulary: self.config().vocabulary,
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
        let stride = self.kv_stride;
        let previous = stride
            .checked_mul(position)
            .ok_or_else(|| Error::InvalidState("Domyn cache size overflow".into()))?;
        let next = previous
            .checked_add(stride)
            .ok_or_else(|| Error::InvalidState("Domyn cache row overflow".into()))?;
        if cache.len() != self.layer_count()
            || cache
                .iter()
                .any(|kv| kv.keys.len() != previous || kv.values.len() != previous)
        {
            return Err(Error::InvalidState("Domyn KV row count mismatch".into()));
        }
        let layout = math::AttentionLayout::contiguous_padded(position + 1)?;
        let global = self.rope.at(position as f32)?;
        let local = self.local_rope.at(position as f32)?;
        for (i, kv) in cache.iter_mut().enumerate() {
            if cancel() {
                return Err(Error::Cancelled);
            }
            let c = self.policy.layer(i)?;
            let angles = if self.policy.local[i] {
                &local
            } else {
                &global
            };
            let crate::llama::LayerProjection {
                query: q,
                key: k,
                value: v,
            } = self.project_layer(i, &hidden, angles, adapters)?;
            kv.keys.extend(k);
            kv.values.extend(v);
            kv.keys.resize(next, 0.);
            kv.values.resize(next, 0.);
            let attention = math::attention_with_policy(
                &q,
                &kv.keys,
                &kv.values,
                c.heads,
                c.kv_heads,
                c.head_dim,
                (c.head_dim as f32).sqrt().recip(),
                layout,
                math::AttentionPolicy {
                    window: self.policy.local[i].then_some(self.policy.window),
                    kv_stride: Some(stride),
                    cap: None,
                },
            )?;
            hidden = self.finish_layer(i, hidden, &attention, adapters)?;
        }
        self.finish_hidden(&hidden, adapters)
    }

    pub(crate) fn project_layer(
        &self,
        i: usize,
        hidden: &[f32],
        angles: &crate::rope::Angles,
        adapters: &AdapterSet,
    ) -> Result<crate::llama::LayerProjection> {
        let c = self.policy.layer(i)?;
        let layer = &self.weights.layers[i];
        let normalized = math::rms_norm(hidden, &layer.attention_norm, c.rms_epsilon)?;
        let (mut q, mut k, v) = layer.qkv.project(&c, i, &normalized, adapters)?;
        // Q has no learned norm scale. K does.
        for head in q.chunks_exact_mut(c.head_dim) {
            math::rms_normalize_unweighted(head, c.rms_epsilon)?;
        }
        normalize_heads(&mut k, &layer.key_norm, c.head_dim, c.rms_epsilon)?;
        if self.policy.rotate[i] {
            angles.neox(&mut q, c.head_dim);
            angles.neox(&mut k, c.head_dim);
        }
        Ok(crate::llama::LayerProjection {
            query: q,
            key: k,
            value: v,
        })
    }
    pub(crate) fn finish_layer(
        &self,
        i: usize,
        mut hidden: Vec<f32>,
        attention: &[f32],
        adapters: &AdapterSet,
    ) -> Result<Vec<f32>> {
        let c = self.policy.layer(i)?;
        let layer = &self.weights.layers[i];
        let project = |name: &str, weight: &Matrix, input: &[f32]| {
            adapters.multiply(&format!("blk.{i}.{name}.weight"), weight, input)
        };
        let projected = project("attn_output", &layer.attention_output, attention)?;
        let projected = math::rms_norm(&projected, &layer.post_attention_norm, c.rms_epsilon)?;
        math::add(&mut hidden, &projected);
        let normalized = math::rms_norm(&hidden, &layer.feed_forward_norm, c.rms_epsilon)?;
        let mut gate = project("ffn_gate", &layer.gate, &normalized)?;
        let up = project("ffn_up", &layer.up, &normalized)?;
        math::native_rows::silu_f32_in_place(&mut gate);
        for (x, y) in gate.iter_mut().zip(up) {
            *x *= y;
        }
        let ffn = project("ffn_down", &layer.down, &gate)?;
        let ffn = math::rms_norm(&ffn, &layer.post_ffn_norm, c.rms_epsilon)?;
        math::add(&mut hidden, &ffn);
        adapters.control(i, &mut hidden);
        math::finite(&hidden, "Domyn Edge layer output")?;
        Ok(hidden)
    }
    pub(crate) fn finish_hidden(
        &self,
        hidden: &[f32],
        adapters: &AdapterSet,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let embedding =
            math::rms_norm(hidden, &self.weights.output_norm, self.config().rms_epsilon)?;
        let logits = adapters.multiply("output.weight", self.output(), &embedding)?;
        math::finite(&logits, "Domyn Edge logits")?;
        Ok((embedding, logits))
    }
    fn calculate_fingerprint(&self) -> u64 {
        let mut hash = Fingerprint::new();
        hash.bytes(b"domynedge-causal-v1");
        self.rope.fingerprint(&mut hash);
        self.local_rope.fingerprint(&mut hash);
        let c = self.config();
        for n in [
            c.vocabulary,
            c.width,
            c.feed_forward,
            c.heads,
            c.head_dim,
            c.kv_heads,
            c.max_context,
            self.policy.local_head_dim,
            self.policy.global_rotation,
            self.policy.local_rotation,
            self.policy.window,
            self.layer_count(),
        ] {
            hash.usize(n);
        }
        hash.floats(&[c.rms_epsilon, c.rope_base]);
        hash.matrix(&self.weights.token_embedding);
        hash.floats(&self.weights.output_norm);
        hash.usize(usize::from(self.weights.output.is_some()));
        if let Some(output) = &self.weights.output {
            hash.matrix(output);
        }
        for (i, layer) in self.weights.layers.iter().enumerate() {
            hash.usize(usize::from(self.policy.local[i]));
            hash.usize(usize::from(self.policy.rotate[i]));
            for row in [
                &layer.attention_norm,
                &layer.key_norm,
                &layer.post_attention_norm,
                &layer.feed_forward_norm,
                &layer.post_ffn_norm,
            ] {
                hash.floats(row);
            }
            layer.qkv.fingerprint(&mut hash);
            for m in [&layer.attention_output, &layer.gate, &layer.up, &layer.down] {
                hash.matrix(m);
            }
        }
        hash.finish()
    }
}
