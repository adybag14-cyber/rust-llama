//! Frozen MPT decoder: optional learned positions, ALiBi, fused QKV clipping,
//! whole-row Q/K LayerNorm, sequential GELU and optional AWQ activation scales.
//! This strict CPU executor owns contiguous F32 KV state.
use crate::llama::{KvLayer, LayerProjection};
use crate::{AdapterSet, Error, Fingerprint, Matrix, Result, check_epsilon, check_positive, math};

#[derive(Debug, Clone)]
pub struct MptConfig {
    pub vocabulary: usize,
    pub width: usize,
    pub feed_forward: usize,
    pub heads: usize,
    pub kv_heads: usize,
    /// Training position-table size, also checked when the table is absent.
    pub positions: usize,
    pub max_context: usize,
    pub norm_epsilon: f32,
    /// Nonpositive values disable ALiBi; positive values select source head slopes.
    pub max_alibi_bias: f32,
    /// Only positive values enable the source fused-QKV clamp.
    pub clamp_qkv: f32,
}
impl MptConfig {
    pub fn validate(&self) -> Result<()> {
        check_positive(&[
            ("vocabulary", self.vocabulary),
            ("width", self.width),
            ("feed_forward", self.feed_forward),
            ("heads", self.heads),
            ("kv_heads", self.kv_heads),
            ("positions", self.positions),
            ("max_context", self.max_context),
        ])?;
        check_epsilon(self.norm_epsilon)?;
        if self.max_context > self.positions {
            return Err(Error::InvalidConfig(
                "MPT context exceeds training positions".into(),
            ));
        }
        if !self.max_alibi_bias.is_finite() || !self.clamp_qkv.is_finite() {
            return Err(Error::InvalidConfig(
                "MPT ALiBi bias and QKV clamp must be finite".into(),
            ));
        }
        self.kv_width()?
            .checked_mul(self.max_context)
            .ok_or_else(|| Error::InvalidConfig("MPT KV size overflow".into()))?;
        self.qkv_width()?;
        Ok(())
    }
    pub fn head_dim(&self) -> Result<usize> {
        crate::checked_head_dimension(self.width, self.heads)
    }
    pub fn kv_width(&self) -> Result<usize> {
        crate::checked_kv_width(self.width, self.heads, self.kv_heads)
    }
    pub fn qkv_width(&self) -> Result<usize> {
        self.kv_width()?
            .checked_mul(2)
            .and_then(|v| v.checked_add(self.width))
            .ok_or_else(|| Error::InvalidConfig("MPT QKV size overflow".into()))
    }
}

#[derive(Debug, Clone)]
pub struct MptLayer {
    pub attention_norm: Vec<f32>,
    pub attention_norm_bias: Option<Vec<f32>>,
    pub qkv: Matrix,
    pub qkv_bias: Option<Vec<f32>>,
    pub query_norm: Option<Vec<f32>>,
    pub query_norm_bias: Option<Vec<f32>>,
    pub key_norm: Option<Vec<f32>>,
    pub key_norm_bias: Option<Vec<f32>>,
    pub attention_output: Matrix,
    pub attention_output_bias: Option<Vec<f32>>,
    pub feed_forward_norm: Vec<f32>,
    pub feed_forward_norm_bias: Option<Vec<f32>>,
    pub up: Matrix,
    pub up_bias: Option<Vec<f32>>,
    pub down: Matrix,
    pub down_bias: Option<Vec<f32>>,
    pub activation_scales: Option<Vec<f32>>,
}
fn optional_vector(value: &Option<Vec<f32>>, width: usize, name: &str) -> Result<()> {
    if let Some(value) = value {
        math::vector(value, width, name)?;
    }
    Ok(())
}
fn optional_add(values: &mut [f32], bias: &Option<Vec<f32>>) {
    if let Some(bias) = bias {
        math::add(values, bias);
    }
}
impl MptLayer {
    fn validate(&self, c: &MptConfig) -> Result<()> {
        math::vector(&self.attention_norm, c.width, "MPT attention norm")?;
        math::vector(&self.feed_forward_norm, c.width, "MPT FFN norm")?;
        for (name, value) in [
            ("attention norm bias", &self.attention_norm_bias),
            ("attention output bias", &self.attention_output_bias),
            ("FFN norm bias", &self.feed_forward_norm_bias),
            ("FFN down bias", &self.down_bias),
            ("query norm", &self.query_norm),
            ("query norm bias", &self.query_norm_bias),
            ("key norm", &self.key_norm),
            ("key norm bias", &self.key_norm_bias),
        ] {
            optional_vector(value, c.width, name)?;
        }
        // The source declares both K affine vectors at full embedding width.
        // A grouped K row cannot consume them when Q normalization activates it.
        if self.query_norm.is_some()
            && c.kv_width()? != c.width
            && (self.key_norm.is_some() || self.key_norm_bias.is_some())
        {
            return Err(Error::InvalidConfig(
                "MPT grouped K normalization cannot consume full-width affine vectors".into(),
            ));
        }
        optional_vector(&self.qkv_bias, c.qkv_width()?, "MPT QKV bias")?;
        optional_vector(&self.up_bias, c.feed_forward, "MPT FFN up bias")?;
        optional_vector(
            &self.activation_scales,
            c.feed_forward,
            "MPT activation scales",
        )?;
        if self
            .activation_scales
            .as_ref()
            .is_some_and(|v| v.contains(&0.0))
        {
            return Err(Error::InvalidConfig(
                "MPT activation scale cannot be zero".into(),
            ));
        }
        self.qkv.shape(c.qkv_width()?, c.width, "MPT QKV")?;
        self.attention_output
            .shape(c.width, c.width, "MPT attention output")?;
        self.up.shape(c.feed_forward, c.width, "MPT FFN up")?;
        self.down.shape(c.width, c.feed_forward, "MPT FFN down")?;
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct MptWeights {
    pub token_embedding: Matrix,
    pub position_embedding: Option<Matrix>,
    pub layers: Vec<MptLayer>,
    pub output_norm: Vec<f32>,
    pub output_norm_bias: Option<Vec<f32>>,
    pub output: Option<Matrix>,
}
#[derive(Debug, Clone)]
pub struct MptModel {
    config: MptConfig,
    weights: MptWeights,
    fingerprint: u64,
}
impl MptModel {
    pub fn new(config: MptConfig, weights: MptWeights) -> Result<Self> {
        config.validate()?;
        check_positive(&[("layers", weights.layers.len())])?;
        weights
            .token_embedding
            .shape(config.vocabulary, config.width, "MPT token embedding")?;
        if let Some(position) = &weights.position_embedding {
            position.shape(config.positions, config.width, "MPT position embedding")?;
        }
        math::vector(&weights.output_norm, config.width, "MPT output norm")?;
        optional_vector(
            &weights.output_norm_bias,
            config.width,
            "MPT output norm bias",
        )?;
        if let Some(output) = &weights.output {
            output.shape(config.vocabulary, config.width, "MPT output")?;
        }
        for layer in &weights.layers {
            layer.validate(&config)?;
        }
        let mut model = Self {
            config,
            weights,
            fingerprint: 0,
        };
        model.fingerprint = model.calculate_fingerprint()?;
        Ok(model)
    }
    pub fn config(&self) -> &MptConfig {
        &self.config
    }
    pub fn weights(&self) -> &MptWeights {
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
        match field {
            "attn_qkv.weight" => Some(&layer.qkv),
            "attn_output.weight" => Some(&layer.attention_output),
            "ffn_up.weight" => Some(&layer.up),
            "ffn_down.weight" => Some(&layer.down),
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
        self.weights.token_embedding.row_owned(token as usize)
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
        if position >= c.max_context {
            return Err(Error::ContextFull {
                maximum: c.max_context,
            });
        }
        math::vector(&hidden, c.width, "MPT input embedding")?;
        if cache.len() != self.layer_count() {
            return Err(Error::InvalidState("MPT cache layer count".into()));
        }
        let kv_width = c.kv_width()?;
        let expected = position
            .checked_mul(kv_width)
            .ok_or_else(|| Error::InvalidState("MPT cache length overflow".into()))?;
        if cache
            .iter()
            .any(|kv| kv.keys.len() != expected || kv.values.len() != expected)
        {
            return Err(Error::InvalidState("MPT cache position mismatch".into()));
        }
        self.prepare_input(&mut hidden, position)?;
        let head_dim = c.head_dim()?;
        let scale = (head_dim as f32).sqrt().recip();
        for (index, kv) in cache.iter_mut().enumerate() {
            if cancel() {
                return Err(Error::Cancelled);
            }
            let projected = self.project_layer(index, &hidden, adapters)?;
            kv.keys.extend_from_slice(&projected.key);
            kv.values.extend_from_slice(&projected.value);
            let attention = mpt_attention(&projected.query, &kv.keys, &kv.values, c, scale)?;
            hidden = self.finish_layer(index, hidden, &attention, adapters)?;
        }
        self.finish_hidden(&hidden, adapters)
    }

    /// The position table applies to both token and explicit embedding inputs.
    /// Native contexts may exceed training positions when no table is present.
    pub(crate) fn prepare_input(&self, hidden: &mut [f32], position: usize) -> Result<()> {
        math::vector(hidden, self.config.width, "MPT input embedding")?;
        if let Some(table) = &self.weights.position_embedding {
            math::add(hidden, &table.row_owned(position)?);
        }
        Ok(())
    }

    pub(crate) fn has_query_norm(&self) -> bool {
        self.weights
            .layers
            .iter()
            .any(|layer| layer.query_norm.is_some())
    }

    // The strict and physical-cache executors share the original arithmetic.
    // Only cache layout, batching and the attention kernel differ.
    pub(crate) fn project_layer(
        &self,
        index: usize,
        hidden: &[f32],
        adapters: &AdapterSet,
    ) -> Result<LayerProjection> {
        let c = &self.config;
        let kv_width = c.kv_width()?;
        let layer = self.weights.layers.get(index).ok_or_else(|| {
            Error::InvalidState("MPT layer projection index is outside the model".into())
        })?;
        let normalized = math::layer_norm_optional_bias(
            hidden,
            &layer.attention_norm,
            layer.attention_norm_bias.as_deref(),
            c.norm_epsilon,
        )?;
        let mut qkv = adapters.multiply(
            &format!("blk.{index}.attn_qkv.weight"),
            &layer.qkv,
            &normalized,
        )?;
        optional_add(&mut qkv, &layer.qkv_bias);
        if c.clamp_qkv > 0.0 {
            for value in &mut qkv {
                *value = value.clamp(-c.clamp_qkv, c.clamp_qkv);
            }
        }
        let (q, rest) = qkv.split_at_mut(c.width);
        let (k, v) = rest.split_at_mut(kv_width);
        if let Some(query_norm) = &layer.query_norm {
            let normalized = math::layer_norm_optional_bias(
                q,
                query_norm,
                layer.query_norm_bias.as_deref(),
                c.norm_epsilon,
            )?;
            q.copy_from_slice(&normalized);
            // Source build_norm still executes when its affine weight is null.
            let identity;
            let key_norm = if let Some(weight) = layer.key_norm.as_deref() {
                weight
            } else {
                let mut values =
                    crate::context::owned::allocate(kv_width, "MPT key norm identity")?;
                values.resize(kv_width, 1.0);
                identity = values;
                &identity
            };
            let normalized = math::layer_norm_optional_bias(
                k,
                key_norm,
                layer.key_norm_bias.as_deref(),
                c.norm_epsilon,
            )?;
            k.copy_from_slice(&normalized);
        }
        let mut key = crate::context::owned::allocate(kv_width, "MPT projected key")?;
        key.extend_from_slice(k);
        let mut value = crate::context::owned::allocate(kv_width, "MPT projected value")?;
        value.extend_from_slice(v);
        qkv.truncate(c.width);
        Ok(LayerProjection {
            query: qkv,
            key,
            value,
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
            Error::InvalidState("MPT layer finish index is outside the model".into())
        })?;
        let mut projected = adapters.multiply(
            &format!("blk.{index}.attn_output.weight"),
            &layer.attention_output,
            attention,
        )?;
        optional_add(&mut projected, &layer.attention_output_bias);
        // Source residual order is attention + input.
        math::add(&mut projected, &hidden);
        hidden = projected;
        let normalized = math::layer_norm_optional_bias(
            &hidden,
            &layer.feed_forward_norm,
            layer.feed_forward_norm_bias.as_deref(),
            c.norm_epsilon,
        )?;
        let mut up = adapters.multiply(
            &format!("blk.{index}.ffn_up.weight"),
            &layer.up,
            &normalized,
        )?;
        optional_add(&mut up, &layer.up_bias);
        for value in &mut up {
            *value = math::gelu(*value);
        }
        if let Some(scales) = &layer.activation_scales {
            for (value, scale) in up.iter_mut().zip(scales) {
                *value /= *scale;
            }
        }
        let mut output =
            adapters.multiply(&format!("blk.{index}.ffn_down.weight"), &layer.down, &up)?;
        optional_add(&mut output, &layer.down_bias);
        math::add(&mut output, &hidden);
        hidden = output;
        adapters.control(index, &mut hidden);
        math::finite(&hidden, "MPT layer output")?;
        Ok(hidden)
    }

    pub(crate) fn finish_hidden(
        &self,
        hidden: &[f32],
        adapters: &AdapterSet,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let c = &self.config;
        let embedding = math::layer_norm_optional_bias(
            hidden,
            &self.weights.output_norm,
            self.weights.output_norm_bias.as_deref(),
            c.norm_epsilon,
        )?;
        let logits = adapters.multiply(
            "output.weight",
            self.weights
                .output
                .as_ref()
                .unwrap_or(&self.weights.token_embedding),
            &embedding,
        )?;
        math::finite(&logits, "MPT logits")?;
        Ok((embedding, logits))
    }
    fn calculate_fingerprint(&self) -> Result<u64> {
        let mut hash = Fingerprint::new();
        hash.bytes(b"mpt-alibi-qknorm-clamp-positions-gelu-v1");
        let c = &self.config;
        for value in [
            c.vocabulary,
            c.width,
            c.feed_forward,
            c.heads,
            c.kv_heads,
            c.positions,
            c.max_context,
            self.layer_count(),
        ] {
            hash.usize(value);
        }
        hash.floats(&[c.norm_epsilon, c.max_alibi_bias, c.clamp_qkv]);
        hash.try_matrix(&self.weights.token_embedding)?;
        for value in [&self.weights.position_embedding, &self.weights.output] {
            hash.usize(usize::from(value.is_some()));
            if let Some(value) = value {
                hash.try_matrix(value)?;
            }
        }
        hash.floats(&self.weights.output_norm);
        hash_optional(&mut hash, &self.weights.output_norm_bias);
        for layer in &self.weights.layers {
            hash.floats(&layer.attention_norm);
            hash.floats(&layer.feed_forward_norm);
            for value in [
                &layer.attention_norm_bias,
                &layer.qkv_bias,
                &layer.query_norm,
                &layer.query_norm_bias,
                &layer.key_norm,
                &layer.key_norm_bias,
                &layer.attention_output_bias,
                &layer.feed_forward_norm_bias,
                &layer.up_bias,
                &layer.down_bias,
                &layer.activation_scales,
            ] {
                hash_optional(&mut hash, value);
            }
            for value in [&layer.qkv, &layer.attention_output, &layer.up, &layer.down] {
                hash.try_matrix(value)?;
            }
        }
        Ok(hash.finish())
    }
}
fn hash_optional(hash: &mut Fingerprint, value: &Option<Vec<f32>>) {
    hash.usize(usize::from(value.is_some()));
    if let Some(value) = value {
        hash.floats(value);
    }
}

/// Nonflash source QK dot, separate F32 scaling and optional ALiBi mask,
/// native-profile padded softmax, followed by F32 products with F64 accumulation.
fn mpt_attention(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    c: &MptConfig,
    scale: f32,
) -> Result<Vec<f32>> {
    let head_dim = c.head_dim()?;
    let kv_width = c.kv_width()?;
    if query.len() != c.width
        || keys.len() != values.len()
        || !keys.len().is_multiple_of(kv_width)
        || !scale.is_finite()
    {
        return Err(Error::Shape("MPT attention shape".into()));
    }
    let count = keys.len() / kv_width;
    if count == 0 || count > c.max_context {
        return Err(Error::Shape("MPT attention token count".into()));
    }
    let padded = count
        .checked_add(255)
        .map(|n| n / 256 * 256)
        .ok_or_else(|| Error::Shape("MPT attention row overflow".into()))?;
    let mut scores = crate::context::owned::allocate(padded, "MPT attention scores")?;
    scores.resize(padded, f32::NEG_INFINITY);
    let mut output = crate::context::owned::allocate(query.len(), "MPT attention accumulation")?;
    output.resize(query.len(), 0.0f64);
    let head_power = 1usize << c.heads.ilog2();
    let m0 = 2.0f32.powf(-c.max_alibi_bias / head_power as f32);
    let m1 = 2.0f32.powf(-(c.max_alibi_bias / 2.0) / head_power as f32);
    for head in 0..c.heads {
        scores.fill(f32::NEG_INFINITY);
        let slope = if c.max_alibi_bias <= 0.0 {
            1.0
        } else if head < head_power {
            m0.powf((head + 1) as f32)
        } else {
            m1.powf((2 * (head - head_power) + 1) as f32)
        };
        let kv_head = head / (c.heads / c.kv_heads);
        let q = &query[head * head_dim..(head + 1) * head_dim];
        for (token, score) in scores.iter_mut().take(count).enumerate() {
            let offset = token * kv_width + kv_head * head_dim;
            let dot = q
                .iter()
                .zip(&keys[offset..offset + head_dim])
                .map(|(a, b)| f64::from(a * b))
                .sum::<f64>() as f32;
            let mask = if c.max_alibi_bias > 0.0 {
                -((count - 1 - token) as i64) as f32
            } else {
                0.0
            };
            *score = dot * scale + slope * mask;
            if !score.is_finite() {
                return Err(Error::NonFinite("MPT attention score".into()));
            }
        }
        math::softmax(&mut scores)?;
        for (token, &probability) in scores.iter().take(count).enumerate() {
            let offset = token * kv_width + kv_head * head_dim;
            for d in 0..head_dim {
                output[head * head_dim + d] += f64::from(probability * values[offset + d]);
            }
        }
    }
    let mut result = crate::context::owned::allocate(output.len(), "MPT attention output")?;
    result.extend(output.into_iter().map(|value| value as f32));
    math::finite(&result, "MPT attention output")?;
    Ok(result)
}
