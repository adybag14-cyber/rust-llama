//! OLMo graph translated from the frozen src/models/olmo.cpp.
//! Unweighted standard LayerNorm, optional post-bias QKV clipping, paired RoPE
//! and parallel SwiGLU share the maintained scalar CPU primitives.
use crate::llama::{KvLayer, LayerProjection};
use crate::{AdapterSet, Error, Fingerprint, Matrix, Result, check_epsilon, check_positive, math};

#[derive(Debug, Clone)]
pub struct OlmoConfig {
    pub vocabulary: usize,
    pub width: usize,
    pub feed_forward: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub max_context: usize,
    pub norm_epsilon: f32,
    pub rope_base: f32,
    /// Positive values clip Q/K/V after active biases; zero/negative values disable clipping.
    pub clamp_kqv: f32,
}

impl OlmoConfig {
    pub fn validate(&self) -> Result<()> {
        check_positive(&[
            ("vocabulary", self.vocabulary),
            ("width", self.width),
            ("feed_forward", self.feed_forward),
            ("heads", self.heads),
            ("kv_heads", self.kv_heads),
            ("max_context", self.max_context),
        ])?;
        check_epsilon(self.norm_epsilon)?;
        if !self.head_dim()?.is_multiple_of(2) {
            return Err(Error::InvalidConfig(
                "Olmo full-head paired RoPE requires an even head dimension".into(),
            ));
        }
        if !self.rope_base.is_finite() || self.rope_base <= 0.0 {
            return Err(Error::InvalidConfig(
                "RoPE base must be finite and positive".into(),
            ));
        }
        if !self.clamp_kqv.is_finite() {
            return Err(Error::InvalidConfig("OLMo QKV clamp must be finite".into()));
        }
        self.kv_width()?
            .checked_mul(self.max_context)
            .ok_or_else(|| Error::InvalidConfig("Olmo KV size overflow".into()))?;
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
            .and_then(|n| n.checked_add(self.width))
            .ok_or_else(|| Error::InvalidConfig("Olmo QKV size overflow".into()))
    }
}

#[derive(Debug, Clone)]
pub enum OlmoQkv {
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
impl OlmoQkv {
    fn validate(&self, c: &OlmoConfig) -> Result<()> {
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
                query.shape(c.width, c.width, "Olmo query")?;
                key.shape(kv, c.width, "Olmo key")?;
                value.shape(kv, c.width, "Olmo value")?;
                (query_bias, key_bias, value_bias)
            }
            Self::Fused {
                projection,
                bias,
                query_bias,
                key_bias,
                value_bias,
            } => {
                projection.shape(c.qkv_width()?, c.width, "Olmo fused QKV")?;
                math::optional_bias(bias, c.qkv_width()?, "Olmo fused QKV bias")?;
                if bias.is_some()
                    && (query_bias.is_some() || key_bias.is_some() || value_bias.is_some())
                {
                    return Err(Error::InvalidConfig(
                        "Olmo fused and separate QKV biases cannot both be active".into(),
                    ));
                }
                (query_bias, key_bias, value_bias)
            }
        };
        math::optional_bias(q_bias, c.width, "Olmo query bias")?;
        math::optional_bias(k_bias, kv, "Olmo key bias")?;
        math::optional_bias(v_bias, kv, "Olmo value bias")?;
        Ok(())
    }
    fn project(
        &self,
        c: &OlmoConfig,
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
                (
                    qkv[..c.width].to_vec(),
                    qkv[c.width..c.width + kv].to_vec(),
                    qkv[c.width + kv..].to_vec(),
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
    fn fingerprint(&self, hash: &mut Fingerprint) {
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
            hash.matrix(matrix);
        }
        for bias in biases {
            hash.usize(usize::from(bias.is_some()));
            if let Some(bias) = bias {
                hash.floats(bias);
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct OlmoLayer {
    pub qkv: OlmoQkv,
    pub attention_output: Matrix,
    pub gate: Matrix,
    pub up: Matrix,
    pub down: Matrix,
}
impl OlmoLayer {
    fn validate(&self, c: &OlmoConfig) -> Result<()> {
        self.qkv.validate(c)?;
        self.attention_output
            .shape(c.width, c.width, "Olmo attention output")?;
        self.gate.shape(c.feed_forward, c.width, "Olmo FFN gate")?;
        self.up.shape(c.feed_forward, c.width, "Olmo FFN up")?;
        self.down.shape(c.width, c.feed_forward, "Olmo FFN down")?;
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct OlmoWeights {
    pub token_embedding: Matrix,
    pub layers: Vec<OlmoLayer>,
    pub output: Option<Matrix>,
}
#[derive(Debug, Clone)]
pub struct OlmoModel {
    config: OlmoConfig,
    weights: OlmoWeights,
    fingerprint: u64,
}
impl OlmoModel {
    pub fn new(config: OlmoConfig, weights: OlmoWeights) -> Result<Self> {
        config.validate()?;
        check_positive(&[("layers", weights.layers.len())])?;
        weights
            .token_embedding
            .shape(config.vocabulary, config.width, "Olmo token embedding")?;
        if let Some(output) = &weights.output {
            output.shape(config.vocabulary, config.width, "Olmo output")?;
        }
        for layer in &weights.layers {
            layer.validate(&config)?;
        }
        let mut result = Self {
            config,
            weights,
            fingerprint: 0,
        };
        result.fingerprint = result.calculate_fingerprint();
        Ok(result)
    }
    pub fn config(&self) -> &OlmoConfig {
        &self.config
    }
    pub fn weights(&self) -> &OlmoWeights {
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
            // The frozen tied head keeps the token-embedding tensor name.
            // Its embedding-special LoRA layout is not a qualified ordinary
            // output projection, so both tied-head targets remain unadmitted.
            return self
                .weights
                .output
                .as_ref()
                .map(|_| &self.weights.token_embedding);
        }
        if name == "output.weight" {
            return self.weights.output.as_ref();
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
        for (index, kv) in cache.iter_mut().enumerate().take(self.layer_count()) {
            if cancel() {
                return Err(Error::Cancelled);
            }
            let projected = self.project_layer(index, &hidden, position, adapters)?;
            kv.keys.extend(projected.key);
            kv.values.extend(projected.value);
            let attention = math::attention(
                &projected.query,
                &kv.keys,
                &kv.values,
                c.heads,
                c.kv_heads,
                head_dim,
                scale,
            )?;
            hidden = self.finish_layer(index, hidden, &attention, adapters)?;
        }
        self.finish_hidden(&hidden, adapters)
    }

    // Keep attention projection, residual/FFN and final normalization separate
    // so the retained Context can own cache publication and rollback.
    pub(crate) fn project_layer(
        &self,
        index: usize,
        hidden: &[f32],
        position: usize,
        adapters: &AdapterSet,
    ) -> Result<LayerProjection> {
        let c = &self.config;
        let layer = self.weights.layers.get(index).ok_or_else(|| {
            Error::InvalidState("Olmo layer projection index is outside the model".into())
        })?;
        let head_dim = c.head_dim()?;
        let normalized = math::layer_norm_unweighted(hidden, c.norm_epsilon)?;
        let (mut q, mut k, mut v) = layer.qkv.project(c, index, &normalized, adapters)?;
        if c.clamp_kqv > 0.0 {
            for value in q.iter_mut().chain(&mut k).chain(&mut v) {
                *value = (*value).clamp(-c.clamp_kqv, c.clamp_kqv);
            }
        }
        math::rope(&mut q, head_dim, position, c.rope_base);
        math::rope(&mut k, head_dim, position, c.rope_base);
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
            Error::InvalidState("Olmo layer finish index is outside the model".into())
        })?;
        let projected = adapters.multiply(
            &format!("blk.{index}.attn_output.weight"),
            &layer.attention_output,
            attention,
        )?;
        math::add(&mut hidden, &projected);
        let normalized = math::layer_norm_unweighted(&hidden, c.norm_epsilon)?;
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
        math::finite(&hidden, "Olmo layer output")?;
        Ok(hidden)
    }

    pub(crate) fn finish_hidden(
        &self,
        hidden: &[f32],
        adapters: &AdapterSet,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let c = &self.config;
        let embedding = math::layer_norm_unweighted(hidden, c.norm_epsilon)?;
        let output = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embedding);
        let logits = adapters.multiply("output.weight", output, &embedding)?;
        math::finite(&logits, "Olmo logits")?;
        Ok((embedding, logits))
    }
    fn calculate_fingerprint(&self) -> u64 {
        let mut hash = Fingerprint::new();
        hash.bytes(b"olmo-unweighted-norm-paired-rope-v1");
        let c = &self.config;
        for value in [
            c.vocabulary,
            c.width,
            c.feed_forward,
            c.heads,
            c.kv_heads,
            c.max_context,
            self.layer_count(),
        ] {
            hash.usize(value);
        }
        hash.floats(&[c.norm_epsilon, c.rope_base, c.clamp_kqv]);
        hash.matrix(&self.weights.token_embedding);
        hash.usize(usize::from(self.weights.output.is_some()));
        if let Some(output) = &self.weights.output {
            hash.matrix(output);
        }
        for layer in &self.weights.layers {
            layer.qkv.fingerprint(&mut hash);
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

    fn model(qkv: OlmoQkv, clamp_kqv: f32) -> OlmoModel {
        OlmoModel::new(
            OlmoConfig {
                vocabulary: 2,
                width: 4,
                feed_forward: 4,
                heads: 2,
                kv_heads: 1,
                max_context: 8,
                norm_epsilon: 1e-5,
                rope_base: 10000.0,
                clamp_kqv,
            },
            OlmoWeights {
                token_embedding: Matrix::zeros(2, 4).unwrap(),
                output: None,
                layers: vec![OlmoLayer {
                    qkv,
                    attention_output: Matrix::zeros(4, 4).unwrap(),
                    gate: Matrix::zeros(4, 4).unwrap(),
                    up: Matrix::zeros(4, 4).unwrap(),
                    down: Matrix::zeros(4, 4).unwrap(),
                }],
            },
        )
        .unwrap()
    }
    fn fused(bias: Option<Vec<f32>>, separate: [Option<Vec<f32>>; 3]) -> OlmoQkv {
        let [query_bias, key_bias, value_bias] = separate;
        OlmoQkv::Fused {
            projection: Matrix::zeros(8, 4).unwrap(),
            bias,
            query_bias,
            key_bias,
            value_bias,
        }
    }

    #[test]
    fn bias_groups_precede_clipping_and_clipping_precedes_paired_rope() {
        let q = vec![2.0, -3.0, 0.01, -0.02];
        let k = vec![4.0, -5.0];
        let v = vec![-6.0, 7.0];
        let separate = OlmoQkv::Separate {
            query: Matrix::zeros(4, 4).unwrap(),
            key: Matrix::zeros(2, 4).unwrap(),
            value: Matrix::zeros(2, 4).unwrap(),
            query_bias: Some(q.clone()),
            key_bias: Some(k.clone()),
            value_bias: Some(v.clone()),
        };
        for projection in [
            separate,
            fused(None, [Some(q.clone()), Some(k.clone()), Some(v.clone())]),
            fused(
                Some(q.iter().chain(&k).chain(&v).copied().collect()),
                [None, None, None],
            ),
        ] {
            let model = model(projection, 0.125);
            let projected = model
                .project_layer(0, &[0.0; 4], 0, &AdapterSet::default())
                .unwrap();
            assert_eq!(projected.query, [0.125, -0.125, 0.01, -0.02]);
            assert_eq!(projected.key, [0.125, -0.125]);
            assert_eq!(projected.value, [-0.125, 0.125]);
            let rotated = model
                .project_layer(0, &[0.0; 4], 3, &AdapterSet::default())
                .unwrap();
            let mut query = projected.query;
            let mut key = projected.key;
            math::rope(&mut query, 2, 3, 10000.0);
            math::rope(&mut key, 2, 3, 10000.0);
            assert_eq!(rotated.query, query);
            assert_eq!(rotated.key, key);
            assert_eq!(rotated.value, projected.value);
        }
        for clamp in [0.0, -0.125] {
            let model = model(
                fused(None, [Some(q.clone()), Some(k.clone()), Some(v.clone())]),
                clamp,
            );
            let projected = model
                .project_layer(0, &[0.0; 4], 0, &AdapterSet::default())
                .unwrap();
            assert_eq!(projected.query, q);
            assert_eq!(projected.key, k);
            assert_eq!(projected.value, v);
        }
        let partial = model(fused(None, [Some(q), Some(k), None]), 0.125);
        let projected = partial
            .project_layer(0, &[0.0; 4], 0, &AdapterSet::default())
            .unwrap();
        assert_eq!(projected.query, [0.0; 4]);
        assert_eq!(projected.key, [0.0; 2]);
        assert_eq!(projected.value, [0.0; 2]);
    }

    #[test]
    fn unweighted_normalization_preserves_signed_zero_and_rejects_invalid_rows() {
        let normalized = math::layer_norm_unweighted(&[-0.0, 0.0, -0.0, 0.0], 1e-5).unwrap();
        assert_eq!(
            normalized.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
            [0x8000_0000, 0, 0x8000_0000, 0]
        );
        assert_eq!(
            math::layer_norm_unweighted(&[0.25; 4], 1e-5).unwrap(),
            [0.0; 4]
        );
        assert!(math::layer_norm_unweighted(&[], 1e-5).is_err());
        assert!(math::layer_norm_unweighted(&[f32::INFINITY, 1.0], 1e-5).is_err());
    }
    #[cfg(all(
        target_arch = "x86_64",
        any(
            all(target_os = "windows", target_env = "msvc"),
            all(target_os = "linux", target_env = "gnu"),
        )
    ))]
    include!("olmo_normalization_tests.rs");
}
