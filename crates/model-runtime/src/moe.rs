//! Strict CPU sparse FFNs for Llama, Qwen, OLMoE and Granite MoE.
//! Route first, then multiply just the selected matrices. This does not reduce
//! model residency: all checked weights belong to the loaded model.
use crate::{
    AdapterSet, DenseConfig, DenseQkv, Error, Fingerprint, Matrix, Result, RopeScaling,
    check_positive, dense::normalize_heads, llama::KvLayer, math, registry, rope,
};

mod qwen2_trace;
mod qwen3_trace;
pub use qwen2_trace::Qwen2ExpertTrace;
pub use qwen3_trace::Qwen3ExpertTrace;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeKind {
    Llama,
    Qwen2,
    Qwen3,
    OlmoE,
    Granite,
}
impl MoeKind {
    pub(crate) fn adjacent(self) -> bool {
        matches!(self, Self::Llama | Self::Granite)
    }
    pub fn architecture(self) -> &'static registry::Architecture {
        &registry::ARCHITECTURES[match self {
            Self::Llama => 1,
            Self::Qwen2 => 25,
            Self::Qwen3 => 29,
            Self::OlmoE => 72,
            Self::Granite => 105,
        }]
    }
}

#[derive(Clone, Debug)]
pub struct MoeConfig {
    pub kind: MoeKind,
    /// feed_forward is the routed *per-expert* width.
    pub attention: DenseConfig,
    pub experts: usize,
    pub used: usize,
    /// Gated Qwen2-MoE branch or the optional ungated Granite branch.
    pub shared_width: Option<usize>,
}
impl MoeConfig {
    pub fn validate(&self) -> Result<()> {
        let c = &self.attention;
        c.validate()?;
        if self.kind == MoeKind::OlmoE && c.heads != c.kv_heads {
            return Err(Error::Unsupported("OLMoE requires full-width keys".into()));
        }
        if !matches!(self.kind, MoeKind::Qwen3 | MoeKind::Granite) && c.width != c.query_width()? {
            return Err(Error::Unsupported(
                "this MoE query width must equal the embedding width".into(),
            ));
        }
        if self.experts == 0 || self.experts > 1024 || !(1..=self.experts).contains(&self.used) {
            return Err(Error::InvalidConfig(
                "MoE requires 1 <= used <= experts <= 1024".into(),
            ));
        }
        if self.kind != MoeKind::Granite
            && (self.kind == MoeKind::Qwen2) != self.shared_width.is_some()
        {
            return Err(Error::InvalidConfig(
                "only Qwen2 MoE needs the gated shared branch".into(),
            ));
        }
        if let Some(width) = self.shared_width {
            check_positive(&[("shared expert width", width)])?;
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct Expert {
    pub gate: Matrix,
    pub up: Matrix,
    pub down: Matrix,
}
impl Expert {
    pub(crate) fn validate(&self, width: usize, hidden: usize) -> Result<()> {
        self.gate.shape(hidden, width, "expert gate")?;
        self.up.shape(hidden, width, "expert up")?;
        self.down.shape(width, hidden, "expert down")
    }
    pub(crate) fn fingerprint(&self, hash: &mut Fingerprint) {
        hash.matrix(&self.gate);
        hash.matrix(&self.up);
        hash.matrix(&self.down);
    }
    pub(crate) fn project(
        &self,
        input: &[f32],
        shared: Option<(&AdapterSet, usize)>,
    ) -> Result<Vec<f32>> {
        // A stacked expert tensor has no 2-D LoRA interpretation. Shared
        // projections are ordinary named matrices and use the adapter path.
        let multiply = |field: &str, matrix: &Matrix, x: &[f32]| match shared {
            Some((adapters, i)) => {
                adapters.multiply(&format!("blk.{i}.ffn_{field}_shexp.weight"), matrix, x)
            }
            None => matrix.multiply(x),
        };
        let mut gate = multiply("gate", &self.gate, input)?;
        let up = multiply("up", &self.up, input)?;
        math::native_rows::silu_f32_in_place(&mut gate);
        for (g, u) in gate.iter_mut().zip(up) {
            *g *= u;
        }
        multiply("down", &self.down, &gate)
    }
}

#[derive(Clone, Debug)]
pub struct SharedExpert {
    pub router: Matrix,
    pub expert: Expert,
}
#[derive(Clone, Debug)]
pub struct MoeLayer {
    pub attention_norm: Vec<f32>,
    pub qkv: DenseQkv,
    pub query_key_norm: Option<(Vec<f32>, Vec<f32>)>,
    pub attention_output: Matrix,
    pub attention_bias: Option<Vec<f32>>,
    pub feed_forward_norm: Vec<f32>,
    pub router: Matrix,
    pub experts: Vec<Expert>,
    pub shared: Option<SharedExpert>,
}
#[derive(Clone, Debug)]
pub struct MoeWeights {
    pub token_embedding: Matrix,
    pub layers: Vec<MoeLayer>,
    pub output_norm: Vec<f32>,
    pub output: Option<Matrix>,
}

impl MoeLayer {
    fn validate(&self, cfg: &MoeConfig) -> Result<()> {
        let c = &cfg.attention;
        math::vector(&self.attention_norm, c.width, "MoE attention RMS")?;
        self.qkv.validate(c)?;
        if self.query_key_norm.is_some() != matches!(cfg.kind, MoeKind::Qwen3 | MoeKind::OlmoE) {
            return Err(Error::InvalidConfig(
                "Qwen3 MoE and OLMoE require Q/K RMS weights".into(),
            ));
        }
        if let Some((q, k)) = &self.query_key_norm {
            let n = if cfg.kind == MoeKind::OlmoE {
                c.width
            } else {
                c.head_dim
            };
            math::vector(q, n, "MoE query RMS")?;
            math::vector(k, n, "MoE key RMS")?;
        }
        self.attention_output
            .shape(c.width, c.query_width()?, "MoE attention output")?;
        if !matches!(cfg.kind, MoeKind::Llama | MoeKind::Granite) && self.attention_bias.is_some() {
            return Err(Error::Unsupported(
                "attention output bias for this MoE graph".into(),
            ));
        }
        math::optional_bias(&self.attention_bias, c.width, "MoE attention bias")?;
        math::vector(&self.feed_forward_norm, c.width, "MoE FFN RMS")?;
        self.router.shape(cfg.experts, c.width, "MoE router")?;
        if self.experts.len() != cfg.experts {
            return Err(Error::Shape("MoE expert count mismatch".into()));
        }
        for expert in &self.experts {
            expert.validate(c.width, c.feed_forward)?;
        }
        match (&self.shared, cfg.shared_width) {
            (None, None) => Ok(()),
            (None, Some(_)) if cfg.kind == MoeKind::Granite => Ok(()),
            (Some(shared), Some(width)) if cfg.kind == MoeKind::Qwen2 => {
                shared.router.shape(1, c.width, "MoE shared router")?;
                shared.expert.validate(c.width, width)
            }
            _ => Err(Error::Shape("MoE shared expert mismatch".into())),
        }
    }

    fn feed_forward(
        &self,
        cfg: &MoeConfig,
        index: usize,
        input: &[f32],
        adapters: &AdapterSet,
        cancel: &mut impl FnMut() -> bool,
    ) -> Result<Vec<f32>> {
        self.feed_forward_observed(cfg, index, input, adapters, cancel, None)
    }

    fn feed_forward_observed(
        &self,
        cfg: &MoeConfig,
        index: usize,
        input: &[f32],
        adapters: &AdapterSet,
        cancel: &mut impl FnMut() -> bool,
        mut capture: Option<&mut Qwen2ExpertTrace>,
    ) -> Result<Vec<f32>> {
        let logits = adapters.multiply(
            &format!("blk.{index}.ffn_gate_inp.weight"),
            &self.router,
            input,
        )?;
        let mut result = if let Some(trace) = capture.as_deref_mut() {
            // Only the Qwen2 diagnostic supplies a capture.
            trace.projected(logits, &self.experts, cfg.used, input, cancel)?
        } else {
            mixture(
                logits,
                &self.experts,
                cfg.used,
                !matches!(cfg.kind, MoeKind::Qwen2 | MoeKind::OlmoE),
                input,
                cancel,
            )?
        };
        let mut undefined_gate = false;
        if let Some(shared) = &self.shared {
            if cancel() {
                return Err(Error::Cancelled);
            }
            let x = adapters.multiply(
                &format!("blk.{index}.ffn_gate_inp_shexp.weight"),
                &shared.router,
                input,
            )?[0];
            // The source computes silu(x)/x, not a single sigmoid. Preserve
            // both rounding steps and report a zero denominator atomically.
            undefined_gate = x == 0.0;
            if undefined_gate && capture.is_none() {
                return Err(Error::NonFinite("Qwen2 MoE shared gate at zero".into()));
            }
            let mut gate = [x];
            math::native_rows::silu_f32_in_place(&mut gate);
            let gain = gate[0] / x;
            let branch = shared.expert.project(input, Some((adapters, index)))?;
            if let Some(trace) = capture {
                trace.shared_router_logits = [x];
                trace.shared_gate = [gain];
                trace.shared_output.clone_from(&branch);
                trace
                    .weighted_shared_output
                    .extend(branch.iter().map(|v| *v * gain));
            }
            for (y, v) in result.iter_mut().zip(branch) {
                *y += v * gain;
            }
        }
        // Only a trace of the source's 0/0 path may be non-finite.
        if !undefined_gate {
            math::finite(&result, "MoE routed FFN")?;
        }
        Ok(result)
    }
}

// Share the routed projection only. The shared-expert gate is
// architecture-specific and applied by each caller separately.
pub(crate) fn mixture(
    logits: Vec<f32>,
    experts: &[Expert],
    used: usize,
    normalize: bool,
    input: &[f32],
    cancel: &mut impl FnMut() -> bool,
) -> Result<Vec<f32>> {
    if logits.len() != experts.len() {
        return Err(Error::Shape("MoE router width".into()));
    }
    let selected = route(logits, used, normalize)?;
    combine_selected(selected, experts, input, cancel)
}

pub(crate) fn combine_selected(
    selected: Vec<(usize, f32)>,
    experts: &[Expert],
    input: &[f32],
    cancel: &mut impl FnMut() -> bool,
) -> Result<Vec<f32>> {
    observe_selected(selected, experts, input, cancel, |_| {})
}

fn observe_selected(
    selected: Vec<(usize, f32)>,
    experts: &[Expert],
    input: &[f32],
    cancel: &mut impl FnMut() -> bool,
    mut observe: impl FnMut(&[f32]),
) -> Result<Vec<f32>> {
    let mut result: Option<Vec<f32>> = None;
    for (id, probability) in selected {
        if cancel() {
            return Err(Error::Cancelled);
        }
        let mut branch = experts[id].project(input, None)?;
        for y in &mut branch {
            *y *= probability;
        }
        observe(&branch);
        match &mut result {
            None => result = Some(branch),
            Some(y) => math::add(y, &branch),
        }
    }
    result.ok_or_else(|| Error::InvalidConfig("empty MoE routing result".into()))
}

// Rank the probabilities, NOT the original logits. Underflow can create
// ties; this CPU path chooses ascending expert ID as its deterministic policy.
fn route(logits: Vec<f32>, used: usize, normalize: bool) -> Result<Vec<(usize, f32)>> {
    observe_route(logits, used, normalize, |_| {})
}

fn observe_route(
    mut logits: Vec<f32>,
    used: usize,
    normalize: bool,
    observe: impl FnOnce(&[f32]),
) -> Result<Vec<(usize, f32)>> {
    if used == 0 || used > logits.len() {
        return Err(Error::InvalidConfig("invalid active expert count".into()));
    }
    math::softmax(&mut logits)?;
    observe(&logits);
    let mut choices: Vec<_> = logits.into_iter().enumerate().collect();
    choices.sort_unstable_by(|(i, a), (j, b)| b.total_cmp(a).then(i.cmp(j)));
    choices.truncate(used);
    if normalize {
        normalize_selected(&mut choices);
    }
    Ok(choices)
}

pub(crate) fn normalize_selected(choices: &mut [(usize, f32)]) {
    // ggml_sum_rows accumulates in double, then rounds to float before
    // the half-normal minimum clamp and *division* (not reciprocal mul).
    let total = choices.iter().map(|(_, p)| f64::from(*p)).sum::<f64>() as f32;
    let denominator = total.max(1.0 / 16384.0);
    for (_, p) in choices {
        *p /= denominator;
    }
}

#[derive(Clone, Debug)]
pub struct GraniteMoe {
    /// Zero embedding/residual multipliers mean no scaling. A zero
    /// attention multiplier resolves to the usual inverse square root.
    pub embedding_scale: f32,
    pub residual_scale: f32,
    pub attention_scale: f32,
    /// Granite divides final logits by the GGUF logit_scale.
    pub logit_divisor: f32,
    /// A separate *ungated* shared expert per layer, or none.
    pub shared: Vec<Expert>,
}

impl GraniteMoe {
    fn validate(&self, cfg: &MoeConfig, layers: usize) -> Result<()> {
        let values = [
            self.embedding_scale,
            self.residual_scale,
            self.attention_scale,
            self.logit_divisor,
            self.logit_divisor.recip(),
        ];
        if !values.into_iter().all(f32::is_finite) {
            return Err(Error::InvalidConfig(
                "invalid Granite MoE multiplier or divisor".into(),
            ));
        }
        if let Some(width) = cfg.shared_width {
            if self.shared.len() != layers {
                return Err(Error::Shape("Granite shared expert count".into()));
            }
            for expert in &self.shared {
                expert.validate(cfg.attention.width, width)?;
            }
        } else if !self.shared.is_empty() {
            return Err(Error::Shape("undeclared Granite shared experts".into()));
        }
        Ok(())
    }
}

fn scale_nonzero(values: &mut [f32], factor: f32) {
    if factor != 0.0 {
        for v in values {
            *v *= factor;
        }
    }
}

#[derive(Clone, Debug)]
pub struct MoeModel {
    granite: Option<GraniteMoe>,
    config: MoeConfig,
    weights: MoeWeights,
    pub(crate) rope: rope::RopePlan,
    fingerprint: u64,
}
impl MoeModel {
    pub fn new(
        config: MoeConfig,
        weights: MoeWeights,
        scaling: RopeScaling,
        factors: Vec<f32>,
    ) -> Result<Self> {
        Self::build(config, weights, scaling, factors, None)
    }
    pub fn new_granite(
        config: MoeConfig,
        weights: MoeWeights,
        scaling: RopeScaling,
        factors: Vec<f32>,
        granite: GraniteMoe,
    ) -> Result<Self> {
        Self::build(config, weights, scaling, factors, Some(granite))
    }
    fn build(
        config: MoeConfig,
        weights: MoeWeights,
        scaling: RopeScaling,
        factors: Vec<f32>,
        granite: Option<GraniteMoe>,
    ) -> Result<Self> {
        config.validate()?;
        check_positive(&[("layers", weights.layers.len())])?;
        if (config.kind == MoeKind::Granite) != granite.is_some() {
            return Err(Error::InvalidConfig(
                "Granite MoE requires its own scaling parameters".into(),
            ));
        }
        if let Some(g) = &granite {
            g.validate(&config, weights.layers.len())?;
        }
        let c = &config.attention;
        weights
            .token_embedding
            .shape(c.vocabulary, c.width, "MoE token embedding")?;
        math::vector(&weights.output_norm, c.width, "MoE output RMS")?;
        if let Some(output) = &weights.output {
            output.shape(c.vocabulary, c.width, "MoE output")?;
        } else if matches!(config.kind, MoeKind::Qwen2 | MoeKind::OlmoE) {
            return Err(Error::InvalidConfig(
                "this MoE graph requires output weights".into(),
            ));
        }
        if !matches!(config.kind, MoeKind::Llama | MoeKind::Granite) && !factors.is_empty() {
            return Err(Error::Unsupported(
                "rotary frequency tensor for this MoE graph".into(),
            ));
        }
        for layer in &weights.layers {
            layer.validate(&config)?;
        }
        let rope = scaling.plan(
            c.head_dim,
            c.rope_base,
            c.max_context,
            rope::LayerScale::Global,
            factors,
        )?;
        let mut model = Self {
            granite,
            config,
            weights,
            rope,
            fingerprint: 0,
        };
        model.fingerprint = model.calculate_fingerprint();
        Ok(model)
    }
    pub fn kind(&self) -> MoeKind {
        self.config.kind
    }
    pub fn config(&self) -> &DenseConfig {
        &self.config.attention
    }
    pub fn routing(&self) -> &MoeConfig {
        &self.config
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
        let i = index.parse::<usize>().ok()?;
        if i.to_string() != index {
            return None;
        }
        let layer = self.weights.layers.get(i)?;
        let shared = layer
            .shared
            .as_ref()
            .map(|s| &s.expert)
            .or_else(|| self.granite.as_ref()?.shared.get(i));
        layer.qkv.weight(field).or_else(|| match field {
            "attn_output.weight" => Some(&layer.attention_output),
            "ffn_gate_inp.weight" => Some(&layer.router),
            "ffn_gate_inp_shexp.weight" => Some(&layer.shared.as_ref()?.router),
            "ffn_gate_shexp.weight" => Some(&shared?.gate),
            "ffn_up_shexp.weight" => Some(&shared?.up),
            "ffn_down_shexp.weight" => Some(&shared?.down),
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
        self.weights.token_embedding.read_row(token as usize)
    }
    pub(crate) fn prepare_input(&self, values: &mut [f32]) -> Result<()> {
        if let Some(g) = &self.granite {
            scale_nonzero(values, g.embedding_scale);
            math::finite(values, "Granite MoE input")?;
        }
        Ok(())
    }
    pub(crate) fn attention_scale(&self) -> f32 {
        self.granite
            .as_ref()
            .map(|g| g.attention_scale)
            .filter(|&s| s != 0.0)
            .unwrap_or_else(|| (self.config().head_dim as f32).sqrt().recip())
    }
    pub(crate) fn step(
        &self,
        mut hidden: Vec<f32>,
        position: usize,
        cache: &mut [KvLayer],
        adapters: &AdapterSet,
        cancel: &mut impl FnMut() -> bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let c = self.config();
        let head = c.head_dim;
        self.prepare_input(&mut hidden)?;
        let scale = self.attention_scale();
        let angles = self.rope.at(position as f32)?;
        for (i, kv) in cache.iter_mut().enumerate() {
            if cancel() {
                return Err(Error::Cancelled);
            }
            let crate::llama::LayerProjection {
                query: q,
                key: k,
                value: v,
            } = self.project_layer(i, &hidden, &angles, adapters)?;
            kv.keys.extend(k);
            kv.values.extend(v);
            let attention =
                math::attention(&q, &kv.keys, &kv.values, c.heads, c.kv_heads, head, scale)?;
            hidden = self.finish_layer(i, hidden, &attention, adapters, cancel)?;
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
        let c = self.config();
        let layer = &self.weights.layers[i];
        let head = c.head_dim()?;
        let norm = math::rms_norm(hidden, &layer.attention_norm, c.rms_epsilon)?;
        let (mut q, mut k, v) = layer.qkv.project(c, i, &norm, adapters)?;
        if let Some((qn, kn)) = &layer.query_key_norm {
            // OLMoE normalizes the full projected vectors before splitting
            // into heads; Qwen3 instead normalizes each head independently.
            let n = if self.kind() == MoeKind::OlmoE {
                c.width
            } else {
                head
            };
            normalize_heads(&mut q, qn, n, c.rms_epsilon)?;
            normalize_heads(&mut k, kn, n, c.rms_epsilon)?;
        }
        if self.kind().adjacent() {
            angles.adjacent(&mut q);
            angles.adjacent(&mut k);
        } else {
            angles.neox(&mut q, head);
            angles.neox(&mut k, head);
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
        cancel: &mut impl FnMut() -> bool,
    ) -> Result<Vec<f32>> {
        let c = self.config();
        let layer = &self.weights.layers[i];
        let mut projected = adapters.multiply(
            &format!("blk.{i}.attn_output.weight"),
            &layer.attention_output,
            attention,
        )?;
        math::bias(&mut projected, &layer.attention_bias);
        if let Some(g) = &self.granite {
            scale_nonzero(&mut projected, g.residual_scale);
        }
        math::add(&mut hidden, &projected);
        let norm = math::rms_norm(&hidden, &layer.feed_forward_norm, c.rms_epsilon)?;
        let mut output = layer.feed_forward(&self.config, i, &norm, adapters, cancel)?;
        if let Some(g) = &self.granite {
            if let Some(expert) = g.shared.get(i) {
                if cancel() {
                    return Err(Error::Cancelled);
                }
                let shared = expert.project(&norm, Some((adapters, i)))?;
                math::add(&mut output, &shared);
            }
            scale_nonzero(&mut output, g.residual_scale);
        }
        math::add(&mut hidden, &output);
        adapters.control(i, &mut hidden);
        math::finite(&hidden, "MoE layer output")?;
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
        let mut logits = adapters.multiply("output.weight", output, &embedding)?;
        if let Some(g) = &self.granite {
            let gain = g.logit_divisor.recip();
            for v in &mut logits {
                *v *= gain;
            }
        }
        math::finite(&logits, "MoE logits")?;
        Ok((embedding, logits))
    }

    fn calculate_fingerprint(&self) -> u64 {
        let mut h = Fingerprint::new();
        h.bytes(b"moe-topk-swiglu-v1");
        h.bytes(self.kind().architecture().name.as_bytes());
        self.rope.fingerprint(&mut h);
        let c = self.config();
        for x in [
            c.vocabulary,
            c.width,
            c.heads,
            c.head_dim,
            c.kv_heads,
            c.feed_forward,
            c.max_context,
            self.layer_count(),
            self.config.experts,
            self.config.used,
            self.config.shared_width.unwrap_or(0),
        ] {
            h.usize(x);
        }
        h.floats(&[c.rms_epsilon, c.rope_base]);
        if let Some(g) = &self.granite {
            h.floats(&[
                g.embedding_scale,
                g.residual_scale,
                g.attention_scale,
                g.logit_divisor,
            ]);
            for expert in &g.shared {
                expert.fingerprint(&mut h);
            }
        }
        h.matrix(&self.weights.token_embedding);
        h.floats(&self.weights.output_norm);
        h.usize(usize::from(self.weights.output.is_some()));
        if let Some(output) = &self.weights.output {
            h.matrix(output);
        }
        for l in &self.weights.layers {
            h.floats(&l.attention_norm);
            l.qkv.fingerprint(&mut h);
            if let Some((q, k)) = &l.query_key_norm {
                h.floats(q);
                h.floats(k);
            }
            h.matrix(&l.attention_output);
            h.floats(l.attention_bias.as_deref().unwrap_or_default());
            h.floats(&l.feed_forward_norm);
            h.matrix(&l.router);
            for e in &l.experts {
                e.fingerprint(&mut h);
            }
            if let Some(s) = &l.shared {
                h.matrix(&s.router);
                s.expert.fingerprint(&mut h);
            }
        }
        h.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn routing_top_k_orders_equal_ids_and_scales_only_selected_probabilities() {
        let logits = vec![1., 2., -3., 2.];
        let raw = route(logits.clone(), 2, false).unwrap();
        assert_eq!([raw[0].0, raw[1].0], [1, 3]);
        assert!(raw[0].1 < 0.5 && raw[0].1 > 0.0);
        assert_eq!(
            route(logits.clone(), 2, true).unwrap(),
            [(1, 0.5), (3, 0.5)]
        );
        assert_eq!(route(logits.clone(), 1, true).unwrap(), [(1, 1.0)]);
        assert!(route(logits.clone(), 0, true).is_err());
        assert!(route(logits, 5, true).is_err());
        assert!(route(vec![0., f32::NAN], 1, false).is_err());
    }
}
