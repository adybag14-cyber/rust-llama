//! Bounded validation of Qwen2-MoE's routed and shared expert projections.
//! No adapters, persistent state or alternative decoding implementation.
use super::*;

/// One unbatched layer, in original slot order. For an exactly zero shared
/// logit this diagnostic exposes the source's 0/0 classification. Ordinary
/// decoding still rejects that request before any cache change.
#[derive(Debug, Default)]
pub struct Qwen2ExpertTrace {
    pub router_logits: Vec<f32>,
    pub probabilities: Vec<f32>,
    pub selected_experts: Vec<i32>,
    pub selected_weights: Vec<f32>,
    pub weighted_experts: Vec<f32>,
    pub routed_output: Vec<f32>,
    pub shared_router_logits: [f32; 1],
    pub shared_gate: [f32; 1],
    pub shared_output: Vec<f32>,
    pub weighted_shared_output: Vec<f32>,
    pub output: Vec<f32>,
}

impl MoeModel {
    pub fn trace_qwen2_experts(&self, index: usize, input: &[f32]) -> Result<Qwen2ExpertTrace> {
        let cfg = self.routing();
        if cfg.kind != MoeKind::Qwen2 {
            return Err(Error::Unsupported("expected Qwen2-MoE routing".into()));
        }
        let layer = self
            .weights
            .layers
            .get(index)
            .ok_or_else(|| Error::Shape("Qwen2 expert trace layer".into()))?;
        layer
            .shared
            .as_ref()
            .ok_or_else(|| Error::Shape("absent shared expert".into()))?;
        if input.len() != cfg.attention.width {
            return Err(Error::Shape("Qwen2 expert trace input".into()));
        }
        math::finite(input, "Qwen2 expert trace input")?;
        let count = cfg
            .used
            .checked_mul(input.len())
            .filter(|&n| n <= 1 << 20)
            .ok_or_else(|| {
                Error::InvalidConfig("Qwen2 trace exceeds 1048576 weighted elements".into())
            })?;
        let mut trace = Qwen2ExpertTrace::default();
        trace
            .weighted_experts
            .try_reserve_exact(count)
            .map_err(|_| Error::InvalidConfig("Qwen2 trace allocation".into()))?;
        trace.output = layer.feed_forward_observed(
            cfg,
            index,
            input,
            &AdapterSet::default(),
            &mut || false,
            Some(&mut trace),
        )?;
        Ok(trace)
    }
}

impl Qwen2ExpertTrace {
    pub(super) fn projected(
        &mut self,
        logits: Vec<f32>,
        experts: &[Expert],
        used: usize,
        input: &[f32],
        cancel: &mut impl FnMut() -> bool,
    ) -> Result<Vec<f32>> {
        if logits.len() != experts.len() {
            return Err(Error::Shape("MoE router width".into()));
        }
        self.router_logits.clone_from(&logits);
        let selected = observe_route(logits, used, false, |row| {
            self.probabilities.extend_from_slice(row)
        })?;
        for &(id, w) in &selected {
            self.selected_experts
                .push(i32::try_from(id).map_err(|_| Error::Shape("Qwen2 expert trace id".into()))?);
            self.selected_weights.push(w);
        }
        let routed = observe_selected(selected, experts, input, cancel, |row| {
            self.weighted_experts.extend_from_slice(row)
        })?;
        self.routed_output.clone_from(&routed);
        Ok(routed)
    }
}
