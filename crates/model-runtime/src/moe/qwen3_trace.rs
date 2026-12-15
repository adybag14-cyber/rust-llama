//! Inspect the existing Qwen3 MoE projection in isolation.
//! No adapters, cache state, shared experts or alternate activation paths.
use super::*;

#[derive(Debug, Default)]
pub struct Qwen3ExpertTrace {
    pub router_logits: Vec<f32>,
    pub probabilities: Vec<f32>,
    pub selected_experts: Vec<i32>,
    pub selected_weights: Vec<f32>,
    pub weighted_experts: Vec<f32>,
    pub output: Vec<f32>,
}

impl MoeModel {
    /// One finite input at one layer. Materialize the selected branches in
    /// routing order before reduction, never a layer-wide expert workspace.
    pub fn trace_qwen3_experts(&self, index: usize, input: &[f32]) -> Result<Qwen3ExpertTrace> {
        let cfg = self.routing();
        if cfg.kind != MoeKind::Qwen3 {
            return Err(Error::Unsupported("expected Qwen3-MoE routing".into()));
        }
        let layer = self
            .weights
            .layers
            .get(index)
            .ok_or_else(|| Error::Shape("Qwen3 expert trace layer".into()))?;
        if input.len() != cfg.attention.width {
            return Err(Error::Shape("Qwen3 expert trace input".into()));
        }
        math::finite(input, "Qwen3 expert trace input")?;
        let count = cfg
            .used
            .checked_mul(input.len())
            .filter(|&n| n <= 1 << 20)
            .ok_or_else(|| {
                Error::InvalidConfig("Qwen3 trace exceeds 1048576 weighted elements".into())
            })?;
        let mut weighted_experts = Vec::new();
        weighted_experts
            .try_reserve_exact(count)
            .map_err(|_| Error::InvalidConfig("Qwen3 trace allocation".into()))?;
        let logits = AdapterSet::default().multiply(
            &format!("blk.{index}.ffn_gate_inp.weight"),
            &layer.router,
            input,
        )?;
        if logits.len() != layer.experts.len() {
            return Err(Error::Shape("MoE router width".into()));
        }
        let mut trace = Qwen3ExpertTrace {
            router_logits: logits.clone(),
            weighted_experts,
            ..Qwen3ExpertTrace::default()
        };
        let selected = observe_route(logits, cfg.used, true, |row| {
            trace.probabilities.extend_from_slice(row)
        })?;
        for &(id, p) in &selected {
            trace
                .selected_experts
                .push(i32::try_from(id).map_err(|_| Error::Shape("Qwen3 expert trace id".into()))?);
            trace.selected_weights.push(p);
        }
        trace.output = observe_selected(selected, &layer.experts, input, &mut || false, |row| {
            trace.weighted_experts.extend_from_slice(row)
        })?;
        math::finite(&trace.output, "Qwen3 expert trace output")?;
        Ok(trace)
    }
}
