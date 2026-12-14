//! CPU optimizer equations with explicit F32 rounding and decoupled decay.
use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Optimizer {
    AdamW,
    Sgd,
}

/// Simultaneous AdamW and SGD settings, in the native CPU callback order.
/// Only the selected optimizer's fields are read or validated.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Parameters {
    pub adamw_alpha: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub epsilon: f32,
    pub adamw_decay: f32,
    pub sgd_alpha: f32,
    pub sgd_decay: f32,
}
impl Default for Parameters {
    fn default() -> Self {
        Self {
            adamw_alpha: 0.001,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            adamw_decay: 0.0,
            sgd_alpha: 0.001,
            sgd_decay: 0.0,
        }
    }
}

#[derive(Clone)]
struct Moments {
    first: Vec<f32>,
    second: Vec<f32>,
}

#[derive(Clone)]
pub(super) struct State {
    pub kind: Optimizer,
    pub updates: u32,
    moments: BTreeMap<String, Moments>,
}
impl State {
    pub fn new(kind: Optimizer) -> Self {
        Self {
            kind,
            updates: 0,
            moments: BTreeMap::new(),
        }
    }
    pub fn apply(
        &self,
        source: &LlamaModel,
        gradients: &Gradients,
        p: Parameters,
    ) -> Result<(LlamaModel, Self)> {
        let step = self
            .updates
            .checked_add(1)
            .ok_or_else(|| invalid("training iteration overflow"))?;
        let (alpha, decay) = match self.kind {
            Optimizer::AdamW => {
                if !(0.0..1.0).contains(&p.beta1)
                    || !(0.0..1.0).contains(&p.beta2)
                    || !p.epsilon.is_finite()
                    || p.epsilon < 0.0
                {
                    return Err(invalid(
                        "AdamW requires betas in [0,1) and a finite nonnegative epsilon",
                    ));
                }
                (p.adamw_alpha, p.adamw_decay)
            }
            Optimizer::Sgd => (p.sgd_alpha, p.sgd_decay),
        };
        if !alpha.is_finite() || alpha <= 0.0 || !(0.0..=1.0).contains(&decay) {
            return Err(invalid(
                "expected positive learning rate and decay in [0,1]",
            ));
        }
        let keep = 1.0 - alpha * decay;
        let mut next = self.clone();
        next.updates = step;
        let mut model = source.clone();
        for (name, grad) in gradients {
            math::finite(grad, "training gradient")?;
            let mut slot = destination(&mut model, name)?;
            let mut values = slot.values()?.to_vec();
            if values.len() != grad.len() {
                return Err(invalid("gradient shape differs from parameter"));
            }
            match self.kind {
                Optimizer::Sgd => {
                    for (w, &g) in values.iter_mut().zip(grad) {
                        *w = *w * keep - alpha * g;
                    }
                }
                Optimizer::AdamW => {
                    let moments = next.moments.entry(name.clone()).or_insert_with(|| Moments {
                        first: vec![0.0; grad.len()],
                        second: vec![0.0; grad.len()],
                    });
                    let h1 = 1.0 / (1.0 - p.beta1.powf(step as f32));
                    let h2 = 1.0 / (1.0 - p.beta2.powf(step as f32));
                    for (((w, &g), m), v) in values
                        .iter_mut()
                        .zip(grad)
                        .zip(&mut moments.first)
                        .zip(&mut moments.second)
                    {
                        *m = *m * p.beta1 + g * (1.0 - p.beta1);
                        *v = *v * p.beta2 + g * g * (1.0 - p.beta2);
                        let mh = *m * h1;
                        let vh = (*v * h2).sqrt() + p.epsilon;
                        *w = *w * keep - alpha * mh / vh;
                    }
                    math::finite(&moments.first, "training first moment")?;
                    math::finite(&moments.second, "training second moment")?;
                }
            }
            math::finite(&values, "updated training weights")?;
            slot.replace(values)?;
        }
        model.fingerprint = model.calculate_fingerprint();
        Ok((model, next))
    }
}

enum Destination<'a> {
    Vector(&'a mut Vec<f32>),
    Projection(&'a mut Matrix),
}
impl Destination<'_> {
    fn values(&self) -> Result<&[f32]> {
        match self {
            Self::Vector(v) => Ok(v),
            Self::Projection(m) => m.try_values(),
        }
    }
    fn replace(&mut self, v: Vec<f32>) -> Result<()> {
        match self {
            Self::Vector(norm) => **norm = v,
            Self::Projection(m) => **m = Matrix::new(m.rows(), m.cols(), v)?,
        };
        Ok(())
    }
}
fn destination<'a>(m: &'a mut LlamaModel, name: &str) -> Result<Destination<'a>> {
    use Destination::{Projection, Vector};
    match name {
        "output_norm.weight" => return Ok(Vector(&mut m.weights.output_norm)),
        "output.weight" => {
            return Ok(Projection(
                m.weights
                    .output
                    .as_mut()
                    .ok_or_else(|| invalid("missing output projection"))?,
            ));
        }
        _ => {}
    }
    let (index, suffix) = name
        .strip_prefix("blk.")
        .and_then(|s| s.split_once('.'))
        .ok_or_else(|| invalid("invalid parameter name"))?;
    let l = index
        .parse::<usize>()
        .ok()
        .and_then(|i| m.weights.layers.get_mut(i))
        .ok_or_else(|| invalid("invalid parameter layer"))?;
    fn bias(v: &mut Option<Vec<f32>>) -> Result<&mut Vec<f32>> {
        v.as_mut().ok_or_else(|| invalid("missing training bias"))
    }
    Ok(match suffix {
        "attn_q.bias" => Vector(bias(&mut l.query_bias)?),
        "attn_k.bias" => Vector(bias(&mut l.key_bias)?),
        "attn_v.bias" => Vector(bias(&mut l.value_bias)?),
        "attn_output.bias" => Vector(bias(&mut l.attention_output_bias)?),
        "ffn_gate.bias" => Vector(bias(&mut l.gate_bias)?),
        "ffn_down.bias" => Vector(bias(&mut l.down_bias)?),
        "ffn_up.bias" => Vector(bias(&mut l.up_bias)?),

        "attn_norm.weight" => Vector(&mut l.attention_norm),
        "attn_q.weight" => Projection(&mut l.query),
        "attn_k.weight" => Projection(&mut l.key),
        "attn_v.weight" => Projection(&mut l.value),
        "attn_output.weight" => Projection(&mut l.attention_output),
        "ffn_norm.weight" => Vector(&mut l.feed_forward_norm),
        "ffn_gate.weight" => Projection(&mut l.gate),
        "ffn_up.weight" => Projection(&mut l.up),
        "ffn_down.weight" => Projection(&mut l.down),
        _ => return Err(invalid("unrecognized parameter name")),
    })
}

#[cfg(test)]
mod tests;
