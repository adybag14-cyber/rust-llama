//! Bounded CPU fine-tuning for a single dense, untied F32 Llama.
//!
//! The optimizer owns independent immutable snapshots; completing a logical
//! batch publishes a new model. A later failure never invalidates an old
//! snapshot or partially applies one update. No global model is mutated.

use super::{LlamaLayer, LlamaModel, Matrix, math};
use crate::{Error, Model, Result};
use std::collections::BTreeMap;
use std::sync::Arc;

mod graph;
mod update;

pub use update::{Optimizer, Parameters};

/// Tokens per example, logical update and physical forward/backward pass.
/// Splitting a context uses cached K/V, so only the two head parameters
/// are trainable in that mode.
#[derive(Debug, Clone, Copy)]
pub struct Schedule {
    pub context: usize,
    pub batch: usize,
    pub microbatch: usize,
}

/// Read-only, row-major F32 values for one parameter. The callback sees
/// the same traversal order used by the frozen dense CPU model.
pub struct Parameter<'a> {
    pub name: &'a str,
    pub rows: usize,
    pub columns: usize,
    pub values: &'a [f32],
}

/// Pre-update predictions for a single physical batch.
#[derive(Debug)]
pub struct Report {
    pub logits: Vec<f32>,
    pub predictions: Vec<u32>,
    pub correct: usize,
    /// Includes the 1/(physical batches per logical batch) factor.
    pub loss: f32,
}

type Gradients = BTreeMap<String, Vec<f32>>;

fn invalid(message: &str) -> Error {
    Error::InvalidConfig(message.into())
}

fn require_dense(m: &Matrix) -> Result<()> {
    if m.packed_bytes().is_some() {
        return Err(invalid("fine-tuning requires dense F32 weights"));
    }
    Ok(())
}

type Projection<'a> = (&'static str, &'a Matrix, Option<&'a [f32]>);
fn layer_parameters(l: &LlamaLayer) -> [Projection<'_>; 7] {
    [
        ("attn_q", &l.query, l.query_bias.as_deref()),
        ("attn_k", &l.key, l.key_bias.as_deref()),
        ("attn_v", &l.value, l.value_bias.as_deref()),
        (
            "attn_output",
            &l.attention_output,
            l.attention_output_bias.as_deref(),
        ),
        ("ffn_gate", &l.gate, l.gate_bias.as_deref()),
        ("ffn_down", &l.down, l.down_bias.as_deref()),
        ("ffn_up", &l.up, l.up_bias.as_deref()),
    ]
}

impl Schedule {
    fn validate(self, m: &LlamaModel) -> Result<()> {
        let Self {
            context: n,
            batch: b,
            microbatch: u,
        } = self;
        if n == 0 || n > 8192 || u == 0 || b == 0 || !n.is_multiple_of(b) || !b.is_multiple_of(u) {
            return Err(invalid(
                "training requires context 1..=8192 divisible by batch divisible by microbatch",
            ));
        }
        let w = &m.weights;
        let output = w
            .output
            .as_ref()
            .ok_or_else(|| invalid("fine-tuning requires a separate output weight"))?;
        require_dense(output)?;
        require_dense(&w.token_embedding)?;
        if !m.projection_scales.is_empty()
            || !m.rope_factors().is_empty()
            || m.rope_frequency_scale_train() != 1.0
            || !m.rope.unit_magnitude()
        {
            return Err(invalid(
                "training does not support scaled projection or extended RoPE",
            ));
        }
        if w.layers.len() > 128 {
            return Err(invalid("training layer count exceeds 128"));
        }
        let c = &m.config;
        let mut count =
            (w.output_norm.len() as u128) + (output.rows() as u128) * (output.cols() as u128) * 2;
        for l in &w.layers {
            count += 2 * c.width as u128;
            for (_, p, bias) in layer_parameters(l) {
                count += bias.map_or(0, <[f32]>::len) as u128;
                require_dense(p)?;
                count += (p.rows() as u128) * (p.cols() as u128);
            }
        }
        if count > 4_000_000 {
            return Err(invalid("training model exceeds 4 million scalar weights"));
        }
        // Conservative scalar bounds for retained tapes, their derivatives,
        // callback outputs and the simultaneous old/new training states.
        let (n, u, d, f, v, h, l) = (
            n as u128,
            u as u128,
            c.width as u128,
            c.feed_forward as u128,
            c.vocabulary as u128,
            c.heads as u128,
            w.layers.len() as u128,
        );
        let tape = u * v * 5 + (l + 1) * (n * d * 4 + u * (18 * d + 10 * f) + u * n * h * 2);
        if tape + count * 14 > 120_000_000 || n * (count + 2 * n * d * l) > 2_000_000_000 {
            return Err(invalid("training activation or computation limit exceeded"));
        }
        Ok(())
    }
}

fn select(
    m: &LlamaModel,
    mut filter: impl FnMut(Parameter<'_>) -> Result<bool>,
) -> Result<Gradients> {
    let mut gradient = Gradients::new();
    let mut visit = |name: &str, columns: usize, values: &[f32]| -> Result<()> {
        if filter(Parameter {
            name,
            rows: values.len() / columns,
            columns,
            values,
        })? {
            gradient.insert(name.into(), vec![0.0; values.len()]);
        }
        Ok(())
    };
    visit("output_norm.weight", m.config.width, &m.weights.output_norm)?;
    let output = m
        .weights
        .output
        .as_ref()
        .ok_or_else(|| invalid("missing output weight"))?;
    visit("output.weight", output.cols(), output.try_values()?)?;
    for (i, l) in m.weights.layers.iter().enumerate() {
        let projections = layer_parameters(l);
        for (suffix, norm, group) in [
            ("attn_norm", &l.attention_norm, &projections[..4]),
            ("ffn_norm", &l.feed_forward_norm, &projections[4..]),
        ] {
            visit(&format!("blk.{i}.{suffix}.weight"), m.config.width, norm)?;
            for &(name, p, _) in group {
                visit(&format!("blk.{i}.{name}.weight"), p.cols(), p.try_values()?)?;
            }
            for &(name, _, bias) in group {
                if let Some(b) = bias {
                    visit(&format!("blk.{i}.{name}.bias"), b.len(), b)?;
                }
            }
        }
    }
    if gradient.is_empty() {
        return Err(invalid(
            "parameter filter did not select any trainable weights",
        ));
    }
    Ok(gradient)
}

/// Optimizer history and the latest published Llama model.
pub struct Trainer {
    model: Arc<Model>,
    schedule: Schedule,
    state: update::State,
    gradients: Gradients,
    first_layer: usize,
}

impl Trainer {
    pub fn new(
        source: &Model,
        schedule: Schedule,
        optimizer: Optimizer,
        filter: impl FnMut(Parameter<'_>) -> Result<bool>,
    ) -> Result<Self> {
        let Model::Llama(original) = source else {
            return Err(invalid("training requires a dense Llama model"));
        };
        schedule.validate(original)?;
        let gradients = select(original, filter)?;
        let first_layer = (0..original.layer_count())
            .find(|i| {
                let prefix = format!("blk.{i}.");
                gradients.keys().any(|name| name.starts_with(&prefix))
            })
            .unwrap_or(original.layer_count());
        if schedule.context != schedule.microbatch && first_layer < original.layer_count() {
            return Err(invalid(
                "layer gradients require a full-context physical batch",
            ));
        }
        let mut model = original.clone();
        model.config.max_context = schedule.context;
        model.fingerprint = model.calculate_fingerprint();
        Ok(Self {
            model: Arc::new(Model::Llama(model)),
            schedule,
            state: update::State::new(optimizer),
            gradients,
            first_layer,
        })
    }
    pub fn model(&self) -> &Arc<Model> {
        &self.model
    }
    pub fn schedule(&self) -> Schedule {
        self.schedule
    }
    pub fn optimizer(&self) -> Optimizer {
        self.state.kind
    }
    pub fn updates(&self) -> u32 {
        self.state.updates
    }

    /// Evaluate or train one example. Pass one sparse target per token.
    /// Requests hyperparameters only for the last microbatch of an update;
    /// a report sees the model after any completed update. If a report
    /// fails, earlier completed updates are retained.
    pub fn sequence(
        &mut self,
        tokens: &[u32],
        labels: &[u32],
        train: bool,
        mut parameters: impl FnMut() -> Result<Parameters>,
        mut report: impl FnMut(&Report, &Arc<Model>) -> Result<()>,
    ) -> Result<()> {
        let Schedule {
            context,
            batch,
            microbatch: u,
        } = self.schedule;
        if tokens.len() != context || labels.len() != context {
            return Err(invalid(
                "expected one training context of inputs and labels",
            ));
        }
        let vocabulary = self.model.vocabulary();
        if let Some(&token) = tokens
            .iter()
            .chain(labels)
            .find(|&&t| t as usize >= vocabulary)
        {
            return Err(Error::InvalidToken { token, vocabulary });
        }
        // Dynamic llama.cpp graphs retain gradient accumulators across
        // logical batches and epochs (not the static graph convention).
        // Stage a private copy so failed passes never poison the next one.
        let mut pending = train.then(|| self.gradients.clone());
        let mut cache = graph::Cache::default();
        for pos in (0..context).step_by(u) {
            let Model::Llama(m) = self.model.as_ref() else {
                return Err(invalid("missing dense Llama weights"));
            };
            let hp = if train && (pos + u) % batch == 0 {
                Some(parameters()?)
            } else {
                None
            };
            let step = graph::Step {
                model: m,
                first_layer: self.first_layer,
                period: batch / u,
                position: pos,
            };
            let result = step.run(
                &tokens[pos..pos + u],
                &labels[pos..pos + u],
                &mut cache,
                pending.as_mut(),
            )?;
            if let Some(params) = hp {
                let completed = pending
                    .as_ref()
                    .ok_or_else(|| invalid("missing training gradients"))?;
                let (model, state) = self.state.apply(m, completed, params)?;
                self.gradients.clone_from(completed);
                self.model = Arc::new(Model::Llama(model));
                self.state = state;
            }
            report(&result, &self.model)?;
        }
        Ok(())
    }
}
