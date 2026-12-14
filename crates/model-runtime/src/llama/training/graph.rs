//! One causal supervised Llama pass. Activations use row-major
//! [token, channel]; attention probabilities use [token, head, key].
use super::*;
use crate::rope::Angles;

mod backward;
use backward::{linear_back, norm_back};

#[derive(Default)]
pub(super) struct Cache(Vec<Kv>);
#[derive(Default)]
struct Kv {
    keys: Vec<f32>,
    values: Vec<f32>,
}

pub(super) struct Step<'a> {
    pub model: &'a LlamaModel,
    pub first_layer: usize,
    pub period: usize,
    pub position: usize,
}

struct Tape {
    input: Vec<f32>,
    norm: Vec<f32>,
    query: Vec<f32>,
    probabilities: Vec<f32>,
    attended: Vec<f32>,
    residual: Vec<f32>,
    hidden: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    activated: Vec<f32>,
    product: Vec<f32>,
}

fn norm(input: &[f32], weight: &[f32], eps: f32) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(input.len());
    for x in input.chunks_exact(weight.len()) {
        out.extend(math::rms_norm(x, weight, eps)?);
    }
    Ok(out)
}

fn linear(weight: &Matrix, input: &[f32]) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(input.len() / weight.cols() * weight.rows());
    for x in input.chunks_exact(weight.cols()) {
        out.extend(weight.multiply(x)?);
    }
    Ok(out)
}

fn project(weight: &Matrix, input: &[f32], bias: &Option<Vec<f32>>) -> Result<Vec<f32>> {
    let mut out = linear(weight, input)?;
    if let Some(bias) = bias {
        for row in out.chunks_exact_mut(bias.len()) {
            math::add(row, bias);
        }
    }
    Ok(out)
}
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| f64::from(x * y)).sum::<f64>() as f32
}

impl Step<'_> {
    fn scale(&self) -> f32 {
        let c = &self.model.config;
        c.attention_scale
            .unwrap_or_else(|| 1.0 / ((c.width / c.heads) as f32).sqrt())
    }

    fn attend(&self, query: &[f32], kv: &Kv) -> Result<(Vec<f32>, Vec<f32>)> {
        let c = &self.model.config;
        let d = c.head_dim()?;
        let stride = d * c.kv_heads;
        let len = kv.keys.len() / stride;
        let scale = self.scale();
        let mut out = vec![0.0; query.len()];
        let mut probabilities = Vec::with_capacity(query.len() / d * len);
        let mut acc = vec![0.0_f64; d];
        for (index, (q, dst)) in query
            .chunks_exact(d)
            .zip(out.chunks_exact_mut(d))
            .enumerate()
        {
            let key_head = index % c.heads / (c.heads / c.kv_heads);
            let upto = self.position + index / c.heads + 1;
            let start = probabilities.len();
            probabilities.resize(start + len, f32::NEG_INFINITY);
            let p = &mut probabilities[start..];
            for (i, score) in p[..upto].iter_mut().enumerate() {
                let off = i * stride + key_head * d;
                *score = dot(q, &kv.keys[off..off + d]) * scale;
            }
            math::softmax(p)?;
            acc.fill(0.0);
            for (i, &prob) in p[..upto].iter().enumerate() {
                let off = i * stride + key_head * d;
                for (a, v) in acc.iter_mut().zip(&kv.values[off..off + d]) {
                    *a += f64::from(prob * v);
                }
            }
            for (y, &a) in dst.iter_mut().zip(&acc) {
                *y = a as f32;
            }
        }
        Ok((out, probabilities))
    }

    fn layer(
        &self,
        l: &LlamaLayer,
        input: Vec<f32>,
        angles: &[Angles],
        kv: &mut Kv,
    ) -> Result<(Vec<f32>, Tape)> {
        let c = &self.model.config;
        let normalized = norm(&input, &l.attention_norm, c.rms_epsilon)?;
        let mut query = project(&l.query, &normalized, &l.query_bias)?;
        let mut keys = project(&l.key, &normalized, &l.key_bias)?;
        for ((q, k), angle) in query
            .chunks_exact_mut(c.width)
            .zip(keys.chunks_exact_mut(c.kv_width()?))
            .zip(angles)
        {
            angle.adjacent(q);
            angle.adjacent(k);
        }
        kv.keys.extend(keys);
        kv.values
            .extend(project(&l.value, &normalized, &l.value_bias)?);
        let (attended, probabilities) = self.attend(&query, kv)?;
        let mut residual = project(&l.attention_output, &attended, &l.attention_output_bias)?;
        math::add(&mut residual, &input);
        let hidden = norm(&residual, &l.feed_forward_norm, c.rms_epsilon)?;
        let gate = project(&l.gate, &hidden, &l.gate_bias)?;
        let up = project(&l.up, &hidden, &l.up_bias)?;
        let mut activated = gate.clone();
        for row in activated.chunks_exact_mut(c.feed_forward) {
            math::native_rows::silu_f32_in_place(row);
        }
        let product: Vec<_> = activated.iter().zip(&up).map(|(g, u)| g * u).collect();
        let mut output = project(&l.down, &product, &l.down_bias)?;
        math::add(&mut output, &residual);
        Ok((
            output,
            Tape {
                input,
                norm: normalized,
                query,
                probabilities,
                attended,
                residual,
                hidden,
                gate,
                up,
                activated,
                product,
            },
        ))
    }

    fn loss(&self, logits: Vec<f32>, labels: &[u32], train: bool) -> Result<(Report, Vec<f32>)> {
        let v = self.model.config.vocabulary;
        let mut predictions = Vec::with_capacity(labels.len());
        let mut correct = 0;
        // Dynamic training calls the CPU scheduler directly. The frozen
        // backend starts at GGML_DEFAULT_N_THREADS=4 before any decode.
        // Reproduce its four contiguous reductions, not four OS threads.
        let mut sums = [0.0_f32; 4];
        let chunk = labels.len().div_ceil(4);
        let mut back = if train { logits.clone() } else { Vec::new() };
        let scale = 1.0 / self.period as f32;
        let grad_scale = scale / labels.len() as f32;
        for (i, (&label, row)) in labels.iter().zip(logits.chunks_exact(v)).enumerate() {
            let mut best = 0;
            for (k, &x) in row.iter().enumerate() {
                // ggml_vec_argmax_f32 keeps the last maximum on ties.
                if x >= row[best] {
                    best = k;
                }
            }
            predictions.push(best as u32);
            correct += usize::from(best as u32 == label);
            // Loss uses scalar expf and logf. Its derivative uses the native
            // row softmax, whose four-lane reduction can differ by a ULP.
            let max = row[best];
            let sum: f64 = row.iter().map(|x| f64::from((x - max).exp())).sum();
            sums[i / chunk] += row[label as usize] - max - (sum as f32).ln();
            if train {
                let ds = &mut back[i * v..(i + 1) * v];
                math::softmax(ds)?;
                ds[label as usize] -= 1.0;
                for d in ds {
                    *d *= grad_scale;
                }
            }
        }
        let total = sums.into_iter().map(f64::from).sum::<f64>() as f32;
        let loss = total * (-1.0 / labels.len() as f32) * scale;
        math::finite(&[loss], "training loss")?;
        Ok((
            Report {
                logits,
                predictions,
                correct,
                loss,
            },
            back,
        ))
    }

    pub fn run(
        &self,
        tokens: &[u32],
        labels: &[u32],
        cache: &mut Cache,
        grads: Option<&mut Gradients>,
    ) -> Result<Report> {
        let weights = &self.model.weights;
        let eps = self.model.config.rms_epsilon;
        let angles: Vec<_> = (self.position..self.position + tokens.len())
            .map(|p| self.model.rope.at(p as f32))
            .collect::<Result<_>>()?;
        let mut hidden = Vec::with_capacity(tokens.len() * self.model.config.width);
        for &token in tokens {
            hidden.extend_from_slice(weights.token_embedding.row(token as usize)?);
        }
        let mut tapes = Vec::new();
        cache.0.resize_with(weights.layers.len(), Kv::default);
        for (index, (layer, kv)) in weights.layers.iter().zip(&mut cache.0).enumerate() {
            let (next, tape) = self.layer(layer, hidden, &angles, kv)?;
            hidden = next;
            if grads.is_some() && index >= self.first_layer {
                tapes.push((index, tape));
            }
        }
        let output = weights
            .output
            .as_ref()
            .ok_or_else(|| invalid("missing output projection"))?;
        let normed = norm(&hidden, &weights.output_norm, eps)?;
        let logits = linear(output, &normed)?;
        let (report, dy) = self.loss(logits, labels, grads.is_some())?;
        let Some(grads) = grads else {
            return Ok(report);
        };
        let head_derivative = !tapes.is_empty() || grads.contains_key("output_norm.weight");
        let dx = linear_back(
            output,
            &normed,
            &dy,
            grads.get_mut("output.weight"),
            head_derivative,
        )?;
        if head_derivative {
            let mut residual = norm_back(
                &hidden,
                &weights.output_norm,
                eps,
                dx,
                grads.get_mut("output_norm.weight"),
            )?;
            for (index, tape) in tapes.into_iter().rev() {
                residual = self.backward(index, tape, &angles, &cache.0[index], residual, grads)?;
            }
        }
        Ok(report)
    }
}
