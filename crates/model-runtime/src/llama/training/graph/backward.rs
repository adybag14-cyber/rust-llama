//! Adjoint of the exact forward layouts. CPU matrix products use rounded
//! products with F64 sums; the backward outer products instead accumulate
//! in F32. Do not silently reuse one in place of the other.
use super::*;

fn axpy(dst: &mut [f32], x: &[f32], a: f32) {
    for (y, &v) in dst.iter_mut().zip(x) {
        *y += v * a;
    }
}

fn bias_back(dy: &[f32], gradient: Option<&mut Vec<f32>>) {
    if let Some(g) = gradient {
        let mut delta = vec![0.0; g.len()];
        for row in dy.chunks_exact(g.len()) {
            math::add(&mut delta, row);
        }
        math::add(g, &delta);
    }
}
pub(super) fn linear_back(
    w: &Matrix,
    x: &[f32],
    dy: &[f32],
    dw: Option<&mut Vec<f32>>,
    need_dx: bool,
) -> Result<Vec<f32>> {
    if let Some(acc) = dw {
        let mut delta = vec![0.0; acc.len()];
        for (a, b) in x.chunks_exact(w.cols()).zip(dy.chunks_exact(w.rows())) {
            for (&v, row) in b.iter().zip(delta.chunks_exact_mut(w.cols())) {
                axpy(row, a, v);
            }
        }
        math::add(acc, &delta);
    }
    if !need_dx {
        return Ok(Vec::new());
    }
    let weights = w.try_values()?;
    let mut dx = vec![0.0; x.len()];
    for (dst, b) in dx.chunks_exact_mut(w.cols()).zip(dy.chunks_exact(w.rows())) {
        for (&v, row) in b.iter().zip(weights.chunks_exact(w.cols())) {
            axpy(dst, row, v);
        }
    }
    math::finite(&dx, "linear derivative")?;
    Ok(dx)
}

pub(super) fn norm_back(
    input: &[f32],
    weight: &[f32],
    eps: f32,
    mut dy: Vec<f32>,
    dw: Option<&mut Vec<f32>>,
) -> Result<Vec<f32>> {
    let n = weight.len();
    let mut delta = vec![0.0; n];
    for (x, dz) in input.chunks_exact(n).zip(dy.chunks_exact_mut(n)) {
        let mut normalized = x.to_vec();
        math::rms_normalize_unweighted(&mut normalized, eps)?;
        for (((g, y), &v), w) in delta
            .iter_mut()
            .zip(dz.iter_mut())
            .zip(&normalized)
            .zip(weight)
        {
            *g += *y * v;
            *y *= w;
        }
        let sum_xx = dot(x, x);
        let rrms = 1.0 / (sum_xx / n as f32 + eps).sqrt();
        let scale = -dot(x, dz) / (sum_xx + eps * n as f32);
        for (d, &v) in dz.iter_mut().zip(x) {
            *d = (*d + v * scale) * rrms;
        }
    }
    if let Some(acc) = dw {
        math::add(acc, &delta);
    }
    math::finite(&dy, "RMS derivative")?;
    Ok(dy)
}

struct AttentionGradients {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
}

impl Step<'_> {
    fn attention_backward(
        &self,
        tape: &Tape,
        kv: &Kv,
        dy: &[f32],
        angles: &[Angles],
    ) -> Result<AttentionGradients> {
        let c = &self.model.config;
        let d = c.head_dim()?;
        let n = angles.len();
        let stride = c.kv_width()?;
        let scale = self.scale();
        let mut dq = vec![0.0; dy.len()];
        let mut dk = vec![0.0; kv.keys.len()];
        let mut dv = vec![0.0; kv.values.len()];
        let mut head_k = vec![0.0; n * d];
        let mut head_v = vec![0.0; n * d];
        let mut dp = vec![0.0; n];
        for h in 0..c.heads {
            let kh = h / (c.heads / c.kv_heads);
            head_k.fill(0.0);
            head_v.fill(0.0);
            for t in 0..n {
                let row = t * c.heads + h;
                let q = &tape.query[row * d..(row + 1) * d];
                let out = &dy[row * d..(row + 1) * d];
                let p = &tape.probabilities[row * n..(row + 1) * n];
                for (i, g) in dp[..=t].iter_mut().enumerate() {
                    let offset = i * stride + kh * d;
                    *g = 0.0;
                    for (&v, &z) in kv.values[offset..offset + d].iter().zip(out) {
                        *g += v * z;
                    }
                    axpy(&mut head_v[i * d..(i + 1) * d], out, p[i]);
                }
                let proj = dot(&p[..=t], &dp[..=t]);
                for i in 0..=t {
                    let ds = scale * (dp[i] - proj) * p[i];
                    let offset = i * stride + kh * d;
                    axpy(
                        &mut dq[row * d..(row + 1) * d],
                        &kv.keys[offset..offset + d],
                        ds,
                    );
                    axpy(&mut head_k[i * d..(i + 1) * d], q, ds);
                }
            }
            // GQA repeat-back reduces each head's complete gradients.
            for i in 0..n {
                let offset = i * stride + kh * d;
                math::add(&mut dk[offset..offset + d], &head_k[i * d..(i + 1) * d]);
                math::add(&mut dv[offset..offset + d], &head_v[i * d..(i + 1) * d]);
            }
        }
        for ((q, k), angle) in dq
            .chunks_exact_mut(c.width)
            .zip(dk.chunks_exact_mut(stride))
            .zip(angles)
        {
            let transposed = Angles(angle.0.iter().map(|&(s, c)| (-s, c)).collect());
            transposed.adjacent(q);
            transposed.adjacent(k);
        }
        Ok(AttentionGradients {
            q: dq,
            k: dk,
            v: dv,
        })
    }

    pub(super) fn backward(
        &self,
        index: usize,
        tape: Tape,
        angles: &[Angles],
        kv: &Kv,
        mut dy: Vec<f32>,
        grads: &mut Gradients,
    ) -> Result<Vec<f32>> {
        let layer = &self.model.weights.layers[index];
        let key = |suffix: &str| format!("blk.{index}.{suffix}.weight");
        let bias = |suffix: &str| format!("blk.{index}.{suffix}.bias");
        let eps = self.model.config.rms_epsilon;
        bias_back(&dy, grads.get_mut(&bias("ffn_down")));
        let mut dgate = linear_back(
            &layer.down,
            &tape.product,
            &dy,
            grads.get_mut(&key("ffn_down")),
            true,
        )?;
        let mut dup = Vec::with_capacity(dgate.len());
        for (((g, &x), &u), &act) in dgate
            .iter_mut()
            .zip(&tape.gate)
            .zip(&tape.up)
            .zip(&tape.activated)
        {
            dup.push(act * *g);
            let sigmoid = 1.0 / (1.0 + (-x).exp());
            *g = *g * u * sigmoid * (1.0 + x * (1.0 - sigmoid));
        }
        bias_back(&dup, grads.get_mut(&bias("ffn_up")));
        bias_back(&dgate, grads.get_mut(&bias("ffn_gate")));
        let mut df = linear_back(
            &layer.up,
            &tape.hidden,
            &dup,
            grads.get_mut(&key("ffn_up")),
            true,
        )?;
        math::add(
            &mut df,
            &linear_back(
                &layer.gate,
                &tape.hidden,
                &dgate,
                grads.get_mut(&key("ffn_gate")),
                true,
            )?,
        );
        let df = norm_back(
            &tape.residual,
            &layer.feed_forward_norm,
            eps,
            df,
            grads.get_mut(&key("ffn_norm")),
        )?;
        math::add(&mut dy, &df);
        bias_back(&dy, grads.get_mut(&bias("attn_output")));
        let da = linear_back(
            &layer.attention_output,
            &tape.attended,
            &dy,
            grads.get_mut(&key("attn_output")),
            true,
        )?;
        let g = self.attention_backward(&tape, kv, &da, angles)?;
        // Reverse the source graph's explicit Q, V, K expansion order.
        bias_back(&g.q, grads.get_mut(&bias("attn_q")));
        bias_back(&g.k, grads.get_mut(&bias("attn_k")));
        bias_back(&g.v, grads.get_mut(&bias("attn_v")));
        let mut dn = linear_back(
            &layer.key,
            &tape.norm,
            &g.k,
            grads.get_mut(&key("attn_k")),
            true,
        )?;
        math::add(
            &mut dn,
            &linear_back(
                &layer.value,
                &tape.norm,
                &g.v,
                grads.get_mut(&key("attn_v")),
                true,
            )?,
        );
        math::add(
            &mut dn,
            &linear_back(
                &layer.query,
                &tape.norm,
                &g.q,
                grads.get_mut(&key("attn_q")),
                true,
            )?,
        );
        let dx = norm_back(
            &tape.input,
            &layer.attention_norm,
            eps,
            dn,
            grads.get_mut(&key("attn_norm")),
        )?;
        math::add(&mut dy, &dx);
        math::finite(&dy, "training residual derivative")?;
        Ok(dy)
    }
}
