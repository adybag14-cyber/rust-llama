//! Validate every dense text tensor before joining shared projections.
use super::{Component, Tensor, make_tensor};
use crate::config::Config;
use crate::qwen35::{Geometry, Reorder};
use crate::{Error, Limits, OutputType, Result, reserve, string};

#[derive(Default)]
struct Layer {
    input: [Option<Component>; 2],
    rates: [Option<Component>; 2],
}
pub(super) struct Builder {
    geometry: Geometry,
    layers: Vec<Layer>,
}
fn check(t: &Component, shape: &[u64]) -> Result<()> {
    if t.shape != shape {
        return Err(Error::Invalid("Qwen3.5 weight shape"));
    }
    Ok(())
}
impl Builder {
    pub(super) fn new(c: &Config) -> Result<Self> {
        let geometry = Geometry::read(c)?;
        let mut layers = Vec::new();
        reserve(&mut layers, c.layers, "Qwen3.5 layer pairs")?;
        layers.resize_with(c.layers, Layer::default);
        Ok(Self { geometry, layers })
    }
    pub(super) fn consume(
        &mut self,
        raw: &str,
        mut part: Component,
        output: OutputType,
        limits: &Limits,
        tensors: &mut Vec<Tensor>,
    ) -> Result<()> {
        let g = &self.geometry;
        let width = u64::from(g.width);
        let name = raw.strip_prefix("model.").unwrap_or(raw);
        let emit = |name: String, kind: &str, parts: Vec<Component>| {
            make_tensor(name, kind, parts, output, limits)
        };
        if !name.starts_with("layers.") {
            let (dest, kind) = match name {
                "embed_tokens.weight" => {
                    check(&part, &[u64::from(g.vocab), width])?;
                    ("token_embd.weight", "TOKEN_EMBD")
                }
                "norm.weight" => {
                    check(&part, &[width])?;
                    part.shift_norm = true;
                    ("output_norm.weight", "OUTPUT_NORM")
                }
                "lm_head.weight" if !g.tied => {
                    check(&part, &[u64::from(g.vocab), width])?;
                    ("output.weight", "OUTPUT")
                }
                _ => return Err(Error::Unsupported("unrecognized Qwen3.5 non-block tensor")),
            };
            tensors.push(emit(string(dest)?, kind, vec![part])?);
            return Ok(());
        }
        let (index, key) = name["layers.".len()..]
            .split_once('.')
            .ok_or(Error::Invalid("Qwen3.5 layer syntax"))?;
        let i = index
            .parse::<usize>()
            .ok()
            .filter(|&i| i < self.layers.len() && i.to_string() == index)
            .ok_or(Error::Invalid("Qwen3.5 layer index"))?;
        let layer = &mut self.layers[i];
        let linear = g.linear[i];
        let inner = u64::from(g.inner);
        let channels = u64::from(g.channels);
        let ffn = u64::from(g.ffn);
        let state = u64::from(g.state);
        let values = u64::from(g.values);
        let kernel = u64::from(g.kernel);
        let dim = u64::from(g.dim);
        let query = dim * u64::from(g.heads);
        let kv = dim * u64::from(g.kv);
        let reorder = |t: &mut Component, prefix, block, repeats| {
            if g.values != g.groups {
                t.transform = crate::gpt::Transform::LinearValues(Reorder {
                    groups: g.groups,
                    values: g.values,
                    prefix,
                    block,
                    repeats,
                });
            }
        };
        let dest = |suffix: &str| format!("blk.{i}.{suffix}");
        let mut kind = "";
        let target = match key {
            "input_layernorm.weight" | "post_attention_layernorm.weight" => {
                check(&part, &[width])?;
                part.shift_norm = true;
                if key.starts_with("input") {
                    "attn_norm.weight"
                } else {
                    "post_attention_norm.weight"
                }
            }
            "mlp.gate_proj.weight" => {
                check(&part, &[ffn, width])?;
                "ffn_gate.weight"
            }
            "mlp.up_proj.weight" => {
                check(&part, &[ffn, width])?;
                "ffn_up.weight"
            }
            "mlp.down_proj.weight" => {
                check(&part, &[width, ffn])?;
                "ffn_down.weight"
            }
            "self_attn.q_proj.weight" if !linear => {
                check(
                    &part,
                    &[
                        query
                            .checked_mul(2)
                            .ok_or(Error::Limit("Qwen3.5 gated query"))?,
                        width,
                    ],
                )?;
                "attn_q.weight"
            }
            "self_attn.k_proj.weight" if !linear => {
                check(&part, &[kv, width])?;
                "attn_k.weight"
            }
            "self_attn.v_proj.weight" if !linear => {
                check(&part, &[kv, width])?;
                "attn_v.weight"
            }
            "self_attn.o_proj.weight" if !linear => {
                check(&part, &[width, query])?;
                "attn_output.weight"
            }
            "self_attn.q_norm.weight" if !linear => {
                check(&part, &[dim])?;
                part.shift_norm = true;
                "attn_q_norm.weight"
            }
            "self_attn.k_norm.weight" if !linear => {
                check(&part, &[dim])?;
                part.shift_norm = true;
                "attn_k_norm.weight"
            }
            "linear_attn.A_log" if linear => {
                check(&part, &[values])?;
                reorder(&mut part, 0, 1, 1);
                "ssm_a"
            }
            "linear_attn.dt_bias" if linear => {
                check(&part, &[values])?;
                reorder(&mut part, 0, 1, 1);
                "ssm_dt.bias"
            }
            "linear_attn.norm.weight" if linear => {
                check(&part, &[state])?;
                "ssm_norm.weight"
            }
            "linear_attn.conv1d.weight" if linear => {
                if part.shape == [channels, 1, kernel] {
                    part.shape.remove(1);
                }
                check(&part, &[channels, kernel])?;
                reorder(&mut part, (channels - inner) * kernel, state * kernel, 1);
                kind = "SSM_CONV1D";
                "ssm_conv1d.weight"
            }
            "linear_attn.out_proj.weight" if linear => {
                check(&part, &[width, inner])?;
                reorder(&mut part, 0, state, g.width);
                "ssm_out.weight"
            }
            _ if linear => {
                let (pair, idx, suffix) = match key {
                    "linear_attn.in_proj_qkv.weight" => {
                        check(&part, &[channels, width])?;
                        reorder(&mut part, (channels - inner) * width, state * width, 1);
                        (&mut layer.input, 0, "attn_qkv_gate.weight")
                    }
                    "linear_attn.in_proj_z.weight" => {
                        check(&part, &[inner, width])?;
                        reorder(&mut part, 0, state * width, 1);
                        (&mut layer.input, 1, "attn_qkv_gate.weight")
                    }
                    "linear_attn.in_proj_a.weight" | "linear_attn.in_proj_b.weight" => {
                        check(&part, &[values, width])?;
                        reorder(&mut part, 0, width, 1);
                        (
                            &mut layer.rates,
                            usize::from(key.ends_with("_a.weight")),
                            "ssm_beta_alpha.weight",
                        )
                    }
                    _ => return Err(Error::Unsupported("unrecognized Qwen3.5 linear tensor")),
                };
                if pair[idx].replace(part).is_some() {
                    return Err(Error::Invalid("repeated Qwen3.5 projection half"));
                }
                if pair.iter().all(Option::is_some) {
                    // Finish at the second contribution, but always in canonical order.
                    let [left, right] = std::mem::take(pair);
                    let parts = vec![left.expect("first present"), right.expect("second present")];
                    tensors.push(emit(dest(suffix), "", parts)?);
                }
                return Ok(());
            }
            _ => return Err(Error::Unsupported("unrecognized Qwen3.5 attention tensor")),
        };
        tensors.push(emit(dest(target), kind, vec![part])?);
        Ok(())
    }
    pub(super) fn finish(self, tensors: &[Tensor]) -> Result<()> {
        let g = &self.geometry;
        // All canonical names are validated above and the common planner
        // rejects duplicates. This cardinality check then proves completeness.
        let expected = g
            .linear
            .iter()
            .try_fold(2usize + usize::from(!g.tied), |n, &linear| {
                n.checked_add(if linear { 12 } else { 11 })
            })
            .ok_or(Error::Limit("Qwen3.5 count"))?;
        if tensors.len() != expected
            || self
                .layers
                .iter()
                .any(|l| l.input.iter().chain(&l.rates).any(Option::is_some))
        {
            return Err(Error::Invalid("incomplete Qwen3.5 text tensor set"));
        }
        Ok(())
    }
}
