//! Bounded native packing of routed FFNs. Preserve the source converter's
//! publication order but never rely on filename or lexical expert ordering.
use super::{Component, Plan, Tensor, make_tensor};
use crate::{
    Error, Limits, OutputType, Result,
    config::{Architecture, Config},
    reserve,
    util::u32_value,
};
use std::io::{Read, Seek, SeekFrom};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Projection {
    Gate,
    Down,
    Up,
    Router,
    SharedGate,
    SharedDown,
    SharedUp,
    SharedRouter,
}
impl Projection {
    fn tag(self) -> (&'static str, &'static str) {
        match self {
            Self::Gate => ("ffn_gate_exps", "FFN_GATE_EXPS"),
            Self::Down => ("ffn_down_exps", "FFN_DOWN_EXPS"),
            Self::Up => ("ffn_up_exps", "FFN_UP_EXPS"),
            Self::Router => ("ffn_gate_inp", "FFN_GATE_INP"),
            Self::SharedGate => ("ffn_gate_shexp", "FFN_GATE_SHEXP"),
            Self::SharedDown => ("ffn_down_shexp", "FFN_DOWN_SHEXP"),
            Self::SharedUp => ("ffn_up_shexp", "FFN_UP_SHEXP"),
            Self::SharedRouter => ("ffn_gate_inp_shexp", "FFN_GATE_INP_SHEXP"),
        }
    }
}
use Projection::*;

#[derive(Default)]
struct Group {
    individual: Vec<(usize, usize, Component)>,
    routed: u8,
    shared: u8,
    router: bool,
}

pub(super) struct Experts<'a> {
    groups: Vec<Group>,
    mixtral: bool,
    count: u64,
    width: u64,
    hidden: u64,
    shared: Option<u64>,
    output: OutputType,
    limits: &'a Limits,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct Stripe {
    pub(super) start: usize,
    pub(super) stride: usize,
    pub(super) bytes: usize,
}
impl Stripe {
    // Read the same bounded span in each packed group. This covers
    // both [expert, 2*f, d] gate/up halves and InternLM2 Q/K/V groups.
    pub(super) fn read(self, reader: &mut (impl Seek + Read), dst: &mut [u8]) -> Result<()> {
        if self.bytes == 0
            || !dst.len().is_multiple_of(self.bytes)
            || self
                .start
                .checked_add(self.bytes)
                .is_none_or(|end| end > self.stride)
        {
            return Err(Error::Invalid("packed group stripe"));
        }
        for (n, chunk) in dst.chunks_exact_mut(self.bytes).enumerate() {
            let offset = n
                .checked_mul(self.stride)
                .and_then(|v| v.checked_add(self.start))
                .ok_or(Error::Limit("packed group offset"))?;
            reader.seek(SeekFrom::Start(offset as u64))?;
            reader.read_exact(chunk)?;
        }
        Ok(())
    }
}

fn index(v: &str, bound: usize) -> Result<usize> {
    if v.is_empty() || !v.bytes().all(|c| c.is_ascii_digit()) || (v.len() > 1 && v.starts_with('0'))
    {
        return Err(Error::Invalid("noncanonical expert index"));
    }
    v.parse::<usize>()
        .ok()
        .filter(|&n| n < bound)
        .ok_or(Error::Invalid(
            "expert or layer index outside configured range",
        ))
}

impl<'a> Experts<'a> {
    pub(super) fn new(c: &Config, output: OutputType, limits: &'a Limits) -> Result<Option<Self>> {
        let mixtral = c.architecture == "MixtralForCausalLM";
        if !mixtral && !c.family.is_qwen_moe() {
            return Ok(None);
        }
        let dim = |key| -> Result<u64> {
            let v = u64::from(u32_value(c.required(&[key])?)?);
            if v == 0 {
                return Err(Error::Invalid("zero expert dimension"));
            }
            Ok(v)
        };
        let count = dim(if mixtral {
            "num_local_experts"
        } else {
            "num_experts"
        })?;
        if dim("num_experts_per_tok")? > count || c.layers == 0 {
            return Err(Error::Invalid("invalid routed expert configuration"));
        }
        let hidden = dim("hidden_size")?;
        let width = dim(if mixtral {
            "intermediate_size"
        } else {
            "moe_intermediate_size"
        })?;
        let shared = if c.family == Architecture::Qwen2Moe {
            Some(dim("shared_expert_intermediate_size")?)
        } else {
            None
        };
        let mut groups = Vec::new();
        reserve(&mut groups, c.layers, "expert layer descriptors")?;
        groups.resize_with(c.layers, Group::default);
        Ok(Some(Self {
            groups,
            mixtral,
            count,
            width,
            hidden,
            shared,
            output,
            limits,
        }))
    }

    fn emit(
        &self,
        layer: usize,
        projection: Projection,
        parts: Vec<Component>,
        out: &mut Vec<Tensor>,
    ) -> Result<()> {
        let (tag, kind) = projection.tag();
        let tensor = make_tensor(
            format!("blk.{layer}.{tag}.weight"),
            kind,
            parts,
            self.output,
            self.limits,
        )?;
        reserve(out, 1, "expert output descriptors")?;
        out.push(tensor);
        Ok(())
    }

    fn single(
        &self,
        layer: usize,
        projection: Projection,
        part: Component,
        out: &mut Vec<Tensor>,
    ) -> Result<()> {
        let mut parts = Vec::new();
        reserve(&mut parts, 1, "expert component")?;
        parts.push(part);
        self.emit(layer, projection, parts, out)
    }

    pub(super) fn consume(
        &mut self,
        name: &str,
        mut part: Component,
        out: &mut Vec<Tensor>,
    ) -> Result<Option<Component>> {
        let Some((layer, tail)) = name
            .strip_prefix("model.layers.")
            .and_then(|v| v.split_once('.'))
        else {
            return Ok(Some(part));
        };
        let Some(leaf) = tail.strip_prefix(if self.mixtral {
            "block_sparse_moe."
        } else {
            "mlp."
        }) else {
            return Ok(Some(part));
        };
        let layer = index(layer, self.groups.len())?;
        let g = &mut self.groups[layer];
        let d = self.hidden;
        let f = self.width;
        let n = self.count;
        if leaf == "gate.weight" {
            if part.shape != [n, d] || g.router {
                return Err(Error::Invalid("routed gate geometry or duplicate"));
            }
            g.router = true;
            self.single(layer, Router, part, out)?;
            return Ok(None);
        }
        if let Some(s) = self.shared {
            let shared = match leaf {
                "shared_expert.gate_proj.weight" => Some((SharedGate, [s, d], 1)),
                "shared_expert.down_proj.weight" => Some((SharedDown, [d, s], 2)),
                "shared_expert.up_proj.weight" => Some((SharedUp, [s, d], 4)),
                "shared_expert_gate.weight" => Some((SharedRouter, [1, d], 8)),
                _ => None,
            };
            if let Some((projection, expected, flag)) = shared {
                if part.shape != expected || g.shared & flag != 0 {
                    return Err(Error::Invalid("shared expert geometry or duplicate"));
                }
                g.shared |= flag;
                self.single(layer, projection, part, out)?;
                return Ok(None);
            }
        }

        let Some(expert) = leaf.strip_prefix("experts.") else {
            return Err(Error::Unsupported("non-routed or unsupported expert block"));
        };
        if !self.mixtral {
            match expert.strip_suffix(".weight").unwrap_or(expert) {
                "down_proj" => {
                    if !g.individual.is_empty() || g.routed & 1 != 0 || part.shape != [n, d, f] {
                        return Err(Error::Invalid("packed down expert geometry or duplicate"));
                    }
                    g.routed |= 1;
                    self.single(layer, Down, part, out)?;
                    return Ok(None);
                }
                "gate_up_proj" => {
                    if !g.individual.is_empty() || g.routed & 6 != 0 || part.shape != [n, 2 * f, d]
                    {
                        return Err(Error::Invalid("packed gate/up geometry or duplicate"));
                    }
                    g.routed |= 6;
                    let stripes =
                        usize::try_from(2 * n).map_err(|_| Error::Limit("packed expert count"))?;
                    if part.input_bytes == 0 || !part.input_bytes.is_multiple_of(stripes) {
                        return Err(Error::Invalid("truncated packed expert"));
                    }
                    let bytes = part.input_bytes / stripes;
                    part.shape[1] = f;
                    part.input_bytes /= 2;
                    part.stripe = Some(Stripe {
                        start: 0,
                        stride: 2 * bytes,
                        bytes,
                    });
                    self.single(layer, Gate, part.clone(), out)?;
                    part.stripe = Some(Stripe {
                        start: bytes,
                        stride: 2 * bytes,
                        bytes,
                    });
                    self.single(layer, Up, part, out)?;
                    return Ok(None);
                }
                _ => {}
            }
        }

        let (xid, proj) = expert
            .split_once('.')
            .ok_or(Error::Invalid("missing expert index"))?;
        let xid = index(xid, n as usize)?;
        let slot = match (self.mixtral, proj) {
            (true, "w1.weight") | (false, "down_proj.weight") => 0,
            (true, "w2.weight") | (false, "gate_proj.weight") => 1,
            (true, "w3.weight") | (false, "up_proj.weight") => 2,
            _ => return Err(Error::Unsupported("unknown expert projection")),
        };
        let projections = if self.mixtral {
            [Gate, Down, Up]
        } else {
            [Down, Gate, Up]
        };
        let expected = if projections[slot] == Down {
            [d, f]
        } else {
            [f, d]
        };
        if part.shape != expected || g.routed != 0 {
            return Err(Error::Invalid("expert geometry or mixed packing"));
        }
        reserve(&mut part.shape, 1, "expert dimension")?;
        part.shape.insert(0, 1);
        reserve(&mut g.individual, 1, "expert descriptor")?;
        g.individual.push((slot, xid, part));
        if g.individual.len() as u64 == 3 * n {
            g.routed = 7;
            let mut pieces = std::mem::take(&mut g.individual);
            pieces.sort_unstable_by_key(|(slot, id, _)| (*slot, *id));
            let mut pieces = pieces.into_iter();
            for (slot, projection) in projections.into_iter().enumerate() {
                let mut parts = Vec::new();
                reserve(&mut parts, n as usize, "routed projection descriptors")?;
                for id in 0..n as usize {
                    let Some((s, x, part)) = pieces.next() else {
                        return Err(Error::Invalid("missing expert"));
                    };
                    if (s, x) != (slot, id) {
                        return Err(Error::Invalid("duplicate or missing expert"));
                    }
                    parts.push(part);
                }
                self.emit(layer, projection, parts, out)?;
            }
        }
        Ok(None)
    }

    pub(super) fn finish(self) -> Result<()> {
        for g in self.groups {
            if !g.router
                || g.routed != 7
                || !g.individual.is_empty()
                || (self.shared.is_some() && g.shared != 15)
            {
                return Err(Error::Invalid("incomplete expert layer"));
            }
        }
        Ok(())
    }
}

impl Plan {
    /// HF's displayed size class uses shared parameters plus *one*
    /// expert per layer, independently of top-k and the total file size.
    pub(crate) fn routed_size(&self, total: u64) -> Result<Option<String>> {
        let mut adjusted = total;
        let mut count = None;
        for t in self
            .tensors
            .iter()
            .filter(|t| t.name.ends_with("_exps.weight"))
        {
            let &[n, rows, cols] = t.shape.as_slice() else {
                return Err(Error::Invalid("expert rank"));
            };
            if n == 0 || count.is_some_and(|v| v != n) {
                return Err(Error::Invalid("expert count changed"));
            }
            count = Some(n);
            adjusted = rows
                .checked_mul(cols)
                .and_then(|s| s.checked_mul(n - 1))
                .and_then(|drop| adjusted.checked_sub(drop))
                .ok_or(Error::Limit("expert size label"))?;
        }
        Ok(count.map(|n| format!("{n}x{}", crate::authorship::size_label(adjusted))))
    }
}
