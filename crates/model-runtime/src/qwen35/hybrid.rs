//! Dense and sparse hybrid text decoders. Routed FFN branches share
//! per-expert projections and normalized top-k with the existing MoE path.

use super::{LayerOps, Qwen35Config, sigmoid};
use crate::{Error, Expert, Fingerprint, Matrix, Result, SharedExpert, math, moe, registry};

#[derive(Debug, Clone, Copy)]
pub struct Routing {
    pub experts: usize,
    pub used: usize,
    pub expert_width: usize,
    pub shared_width: usize,
}

#[derive(Debug, Clone, Copy)]
pub enum Family {
    Dense,
    Moe(Routing),
    Next(Routing),
}
impl Family {
    pub fn routing(self) -> Option<Routing> {
        match self {
            Self::Dense => None,
            Self::Moe(r) | Self::Next(r) => Some(r),
        }
    }
    pub fn architecture(self) -> &'static registry::Architecture {
        &registry::ARCHITECTURES[match self {
            Self::Dense => 34,
            Self::Moe(_) => 35,
            Self::Next(_) => 31,
        }]
    }
    pub(super) fn validate(self, width: usize) -> Result<()> {
        if let Some(r) = self.routing() {
            if r.experts == 0
                || r.experts > 1024
                || r.used == 0
                || r.used > r.experts
                || r.expert_width == 0
                || r.shared_width == 0
            {
                return Err(Error::InvalidConfig(
                    "hybrid MoE widths or expert counts".into(),
                ));
            }
            for hidden in [r.expert_width, r.shared_width] {
                width
                    .checked_mul(hidden)
                    .and_then(|n| n.checked_mul(size_of::<f32>()))
                    .filter(|&n| n <= isize::MAX as usize)
                    .ok_or_else(super::overflow)?;
            }
        }
        Ok(())
    }
    pub(super) fn fingerprint(self, h: &mut Fingerprint) {
        match self {
            Self::Dense => h.bytes(b"qwen35-hybrid-text-v1"),
            Self::Moe(_) => h.bytes(b"qwen35moe-hybrid-text-v1"),
            Self::Next(_) => h.bytes(b"qwen3next-hybrid-text-v1"),
        }
        if let Some(r) = self.routing() {
            for v in [r.experts, r.used, r.expert_width, r.shared_width] {
                h.usize(v);
            }
        }
    }
}

#[derive(Debug, Clone)]
pub enum FeedForward {
    Dense(Expert),
    Routed {
        router: Matrix,
        experts: Vec<Expert>,
        shared: Box<SharedExpert>,
    },
}
impl FeedForward {
    pub(super) fn validate(&self, c: &Qwen35Config) -> Result<()> {
        let width = c.dense.width;
        match (self, c.family.routing()) {
            (Self::Dense(e), None) => e.validate(width, c.dense.feed_forward),
            (
                Self::Routed {
                    router,
                    experts,
                    shared,
                },
                Some(r),
            ) => {
                router.shape(r.experts, width, "hybrid router")?;
                if experts.len() != r.experts {
                    return Err(Error::Shape("hybrid expert count".into()));
                }
                for e in experts {
                    e.validate(width, r.expert_width)?;
                }
                shared.router.shape(1, width, "shared gate")?;
                shared.expert.validate(width, r.shared_width)
            }
            _ => Err(Error::InvalidConfig("hybrid FFN kind".into())),
        }
    }
    pub(super) fn weight(&self, name: &str) -> Option<&Matrix> {
        match self {
            Self::Dense(e) => match name {
                "ffn_gate.weight" => Some(&e.gate),
                "ffn_up.weight" => Some(&e.up),
                "ffn_down.weight" => Some(&e.down),
                _ => None,
            },
            Self::Routed { router, shared, .. } => match name {
                "ffn_gate_inp.weight" => Some(router),
                "ffn_gate_inp_shexp.weight" => Some(&shared.router),
                "ffn_gate_shexp.weight" => Some(&shared.expert.gate),
                "ffn_up_shexp.weight" => Some(&shared.expert.up),
                "ffn_down_shexp.weight" => Some(&shared.expert.down),
                _ => None,
            },
        }
    }
    pub(super) fn fingerprint(&self, h: &mut Fingerprint) {
        match self {
            Self::Dense(e) => e.fingerprint(h),
            Self::Routed {
                router,
                experts,
                shared,
            } => {
                h.matrix(router);
                for e in experts {
                    e.fingerprint(h);
                }
                h.matrix(&shared.router);
                shared.expert.fingerprint(h);
            }
        }
    }
}

/// All Q rows, then all K, V and gate rows. A fused projection remains a
/// single matrix, including when it carries a low-rank adapter.
#[derive(Debug, Clone)]
pub enum DeltaInput {
    Split { qkv: Matrix, gate: Matrix },
    Joined(Matrix),
}
impl DeltaInput {
    pub(super) fn validate(&self, c: &Qwen35Config) -> Result<()> {
        let width = c.dense.width;
        match self {
            Self::Split { qkv, gate } => {
                qkv.shape(c.channels()?, width, "delta QKV")?;
                gate.shape(c.inner, width, "delta gate")
            }
            Self::Joined(m) if matches!(c.family, Family::Dense) => m.shape(
                c.channels()?
                    .checked_add(c.inner)
                    .ok_or_else(super::overflow)?,
                width,
                "delta QKV/gate",
            ),
            _ => Err(Error::InvalidConfig("hybrid delta input kind".into())),
        }
    }
    pub(super) fn weight(&self, name: &str) -> Option<&Matrix> {
        match (self, name) {
            (Self::Split { qkv, .. }, "attn_qkv.weight") => Some(qkv),
            (Self::Split { gate, .. }, "attn_gate.weight") => Some(gate),
            (Self::Joined(m), "attn_qkv_gate.weight") => Some(m),
            _ => None,
        }
    }
    pub(super) fn fingerprint(&self, h: &mut Fingerprint) {
        match self {
            Self::Joined(m) => {
                h.bytes(b"attn_qkv_gate");
                h.matrix(m);
            }
            Self::Split { qkv, gate } => {
                h.matrix(qkv);
                h.matrix(gate);
            }
        }
    }
}
#[derive(Debug, Clone)]
pub enum Rates {
    /// All beta rows, then all alpha rows, *not* interleaved by key group.
    Joined(Matrix),
    Split {
        alpha: Matrix,
        beta: Matrix,
    },
    /// Each key group is [beta_0 ... beta_n, alpha_0 ... alpha_n].
    Grouped(Matrix),
}
impl Rates {
    pub(super) fn validate(&self, c: &Qwen35Config) -> Result<()> {
        let width = c.dense.width;
        match (self, c.family) {
            (Self::Joined(m), Family::Dense) => m.shape(
                c.value_heads.checked_mul(2).ok_or_else(super::overflow)?,
                width,
                "delta beta/alpha",
            ),
            (Self::Grouped(m), Family::Next(_)) => m.shape(
                c.value_heads.checked_mul(2).ok_or_else(super::overflow)?,
                width,
                "delta grouped beta/alpha",
            ),
            (Self::Split { alpha, beta }, Family::Dense | Family::Moe(_)) => {
                alpha.shape(c.value_heads, width, "delta alpha")?;
                beta.shape(c.value_heads, width, "delta beta")
            }
            _ => Err(Error::InvalidConfig("hybrid beta/alpha kind".into())),
        }
    }
    pub(super) fn weight(&self, name: &str) -> Option<&Matrix> {
        match (self, name) {
            (Self::Split { alpha, .. }, "ssm_alpha.weight") => Some(alpha),
            (Self::Split { beta, .. }, "ssm_beta.weight") => Some(beta),
            (Self::Joined(m), "ssm_beta_alpha.weight") => Some(m),
            (Self::Grouped(m), "ssm_ba.weight") => Some(m),
            _ => None,
        }
    }
    pub(super) fn fingerprint(&self, h: &mut Fingerprint) {
        match self {
            Self::Joined(m) => {
                h.bytes(b"ssm_beta_alpha");
                h.matrix(m);
            }
            Self::Grouped(m) => h.matrix(m),
            Self::Split { alpha, beta } => {
                h.matrix(alpha);
                h.matrix(beta);
            }
        }
    }
}

impl LayerOps<'_> {
    pub(super) fn project(&self, input: &DeltaInput, x: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        match input {
            DeltaInput::Split { qkv, gate } => {
                Ok((self.mm("attn_qkv", qkv, x)?, self.mm("attn_gate", gate, x)?))
            }
            DeltaInput::Joined(m) => {
                let mut qkv = self.mm("attn_qkv_gate", m, x)?;
                let gate = qkv.split_off(self.config.channels()?);
                Ok((qkv, gate))
            }
        }
    }
    pub(super) fn rates(&self, rates: &Rates, x: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        match rates {
            Rates::Split { alpha, beta } => Ok((
                self.mm("ssm_alpha", alpha, x)?,
                self.mm("ssm_beta", beta, x)?,
            )),
            Rates::Joined(m) => {
                let mut beta = self.mm("ssm_beta_alpha", m, x)?;
                let alpha = beta.split_off(self.config.value_heads);
                Ok((alpha, beta))
            }
            Rates::Grouped(m) => {
                let c = self.config;
                let projection = self.mm("ssm_ba", m, x)?;
                let n = c.value_heads / c.key_heads;
                let mut alpha = Vec::with_capacity(c.value_heads);
                let mut beta = Vec::with_capacity(c.value_heads);
                for pair in projection.chunks_exact(2 * n) {
                    beta.extend_from_slice(&pair[..n]);
                    alpha.extend_from_slice(&pair[n..]);
                }
                Ok((alpha, beta))
            }
        }
    }
    pub(super) fn feed_forward(
        &self,
        ffn: &FeedForward,
        x: &[f32],
        cancel: &mut impl FnMut() -> bool,
    ) -> Result<Vec<f32>> {
        match ffn {
            FeedForward::Dense(e) => {
                let mut gate = self.mm("ffn_gate", &e.gate, x)?;
                let up = self.mm("ffn_up", &e.up, x)?;
                math::native_rows::silu_f32_in_place(&mut gate);
                for (g, u) in gate.iter_mut().zip(up) {
                    *g *= u;
                }
                self.mm("ffn_down", &e.down, &gate)
            }
            FeedForward::Routed {
                router,
                experts,
                shared,
            } => {
                let r = self
                    .config
                    .family
                    .routing()
                    .ok_or_else(|| Error::InvalidConfig("missing hybrid routing".into()))?;
                let logits = self.mm("ffn_gate_inp", router, x)?;
                let mut output = moe::mixture(logits, experts, r.used, true, x, cancel)?;
                if cancel() {
                    return Err(Error::Cancelled);
                }
                // Unlike Qwen2-MoE's silu(x) / x, this gate is a direct
                // sigmoid. In particular x=0 has a finite gain of 1/2.
                let gain = sigmoid(self.mm("ffn_gate_inp_shexp", &shared.router, x)?[0]);
                let branch = shared
                    .expert
                    .project(x, Some((self.adapters, self.index)))?;
                for (v, b) in output.iter_mut().zip(branch) {
                    *v += gain * b;
                }
                math::finite(&output, "hybrid routed FFN")?;
                Ok(output)
            }
        }
    }
}
