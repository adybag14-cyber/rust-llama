//! Shared scalar CPU matrix products. A packed RHS is reused across all
//! channels and broadcast slots for one token. Expert weights are read
//! directly from their strided rows, never copied into a dense expert bank.
use crate::graph::check_cancel;
use crate::{DType, Op, Result, Tensor, TensorDesc, TensorError, reserved, zeros};
use llama_quant::{bf16_to_f32, f32_to_bf16};
use std::borrow::Cow;
use std::sync::atomic::AtomicBool;

struct Scale {
    factors: Vec<f32>,
    channel_stride: usize,
    expert_stride: usize,
}

impl Scale {
    fn new(tensor: &Tensor, channels: usize, experts: Option<usize>) -> Result<Self> {
        if tensor.dtype() != DType::F32 {
            return Err(TensorError::Type {
                expected: DType::F32,
                actual: tensor.dtype(),
            });
        }
        let (channel_stride, expert_stride) = match (tensor.shape(), experts) {
            ([1, 1, 1, 1], _) => (0, 0),
            ([n, 1, 1, 1], None) if n == channels => (1, 0),
            ([n, 1, 1, 1], Some(e)) if n == e => (0, 1),
            ([m, n, 1, 1], Some(e)) if m == channels && n == e => (1, m),
            _ => return Err(TensorError::Shape("incompatible matrix weight scale")),
        };
        Ok(Self {
            factors: tensor.to_f32()?,
            channel_stride,
            expert_stride,
        })
    }

    fn get(&self, channel: usize, expert: usize) -> f32 {
        self.factors[channel * self.channel_stride + expert * self.expert_stride]
    }
}

struct Output {
    desc: TensorDesc,
    bytes: Vec<u8>,
    scale: Option<Scale>,
}

impl Output {
    fn new(desc: TensorDesc, scale: Option<Scale>) -> Result<Self> {
        let size = desc.byte_span()?;
        let mut bytes = reserved(size)?;
        // -1 expert slots stay positive zero, even with a negative scale.
        bytes.resize(size, 0);
        Ok(Self { desc, bytes, scale })
    }

    fn write(&mut self, row: usize, channel: usize, expert: usize, value: f32) {
        let at = row * self.desc.nb[1] + channel * self.desc.nb[0];
        if self.desc.dtype == DType::BF16 {
            // The original first stores the dot, then performs scaling as
            // a separate pass. The two roundings cannot be fused.
            let mut bits = f32_to_bf16(value);
            if let Some(scale) = &self.scale {
                bits = f32_to_bf16(bf16_to_f32(bits) * scale.get(channel, expert));
            }
            self.bytes[at..at + 2].copy_from_slice(&bits.to_le_bytes());
        } else {
            let scaled = self
                .scale
                .as_ref()
                .map_or(value, |s| value * s.get(channel, expert));
            self.bytes[at..at + 4].copy_from_slice(&scaled.to_le_bytes());
        }
    }

    fn finish(self) -> Result<Tensor> {
        Tensor::from_bytes(self.desc, self.bytes)
    }
}

/// Validated tensor descriptors bound the affine offset for every in-range
/// row, including singleton axes, padded rows and offset subviews.
fn row(t: &Tensor, bytes: usize, i1: usize, i2: usize, i3: usize) -> &[u8] {
    let [_, n1, n2, n3] = t.desc.nb;
    let at = t.offset + i1 * n1 + i2 * n2 + i3 * n3;
    &t.data[at..at + bytes]
}

enum Activation<'a> {
    Scalars(Vec<f32>),
    Packed(Cow<'a, [u8]>),
}

impl<'a> Activation<'a> {
    fn load(src: DType, dst: DType, bytes: &'a [u8], width: usize) -> Result<Self> {
        if dst.block_size() > 1 && src == dst {
            return Ok(Self::Packed(Cow::Borrowed(bytes)));
        }
        let mut values = llama_quant::dequantize(src, bytes, width)?;
        if dst.block_size() > 1 {
            return Ok(Self::Packed(Cow::Owned(llama_quant::quantize(
                dst, &values,
            )?)));
        }
        if dst == DType::BF16 && src != dst {
            for v in &mut values {
                *v = bf16_to_f32(f32_to_bf16(*v));
            }
        }
        Ok(Self::Scalars(values))
    }

    fn dot(&self, dtype: DType, lhs: &[u8], width: usize, scratch: &mut [f32]) -> Result<f32> {
        match self {
            Self::Packed(rhs) => Ok(llama_quant::dot_packed(dtype, lhs, rhs, width)?),
            Self::Scalars(rhs) => {
                llama_quant::dequantize_into(dtype, lhs, scratch)?;
                let products = scratch.iter().zip(rhs).map(|(x, y)| x * y);
                if dtype == DType::F8_E4M3 {
                    Ok(products.fold(0.0_f32, |sum, p| sum + p))
                } else {
                    // Scalar reference: F32 products in a binary64 sum.
                    Ok(products.fold(0.0_f64, |sum, p| sum + f64::from(p)) as f32)
                }
            }
        }
    }
}

struct Layout {
    shape: [usize; 4],
    indices: Option<Vec<i32>>,
}

impl Layout {
    fn new(a: &Tensor, b: &Tensor, ids: Option<&Tensor>) -> Result<Self> {
        let [k, m, groups, batches] = a.shape();
        let [width, n, tokens, outer] = b.shape();
        if k != width || k == 0 || groups == 0 || batches == 0 {
            return Err(TensorError::Shape(
                "invalid matrix reduction or batch dimension",
            ));
        }
        if a.desc.nb[0] != a.dtype().type_size()
            || b.desc.nb[0] != b.dtype().type_size()
            || a.desc.nb[0] > a.desc.nb[1]
        {
            return Err(TensorError::Layout(
                "matrix products require contiguous row blocks and untransposed weights",
            ));
        }
        if let Some(ids) = ids {
            let [slots, rows, z, w] = ids.shape();
            if batches != 1
                || outer != 1
                || rows != tokens
                || z != 1
                || w != 1
                || n == 0
                || !slots.is_multiple_of(n)
            {
                return Err(TensorError::Shape(
                    "incompatible expert, slot or token dimensions",
                ));
            }
            let indices = ids.to_i32()?;
            if indices
                .iter()
                .any(|&id| id < -1 || (id >= 0 && id as usize >= groups))
            {
                return Err(TensorError::Bounds);
            }
            Ok(Self {
                shape: [m, slots, tokens, 1],
                indices: Some(indices),
            })
        } else {
            if !tokens.is_multiple_of(groups) || !outer.is_multiple_of(batches) {
                return Err(TensorError::Shape("incompatible grouped matrix batches"));
            }
            Ok(Self {
                shape: [m, n, tokens, outer],
                indices: None,
            })
        }
    }
}

pub(super) fn evaluate(
    op: &Op,
    src: &[&Tensor],
    compute_type: DType,
    cancel: &AtomicBool,
) -> Result<Tensor> {
    let (a, b) = (src[0], src[1]);
    let routed = matches!(op, Op::MatMulId | Op::MatMulIdScaled);
    let layout = Layout::new(a, b, routed.then(|| src[2]))?;
    let [k, channels, groups, batches] = a.shape();
    let [_, slots, tokens, outer] = layout.shape;
    let activation = llama_quant::matvec_activation_dtype(a.dtype())?;
    let widen_half = !routed && activation == DType::F32 && b.dtype() == DType::F16;
    if !matches!(b.dtype(), DType::F32 | DType::BF16) && b.dtype() != activation && !widen_half {
        return Err(TensorError::Unsupported(
            "unsupported matrix activation type",
        ));
    }
    let scale = match op {
        Op::MatMulScaled => Some(Scale::new(src[2], channels, None)?),
        Op::MatMulIdScaled => Some(Scale::new(src[3], channels, Some(groups))?),
        _ => None,
    };
    let desc = TensorDesc::contiguous(compute_type, layout.shape)?;
    let mut out = Output::new(desc, scale)?;
    if out.bytes.is_empty() {
        return out.finish();
    }
    let a_bytes = a.dtype().row_bytes(k)?;
    let b_bytes = b.dtype().row_bytes(k)?;
    let mut scratch = zeros(if a.dtype().block_size() == 1 { k } else { 0 })?;
    let rhs_slots = b.shape()[1];
    for i3 in 0..outer {
        let batch = i3 / (outer / batches);
        for token in 0..tokens {
            for r in 0..rhs_slots {
                check_cancel(cancel)?;
                let rhs =
                    Activation::load(b.dtype(), activation, row(b, b_bytes, r, token, i3), k)?;
                // Routed IDs select weights, but RHS selection uses slot % rhs_slots.
                for slot in (r..slots).step_by(rhs_slots) {
                    let index = slot + slots * (token + tokens * i3);
                    let expert = match &layout.indices {
                        Some(ids) if ids[index] < 0 => continue,
                        Some(ids) => ids[index] as usize,
                        None => token / (tokens / groups),
                    };
                    for channel in 0..channels {
                        if channel % 64 == 0 {
                            check_cancel(cancel)?;
                        }
                        let weights = row(a, a_bytes, channel, expert, batch);
                        let value = rhs.dot(a.dtype(), weights, k, &mut scratch)?;
                        out.write(index, channel, expert, value);
                    }
                }
            }
        }
    }
    out.finish()
}
