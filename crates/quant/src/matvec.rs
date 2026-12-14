//! Scalar CPU dot arithmetic and activation conversion from the frozen GGML CPU traits.
//! Integer products are accumulated before block scales are applied; decoding
//! both operands to F32 is not numerically equivalent to quantized inference.
use crate::{
    DType, QuantError, bf16_to_f32, f8_e4m3_to_f32, f16_to_f32, f32_to_bf16, half, quantize, u32le,
};

/// Activation dtype selected by the frozen CPU vec_dot trait for implemented paths.
pub fn matvec_activation_dtype(weights: DType) -> Result<DType, QuantError> {
    use DType::*;
    match weights {
        PTQ1_0 | Q1_0 | Q2_0 | Q4_0 | Q5_0 | Q8_0 | MXFP4 | NVFP4 | IQ4_NL => Ok(Q8_0),
        Q4_1 | Q5_1 => Ok(Q8_1),
        Q2_K | Q3_K | Q4_K | Q5_K | Q6_K | IQ2_XXS | IQ2_XS | IQ2_S | IQ3_XXS | IQ3_S | IQ1_S
        | IQ1_M | IQ4_XS | TQ1_0 | TQ2_0 => Ok(Q8_K),
        F32 | F16 | F8_E4M3 => Ok(F32),
        BF16 => Ok(BF16),
        _ => Err(QuantError::UnsupportedMatVec(weights)),
    }
}

/// Row-major GGML matrix-vector multiplication with its native activation dtype.
/// Supports every weight dtype with a CPU vec_dot in the frozen source: 25
/// packed formats and scalar F32/F16/BF16/F8_E4M3.
/// This is the scalar arithmetic path, not a claim of ISA-specific accumulation.
pub fn matvec(
    weights_type: DType,
    weights: &[u8],
    rows: usize,
    cols: usize,
    input: &[f32],
) -> Result<Vec<f32>, QuantError> {
    let activation_type = matvec_activation_dtype(weights_type)?;
    if rows == 0 || cols == 0 {
        return Err(QuantError::InvalidMatrixShape { rows, cols });
    }
    if input.len() != cols {
        return Err(QuantError::InvalidVectorLength {
            expected: cols,
            actual: input.len(),
        });
    }
    let row_bytes = weights_type.row_bytes(cols)?;
    let expected = row_bytes
        .checked_mul(rows)
        .ok_or(QuantError::SizeOverflow)?;
    if weights.len() != expected {
        return Err(QuantError::InvalidLength {
            expected,
            actual: weights.len(),
        });
    }
    for (index, &v) in input.iter().enumerate() {
        if !v.is_finite() {
            return Err(QuantError::NonFiniteInput { index });
        }
    }
    let mut output = Vec::new();
    output
        .try_reserve_exact(rows)
        .map_err(|_| QuantError::AllocationFailed)?;
    let rows = weights.chunks_exact(row_bytes);
    // Scalar floating weights are already in the order needed for a dot.
    // Decode each value at use; do not materialize one Vec per output row.
    // A BF16 matrix still rounds the activation once, before any products.
    match weights_type {
        DType::F16 => output
            .extend(rows.map(|row| float_dot(row, input, |b| f16_to_f32(u16::from_le_bytes(b))))),
        DType::F32 => output.extend(rows.map(|row| float_dot(row, input, f32::from_le_bytes))),
        DType::BF16 => {
            let mut rounded = Vec::new();
            rounded
                .try_reserve_exact(cols)
                .map_err(|_| QuantError::AllocationFailed)?;
            rounded.extend(input.iter().map(|&v| bf16_to_f32(f32_to_bf16(v))));
            output.extend(
                rows.map(|row| float_dot(row, &rounded, |b| bf16_to_f32(u16::from_le_bytes(b)))),
            );
        }
        DType::F8_E4M3 => {
            // The F8 scalar kernel specifically uses F32 accumulation.
            output.extend(rows.map(|row| {
                row.iter()
                    .zip(input)
                    .fold(0.0f32, |sum, (&x, &y)| sum + f8_e4m3_to_f32(x) * y)
            }));
        }
        _ => {
            let activation = quantize(activation_type, input)?;
            output.extend(rows.map(|row| dot_packed_unchecked(weights_type, row, &activation)));
        }
    }
    Ok(output)
}

#[inline]
fn float_dot<const N: usize>(row: &[u8], input: &[f32], decode: impl Fn([u8; N]) -> f32) -> f32 {
    // Products rounded to binary32, then a sequential ggml_float sum.
    row.as_chunks::<N>()
        .0
        .iter()
        .zip(input)
        .fold(0.0f64, |sum, (&x, &y)| sum + f64::from(decode(x) * y)) as f32
}

/// Dot two already packed rows. The right row must use matvec_activation_dtype().
pub fn dot_packed(
    weights_type: DType,
    weights: &[u8],
    activation: &[u8],
    elements: usize,
) -> Result<f32, QuantError> {
    let activation_type = matvec_activation_dtype(weights_type)?;
    if weights_type.block_size() == 1 {
        return Err(QuantError::UnsupportedMatVec(weights_type));
    }
    crate::validate(weights_type, weights.len(), elements)?;
    crate::validate(activation_type, activation.len(), elements)?;
    Ok(dot_packed_unchecked(weights_type, weights, activation))
}

fn dot_packed_unchecked(t: DType, x: &[u8], y: &[u8]) -> f32 {
    match t {
        DType::Q8_0 => dot_q8(x, y),
        DType::Q4_0 => dot_q45::<18, 34>(x, y),
        DType::Q4_1 => dot_q45::<20, 36>(x, y),
        DType::Q5_0 => dot_q45::<22, 34>(x, y),
        DType::Q5_1 => dot_q45::<24, 36>(x, y),
        _ => crate::matvec_extra::dot(t, x, y),
    }
}

fn dot_q8(x: &[u8], y: &[u8]) -> f32 {
    let mut sum = 0.0_f32;
    for (x, y) in x.as_chunks::<34>().0.iter().zip(y.as_chunks::<34>().0) {
        let dx = half(x, 0);
        let dy = half(y, 0);
        let mut products = 0i32;
        for i in 0..16 {
            products += (x[2 + i] as i8 as i32) * (y[2 + i] as i8 as i32);
            products += (x[18 + i] as i8 as i32) * (y[18 + i] as i8 as i32);
        }
        sum += products as f32 * (dx * dy);
    }
    sum
}

fn dot_q45<const X: usize, const Y: usize>(x: &[u8], y: &[u8]) -> f32 {
    const {
        assert!(matches!((X, Y), (18, 34) | (20, 36) | (22, 34) | (24, 36)));
    }
    let affine = Y == 36;
    let five = X >= 22;
    let mut sum = 0.0_f32;
    for (x, y) in x.as_chunks::<X>().0.iter().zip(y.as_chunks::<Y>().0) {
        let dx = half(x, 0);
        let dy = half(y, 0);
        let high = if five { u32le(x, X - 20) } else { 0 };
        let zero = if affine {
            0
        } else if five {
            16
        } else {
            8
        };
        let mut products = 0i32;
        for i in 0..16 {
            let q = x[X - 16 + i];
            let lo = i32::from(q & 15) + (((high >> i) & 1) as i32) * 16 - zero;
            let hi = i32::from(q >> 4) + (((high >> (16 + i)) & 1) as i32) * 16 - zero;
            products += lo * (y[Y - 32 + i] as i8 as i32) + hi * (y[Y - 16 + i] as i8 as i32);
        }
        sum += if affine {
            (dx * dy) * products as f32 + half(x, 2) * half(y, 2)
        } else if five {
            (dx * dy) * products as f32
        } else {
            // Q4_0 alone rounds the first multiplication before applying dy.
            products as f32 * dx * dy
        };
    }
    sum
}
