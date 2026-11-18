//! Frozen typed ADD conversion, timestep rows and matrix-hint Hadamard path.
//!
//! These helpers share the checked scalar codecs and ordinary F32 ADD evaluator.
//! They allocate immutable results; callers which publish to foreign descriptors
//! must separately preserve the native destination layout and alias contract.
use crate::graph::check_cancel;
use crate::{DType, Op, Result, Tensor, TensorDesc, TensorError, reserved, zeros};
use std::sync::atomic::AtomicBool;

fn quantized_add_input(dtype: DType) -> bool {
    use DType::*;
    matches!(
        dtype,
        Q1_0 | Q2_0
            | Q4_0
            | Q4_1
            | Q5_0
            | Q5_1
            | Q8_0
            | MXFP4
            | NVFP4
            | F8_E4M3
            | Q2_K
            | Q3_K
            | Q4_K
            | Q5_K
            | Q6_K
            | TQ1_0
            | TQ2_0
            | IQ2_XXS
            | IQ2_XS
            | IQ3_XXS
            | IQ1_S
            | IQ1_M
            | IQ4_NL
            | IQ4_XS
            | IQ3_S
            | IQ2_S
    )
}

fn cpu_encoder(dtype: DType) -> bool {
    use DType::*;
    matches!(
        dtype,
        F32 | F16
            | BF16
            | I32
            | Q1_0
            | Q2_0
            | Q4_0
            | Q4_1
            | Q5_0
            | Q5_1
            | Q8_0
            | Q8_1
            | MXFP4
            | NVFP4
            | F8_E4M3
            | Q2_K
            | Q3_K
            | Q4_K
            | Q5_K
            | Q6_K
            | Q8_K
            | IQ4_NL
            | IQ4_XS
            | TQ1_0
            | TQ2_0
    )
}

fn alignment(dtype: DType) -> usize {
    match dtype {
        DType::F32 | DType::I32 | DType::Q8_K => 4,
        DType::F64 | DType::I64 => 8,
        DType::I8 | DType::F8_E4M3 | DType::MXFP4 | DType::NVFP4 => 1,
        _ => 2,
    }
}

/// Source-defined CPU ADD followed by exactly one destination encoding.
///
/// The six F16/BF16 combinations and ordinary F32 combination use repeated
/// scalar rows. Packed/F8 sources require an equal-shaped F32 addend. Their
/// destination must have a real CPU `from_float` encoder: null encoder entries
/// in the C kernel's raw-copy branch are not model quantizer support.
pub fn add_cast(a: &Tensor, b: &Tensor, dtype: DType, cancel: &AtomicBool) -> Result<Tensor> {
    check_cancel(cancel)?;
    let packed = quantized_add_input(a.dtype());
    if packed {
        if b.dtype() != DType::F32 || a.shape() != b.shape() || !cpu_encoder(dtype) {
            return Err(TensorError::Unsupported(
                "packed ADD requires equal F32 addends and a CPU destination encoder",
            ));
        }
        let rows = a.shape()[1..].iter().try_fold(1usize, |n, &v| {
            n.checked_mul(v).ok_or(TensorError::Overflow)
        })?;
        if rows > i32::MAX as usize || b.desc().nb[0] != 4 {
            return Err(TensorError::Layout(
                "packed ADD requires I32 row count and contiguous F32 addend rows",
            ));
        }
    } else if !matches!(
        (a.dtype().id(), b.dtype().id(), dtype.id()),
        (0, 0, 0) | (1, 1, 1) | (30, 30, 30) | (1, 0, 1) | (1, 0, 0) | (30, 0, 30) | (30, 0, 0)
    ) {
        return Err(TensorError::Unsupported(
            "unsupported frozen CPU ADD operand/output types",
        ));
    }
    if a.desc().nb[0] != a.dtype().type_size() {
        return Err(TensorError::Layout(
            "ADD requires contiguous first-operand blocks",
        ));
    }
    for input in [a, b] {
        let alignment = alignment(input.dtype());
        if (0..4)
            .any(|axis| input.shape()[axis] > 1 && !input.desc().nb[axis].is_multiple_of(alignment))
        {
            return Err(TensorError::Layout(
                "ADD source rows and scalar reads require aligned storage",
            ));
        }
    }
    let target = TensorDesc::contiguous(dtype, a.shape())?;
    // Reuse the existing arithmetic and broadcast order. Encoding only occurs
    // after the F32 sum, never by first rounding the sum to the input dtype.
    let left = Tensor::from_f32(a.shape(), &a.to_f32()?)?;
    let right = Tensor::from_f32(b.shape(), &b.to_f32()?)?;
    let sum = crate::cpu::evaluate(&Op::Add, &[&left, &right], cancel)?;
    if dtype == DType::F32 {
        return Ok(sum);
    }
    let values = sum.to_f32()?;
    let mut bytes = reserved(target.byte_span()?)?;
    let row = a.shape()[0];
    if row != 0 {
        for values in values.chunks_exact(row) {
            check_cancel(cancel)?;
            let encoded = if dtype == DType::I32 {
                llama_quant::convert_f32_to_integer(dtype, values)?
            } else {
                llama_quant::quantize(dtype, values)?
            };
            bytes.extend_from_slice(&encoded);
        }
    }
    Tensor::from_bytes(target, bytes)
}

/// Frozen TIMESTEP_EMBEDDING rows, including signed max-period parameters.
///
/// Only the first `ne[0]` flat F32 values are read. A dimension of one writes
/// zeros without reading the source payload or evaluating a logarithm. Zero
/// dimensions produce no result values; the public dispatcher skips that case.
pub fn timestep_embedding(
    a: &Tensor,
    dimensions: usize,
    max_period: i32,
    cancel: &AtomicBool,
) -> Result<Tensor> {
    check_cancel(cancel)?;
    if dimensions > i32::MAX as usize {
        return Err(TensorError::Parameters("timestep dimensions exceed I32"));
    }
    if a.dtype() != DType::F32 || a.desc().nb[0] != 4 {
        return Err(TensorError::Layout(
            "TIMESTEP_EMBEDDING requires flat F32 source values",
        ));
    }
    let rows = a.shape()[0];
    let shape = [dimensions, rows, 1, 1];
    let mut output = zeros(TensorDesc::contiguous(DType::F32, shape)?.elements()?)?;
    let half = dimensions / 2;
    if half != 0 && rows != 0 {
        let prefix = a.view(TensorDesc::contiguous(DType::F32, [rows, 1, 1, 1])?, 0)?;
        for (row, timestep) in prefix.to_f32()?.into_iter().enumerate() {
            check_cancel(cancel)?;
            for j in 0..half {
                let frequency = (-(max_period as f32).ln() * j as f32 / half as f32).exp();
                let angle = timestep * frequency;
                output[row * dimensions + j] = angle.cos();
                output[row * dimensions + j + half] = angle.sin();
            }
        }
    }
    Tensor::from_f32(shape, &output)
}

/// The actual normalized Walsh-Hadamard transform selected by MUL_MAT hint 1.
///
/// The frozen path ignores the left matrix's values. Each RHS row is read as a
/// flat F32/F16 prefix regardless of its advertised inner stride; outer strides
/// remain significant. All scalar butterfly passes preserve the native order.
pub fn hadamard_rows(rhs: &Tensor, cancel: &AtomicBool) -> Result<Tensor> {
    check_cancel(cancel)?;
    if !matches!(rhs.dtype(), DType::F32 | DType::F16) {
        return Err(TensorError::Unsupported(
            "Hadamard matrix hint requires F32 or F16 RHS rows",
        ));
    }
    let shape = rhs.shape();
    if (1..4)
        .any(|axis| shape[axis] > 1 && !rhs.desc().nb[axis].is_multiple_of(rhs.dtype().type_size()))
    {
        return Err(TensorError::Layout(
            "Hadamard RHS active outer strides require scalar alignment",
        ));
    }
    let n = shape[0];
    if !n.is_power_of_two() {
        return Err(TensorError::Shape(
            "Hadamard matrix hint requires a positive power-of-two width",
        ));
    }
    let mut desc = *rhs.desc();
    desc.nb[0] = rhs.dtype().type_size();
    let mut output = rhs.view(desc, 0)?.to_f32()?;
    let scale = 1.0_f32 / (n as f32).sqrt();
    for row in output.chunks_exact_mut(n) {
        check_cancel(cancel)?;
        for value in row.iter_mut() {
            *value *= scale;
        }
        let mut len = 1;
        while len < n {
            check_cancel(cancel)?;
            for block in row.chunks_exact_mut(2 * len) {
                for j in 0..len {
                    let u = block[j];
                    let v = block[len + j];
                    // Preserve the qualified scalar C profile/type-specific
                    // NaN priorities below. Rust's arithmetic does not promise
                    // the same payload selection for these two expressions.
                    block[j] = hadamard_sum(rhs.dtype(), u, v);
                    block[len + j] = hadamard_difference(u, v);
                }
            }
            len *= 2;
        }
    }
    Tensor::from_f32(shape, &output)
}

// Captured x86-64 MSVC/GNU scalar FWHT profile. Keep ordinary finite and
// infinity arithmetic unchanged; only choose and quiet an existing NaN.
fn hadamard_sum(dtype: DType, u: f32, v: f32) -> f32 {
    // The GNU F16 template uses the left operand as ADD's instruction
    // destination; GNU F32 and both MSVC templates use the right operand.
    let left_first = dtype == DType::F16
        && cfg!(all(
            target_arch = "x86_64",
            target_os = "linux",
            target_env = "gnu"
        ));
    let (first, second) = if left_first { (u, v) } else { (v, u) };
    if first.is_nan() {
        f32::from_bits(first.to_bits() | 0x0040_0000)
    } else if second.is_nan() {
        f32::from_bits(second.to_bits() | 0x0040_0000)
    } else {
        u + v
    }
}

fn hadamard_difference(u: f32, v: f32) -> f32 {
    if u.is_nan() {
        f32::from_bits(u.to_bits() | 0x0040_0000)
    } else if v.is_nan() {
        f32::from_bits(v.to_bits() | 0x0040_0000)
    } else {
        u - v
    }
}
