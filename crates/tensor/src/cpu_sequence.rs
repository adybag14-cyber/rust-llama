//! Frozen REPEAT/CONCAT storage copies and zero-input ARANGE arithmetic.
//!
//! Copies preserve scalar and packed words without floating conversion. Public
//! metadata may describe signed or wrapped geometry; executable Tensor values
//! retain the independent checked-layout and backing-span contract.

use crate::graph::check_cancel;
use crate::{DType, Op, Result, Tensor, TensorDesc, TensorError, reserved, zeros};
use std::sync::atomic::AtomicBool;

/// One original copy operation. Scalar REPEAT assignments may read bytes
/// written by an earlier assignment. Each CONCAT copy is a distinct memcpy;
/// its source and destination must be disjoint even when other copies alias.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SequenceCopyKind {
    Scalar,
    Nonoverlapping,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SequenceCopy {
    pub source: usize,
    pub source_offset: usize,
    pub destination_offset: usize,
    pub bytes: usize,
    pub kind: SequenceCopyKind,
}

/// A bounded-size description of the source kernel's copy order. The plan
/// stores no payload and allocates no per-element list. A caller executes each
/// copy against current shared storage before requesting the next one.
pub struct SequenceCopyPlan {
    sources: [TensorDesc; 2],
    destination: TensorDesc,
    axis: Option<usize>,
    logical_bytes: usize,
}

impl SequenceCopyPlan {
    pub fn new(op: &Op, sources: &[TensorDesc], destination: TensorDesc) -> Result<Self> {
        let axis = match op {
            Op::Repeat { shape } if *shape == destination.ne => None,
            Op::Repeat { .. } => return Err(TensorError::Shape("REPEAT output shape differs")),
            Op::Concat { axis } if *axis < 4 => Some(*axis),
            Op::Concat { .. } => {
                return Err(TensorError::Parameters("concat axis is outside 0..4"));
            }
            _ => {
                return Err(TensorError::Parameters(
                    "operation has no sequence copy plan",
                ));
            }
        };
        destination.validate()?;
        let expected_sources = if axis.is_some() { 2 } else { 1 };
        if sources.len() != expected_sources {
            return Err(TensorError::Parameters(
                "sequence copy source count differs",
            ));
        }
        let mut input = [destination; 2];
        input[..sources.len()].copy_from_slice(sources);
        let logical_bytes = if destination.ne.contains(&0) {
            0
        } else {
            destination
                .dtype
                .row_bytes(destination.ne[0])?
                .checked_mul(destination.ne[1])
                .and_then(|n| n.checked_mul(destination.ne[2]))
                .and_then(|n| n.checked_mul(destination.ne[3]))
                .ok_or(TensorError::Overflow)?
        };
        let plan = Self {
            sources: input,
            destination,
            axis,
            logical_bytes,
        };
        if destination.elements()? == 0 {
            return Ok(plan);
        }
        i64::try_from(destination.elements()?).map_err(|_| TensorError::Overflow)?;
        if destination.nb[0] != destination.dtype.type_size() {
            return Err(TensorError::Layout(
                "sequence output needs its native element/block stride",
            ));
        }
        for source in sources {
            source.validate()?;
            if source.dtype != destination.dtype {
                return Err(TensorError::Type {
                    expected: destination.dtype,
                    actual: source.dtype,
                });
            }
        }
        if let Some(axis) = axis {
            let a = sources[0];
            let b = sources[1];
            for dimension in 0..4 {
                let expected = if dimension == axis {
                    a.ne[dimension]
                        .checked_add(b.ne[dimension])
                        .ok_or(TensorError::Overflow)?
                } else {
                    if a.ne[dimension] != b.ne[dimension] {
                        return Err(TensorError::Shape("CONCAT input dimensions differ"));
                    }
                    a.ne[dimension]
                };
                if destination.ne[dimension] != expected {
                    return Err(TensorError::Shape("CONCAT output dimensions differ"));
                }
            }
            for source in sources {
                if source.dtype.block_size() > 1 && source.nb[0] != source.dtype.type_size() {
                    return Err(TensorError::Layout(
                        "frozen CPU CONCAT requires contiguous packed rows",
                    ));
                }
                if source.nb[0] != source.dtype.type_size()
                    && !matches!(source.dtype.type_size(), 1 | 2 | 4 | 8)
                {
                    return Err(TensorError::Unsupported(
                        "CONCAT has unsupported strided element size",
                    ));
                }
            }
        } else {
            let source = sources[0];
            if !matches!(
                source.dtype,
                DType::F16 | DType::BF16 | DType::I16 | DType::F32 | DType::I32
            ) {
                return Err(TensorError::Unsupported(
                    "frozen CPU REPEAT supports F16/BF16/I16/F32/I32",
                ));
            }
            if source.nb[0] != source.dtype.type_size() {
                return Err(TensorError::Layout(
                    "frozen CPU REPEAT requires contiguous scalar rows",
                ));
            }
            for (&extent, wanted) in source.ne.iter().zip(destination.ne) {
                if extent == 0 || !wanted.is_multiple_of(extent) {
                    return Err(TensorError::Shape(
                        "input does not tile the repeat output shape",
                    ));
                }
                if extent > i32::MAX as usize || wanted / extent > i32::MAX as usize {
                    return Err(TensorError::Unsupported(
                        "REPEAT exceeds the qualified frozen C int loop range",
                    ));
                }
            }
        }
        Ok(plan)
    }

    /// Total bytes copied, including repeated writes to aliased output rows.
    /// Foreign adapters use this separately from physical span for admission.
    pub fn logical_bytes(&self) -> usize {
        self.logical_bytes
    }

    pub fn visit<E>(
        &self,
        mut copy: impl FnMut(SequenceCopy) -> std::result::Result<(), E>,
    ) -> std::result::Result<(), E> {
        if self.logical_bytes == 0 {
            return Ok(());
        }
        if let Some(axis) = self.axis {
            self.visit_concat(axis, &mut copy)
        } else {
            let source = self.sources[0];
            let destination = self.destination;
            let width = source.dtype.type_size();
            // Flatten only the adjacent repeat/source pairs: each pair visits
            // destination coordinates increasingly, exactly i3/k3/i2/k2/i1/k1.
            for d3 in 0..destination.ne[3] {
                for d2 in 0..destination.ne[2] {
                    for d1 in 0..destination.ne[1] {
                        let source_row = (d3 % source.ne[3]) * source.nb[3]
                            + (d2 % source.ne[2]) * source.nb[2]
                            + (d1 % source.ne[1]) * source.nb[1];
                        let destination_row = d3 * destination.nb[3]
                            + d2 * destination.nb[2]
                            + d1 * destination.nb[1];
                        for d0 in 0..destination.ne[0] {
                            copy(SequenceCopy {
                                source: 0,
                                source_offset: source_row + (d0 % source.ne[0]) * width,
                                destination_offset: destination_row + d0 * width,
                                bytes: width,
                                kind: SequenceCopyKind::Scalar,
                            })?;
                        }
                    }
                }
            }
            Ok(())
        }
    }

    fn visit_concat<E>(
        &self,
        axis: usize,
        copy: &mut impl FnMut(SequenceCopy) -> std::result::Result<(), E>,
    ) -> std::result::Result<(), E> {
        let destination = self.destination;
        let left = self.sources[0];
        let rows = destination.ne[1] * destination.ne[2] * destination.ne[3];
        let left_row_bytes = left.ne[0] / left.dtype.block_size() * left.dtype.type_size();
        let mut row = 0;
        while row < rows {
            let at = [
                0,
                row % destination.ne[1],
                (row / destination.ne[1]) % destination.ne[2],
                row / (destination.ne[1] * destination.ne[2]),
            ];
            let mut count = (rows - row).min(destination.ne[1] - at[1]).min(32);
            if axis == 1 && at[1] < left.ne[1] {
                count = count.min(left.ne[1] - at[1]);
            }
            let destination_offset =
                at[1] * destination.nb[1] + at[2] * destination.nb[2] + at[3] * destination.nb[3];
            if axis == 0 || at[axis] < left.ne[axis] {
                self.visit_concat_rows(0, at, destination_offset, count, copy)?;
            }
            if axis == 0 || at[axis] >= left.ne[axis] {
                let mut right_at = at;
                // Frozen i[0] is never part of a row address. Avoid its
                // deliberately negative unused value when axis is zero.
                if axis != 0 {
                    right_at[axis] -= left.ne[axis];
                }
                self.visit_concat_rows(
                    1,
                    right_at,
                    destination_offset + if axis == 0 { left_row_bytes } else { 0 },
                    count,
                    copy,
                )?;
            }
            row += count;
        }
        Ok(())
    }

    fn visit_concat_rows<E>(
        &self,
        index: usize,
        at: [usize; 4],
        destination_offset: usize,
        count: usize,
        copy: &mut impl FnMut(SequenceCopy) -> std::result::Result<(), E>,
    ) -> std::result::Result<(), E> {
        let source = self.sources[index];
        if source.ne[0] == 0 {
            // A zero-byte row needs no address, even if unused strides are huge.
            return Ok(());
        }
        let source_offset = at[1] * source.nb[1] + at[2] * source.nb[2] + at[3] * source.nb[3];
        let width = source.dtype.type_size();
        if source.nb[0] == width {
            let bytes = source.ne[0] / source.dtype.block_size() * width;
            if bytes != 0 {
                for row in 0..count {
                    copy(SequenceCopy {
                        source: index,
                        source_offset: source_offset + row * source.nb[1],
                        destination_offset: destination_offset + row * self.destination.nb[1],
                        bytes,
                        kind: SequenceCopyKind::Nonoverlapping,
                    })?;
                }
            }
        } else {
            // This is element-first, then row, as in ggml_concat_copy_strided.
            // Row-first traversal changes observable overlapping destinations.
            for element in 0..source.ne[0] {
                for row in 0..count {
                    copy(SequenceCopy {
                        source: index,
                        source_offset: source_offset + row * source.nb[1] + element * source.nb[0],
                        destination_offset: destination_offset
                            + row * self.destination.nb[1]
                            + element * width,
                        bytes: width,
                        kind: SequenceCopyKind::Nonoverlapping,
                    })?;
                }
            }
        }
        Ok(())
    }
}

/// Compute the signed descriptor length from the frozen ARANGE expression.
///
/// `stop > start` is the constructor assertion. A nonfinite or out-of-i64
/// rounded quotient has an undefined C integer conversion and is rejected.
/// Negative lengths and a zero quotient remain valid metadata results; they
/// do not authorize a backing allocation or execution of negative geometry.
pub fn arange_steps(start: f32, stop: f32, step: f32) -> Result<i64> {
    let ordered = stop > start;
    if !ordered {
        return Err(TensorError::Parameters(
            "ARANGE construction requires stop > start",
        ));
    }
    arange_kernel_steps(start, stop, step)
}

/// Kernel count after constructor-only assertions have already run. Foreign
/// graph adapters use this before allocating a possibly mutated ARANGE result.
pub fn arange_kernel_steps(start: f32, stop: f32, step: f32) -> Result<i64> {
    let steps = ((stop - start) / step).ceil();
    const I64_LIMIT: f32 = 9_223_372_036_854_775_808.0;
    if !steps.is_finite() || steps < -I64_LIMIT || steps >= I64_LIMIT {
        return Err(TensorError::Overflow);
    }
    Ok(steps as i64)
}

pub(crate) fn evaluate(
    op: &Op,
    sources: &[&Tensor],
    cancel: &AtomicBool,
) -> Option<Result<Tensor>> {
    match op {
        Op::Repeat { shape } => Some(repeat(sources[0], *shape, cancel)),
        Op::Concat { axis } => Some(concat(sources[0], sources[1], *axis, cancel)),
        Op::Arange { start, stop, step } => Some(arange(*start, *stop, *step, cancel)),
        _ => None,
    }
}

fn coordinates(mut index: usize, shape: [usize; 4]) -> [usize; 4] {
    std::array::from_fn(|axis| {
        let coordinate = index % shape[axis];
        index /= shape[axis];
        coordinate
    })
}

fn flat(at: [usize; 4], shape: [usize; 4]) -> usize {
    at[0] + shape[0] * (at[1] + shape[1] * (at[2] + shape[2] * at[3]))
}

fn append_word(output: &mut Vec<u8>, source: &[u8], index: usize, width: usize) -> Result<()> {
    let offset = index.checked_mul(width).ok_or(TensorError::Overflow)?;
    let end = offset.checked_add(width).ok_or(TensorError::Overflow)?;
    output.extend_from_slice(source.get(offset..end).ok_or(TensorError::Bounds)?);
    Ok(())
}

fn repeat(source: &Tensor, shape: [usize; 4], cancel: &AtomicBool) -> Result<Tensor> {
    let dtype = source.dtype();
    let target = TensorDesc::contiguous(dtype, shape)?;
    // The frozen CPU dispatcher returns before type/stride/division checks
    // for an empty output. There is no data access or integer remainder here.
    if target.elements()? == 0 {
        return Tensor::from_bytes(target, Vec::new());
    }
    let input_shape = source.shape();
    if input_shape
        .iter()
        .zip(shape)
        .any(|(&a, b)| a == 0 || !b.is_multiple_of(a))
    {
        return Err(TensorError::Shape(
            "input does not tile the repeat output shape",
        ));
    }
    if !matches!(
        dtype,
        DType::F16 | DType::BF16 | DType::I16 | DType::F32 | DType::I32
    ) {
        return Err(TensorError::Unsupported(
            "frozen CPU REPEAT supports F16/BF16/I16/F32/I32",
        ));
    }
    let width = dtype.type_size();
    if source.desc().nb[0] != width {
        return Err(TensorError::Layout(
            "frozen CPU REPEAT requires contiguous scalar rows",
        ));
    }
    if input_shape
        .iter()
        .zip(shape)
        .any(|(&a, b)| a > i32::MAX as usize || b / a > i32::MAX as usize)
    {
        return Err(TensorError::Unsupported(
            "REPEAT exceeds the qualified frozen C int loop range",
        ));
    }
    check_cancel(cancel)?;
    let input = source.to_bytes()?;
    let mut output = reserved(target.byte_span()?)?;
    for index in 0..target.elements()? {
        if index % 4096 == 0 {
            check_cancel(cancel)?;
        }
        let at = coordinates(index, shape);
        let from = std::array::from_fn(|axis| at[axis] % input_shape[axis]);
        append_word(&mut output, &input, flat(from, input_shape), width)?;
    }
    Tensor::from_bytes(target, output)
}

fn concat(a: &Tensor, b: &Tensor, axis: usize, cancel: &AtomicBool) -> Result<Tensor> {
    if axis >= 4 {
        return Err(TensorError::Parameters("concat axis is outside 0..4"));
    }
    if a.dtype() != b.dtype() {
        return Err(TensorError::Type {
            expected: a.dtype(),
            actual: b.dtype(),
        });
    }
    let an = a.shape();
    let bn = b.shape();
    for dimension in 0..4 {
        if dimension != axis && an[dimension] != bn[dimension] {
            return Err(TensorError::Shape("concat dimensions do not match"));
        }
    }
    let mut shape = an;
    shape[axis] = an[axis]
        .checked_add(bn[axis])
        .ok_or(TensorError::Overflow)?;
    let dtype = a.dtype();
    let target = TensorDesc::contiguous(dtype, shape)?;
    if target.elements()? == 0 {
        return Tensor::from_bytes(target, Vec::new());
    }
    let width = dtype.type_size();
    let block = dtype.block_size();
    if block > 1 && (a.desc().nb[0] != width || b.desc().nb[0] != width) {
        return Err(TensorError::Layout(
            "frozen CPU CONCAT requires contiguous packed rows",
        ));
    }
    // Every admitted Tensor already has complete axis-0 blocks and bounded
    // physical accesses. Copying block coordinates is equivalent to the C
    // row memcpy for packed types and the C element copy for scalar types.
    check_cancel(cancel)?;
    let left = a.to_bytes()?;
    let right = b.to_bytes()?;
    let left_shape = [an[0] / block, an[1], an[2], an[3]];
    let right_shape = [bn[0] / block, bn[1], bn[2], bn[3]];
    let block_shape = [shape[0] / block, shape[1], shape[2], shape[3]];
    let blocks = target.elements()? / block;
    let mut output = reserved(target.byte_span()?)?;
    for index in 0..blocks {
        if index % 4096 == 0 {
            check_cancel(cancel)?;
        }
        let mut at = coordinates(index, block_shape);
        if at[axis] < left_shape[axis] {
            append_word(&mut output, &left, flat(at, left_shape), width)?;
        } else {
            at[axis] -= left_shape[axis];
            append_word(&mut output, &right, flat(at, right_shape), width)?;
        }
    }
    Tensor::from_bytes(target, output)
}

fn arange(start: f32, stop: f32, step: f32, cancel: &AtomicBool) -> Result<Tensor> {
    // The constructor asserts stop > start; the frozen CPU kernel only
    // recomputes the signed count from the raw parameter words. Preserve that
    // separation when a caller later changes an existing node's parameters.
    let count = usize::try_from(arange_kernel_steps(start, stop, step)?)
        .map_err(|_| TensorError::Unsupported("negative ARANGE metadata is not executable"))?;
    let shape = [count, 1, 1, 1];
    let descriptor = TensorDesc::contiguous(DType::F32, shape)?;
    descriptor.byte_span()?;
    let mut output = zeros(count)?;
    for (index, value) in output.iter_mut().enumerate() {
        if index % 4096 == 0 {
            check_cancel(cancel)?;
        }
        // The frozen C expression converts its signed i64 index to float,
        // multiplies by step, then adds start. No accumulated-step recurrence.
        *value = start + step * index as f32;
    }
    Tensor::from_f32(shape, &output)
}
