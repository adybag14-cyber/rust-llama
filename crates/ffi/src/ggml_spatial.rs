//! Frozen padding, roll and triangular-mask construction and CPU admission.
//! Constructors copy only the metadata read by ggml.c. Nonempty execution is
//! F32, as in the frozen CPU dispatcher; empty output skips the kernel first.

use crate::ggml_context::GgmlContext;
use crate::ggml_layout::contiguous;
use crate::ggml_memory::{GraphMemory, descriptor};
use crate::{GgmlTensor, Result, ffi, reference, reference_mut};
use llama_tensor::{DType, Op, OpCode, SequenceCopy, SequenceCopyKind, TensorDesc, Triangle};
use std::ptr;

fn padded_shape(ne: [i64; 4], left: [i32; 4], right: [i32; 4]) -> Result<[i64; 4]> {
    let mut result = ne;
    for axis in 0..4 {
        result[axis] = ne[axis]
            .checked_add(i64::from(left[axis]))
            .and_then(|n| n.checked_add(i64::from(right[axis])))
            .ok_or("PAD construction has undefined signed extent overflow")?;
    }
    Ok(result)
}

/// # Safety
/// The context/source descriptor are live and exclusive for construction.
unsafe fn padding(
    context: *mut GgmlContext,
    a: *mut GgmlTensor,
    left: [i32; 4],
    right: [i32; 4],
    circular: bool,
) -> Result<*mut GgmlTensor> {
    let source = unsafe { reference(a)? };
    let mut metadata = GgmlTensor {
        type_: source.type_,
        ne: padded_shape(source.ne, left, right)?,
        ..GgmlTensor::default()
    };
    let pointer = unsafe { reference_mut(context)?.tensor_metadata_duplicate(&mut metadata)? };
    let tensor = unsafe { reference_mut(pointer)? };
    for axis in 0..4 {
        tensor.op_params[2 * axis] = left[axis];
        tensor.op_params[2 * axis + 1] = right[axis];
    }
    tensor.op_params[8] = i32::from(circular);
    tensor.op = OpCode::PAD.id() as i32;
    tensor.src[0] = a;
    Ok(pointer)
}

ffi!(
    ggml_pad(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        p0: i32,
        p1: i32,
        p2: i32,
        p3: i32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { padding(context, a, [0; 4], [p0, p1, p2, p3], false) } }
);
ffi!(
    ggml_pad_circular(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        p0: i32,
        p1: i32,
        p2: i32,
        p3: i32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { padding(context, a, [0; 4], [p0, p1, p2, p3], true) } }
);
ffi!(
    ggml_pad_ext(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        lp0: i32,
        rp0: i32,
        lp1: i32,
        rp1: i32,
        lp2: i32,
        rp2: i32,
        lp3: i32,
        rp3: i32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        unsafe {
            padding(
                context,
                a,
                [lp0, lp1, lp2, lp3],
                [rp0, rp1, rp2, rp3],
                false,
            )
        }
    }
);
ffi!(
    ggml_pad_ext_circular(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        lp0: i32,
        rp0: i32,
        lp1: i32,
        rp1: i32,
        lp2: i32,
        rp2: i32,
        lp3: i32,
        rp3: i32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { padding(context, a, [lp0, lp1, lp2, lp3], [rp0, rp1, rp2, rp3], true) } }
);

ffi!(
    ggml_pad_reflect_1d(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        left: i32,
        right: i32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let source = unsafe { reference(a)? };
        if left < 0
            || right < 0
            || i64::from(left) >= source.ne[0]
            || i64::from(right) >= source.ne[0]
        {
            return Err(
                "reflection padding must be nonnegative and smaller than the source row".into(),
            );
        }
        if !contiguous(source, 0, 4)? || source.type_ != 0 {
            return Err("reflection padding construction requires contiguous F32 input".into());
        }
        let mut metadata = GgmlTensor {
            type_: source.type_,
            ne: padded_shape(source.ne, [left, 0, 0, 0], [right, 0, 0, 0])?,
            ..GgmlTensor::default()
        };
        let pointer = unsafe { reference_mut(context)?.tensor_metadata_duplicate(&mut metadata)? };
        let tensor = unsafe { reference_mut(pointer)? };
        tensor.op_params[..2].copy_from_slice(&[left, right]);
        tensor.op = OpCode::PAD_REFLECT_1D.id() as i32;
        tensor.src[0] = a;
        Ok(pointer)
    }
);

ffi!(
    ggml_roll(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        shift0: i32,
        shift1: i32,
        shift2: i32,
        shift3: i32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let source = unsafe { reference(a)? };
        if source.nb[0] != crate::ggml_metadata::type_layout(source.type_)?.0 {
            return Err("ROLL construction requires the native element/block stride".into());
        }
        let shifts = [shift0, shift1, shift2, shift3];
        for (axis, &shift) in shifts.iter().enumerate() {
            let lower = source.ne[axis]
                .checked_neg()
                .ok_or("ROLL has undefined signed negation overflow")?;
            if i64::from(shift) <= lower || i64::from(shift) >= source.ne[axis] {
                return Err("ROLL shifts must lie strictly inside each signed axis length".into());
            }
        }
        let pointer = unsafe { reference_mut(context)?.tensor_metadata_duplicate(a)? };
        let tensor = unsafe { reference_mut(pointer)? };
        tensor.op_params[..4].copy_from_slice(&shifts);
        tensor.op = OpCode::ROLL.id() as i32;
        tensor.src[0] = a;
        Ok(pointer)
    }
);

ffi!(
    ggml_tri(context: *mut GgmlContext, a: *mut GgmlTensor, kind: i32) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let source = unsafe { reference(a)? };
        if source.type_ != 0 || !contiguous(source, 0, 4)? || source.ne[0] != source.ne[1] {
            return Err("TRI construction requires contiguous square F32 matrices".into());
        }
        let pointer = unsafe { reference_mut(context)?.tensor_metadata_duplicate(a)? };
        let tensor = unsafe { reference_mut(pointer)? };
        // The source retains every enum word here; its CPU kernel checks validity.
        tensor.op_params[0] = kind;
        tensor.op = OpCode::TRI.id() as i32;
        tensor.src[0] = a;
        Ok(pointer)
    }
);

/// # Safety
/// Source metadata remains live for the call. No payload is read here.
pub(crate) unsafe fn lower(tensor: &GgmlTensor) -> Result<Op> {
    let source = unsafe { reference(tensor.src[0])? };
    let input = descriptor(source)?;
    let output = descriptor(tensor)?;
    if input.dtype != DType::F32 || output.dtype != DType::F32 {
        return Err("nonempty frozen CPU padding/roll/TRI execution requires F32".into());
    }
    if output.nb[0] != 4 {
        return Err("frozen CPU padding/roll/TRI output requires a four-byte scalar stride".into());
    }
    for layout in [input, output] {
        let bytes = layout
            .elements()
            .map_err(|error| error.to_string())?
            .checked_mul(4)
            .ok_or("spatial logical byte count overflow")?;
        if bytes > crate::ggml_memory::MAX_GRAPH_BYTES {
            return Err("spatial logical payload exceeds the supported graph byte limit".into());
        }
    }
    if [OpCode::PAD_REFLECT_1D, OpCode::TRI]
        .iter()
        .any(|code| tensor.op == code.id() as i32)
        && (1..4).any(|axis| output.ne[axis] > 1 && output.nb[axis] % 4 != 0)
    {
        return Err("reflection/TRI would dereference an unaligned destination float".into());
    }
    let p = tensor.op_params;
    let op = if tensor.op == OpCode::PAD.id() as i32 {
        let left = [p[0], p[2], p[4], p[6]];
        let right = [p[1], p[3], p[5], p[7]];
        if padded_shape(source.ne, left, right)? != tensor.ne {
            return Err("PAD output shape differs from its signed padding parameters".into());
        }
        // PAD writes row*ne0 into a flat destination, ignoring nb1/2/3.
        // GraphMemory::store_contiguous follows those exact addresses.
        let bytes = output
            .elements()
            .map_err(|error| error.to_string())?
            .checked_mul(4)
            .ok_or("PAD output byte count overflow")?;
        if bytes > crate::ggml_memory::MAX_GRAPH_BYTES
            || bytes > output.byte_span().map_err(|error| error.to_string())?
        {
            return Err("flat PAD output exceeds its supported storage".into());
        }
        let circular = p[8] != 0;
        if circular
            && (0..4).any(|axis| {
                let size = input.ne[axis] as i128;
                let first = size - left[axis] as i128;
                size == 0 || (size > 1 && first < 0 && (output.ne[axis] != 1 || first % size != 0))
            })
        {
            return Err("circular PAD would divide by zero or read a negative source index".into());
        }
        Op::Pad {
            left,
            right,
            circular,
        }
    } else if tensor.op == OpCode::PAD_REFLECT_1D.id() as i32 {
        if !contiguous(source, 0, 4)? {
            return Err("reflection padding requires contiguous input".into());
        }
        let left = usize::try_from(p[0]).map_err(|_| "negative reflection padding")?;
        let right = usize::try_from(p[1]).map_err(|_| "negative reflection padding")?;
        if left >= input.ne[0]
            || right >= input.ne[0]
            || padded_shape(source.ne, [p[0], 0, 0, 0], [p[1], 0, 0, 0])? != tensor.ne
        {
            return Err("reflection padding geometry is invalid".into());
        }
        Op::PadReflect1d { left, right }
    } else if tensor.op == OpCode::ROLL.id() as i32 {
        if input.nb[0] != 4 || source.ne != tensor.ne {
            return Err(
                "ROLL requires native input scalar stride and equal input/output shapes".into(),
            );
        }
        if (0..4)
            .any(|axis| input.ne[axis] == 0 || (p[axis] as i128).abs() >= input.ne[axis] as i128)
        {
            return Err("ROLL shifts must lie strictly inside each signed axis length".into());
        }
        Op::Roll {
            shifts: [p[0], p[1], p[2], p[3]],
        }
    } else if tensor.op == OpCode::TRI.id() as i32 {
        if !contiguous(source, 0, 4)? || source.ne != tensor.ne || input.ne[0] != input.ne[1] {
            return Err("TRI requires contiguous equal square input/output matrices".into());
        }
        Op::Tri {
            triangle: match p[0] {
                0 => Triangle::UpperDiagonal,
                1 => Triangle::Upper,
                2 => Triangle::LowerDiagonal,
                3 => Triangle::Lower,
                _ => return Err("invalid TRI type".into()),
            },
        }
    } else {
        return Err("not a padding/roll/TRI operation".into());
    };
    Ok(op)
}

fn byte_offset(layout: TensorDesc, coordinates: [usize; 4]) -> Result<usize> {
    let mut offset = 0usize;
    for (coordinate, stride) in coordinates.into_iter().zip(layout.nb) {
        offset = coordinate
            .checked_mul(stride)
            .and_then(|n| offset.checked_add(n))
            .ok_or("spatial source byte offset overflow")?;
    }
    Ok(offset)
}

fn scalar(
    memory: &mut GraphMemory,
    destination: *mut GgmlTensor,
    source: *mut GgmlTensor,
    to: usize,
    from: usize,
) -> Result<()> {
    memory.copy_live(
        destination,
        source,
        SequenceCopy {
            source: 0,
            source_offset: from,
            destination_offset: to,
            bytes: 4,
            kind: SequenceCopyKind::Scalar,
        },
    )
}

/// Execute the frozen one-worker copy order when scalar aliases are observable,
/// or ROLL rounds an odd row-byte offset down to a float index. Normal disjoint
/// layouts continue through the existing immutable tensor kernels.
/// # Safety
/// Descriptors remain live; GraphMemory owns and validates all payload accesses.
pub(crate) unsafe fn execute_live_if_needed(
    memory: &mut GraphMemory,
    pointer: *mut GgmlTensor,
    tensor: &GgmlTensor,
    op: &Op,
) -> Result<bool> {
    let source = tensor.src[0];
    let input = descriptor(unsafe { reference(source)? })?;
    let output = descriptor(tensor)?;
    let rounded_rows = matches!(op, Op::Roll { .. })
        && (1..4).any(|axis| {
            (input.ne[axis] > 1 && input.nb[axis] % 4 != 0)
                || (output.ne[axis] > 1 && output.nb[axis] % 4 != 0)
        });
    if !rounded_rows && memory.overlap_offset(pointer, source)?.is_none() {
        return Ok(false);
    }
    match op {
        Op::Pad {
            left,
            right,
            circular,
        } => {
            let row_words = output.ne[0];
            let rows = output.ne[1]
                .checked_mul(output.ne[2])
                .and_then(|n| n.checked_mul(output.ne[3]))
                .ok_or("PAD row count overflow")?;
            for row in 0..rows {
                let at = [
                    0,
                    row % output.ne[1],
                    (row / output.ne[1]) % output.ne[2],
                    row / (output.ne[1] * output.ne[2]),
                ];
                let to = row * row_words * 4;
                if *circular {
                    for i0 in 0..row_words {
                        let mut from = [0; 4];
                        for axis in 0..4 {
                            let coordinate = if axis == 0 { i0 } else { at[axis] };
                            // lower() admitted exactly the nonnegative C remainder domain.
                            from[axis] = ((coordinate as i128 - left[axis] as i128
                                + input.ne[axis] as i128)
                                % input.ne[axis] as i128)
                                as usize;
                        }
                        scalar(
                            memory,
                            pointer,
                            source,
                            to + i0 * 4,
                            byte_offset(input, from)?,
                        )?;
                    }
                } else {
                    let interior = (1..4).all(|axis| {
                        let coordinate = at[axis] as i128 - left[axis] as i128;
                        coordinate >= 0 && coordinate < input.ne[axis] as i128
                    });
                    if !interior {
                        memory.clear_live(pointer, to, row_words * 4)?;
                        continue;
                    }
                    let mut from = [0; 4];
                    for axis in 1..4 {
                        from[axis] = (at[axis] as i128 - left[axis] as i128) as usize;
                    }
                    let source_row = byte_offset(input, from)?;
                    if input.nb[0] == 4 && left[0] >= 0 && right[0] >= 0 {
                        let leading = left[0] as usize * 4;
                        let bytes = input.ne[0] * 4;
                        memory.clear_live(pointer, to, leading)?;
                        memory.copy_live(
                            pointer,
                            source,
                            SequenceCopy {
                                source: 0,
                                source_offset: source_row,
                                destination_offset: to + leading,
                                bytes,
                                kind: SequenceCopyKind::Nonoverlapping,
                            },
                        )?;
                        memory.clear_live(pointer, to + leading + bytes, right[0] as usize * 4)?;
                    } else {
                        for i0 in 0..row_words {
                            let coordinate = i0 as i128 - left[0] as i128;
                            if coordinate >= 0 && coordinate < input.ne[0] as i128 {
                                from[0] = coordinate as usize;
                                scalar(
                                    memory,
                                    pointer,
                                    source,
                                    to + i0 * 4,
                                    byte_offset(input, from)?,
                                )?;
                            } else {
                                memory.clear_live(pointer, to + i0 * 4, 4)?;
                            }
                        }
                    }
                }
            }
        }
        Op::PadReflect1d { left, right } => {
            for i3 in 0..output.ne[3] {
                for i2 in 0..output.ne[2] {
                    for i1 in 0..output.ne[1] {
                        let from = byte_offset(input, [0, i1, i2, i3])?;
                        let to = byte_offset(output, [0, i1, i2, i3])?;
                        // ggml_vec_cpy_f32 is a forward scalar loop, not memcpy.
                        for i0 in 0..input.ne[0] {
                            scalar(memory, pointer, source, to + (left + i0) * 4, from + i0 * 4)?;
                        }
                        for i0 in 1..=*left {
                            scalar(
                                memory,
                                pointer,
                                pointer,
                                to + (left - i0) * 4,
                                to + (left + i0) * 4,
                            )?;
                        }
                        let edge = left + input.ne[0] - 1;
                        for i0 in 1..=*right {
                            scalar(
                                memory,
                                pointer,
                                pointer,
                                to + (edge + i0) * 4,
                                to + (edge - i0) * 4,
                            )?;
                        }
                    }
                }
            }
        }
        Op::Roll { shifts } => {
            for i3 in 0..output.ne[3] {
                for i2 in 0..output.ne[2] {
                    for i1 in 0..output.ne[1] {
                        let at = [0, i1, i2, i3];
                        let mut from = [0; 4];
                        for axis in 1..4 {
                            from[axis] = (at[axis] as i128 - shifts[axis] as i128)
                                .rem_euclid(input.ne[axis] as i128)
                                as usize;
                        }
                        // The C kernel divides the complete row byte offset by sizeof(float).
                        let source_row = byte_offset(input, from)? / 4 * 4;
                        let to = byte_offset(output, at)? / 4 * 4;
                        let start = (-(shifts[0] as i128)).rem_euclid(input.ne[0] as i128) as usize;
                        let count = input.ne[0] - start;
                        for i0 in 0..count {
                            scalar(
                                memory,
                                pointer,
                                source,
                                to + i0 * 4,
                                source_row + (start + i0) * 4,
                            )?;
                        }
                        for i0 in 0..start {
                            scalar(
                                memory,
                                pointer,
                                source,
                                to + (count + i0) * 4,
                                source_row + i0 * 4,
                            )?;
                        }
                    }
                }
            }
        }
        Op::Tri { triangle } => {
            for i3 in 0..output.ne[3] {
                for i2 in 0..output.ne[2] {
                    for i1 in 0..output.ne[1] {
                        let from = byte_offset(input, [0, i1, i2, i3])?;
                        let to = byte_offset(output, [0, i1, i2, i3])?;
                        for i0 in 0..output.ne[0] {
                            let keep = match triangle {
                                Triangle::UpperDiagonal => i0 >= i1,
                                Triangle::Upper => i0 > i1,
                                Triangle::LowerDiagonal => i0 <= i1,
                                Triangle::Lower => i0 < i1,
                            };
                            if keep {
                                scalar(memory, pointer, source, to + i0 * 4, from + i0 * 4)?;
                            } else {
                                memory.clear_live(pointer, to + i0 * 4, 4)?;
                            }
                        }
                    }
                }
            }
        }
        _ => return Err("operation has no spatial live-copy plan".into()),
    }
    Ok(true)
}

#[cfg(test)]
#[path = "ggml_spatial_tests.rs"]
mod tests;
