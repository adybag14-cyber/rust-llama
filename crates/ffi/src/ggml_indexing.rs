//! Frozen argsort, full-sort views, partial top-k and top-k mask constructors.
//!
//! Sorting uses the existing Rust GNU/MSVC native-order algorithms. The C CPU
//! kernels flatten rows through nb[1]; mask execution instead uses all public
//! strides and observes earlier writes in canonical graph shadow storage.

use crate::ggml_context::GgmlContext;
use crate::ggml_memory::{GraphMemory, MAX_GRAPH_BYTES, descriptor, zeros};
use crate::{GgmlTensor, Result, ffi, reference, reference_mut};
use llama_tensor::{DType, Op, OpCode, SequenceCopy, SequenceCopyKind, SortOrder, TensorDesc};
use std::cmp::Ordering;
use std::ptr;

/// # Safety
/// Context and descriptor are live and exclusive for construction.
unsafe fn argsort(
    context: *mut GgmlContext,
    source: *mut GgmlTensor,
    order: i32,
) -> Result<*mut GgmlTensor> {
    let input = unsafe { reference(source)? };
    if input.ne[0] > i64::from(i32::MAX) {
        return Err("ARGSORT source row exceeds INT32_MAX".into());
    }
    let mut metadata = GgmlTensor {
        type_: DType::I32.id() as i32,
        ne: input.ne,
        ..GgmlTensor::default()
    };
    let output = unsafe { reference_mut(context)?.tensor_metadata_duplicate(&mut metadata)? };
    let value = unsafe { reference_mut(output)? };
    value.op = OpCode::ARGSORT.id() as i32;
    // Construction retains every enum word. Nonempty execution checks it.
    value.op_params[0] = order;
    value.src[0] = source;
    Ok(output)
}

ffi!(
    ggml_argsort(context: *mut GgmlContext, source: *mut GgmlTensor, order: i32) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { argsort(context, source, order) } }
);

ffi!(
    ggml_argsort_top_k(
        context: *mut GgmlContext,
        source: *mut GgmlTensor,
        k: i32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        if unsafe { reference(source)? }.ne[0] < i64::from(k) {
            return Err("ARGSORT_TOP_K count exceeds the source row".into());
        }
        // The original allocates and keeps a full descending sort, then adds a
        // separate strided VIEW. Its ties and storage differ from partial TOP_K.
        let sorted = unsafe { argsort(context, source, 1)? };
        let full = unsafe { *reference(sorted)? };
        unsafe {
            reference_mut(context)?.tensor_metadata_strided_view(
                sorted,
                [i64::from(k), full.ne[1], full.ne[2], full.ne[3]],
                full.nb,
                0,
            )
        }
    }
);

ffi!(
    ggml_top_k(context: *mut GgmlContext, source: *mut GgmlTensor, k: i32) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let input = unsafe { reference(source)? };
        if input.ne[0] < i64::from(k) {
            return Err("TOP_K count exceeds the source row".into());
        }
        let mut metadata = GgmlTensor {
            type_: DType::I32.id() as i32,
            ne: [i64::from(k), input.ne[1], input.ne[2], input.ne[3]],
            ..GgmlTensor::default()
        };
        let output = unsafe { reference_mut(context)?.tensor_metadata_duplicate(&mut metadata)? };
        let value = unsafe { reference_mut(output)? };
        value.op = OpCode::TOP_K.id() as i32;
        value.src[0] = source;
        Ok(output)
    }
);

/// Read only the exact metadata used by the frozen mask constructor. In
/// particular, absent score/blocks/extra slots retain their public positions.
/// # Safety
/// Every non-null pointer addresses a live descriptor.
unsafe fn mask_metadata(
    mask: *mut GgmlTensor,
    top: *mut GgmlTensor,
    score: *mut GgmlTensor,
    blocks: *mut GgmlTensor,
    extra: *mut GgmlTensor,
) -> Result<[i64; 4]> {
    let mask = unsafe { reference(mask)? };
    let top = unsafe { reference(top)? };
    if !matches!(mask.type_, 0 | 1) || mask.nb[0] != if mask.type_ == 1 { 2 } else { 4 } {
        return Err("TOP_K_MASK requires F16/F32 mask rows with their scalar stride".into());
    }
    if top.type_ != DType::I32.id() as i32 {
        return Err("TOP_K_MASK indices must be I32".into());
    }
    for axis in 1..4 {
        // Source modulo zero and INT64_MIN/-1 are undefined, never an implied
        // successful metadata domain. checked_rem covers both before allocation.
        if top.ne[axis].checked_rem(mask.ne[axis]) != Some(0) {
            return Err(
                "TOP_K_MASK mask batches must divide index batches without undefined remainder"
                    .into(),
            );
        }
    }
    if !score.is_null() {
        let score = unsafe { reference(score)? };
        if score.type_ != 0 || score.ne[1..] != top.ne[1..] {
            return Err("TOP_K_MASK score must be F32 with index batch dimensions".into());
        }
    }
    if !blocks.is_null() {
        let blocks = unsafe { reference(blocks)? };
        if blocks.type_ != DType::I32.id() as i32
            || blocks.ne[2..] != [1, 1]
            || !score.is_null() && blocks.ne[1] != unsafe { reference(score)? }.ne[0]
        {
            return Err("TOP_K_MASK blocks must be a compatible I32 matrix".into());
        }
    }
    if !extra.is_null() {
        let extra = unsafe { reference(extra)? };
        if extra.type_ != DType::I32.id() as i32 || extra.ne[1..] != top.ne[1..] {
            return Err("TOP_K_MASK extra indices must be I32 with index batch dimensions".into());
        }
    }
    Ok([mask.ne[0], top.ne[1], top.ne[2], top.ne[3]])
}

ffi!(
    ggml_top_k_mask(
        context: *mut GgmlContext,
        mask: *mut GgmlTensor,
        top: *mut GgmlTensor,
        score: *mut GgmlTensor,
        blocks: *mut GgmlTensor,
        extra: *mut GgmlTensor,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let ne = unsafe { mask_metadata(mask, top, score, blocks, extra)? };
        let mut metadata = GgmlTensor {
            type_: unsafe { reference(mask)? }.type_,
            ne,
            ..GgmlTensor::default()
        };
        let output = unsafe { reference_mut(context)?.tensor_metadata_duplicate(&mut metadata)? };
        let value = unsafe { reference_mut(output)? };
        value.op = OpCode::TOP_K_MASK.id() as i32;
        value.src[..5].copy_from_slice(&[mask, top, score, blocks, extra]);
        Ok(output)
    }
);

fn logical_bound(desc: TensorDesc) -> Result<()> {
    let bytes = desc
        .elements()
        .map_err(|error| error.to_string())?
        .checked_mul(desc.dtype.type_size())
        .ok_or("indexing logical extent overflow")?;
    if bytes > MAX_GRAPH_BYTES {
        return Err("indexing logical payload exceeds the supported graph byte limit".into());
    }
    Ok(())
}

fn rows(desc: TensorDesc) -> Result<usize> {
    desc.ne[1]
        .checked_mul(desc.ne[2])
        .and_then(|n| n.checked_mul(desc.ne[3]))
        .ok_or_else(|| "indexing row count overflow".into())
}

fn flat_rows(desc: TensorDesc, width: usize) -> Result<()> {
    let rows = rows(desc)?;
    if rows > 1 && !desc.nb[1].is_multiple_of(4) {
        return Err("sort row stride would dereference unaligned four-byte values".into());
    }
    let end = rows
        .saturating_sub(1)
        .checked_mul(desc.nb[1])
        .and_then(|offset| width.checked_mul(4).and_then(|n| offset.checked_add(n)))
        .ok_or("sort flattened extent overflow")?;
    if end > desc.byte_span().map_err(|error| error.to_string())? {
        return Err("sort flattened rows exceed the admitted tensor storage".into());
    }
    Ok(())
}

fn aligned_scalar_layout(desc: TensorDesc) -> Result<()> {
    if !desc.ne.contains(&0)
        && (0..4).any(|axis| desc.ne[axis] > 1 && !desc.nb[axis].is_multiple_of(4))
    {
        return Err("TOP_K_MASK index/score stride would dereference an unaligned scalar".into());
    }
    Ok(())
}

/// # Safety
/// All descriptor source slots remain live; no payload is read here.
pub(crate) unsafe fn lower(tensor: &GgmlTensor) -> Result<Op> {
    let output = descriptor(tensor)?;
    logical_bound(output)?;
    if tensor.op == OpCode::TOP_K_MASK.id() as i32 {
        let shape = unsafe {
            mask_metadata(
                tensor.src[0],
                tensor.src[1],
                tensor.src[2],
                tensor.src[3],
                tensor.src[4],
            )?
        };
        let mask = unsafe { reference(tensor.src[0])? };
        if tensor.ne != shape
            || tensor.type_ != mask.type_
            || output.nb[0] != output.dtype.type_size()
        {
            return Err(
                "TOP_K_MASK output metadata differs from its mask and index batches".into(),
            );
        }
        let width = output.dtype.type_size();
        if (1..4).any(|axis| output.ne[axis] > 1 && output.nb[axis] % width != 0) {
            return Err("TOP_K_MASK fill would dereference an unaligned destination scalar".into());
        }
        for &source in &tensor.src[1..5] {
            if !source.is_null() {
                let desc = descriptor(unsafe { reference(source)? })?;
                logical_bound(desc)?;
                aligned_scalar_layout(desc)?;
            }
        }
        return Ok(Op::TopKMask {
            with_scores: !tensor.src[2].is_null(),
            with_blocks: !tensor.src[3].is_null(),
            with_extra: !tensor.src[4].is_null(),
        });
    }
    let input = descriptor(unsafe { reference(tensor.src[0])? })?;
    logical_bound(input)?;
    if input.dtype != DType::F32 || output.dtype != DType::I32 || output.nb[0] != 4 {
        return Err("nonempty frozen CPU sorting requires F32 input and I32 output with four-byte destination stride".into());
    }
    if input.ne[0] > i32::MAX as usize || output.ne[1..] != input.ne[1..] {
        return Err("sort source width must fit I32 and output batches must match".into());
    }
    flat_rows(input, input.ne[0])?;
    flat_rows(output, output.ne[0])?;
    if tensor.op == OpCode::ARGSORT.id() as i32 {
        if output.ne[0] != input.ne[0] {
            return Err("ARGSORT output width differs from its source".into());
        }
        let order = match tensor.op_params[0] {
            0 => SortOrder::Ascending,
            1 => SortOrder::Descending,
            _ => return Err("invalid sort order".into()),
        };
        Ok(Op::Argsort { order })
    } else if tensor.op == OpCode::TOP_K.id() as i32 {
        if output.ne[0] > input.ne[0] {
            return Err("TOP_K count exceeds the source row".into());
        }
        Ok(Op::TopK {
            count: output.ne[0],
        })
    } else {
        Err("unknown indexing operation".into())
    }
}

fn offset(desc: TensorDesc, at: [usize; 4]) -> Result<usize> {
    let mut result = 0usize;
    for (axis, coordinate) in at.into_iter().enumerate() {
        if coordinate >= desc.ne[axis] {
            return Err("TOP_K_MASK coordinate exceeds its source shape".into());
        }
        result = coordinate
            .checked_mul(desc.nb[axis])
            .and_then(|part| result.checked_add(part))
            .ok_or("TOP_K_MASK byte offset overflow")?;
    }
    Ok(result)
}

fn read_i32(
    memory: &GraphMemory,
    pointer: *mut GgmlTensor,
    desc: TensorDesc,
    at: [usize; 4],
) -> Result<i32> {
    Ok(i32::from_le_bytes(
        memory.read_live(pointer, offset(desc, at)?)?,
    ))
}

// Keep the source/destination row offsets and scalar layout explicit at both call sites.
#[allow(clippy::too_many_arguments)]
fn keep(
    memory: &mut GraphMemory,
    output: *mut GgmlTensor,
    mask: *mut GgmlTensor,
    source_row: usize,
    destination_row: usize,
    width: usize,
    count: usize,
    column: i32,
) -> Result<()> {
    let Ok(column) = usize::try_from(column) else {
        return Ok(());
    };
    if column >= count {
        return Ok(());
    }
    let column = column
        .checked_mul(width)
        .ok_or("TOP_K_MASK column byte overflow")?;
    memory.copy_live(
        output,
        mask,
        SequenceCopy {
            source: 0,
            source_offset: source_row
                .checked_add(column)
                .ok_or("TOP_K_MASK source extent overflow")?,
            destination_offset: destination_row
                .checked_add(column)
                .ok_or("TOP_K_MASK destination extent overflow")?,
            bytes: width,
            kind: SequenceCopyKind::Nonoverlapping,
        },
    )
}

/// Execute the frozen single-worker mask sequence. Filling a row precedes its
/// live index/score reads and every individually nonoverlapping memcpy. Earlier
/// rows and copied values remain visible through all canonical payload aliases.
/// # Safety
/// The graph's foreign descriptor and payload contracts remain in force.
pub(crate) unsafe fn execute_mask(
    memory: &mut GraphMemory,
    pointer: *mut GgmlTensor,
    tensor: &GgmlTensor,
) -> Result<()> {
    let output = descriptor(tensor)?;
    let mask = descriptor(unsafe { reference(tensor.src[0])? })?;
    let top = descriptor(unsafe { reference(tensor.src[1])? })?;
    let mut optional = [None; 3];
    for (slot, &source) in optional.iter_mut().zip(&tensor.src[2..5]) {
        if !source.is_null() {
            *slot = Some(descriptor(unsafe { reference(source)? })?);
        }
    }
    let [score, blocks, extra] = optional;
    let count = mask.ne[0];
    let width = output.dtype.type_size();
    let n_pick = blocks.map_or_else(|| score.map_or(count, |s| s.ne[0]), |b| b.ne[1]);
    let mut fill = zeros(
        count
            .checked_mul(width)
            .ok_or("TOP_K_MASK row extent overflow")?,
    )?;
    let ninf = if output.dtype == DType::F16 {
        [0x00, 0xfc, 0, 0]
    } else {
        f32::NEG_INFINITY.to_le_bytes()
    };
    for word in fill.chunks_exact_mut(width) {
        word.copy_from_slice(&ninf[..width]);
    }
    for row in 0..rows(output)? {
        let i1 = row % output.ne[1];
        let i2 = row / output.ne[1] % output.ne[2];
        let i3 = row / output.ne[1] / output.ne[2];
        let destination = offset(output, [0, i1, i2, i3])?;
        let source = offset(mask, [0, i1 % mask.ne[1], i2 % mask.ne[2], i3 % mask.ne[3]])?;
        memory.write_live(pointer, destination, &fill)?;
        for j in 0..top.ne[0] {
            let selected = read_i32(memory, tensor.src[1], top, [j, i1, i2, i3])?;
            let Ok(selected) = usize::try_from(selected) else {
                continue;
            };
            if selected >= n_pick {
                continue;
            }
            if let Some(score) = score {
                let value = f32::from_le_bytes(
                    memory.read_live(tensor.src[2], offset(score, [selected, i1, i2, i3])?)?,
                );
                // This exact ordered comparison rejects -infinity and NaNs,
                // but accepts +infinity and every finite score.
                if value.partial_cmp(&f32::NEG_INFINITY) != Some(Ordering::Greater) {
                    continue;
                }
            }
            if let Some(blocks) = blocks {
                for block in 0..blocks.ne[0] {
                    let column = read_i32(memory, tensor.src[3], blocks, [block, selected, 0, 0])?;
                    keep(
                        memory,
                        pointer,
                        tensor.src[0],
                        source,
                        destination,
                        width,
                        count,
                        column,
                    )?;
                }
            } else {
                keep(
                    memory,
                    pointer,
                    tensor.src[0],
                    source,
                    destination,
                    width,
                    count,
                    selected as i32,
                )?;
            }
        }
        if let Some(extra) = extra {
            for j in 0..extra.ne[0] {
                let column = read_i32(memory, tensor.src[4], extra, [j, i1, i2, i3])?;
                keep(
                    memory,
                    pointer,
                    tensor.src[0],
                    source,
                    destination,
                    width,
                    count,
                    column,
                )?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "ggml_indexing_tests.rs"]
mod tests;
