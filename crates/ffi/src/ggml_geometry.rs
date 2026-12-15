//! Public tensor geometry queries, independent of payload execution and storage.
//!
//! Dimension products follow the frozen signed expression order and reject
//! source-undefined overflow. Byte queries preserve defined size_t wrapping;
//! allocation helpers retain their separate, stricter storage requirements.

use crate::{GgmlTensor, Result, ffi, reference};
use llama_quant::DType;

pub(crate) fn dtype(value: i32) -> Result<DType> {
    // Public GGML geometry uses the frozen numeric table, not the supplemental Rust registry.
    crate::ggml_metadata::type_layout(value)?;
    DType::from_id(u32::try_from(value).map_err(|_| "negative GGML tensor type")?)
        .map_err(|error| error.to_string())
}

const MEM_ALIGN: usize = if cfg!(target_pointer_width = "32") {
    4
} else if cfg!(target_os = "emscripten") {
    8
} else {
    16
};

pub(crate) fn elements(ne: &[i64]) -> Result<i64> {
    ne.iter().try_fold(1_i64, |count, &extent| {
        count
            .checked_mul(extent)
            .ok_or_else(|| "GGML dimension product exceeds INT64 range".into())
    })
}

pub(crate) fn bytes(tensor: &GgmlTensor) -> Result<usize> {
    // The source returns before consulting the type or strides for any empty
    // dimension, including a negative dimension in a caller-owned descriptor.
    if tensor.ne.iter().any(|&extent| extent <= 0) {
        return Ok(0);
    }
    let kind = dtype(tensor.dtype)?;
    let (mut size, first) = if kind.block_size() == 1 {
        (kind.type_size(), 0)
    } else {
        let row = if usize::BITS >= 64 {
            (tensor.ne[0] as usize).wrapping_mul(tensor.nb[0]) / kind.block_size()
        } else {
            // On a 32-bit ABI, int64_t can represent size_t, so the original
            // multiplication and division take place in signed 64-bit space.
            let product = tensor.ne[0]
                .checked_mul(tensor.nb[0] as i64)
                .ok_or("GGML packed byte span has undefined signed overflow")?;
            (product / kind.block_size() as i64) as usize
        };
        (row, 1)
    };
    for (index, &extent) in tensor.ne.iter().enumerate().skip(first) {
        size = if usize::BITS >= 64 {
            size.wrapping_add(((extent - 1) as usize).wrapping_mul(tensor.nb[index]))
        } else {
            let additional = (extent - 1)
                .checked_mul(tensor.nb[index] as i64)
                .ok_or("GGML byte stride has undefined signed overflow")?;
            (size as i64)
                .checked_add(additional)
                .ok_or("GGML byte span has undefined signed overflow")? as usize
        };
    }
    Ok(size)
}

fn row_size(kind: i32, count: i64) -> Result<usize> {
    let kind = dtype(kind)?;
    let block = kind.block_size() as i64;
    if count % block != 0 {
        return Err("GGML row length is not a complete quantization block".into());
    }
    // The C operands have different signedness. On a 64-bit ABI the int64_t
    // count converts to size_t, including a negative block-aligned count.
    if usize::BITS >= 64 {
        Ok(kind.type_size().wrapping_mul(count as usize) / kind.block_size())
    } else {
        let product = (kind.type_size() as i64)
            .checked_mul(count)
            .ok_or("GGML row byte count has undefined signed overflow")?;
        Ok((product / block) as usize)
    }
}

fn coordinates(ne: [i64; 4], index: i64) -> Result<[i64; 4]> {
    // ne[3], tensor type and strides are deliberately irrelevant. The source
    // permits indices outside the tensor and uses C signed truncating division.
    let volume = elements(&[ne[2], ne[1], ne[0]])?;
    let plane = elements(&[ne[1], ne[0]])?;
    let i3 = index
        .checked_div(volume)
        .ok_or("GGML index divisor is zero or overflows")?;
    let offset3 = elements(&[i3, ne[2], ne[1], ne[0]])?;
    let remainder3 = index
        .checked_sub(offset3)
        .ok_or("GGML index subtraction overflow")?;
    let i2 = remainder3
        .checked_div(plane)
        .ok_or("GGML index divisor is zero or overflows")?;
    let offset2 = elements(&[i2, ne[1], ne[0]])?;
    let remainder2 = remainder3
        .checked_sub(offset2)
        .ok_or("GGML index subtraction overflow")?;
    let i1 = remainder2
        .checked_div(ne[0])
        .ok_or("GGML index divisor is zero or overflows")?;
    let offset1 = elements(&[i1, ne[0]])?;
    let i0 = remainder2
        .checked_sub(offset1)
        .ok_or("GGML index subtraction overflow")?;
    Ok([i0, i1, i2, i3])
}

ffi!(ggml_nrows(tensor: *const GgmlTensor) -> i64, 0, {
    elements(&unsafe { reference(tensor)? }.ne[1..])
});
ffi!(ggml_row_size(kind: i32, count: i64) -> usize, 0, {
    row_size(kind, count)
});
ffi!(ggml_nbytes_pad(tensor: *const GgmlTensor) -> usize, 0, {
    Ok(
        unsafe { crate::user_model::callback::byte_count(tensor)? }.wrapping_add(MEM_ALIGN - 1)
            & !(MEM_ALIGN - 1),
    )
});
ffi!(
    ggml_unravel_index(
        tensor: *const GgmlTensor,
        index: i64,
        i0: *mut i64,
        i1: *mut i64,
        i2: *mut i64,
        i3: *mut i64,
    ) -> (),
    (),
    {
        // Copy all inputs before output access. The optional coordinates may
        // alias one another or the descriptor, as in the original routine.
        let ne = unsafe { reference(tensor)? }.ne;
        let values = coordinates(ne, index)?;
        let outputs = [i0, i1, i2, i3];
        if outputs
            .iter()
            .any(|&output| !output.is_null() && !output.is_aligned())
        {
            return Err("misaligned GGML coordinate output".into());
        }
        for (output, value) in outputs.into_iter().zip(values) {
            if !output.is_null() {
                // SAFETY: the foreign caller supplies a live aligned i64 slot.
                // Input borrows have ended; sequential raw writes permit aliasing.
                unsafe { output.write(value) };
            }
        }
        Ok(())
    }
);
