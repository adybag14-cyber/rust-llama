//! Frozen ggml_quantize_chunk and the real IQ quantizer table lifecycle.
use crate::{MAX_FOREIGN_ELEMENTS, Result, ffi, input_slice};
use llama_quant::{
    DType, initialize_quantization, quantization_chunk_uses_importance, quantize_chunk_row,
    supports_quantization_chunk,
};
use std::ffi::c_void;
use std::mem::align_of;
use std::ptr;

fn chunk_type(kind: i32) -> Result<DType> {
    let dtype = DType::from_id(kind as u32).map_err(|e| e.to_string())?;
    if supports_quantization_chunk(dtype) {
        Ok(dtype)
    } else {
        Err(format!(
            "frozen ggml_quantize_chunk has no {dtype:?} encoder"
        ))
    }
}

struct Layout {
    start: usize,
    elements: usize,
    columns: usize,
    source_offset: usize,
    source_bytes: usize,
    output_offset: usize,
    output_bytes: usize,
    row_bytes: usize,
}

fn layout(dtype: DType, start: i64, rows: i64, columns: i64) -> Result<Layout> {
    let start = usize::try_from(start).map_err(|_| "negative quantization start")?;
    let rows = usize::try_from(rows).map_err(|_| "negative quantization row count")?;
    let columns = usize::try_from(columns).map_err(|_| "negative quantization row width")?;
    if columns == 0 || columns > MAX_FOREIGN_ELEMENTS {
        return Err(
            "quantization row width must be positive and within the foreign element limit".into(),
        );
    }
    if !start.is_multiple_of(dtype.block_size()) || !start.is_multiple_of(columns) {
        return Err(
            "quantization start must align to both a block and a complete source row".into(),
        );
    }
    let row_bytes = dtype.row_bytes(columns).map_err(|e| e.to_string())?;
    let elements = rows
        .checked_mul(columns)
        .ok_or("quantization element count overflow")?;
    if elements > MAX_FOREIGN_ELEMENTS {
        return Err("quantization chunk exceeds the foreign element limit".into());
    }
    let source_offset = start
        .checked_mul(4)
        .ok_or("quantization source offset overflow")?;
    let source_bytes = elements
        .checked_mul(4)
        .ok_or("quantization source length overflow")?;
    let output_offset = (start / columns)
        .checked_mul(row_bytes)
        .ok_or("quantization destination offset overflow")?;
    let output_bytes = rows
        .checked_mul(row_bytes)
        .ok_or("quantization destination length overflow")?;
    for (offset, length) in [(source_offset, source_bytes), (output_offset, output_bytes)] {
        if offset
            .checked_add(length)
            .is_none_or(|end| end > isize::MAX as usize)
        {
            return Err("quantization pointer span exceeds ISIZE_MAX".into());
        }
    }
    Ok(Layout {
        start,
        elements,
        columns,
        source_offset,
        source_bytes,
        output_offset,
        output_bytes,
        row_bytes,
    })
}

fn range(base: usize, offset: usize, bytes: usize) -> Result<(usize, usize)> {
    let start = base
        .checked_add(offset)
        .ok_or("quantization pointer address overflow")?;
    let end = start
        .checked_add(bytes)
        .ok_or("quantization pointer address overflow")?;
    Ok((start, end))
}

fn overlaps(a: (usize, usize), b: (usize, usize)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

ffi!(ggml_quantize_init(kind: i32) -> (), (), {
    // The frozen switch's default is a no-op, including removed or unknown raw
    // enum values. This is distinct from chunk's exact encoder admission.
    if let Ok(dtype) = DType::from_id(kind as u32) {
        initialize_quantization(dtype).map_err(|e| e.to_string())?;
    }
    Ok(())
});

ffi!(ggml_quantize_free() -> (), (), {
    llama_quant::free_quantization();
    Ok(())
});

ffi!(ggml_quantize_requires_imatrix(kind: i32) -> bool, false, {
    Ok(matches!(kind, 16 | 17 | 19))
});

ffi!(
    ggml_quantize_chunk(
        kind: i32,
        src: *const f32,
        dst: *mut c_void,
        start: i64,
        rows: i64,
        columns: i64,
        imatrix: *const f32,
    ) -> usize,
    0,
    {
        let dtype = chunk_type(kind)?;
        let layout = layout(dtype, start, rows, columns)?;
        if llama_quant::requires_importance_weights(dtype) && imatrix.is_null() {
            return Err(format!(
                "the source requires explicit importance weights for {dtype:?}"
            ));
        }
        if !cfg!(target_endian = "little") {
            return Err(
                "GGML quantization chunk storage currently requires a little-endian host".into(),
            );
        }
        if layout.elements == 0 {
            // The source still initializes tables for a zero-row chunk. No source,
            // destination or importance values are read; required importance remains
            // a non-null contract even when its elements will not be inspected.
            initialize_quantization(dtype).map_err(|e| e.to_string())?;
            return Ok(0);
        }
        if src.is_null() || dst.is_null() || !(src as usize).is_multiple_of(align_of::<f32>()) {
            return Err("null quantization buffer or misaligned F32 source".into());
        }
        let source_range = range(src as usize, layout.source_offset, layout.source_bytes)?;
        let output_range = range(dst as usize, layout.output_offset, layout.output_bytes)?;
        if overlaps(source_range, output_range) {
            return Err("quantization destination must not overlap its source values".into());
        }
        let use_importance = quantization_chunk_uses_importance(dtype) && !imatrix.is_null();
        if use_importance {
            let weights_range = range(imatrix as usize, 0, layout.columns * 4)?;
            if overlaps(weights_range, output_range) {
                return Err(
                    "quantization destination must not overlap active importance weights".into(),
                );
            }
        }
        // SAFETY: the caller supplies complete live allocations through the checked
        // offsets; these bounded ranges are disjoint from the eventual output.
        let values = unsafe { input_slice(src.add(layout.start), layout.elements)? };
        let importance = if use_importance {
            Some(unsafe { input_slice(imatrix, layout.columns)? })
        } else {
            None
        };
        initialize_quantization(dtype).map_err(|e| e.to_string())?;
        let mut staged = Vec::new();
        staged
            .try_reserve_exact(layout.output_bytes)
            .map_err(|_| "unable to allocate quantization chunk output")?;
        staged.resize(layout.output_bytes, 0);
        for (source_row, destination_row) in values
            .chunks_exact(layout.columns)
            .zip(staged.chunks_exact_mut(layout.row_bytes))
        {
            // The same unshifted importance row is reused for every source row.
            // Legacy weighted encoders calculate variance over this complete row.
            let encoded =
                quantize_chunk_row(dtype, source_row, importance).map_err(|e| e.to_string())?;
            destination_row.copy_from_slice(&encoded);
        }
        // SAFETY: foreign destination bounds and exclusivity are the caller's
        // contract; no foreign write has occurred until every row succeeds.
        unsafe {
            ptr::copy_nonoverlapping(
                staged.as_ptr(),
                dst.cast::<u8>().add(layout.output_offset),
                staged.len(),
            );
        }
        Ok(staged.len())
    }
);

#[cfg(test)]
#[path = "ggml_quantize_tests.rs"]
mod tests;

#[cfg(all(
    test,
    target_arch = "x86_64",
    any(
        all(target_os = "windows", target_env = "msvc"),
        all(target_os = "linux", target_env = "gnu")
    )
))]
#[path = "ggml_quantize_original_tests.rs"]
mod original;

#[cfg(all(
    test,
    target_arch = "x86_64",
    any(
        all(target_os = "windows", target_env = "msvc"),
        all(target_os = "linux", target_env = "gnu")
    )
))]
#[path = "ggml_quantize_iq1_original_tests.rs"]
mod iq1_original;
