//! Frozen window partition, window assembly and relative-position copies.
//!
//! Construction follows ggml.c's signed metadata arithmetic. The CPU kernels
//! use flat scalar arrays rather than public strides, and their reads observe
//! earlier writes when payloads overlap. Execution retains that order inside
//! the graph's existing canonical shadow storage and transaction boundary.

use crate::ggml_context::GgmlContext;
use crate::ggml_memory::{GraphMemory, MAX_GRAPH_BYTES, descriptor};
use crate::{GgmlTensor, Result, ffi, reference, reference_mut};
use llama_tensor::{Op, OpCode, SequenceCopy, SequenceCopyKind};
use std::ptr;

fn add(a: i64, b: i64) -> Result<i64> {
    a.checked_add(b)
        .ok_or_else(|| "window operation has undefined signed addition overflow".into())
}

fn mul(a: i64, b: i64) -> Result<i64> {
    a.checked_mul(b)
        .ok_or_else(|| "window operation has undefined signed multiplication overflow".into())
}

fn narrow_product(a: i32, b: i32) -> Result<i32> {
    a.checked_mul(b)
        .ok_or_else(|| "window operation has undefined signed I32 multiplication overflow".into())
}

fn narrow_sum(a: i32, b: i32) -> Result<i32> {
    a.checked_add(b)
        .ok_or_else(|| "window operation has undefined signed I32 addition overflow".into())
}

/// Both remainders and the division in ggml.c are I64. Their assignments to
/// int preserve the low I32 word on the pinned GNU/MSVC targets. A zero divisor
/// and INT64_MIN / -1 are undefined in C and are rejected before allocation.
fn window_count(extent: i64, window: i32) -> Result<i32> {
    let w = i64::from(window);
    let remainder = extent
        .checked_rem(w)
        .ok_or("window operation has undefined signed remainder")?;
    let padding = w
        .checked_sub(remainder)
        .and_then(|value| value.checked_rem(w))
        .ok_or("window operation has undefined padding arithmetic")? as i32;
    let count = add(i64::from(padding), extent)?
        .checked_div(w)
        .ok_or("window operation has undefined signed division")?;
    Ok(count as i32)
}

/// # Safety
/// Context and source metadata remain live and exclusive for construction.
unsafe fn construct(
    context: *mut GgmlContext,
    source: *mut GgmlTensor,
    kind: i32,
    shape: [i64; 4],
    op: OpCode,
    params: &[i32],
) -> Result<*mut GgmlTensor> {
    let mut metadata = GgmlTensor {
        type_: kind,
        ne: shape,
        ..GgmlTensor::default()
    };
    let pointer = unsafe { reference_mut(context)?.tensor_metadata_duplicate(&mut metadata)? };
    let output = unsafe { reference_mut(pointer)? };
    output.op = op.id() as i32;
    output.op_params[..params.len()].copy_from_slice(params);
    output.src[0] = source;
    Ok(pointer)
}

ffi!(
    ggml_win_part(context: *mut GgmlContext, a: *mut GgmlTensor, window: i32) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let source = unsafe { reference(a)? };
        if source.type_ != 0 || source.ne[3] != 1 {
            return Err("WIN_PART construction requires F32 input with ne3 == 1".into());
        }
        let nx = window_count(source.ne[1], window)?;
        let ny = window_count(source.ne[2], window)?;
        let count = narrow_product(nx, ny)?;
        unsafe {
            construct(
                context,
                a,
                0,
                [
                    source.ne[0],
                    i64::from(window),
                    i64::from(window),
                    i64::from(count),
                ],
                OpCode::WIN_PART,
                &[nx, ny, window],
            )
        }
    }
);

ffi!(
    ggml_win_unpart(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        width: i32,
        height: i32,
        window: i32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let source = unsafe { reference(a)? };
        if source.type_ != 0 {
            return Err("WIN_UNPART construction requires F32 input".into());
        }
        // The constructor does not divide by or validate the window word.
        // Empty output bypasses that later CPU arithmetic in the source.
        unsafe {
            construct(
                context,
                a,
                0,
                [source.ne[0], i64::from(width), i64::from(height), 1],
                OpCode::WIN_UNPART,
                &[window],
            )
        }
    }
);

ffi!(
    ggml_get_rel_pos(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        query: i32,
        key: i32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let source = unsafe { reference(a)? };
        if query != key {
            return Err("GET_REL_POS construction requires equal query and key lengths".into());
        }
        let rows = query
            .checked_mul(2)
            .and_then(|n| n.checked_sub(1))
            .ok_or("GET_REL_POS construction has undefined signed I32 arithmetic")?;
        if source.ne[1] != i64::from(rows) {
            return Err(
                "GET_REL_POS source row count differs from twice the query minus one".into(),
            );
        }
        // No source dtype, stride, payload or higher-dimension check occurs in
        // this constructor. Both F16 and BF16 CPU inputs are copied as raw
        // 16-bit words to the constructor's unconditional F16 output.
        unsafe {
            construct(
                context,
                a,
                1,
                [source.ne[0], i64::from(key), i64::from(query), 1],
                OpCode::GET_REL_POS,
                &[],
            )
        }
    }
);

/// Retain the existing typed operations for graph metadata and differentiation.
/// Forward execution below reads the actual stored I32 words, including the
/// defined small-output domains of negative WIN_UNPART window values.
pub(crate) fn lower(tensor: &GgmlTensor) -> Result<Op> {
    let shape = descriptor(tensor)?.ne;
    let window = |word: i32| -> Result<usize> {
        usize::try_from(word).map_err(|_| "negative window has no typed backward operation".into())
    };
    if tensor.op == OpCode::WIN_PART.id() as i32 {
        Ok(Op::WindowPartition {
            window: window(tensor.op_params[2])?,
        })
    } else if tensor.op == OpCode::WIN_UNPART.id() as i32 {
        Ok(Op::WindowUnpartition {
            width: shape[1],
            height: shape[2],
            window: window(tensor.op_params[0])?,
        })
    } else if tensor.op == OpCode::GET_REL_POS.id() as i32 {
        Ok(Op::GetRelativePosition {
            query: shape[2],
            key: shape[1],
        })
    } else {
        Err("operation has no window or relative-position lowering".into())
    }
}

fn byte_offset(index: i64, bytes: usize) -> Result<usize> {
    usize::try_from(index)
        .ok()
        .and_then(|n| n.checked_mul(bytes))
        .ok_or_else(|| "window scalar address is negative or overflows size_t".into())
}

fn flat3(i0: i64, i1: i64, i2: i64, n0: i64, n1: i64) -> Result<i64> {
    // Preserve the original left-associated signed product/addition order.
    add(add(mul(mul(i2, n1)?, n0)?, mul(i1, n0)?)?, i0)
}

fn copy(
    memory: &mut GraphMemory,
    destination: *mut GgmlTensor,
    source: *mut GgmlTensor,
    to: i64,
    from: i64,
    bytes: usize,
) -> Result<()> {
    memory.copy_live(
        destination,
        source,
        SequenceCopy {
            source: 0,
            source_offset: byte_offset(from, bytes)?,
            destination_offset: byte_offset(to, bytes)?,
            bytes,
            kind: SequenceCopyKind::Scalar,
        },
    )
}

fn validate_scalar(tensor: &GgmlTensor, bytes: usize) -> Result<()> {
    let layout = descriptor(tensor)?;
    let size = layout
        .elements()
        .map_err(|error| error.to_string())?
        .checked_mul(bytes)
        .ok_or("window logical byte count overflow")?;
    if size > MAX_GRAPH_BYTES {
        return Err("window logical payload exceeds the supported graph byte limit".into());
    }
    if !tensor.data.is_null() && !(tensor.data as usize).is_multiple_of(bytes) {
        return Err("window payload would dereference an unaligned scalar".into());
    }
    // Public nb[] is deliberately not used to derive kernel addresses. Each
    // scalar copy/clear independently checks the admitted actual storage span.
    Ok(())
}

/// # Safety
/// Descriptors and payload owners remain live and exclusive during execution.
/// GraphMemory already owns every payload read/write; publication occurs only
/// after the entire graph succeeds. No foreign payload is touched here.
pub(crate) unsafe fn execute(
    memory: &mut GraphMemory,
    pointer: *mut GgmlTensor,
    tensor: &GgmlTensor,
) -> Result<()> {
    let source_pointer = tensor.src[0];
    let source = unsafe { reference(source_pointer)? };
    let [n0, n1, n2, n3] = tensor.ne;
    let [s0, s1, s2, _] = source.ne;
    // The frozen dispatcher selects raw scalar width from src0 alone. A
    // retagged destination retains its untouched bytes within the checked span.
    if tensor.op == OpCode::GET_REL_POS.id() as i32 {
        if !matches!(source.type_, 1 | 30) {
            return Err("nonempty GET_REL_POS requires F16/BF16 input".into());
        }
        validate_scalar(source, 2)?;
        validate_scalar(tensor, 2)?;
        for i2 in 0..n2 {
            for i1 in 0..n1 {
                let position = add(n1 - i1 - 1, i2)?;
                for i0 in 0..n0 {
                    copy(
                        memory,
                        pointer,
                        source_pointer,
                        flat3(i0, i1, i2, n0, n1)?,
                        add(mul(position, s0)?, i0)?,
                        2,
                    )?;
                }
            }
        }
        return Ok(());
    }
    if source.type_ != 0 || s0 != n0 {
        return Err(
            "nonempty window copies require F32 input and equal source/output channels".into(),
        );
    }
    validate_scalar(source, 4)?;
    validate_scalar(tensor, 4)?;
    if tensor.op == OpCode::WIN_PART.id() as i32 {
        let [nx, ny, window] = [
            tensor.op_params[0],
            tensor.op_params[1],
            tensor.op_params[2],
        ];
        if i64::from(narrow_product(nx, ny)?) != n3 {
            return Err("WIN_PART output ne3 differs from the stored window grid".into());
        }
        for py in 0..ny {
            for px in 0..nx {
                let i3 = i64::from(narrow_sum(narrow_product(py, nx)?, px)?);
                for i2 in 0..n2 {
                    for i1 in 0..n1 {
                        for i0 in 0..n0 {
                            let y = add(i64::from(narrow_product(py, window)?), i2)?;
                            let x = add(i64::from(narrow_product(px, window)?), i1)?;
                            let to =
                                add(mul(mul(mul(i3, n2)?, n1)?, n0)?, flat3(i0, i1, i2, n0, n1)?)?;
                            // The source forms j before testing the padding
                            // branch, so its signed-overflow checks also apply.
                            let from = flat3(i0, x, y, s0, s1)?;
                            if y >= s2 || x >= s1 {
                                memory.clear_live(pointer, byte_offset(to, 4)?, 4)?;
                            } else {
                                copy(memory, pointer, source_pointer, to, from, 4)?;
                            }
                        }
                    }
                }
            }
        }
    } else if tensor.op == OpCode::WIN_UNPART.id() as i32 {
        let window = tensor.op_params[0];
        let w = i64::from(window);
        let nx = window_count(n1, window)?;
        for i2 in 0..n2 {
            for i1 in 0..n1 {
                for i0 in 0..n0 {
                    let py = i2
                        .checked_div(w)
                        .ok_or("WIN_UNPART undefined window division")?
                        as i32;
                    let px = i1
                        .checked_div(w)
                        .ok_or("WIN_UNPART undefined window division")?
                        as i32;
                    let y = i2
                        .checked_rem(w)
                        .ok_or("WIN_UNPART undefined window remainder")?;
                    let x = i1
                        .checked_rem(w)
                        .ok_or("WIN_UNPART undefined window remainder")?;
                    let tile = i64::from(narrow_sum(narrow_product(py, nx)?, px)?);
                    let from = add(mul(mul(mul(tile, s2)?, s1)?, s0)?, flat3(i0, x, y, s0, s1)?)?;
                    copy(
                        memory,
                        pointer,
                        source_pointer,
                        flat3(i0, i1, i2, n0, n1)?,
                        from,
                        4,
                    )?;
                }
            }
        }
    } else {
        return Err("operation has no window scalar-copy execution".into());
    }
    Ok(())
}

#[cfg(test)]
#[path = "ggml_window_tests.rs"]
mod tests;
