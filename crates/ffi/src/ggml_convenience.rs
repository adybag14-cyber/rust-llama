//! Shape and SET convenience constructors for the frozen public GGML ABI.
//!
//! These functions build metadata with the existing checked operations. They
//! do not supply a new execution kernel or read either operand's payload.

use crate::ggml_context::{GgmlContext, dtype};
use crate::ggml_layout::contiguous;
use crate::ggml_memory::descriptor;
use crate::ggml_ops::{from_core, name, simple};
use crate::{GgmlTensor, Result, ffi, reference, reference_mut};
use llama_tensor::{Op, TensorDesc};
use std::ptr;

fn validate_result_shape(extents: [i64; 4]) -> Result<()> {
    if extents.iter().any(|&value| value < 0) {
        return Err("negative GGML constructor extent".into());
    }
    // ggml_new_tensor_impl deliberately skips later zero/one extents and
    // uses a strict division bound, even if the final element count is zero.
    let mut current = extents[0];
    for &extent in &extents[1..] {
        if extent > 1 {
            if i64::MAX / extent <= current {
                return Err("GGML constructor shape fails the original per-axis bound".into());
            }
            current = current
                .checked_mul(extent)
                .ok_or("GGML constructor shape multiplication overflow")?;
        }
    }
    Ok(())
}

fn shape(extents: [i64; 4]) -> Result<[usize; 4]> {
    validate_result_shape(extents)?;
    let mut result = [0; 4];
    for (target, value) in result.iter_mut().zip(extents) {
        *target = usize::try_from(value).map_err(|_| "negative GGML constructor extent")?;
    }
    Ok(result)
}

fn elements(extents: [i64; 4]) -> Result<i64> {
    // Reject negative dimensions even when another zero dimension would make
    // their product zero. Signed overflow is outside the reference contract.
    if extents.iter().any(|&value| value < 0) {
        return Err("negative GGML constructor extent".into());
    }
    extents
        .iter()
        .try_fold(1_i64, |count, &extent| count.checked_mul(extent))
        .ok_or_else(|| "GGML constructor element count exceeds INT64_MAX".into())
}

/// # Safety
/// The context and both descriptors are live and exclusively accessible.
unsafe fn set_rank(
    context: *mut GgmlContext,
    a: *mut GgmlTensor,
    b: *mut GgmlTensor,
    row_stride: Option<usize>,
    offset: usize,
    inplace: bool,
) -> Result<*mut GgmlTensor> {
    let base = unsafe { reference(a)? };
    let values = unsafe { reference(b)? };
    descriptor(base)?;
    descriptor(values)?;
    if elements(values.ne)? > elements(base.ne)? || offset >= 1usize << 30 {
        return Err("SET value count or offset is outside the original constructor bounds".into());
    }
    validate_result_shape(base.ne)?;
    let strides = [row_stride.unwrap_or(base.nb[1]), base.nb[2], base.nb[3]];
    for stride in strides {
        i32::try_from(stride).map_err(|_| "SET stride exceeds the signed operation parameter")?;
    }
    if inplace {
        // from_core derives the alias name from the immediate operand. Check
        // its termination before the destination context can be changed.
        name(base)?;
    }
    unsafe {
        simple(
            reference_mut(context)?,
            Op::Set { strides, offset },
            &[a, b],
            inplace,
        )
    }
}

ffi!(
    ggml_set_1d(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
        offset: usize,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { set_rank(context, a, b, None, offset, false) } }
);
ffi!(
    ggml_set_1d_inplace(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
        offset: usize,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { set_rank(context, a, b, None, offset, true) } }
);
ffi!(
    ggml_set_2d(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
        nb1: usize,
        offset: usize,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { set_rank(context, a, b, Some(nb1), offset, false) } }
);
ffi!(
    ggml_set_2d_inplace(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
        nb1: usize,
        offset: usize,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { set_rank(context, a, b, Some(nb1), offset, true) } }
);

/// # Safety
/// The context and input descriptor are live and exclusively accessible.
unsafe fn cont_rank(
    context: *mut GgmlContext,
    a: *mut GgmlTensor,
    extents: [i64; 4],
) -> Result<*mut GgmlTensor> {
    let source = unsafe { reference(a)? };
    if elements(source.ne)? != elements(extents)? {
        return Err("CONT changes the element count".into());
    }
    name(source)?;
    unsafe {
        simple(
            reference_mut(context)?,
            Op::ContiguousShape {
                shape: shape(extents)?,
            },
            &[a],
            false,
        )
    }
}

ffi!(
    ggml_cont_1d(context: *mut GgmlContext, a: *mut GgmlTensor, n0: i64) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { cont_rank(context, a, [n0, 1, 1, 1]) } }
);
ffi!(
    ggml_cont_3d(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        n0: i64,
        n1: i64,
        n2: i64,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { cont_rank(context, a, [n0, n1, n2, 1]) } }
);

/// # Safety
/// The context and input descriptor are live and exclusively accessible.
unsafe fn reshape_rank(
    context: *mut GgmlContext,
    a: *mut GgmlTensor,
    extents: [i64; 4],
) -> Result<*mut GgmlTensor> {
    let source = unsafe { reference(a)? };
    if !contiguous(source, 0, 4)? || elements(source.ne)? != elements(extents)? {
        return Err("reshape requires contiguous storage and equal element count".into());
    }
    name(source)?;
    let target = shape(extents)?;
    let desc =
        TensorDesc::contiguous(dtype(source.type_)?, target).map_err(|error| error.to_string())?;
    unsafe {
        from_core(
            reference_mut(context)?,
            &Op::Reshape { shape: target },
            desc,
            &[a],
            Some((a, 0)),
        )
    }
}

ffi!(
    ggml_reshape(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        // The reference consumes only b.ne. In particular, b's type, strides,
        // payload, name and graph roles do not enter the result or graph.
        let source = unsafe { reference(a)? };
        if !contiguous(source, 0, 4)? {
            return Err("reshape requires contiguous storage and equal element count".into());
        }
        let extents = unsafe { reference(b)? }.ne;
        unsafe { reshape_rank(context, a, extents) }
    }
);
ffi!(
    ggml_reshape_1d(context: *mut GgmlContext, a: *mut GgmlTensor, n0: i64) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { reshape_rank(context, a, [n0, 1, 1, 1]) } }
);
