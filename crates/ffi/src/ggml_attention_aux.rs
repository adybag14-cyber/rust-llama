//! Frozen relative-position, triangular-solve and Lightning Indexer constructors.
//!
//! Constructors retain source metadata checks without inspecting payloads.
//! Nonempty graph execution uses the maintained scalar kernels and checks the
//! destination layout and alias relation before numerical work or publication.

use crate::ggml_context::GgmlContext;
use crate::ggml_layout::contiguous;
use crate::ggml_memory::GraphMemory;
use crate::ggml_ops::LoweredOp;
use crate::{GgmlTensor, Result, ffi, reference, reference_mut};
use llama_tensor::{Op, OpCode};
use std::ptr;

fn relative_shape(a: &GgmlTensor, pw: &GgmlTensor, ph: &GgmlTensor) -> Result<[i64; 4]> {
    if pw.ne != ph.ne
        || !contiguous(a, 0, 4)?
        || !contiguous(pw, 0, 4)?
        || !contiguous(ph, 0, 4)?
        || ph.type_ != 0
        || pw.type_ != 0
        || pw.ne[3] != a.ne[2]
        || pw.ne[0].checked_mul(pw.ne[0]) != Some(a.ne[0])
        || pw.ne[1].checked_mul(pw.ne[2]) != Some(a.ne[1])
    {
        return Err("ADD_REL_POS requires contiguous scores, equal F32 offsets and matching key/query/patch axes".into());
    }
    // The constructor does not require F32 scores and leaves ne[3] unchanged.
    // The CPU kernel's F32-only dispatch is a separate nonempty boundary.
    Ok(a.ne)
}

fn solve_shape(
    a: &GgmlTensor,
    b: &GgmlTensor,
    left: bool,
    lower: bool,
    unit: bool,
) -> Result<[i64; 4]> {
    if a.type_ != 0
        || b.type_ != 0
        || a.ne[0] != a.ne[1]
        || a.ne[1] != b.ne[1]
        || a.ne[2..] != b.ne[2..]
        || !contiguous(a, 0, 4)?
        || !contiguous(b, 0, 4)?
        || !left
        || !lower
        || unit
    {
        return Err("SOLVE_TRI requires contiguous F32 square A and matching RHS batches for a left lower non-unit solve".into());
    }
    Ok(b.ne)
}

fn lightning_shape(
    q: &GgmlTensor,
    k: &GgmlTensor,
    weights: &GgmlTensor,
    mask: &GgmlTensor,
) -> Result<[i64; 4]> {
    if q.type_ != 0
        || weights.type_ != 0
        || mask.type_ != 1
        || q.ne[0] != k.ne[0]
        || mask.ne[0] != k.ne[2]
        || q.ne[1] != weights.ne[0]
        || k.ne[1] != 1
        || mask.ne[1] != q.ne[2]
        || q.ne[2] != weights.ne[1]
        || weights.ne[2] != 1
        || mask.ne[2] != 1
        || q.ne[3] != k.ne[3]
        || k.ne[3] != weights.ne[3]
        // Remainder by zero and MIN/-1 are source-undefined metadata domains.
        || weights.ne[3].checked_rem(mask.ne[3]) != Some(0)
    {
        return Err(
            "LIGHTNING_INDEXER requires matching F32 Q/weights, F16 mask and divisor mask streams"
                .into(),
        );
    }
    // K's dtype and every source stride are deferred to actual execution.
    Ok([k.ne[2], q.ne[2], 1, q.ne[3]])
}

/// # Safety
/// Context and all descriptors remain live and exclusively accessible.
unsafe fn allocate(
    context: *mut GgmlContext,
    shape: [i64; 4],
    code: OpCode,
    sources: &[*mut GgmlTensor],
) -> Result<*mut GgmlTensor> {
    let mut metadata = GgmlTensor {
        type_: 0,
        ne: shape,
        ..GgmlTensor::default()
    };
    let output = unsafe { reference_mut(context)?.tensor_metadata_duplicate(&mut metadata)? };
    let tensor = unsafe { reference_mut(output)? };
    tensor.op = code.id() as i32;
    tensor.src[..sources.len()].copy_from_slice(sources);
    Ok(output)
}

/// # Safety
/// Context, source descriptors and any borrowed view owner remain live.
unsafe fn relative(
    context: *mut GgmlContext,
    a: *mut GgmlTensor,
    pw: *mut GgmlTensor,
    ph: *mut GgmlTensor,
    inplace: bool,
) -> Result<*mut GgmlTensor> {
    relative_shape(
        unsafe { reference(a)? },
        unsafe { reference(pw)? },
        unsafe { reference(ph)? },
    )?;
    let context = unsafe { reference_mut(context)? };
    let output = if inplace {
        unsafe { context.tensor_metadata_view(a)? }
    } else {
        unsafe { context.tensor_metadata_duplicate(a)? }
    };
    let tensor = unsafe { reference_mut(output)? };
    tensor.op = OpCode::ADD_REL_POS.id() as i32;
    tensor.op_params[0] = i32::from(inplace);
    tensor.src[..3].copy_from_slice(&[a, pw, ph]);
    Ok(output)
}

ffi!(
    ggml_add_rel_pos(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        pw: *mut GgmlTensor,
        ph: *mut GgmlTensor,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { relative(context, a, pw, ph, false) } }
);

ffi!(
    ggml_add_rel_pos_inplace(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        pw: *mut GgmlTensor,
        ph: *mut GgmlTensor,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { relative(context, a, pw, ph, true) } }
);

ffi!(
    ggml_solve_tri(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
        left: bool,
        lower: bool,
        unit: bool,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let shape = solve_shape(
            unsafe { reference(a)? },
            unsafe { reference(b)? },
            left,
            lower,
            unit,
        )?;
        unsafe { allocate(context, shape, OpCode::SOLVE_TRI, &[a, b]) }
    }
);

ffi!(
    ggml_lightning_indexer(
        context: *mut GgmlContext,
        q: *mut GgmlTensor,
        k: *mut GgmlTensor,
        weights: *mut GgmlTensor,
        mask: *mut GgmlTensor,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let shape = lightning_shape(
            unsafe { reference(q)? },
            unsafe { reference(k)? },
            unsafe { reference(weights)? },
            unsafe { reference(mask)? },
        )?;
        unsafe {
            allocate(
                context,
                shape,
                OpCode::LIGHTNING_INDEXER,
                &[q, k, weights, mask],
            )
        }
    }
);

/// # Safety
/// All non-null input pointers reference live descriptors.
pub(crate) unsafe fn lower(tensor: &GgmlTensor) -> Result<LoweredOp> {
    let a = unsafe { reference(tensor.src[0])? };
    let b = unsafe { reference(tensor.src[1])? };
    let (op, shape, count) = match OpCode::from_id(tensor.op as u32) {
        Some(OpCode::ADD_REL_POS) => {
            let c = unsafe { reference(tensor.src[2])? };
            (Op::AddRelativePosition, relative_shape(a, b, c)?, 3)
        }
        Some(OpCode::SOLVE_TRI) => (
            Op::SolveTriangular,
            solve_shape(a, b, true, true, false)?,
            2,
        ),
        Some(OpCode::LIGHTNING_INDEXER) => {
            let c = unsafe { reference(tensor.src[2])? };
            let d = unsafe { reference(tensor.src[3])? };
            (Op::LightningIndexer, lightning_shape(a, b, c, d)?, 4)
        }
        _ => return Err("unknown attention auxiliary operation".into()),
    };
    if tensor.type_ != 0 || tensor.ne != shape {
        return Err("attention auxiliary CPU output requires the source-defined F32 shape".into());
    }
    Ok(LoweredOp {
        op,
        sources: tensor.src[..count].to_vec(),
    })
}

/// Descriptors have already passed common graph-memory admission.
pub(crate) fn require_output(
    memory: &GraphMemory,
    pointer: *mut GgmlTensor,
    tensor: &GgmlTensor,
    sources: &[*mut GgmlTensor],
) -> Result<()> {
    let relative = tensor.op == OpCode::ADD_REL_POS.id() as i32;
    let inplace = relative && tensor.op_params[0] != 0;
    if relative {
        // This kernel copies and updates a single flat score array. Arbitrary
        // output strides cannot be represented by logical scatter afterward.
        if !contiguous(tensor, 0, 4)? {
            return Err("ADD_REL_POS requires contiguous active destination axes".into());
        }
        if inplace && memory.overlap_offset(pointer, sources[0])? != Some(0) {
            return Err(
                "inplace ADD_REL_POS requires the complete original score-buffer alias".into(),
            );
        }
    } else if tensor.op == OpCode::SOLVE_TRI.id() as i32 {
        let columns = usize::try_from(tensor.ne[0]).map_err(|_| "negative solve columns")?;
        let row_bytes = columns.checked_mul(4).ok_or("solve output row overflow")?;
        if (tensor.ne[0] > 1 && tensor.nb[0] != 4)
            || (tensor.ne[1] > 1 && tensor.nb[1] != row_bytes)
            || (2..4).any(|axis| tensor.ne[axis] > 1 && !tensor.nb[axis].is_multiple_of(4))
        {
            return Err(
                "SOLVE_TRI requires flat destination matrices and aligned batch strides".into(),
            );
        }
        // Each matrix is solved independently in batch order. Its row/column
        // write order differs from scatter, but addresses within a matrix are
        // distinct. Repeated/overlapping complete batches retain final bytes.
    } else {
        // The source explicitly asserts nb0==4 even for a single output key.
        // Its stream/token/key writes match the graph's logical scatter order.
        if tensor.nb[0] != 4
            || [1, 3]
                .into_iter()
                .any(|axis| tensor.ne[axis] > 1 && !tensor.nb[axis].is_multiple_of(4))
        {
            return Err("LIGHTNING_INDEXER requires scalar destination keys and aligned token/stream strides".into());
        }
    }
    for (index, &source) in sources.iter().enumerate() {
        if !(inplace && index == 0) && memory.overlap_offset(pointer, source)?.is_some() {
            return Err(
                "attention auxiliary output/input overlap requires native live-write execution"
                    .into(),
            );
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "ggml_attention_aux_tests.rs"]
mod tests;
