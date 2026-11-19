//! Frozen mixture-of-experts graph constructors and C descriptor lowering.
//!
//! Constructors copy only metadata inspected by the source. Execution uses the
//! existing checked indexed CPU kernels, including the -1 expert sentinel and
//! selection of a broadcast RHS row by slot rather than by expert number.

use crate::ggml_context::GgmlContext;
use crate::ggml_memory::GraphMemory;
use crate::{GgmlTensor, Result, ffi, reference, reference_mut};
use llama_tensor::{Op, OpCode};
use std::mem::size_of;
use std::ptr;

ffi!(
    ggml_add_id(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        bias: *mut GgmlTensor,
        ids: *mut GgmlTensor,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let source = unsafe { reference(a)? };
        let bias_metadata = unsafe { reference(bias)? };
        let index_metadata = unsafe { reference(ids)? };
        if source.ne[0] != bias_metadata.ne[0]
            || source.ne[1] != index_metadata.ne[0]
            || source.ne[2] != index_metadata.ne[1]
            || index_metadata.type_ != 26
        {
            return Err("ADD_ID construction requires matching dimensions and I32 indices".into());
        }
        // ggml_dup_tensor copies type/ne, not the source strides, flags, name,
        // aliases or data. Neither the bias type nor expert IDs are read here.
        let result = unsafe { reference_mut(context)?.tensor_metadata_duplicate(a)? };
        let output = unsafe { reference_mut(result)? };
        output.op = OpCode::ADD_ID.id() as i32;
        output.src[..3].copy_from_slice(&[a, bias, ids]);
        Ok(result)
    }
);

ffi!(
    ggml_mul_mat_id(
        context: *mut GgmlContext,
        experts: *mut GgmlTensor,
        b: *mut GgmlTensor,
        ids: *mut GgmlTensor,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let a = unsafe { reference(experts)? };
        let rhs = unsafe { reference(b)? };
        let indices = unsafe { reference(ids)? };
        if a.nb[0] > a.nb[1] {
            return Err(
                "MUL_MAT_ID construction does not accept transposed expert matrices".into(),
            );
        }
        if indices.type_ != 26
            || a.ne[3] != 1
            || rhs.ne[3] != 1
            || indices.ne[2..] != [1, 1]
            || indices.ne[1] != rhs.ne[2]
            || a.ne[0] != rhs.ne[0]
        {
            return Err(
                "MUL_MAT_ID construction requires compatible matrix and I32 index shapes".into(),
            );
        }
        // The frozen signed remainder is undefined for a zero divisor and
        // INT64_MIN % -1. Report those inputs rather than invoking Rust panic
        // or silently admitting an original undefined-address configuration.
        if indices.ne[0].checked_rem(rhs.ne[1]) != Some(0) {
            return Err("MUL_MAT_ID construction requires defined exact slot broadcasting".into());
        }
        let mut output_metadata = GgmlTensor {
            type_: 0,
            ne: [a.ne[1], indices.ne[0], rhs.ne[2], 1],
            ..GgmlTensor::default()
        };
        // This temporary is a metadata value, never an input dependency. The
        // context copies it using the frozen dense allocation arithmetic.
        let result =
            unsafe { reference_mut(context)?.tensor_metadata_duplicate(&mut output_metadata)? };
        let output = unsafe { reference_mut(result)? };
        output.op = OpCode::MUL_MAT_ID.id() as i32;
        output.src[..3].copy_from_slice(&[experts, b, ids]);
        Ok(result)
    }
);

pub(crate) fn lower(tensor: &GgmlTensor) -> Result<Op> {
    if tensor.type_ != 0 || tensor.nb[0] != size_of::<f32>() {
        return Err("frozen CPU indexed operations require F32 destination rows".into());
    }
    match OpCode::from_id(tensor.op as u32) {
        Some(OpCode::ADD_ID) => Ok(Op::AddId),
        Some(OpCode::MUL_MAT_ID) => {
            if tensor.nb.windows(2).any(|pair| pair[0] > pair[1]) {
                return Err(
                    "frozen CPU MUL_MAT_ID destination cannot be transposed or permuted".into(),
                );
            }
            // The frozen kernel publishes by expert, whereas the immutable
            // graph result is stored in logical slot/token order. These orders
            // agree only when active destination rows and planes are disjoint.
            // An extent-one axis never advances, so its unused stride need not
            // cover the preceding span. Padding after the final row is unused.
            let destination = crate::ggml_memory::descriptor(tensor)?;
            if !destination.ne.contains(&0) {
                let mut span = size_of::<f32>();
                for (extent, stride) in destination.ne.into_iter().zip(destination.nb) {
                    if extent <= 1 {
                        continue;
                    }
                    if stride < span {
                        return Err("MUL_MAT_ID overlapping destination rows or planes are outside the qualified native execution domain".into());
                    }
                    span = (extent - 1)
                        .checked_mul(stride)
                        .and_then(|additional| span.checked_add(additional))
                        .ok_or("MUL_MAT_ID destination span overflow")?;
                }
            }
            // Frozen ordinary CPU expert multiplication ignores accumulator
            // and source-precision hints. Retain all raw parameter words.
            Ok(Op::MatMulId)
        }
        _ => Err("indexed lowerer requires ADD_ID or MUL_MAT_ID".into()),
    }
}

/// The public constructors allocate a separate destination. Raw destination
/// rebinding can create live read/write dependencies which immutable snapshots
/// do not preserve. Admit only disjoint payloads until those native execution
/// orders are implemented; input/input overlap remains read-only and valid.
pub(crate) fn require_disjoint_output(
    memory: &GraphMemory,
    output: *mut GgmlTensor,
    sources: &[*mut GgmlTensor],
) -> Result<()> {
    for &source in sources {
        if memory.overlap_offset(output, source)?.is_some() {
            return Err(
                "indexed output/input overlap is outside the qualified native execution domain"
                    .into(),
            );
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "ggml_moe_tests.rs"]
mod tests;
