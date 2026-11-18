//! Frozen REPEAT, CONCAT and ARANGE metadata constructors.
//! Payload and checked execution admission remain separate from construction.

use crate::ggml_context::GgmlContext;
use crate::{GgmlTensor, Result, ffi, reference, reference_mut};
use llama_tensor::OpCode;
use std::ptr;

pub(crate) fn validate_destination(tensor: &GgmlTensor) -> Result<()> {
    let descriptor = crate::ggml_memory::descriptor(tensor)?;
    if descriptor.nb[0] != descriptor.dtype.type_size() {
        return Err(
            "frozen CPU REPEAT/CONCAT/ARANGE requires the native output element/block stride"
                .into(),
        );
    }
    if tensor.op == OpCode::ARANGE.id() as i32 {
        if descriptor.dtype != llama_tensor::DType::F32 {
            return Err("frozen CPU ARANGE requires F32 output".into());
        }
        let parameters: [f32; 3] =
            std::array::from_fn(|i| f32::from_bits(tensor.op_params[i] as u32));
        let count = llama_tensor::arange_kernel_steps(parameters[0], parameters[1], parameters[2])
            .map_err(|error| error.to_string())?;
        let count =
            usize::try_from(count).map_err(|_| "negative ARANGE count is not executable")?;
        if count != descriptor.elements().map_err(|error| error.to_string())? {
            return Err("ARANGE output element count differs from its kernel parameters".into());
        }
        let bytes = count
            .checked_mul(4)
            .ok_or("ARANGE output byte count overflow")?;
        if bytes > crate::ggml_memory::MAX_GRAPH_BYTES {
            return Err("ARANGE output exceeds the supported graph byte limit".into());
        }
        if bytes > descriptor.byte_span().map_err(|error| error.to_string())? {
            return Err("flat graph output exceeds its tensor storage".into());
        }
    }
    Ok(())
}

ffi!(
    ggml_repeat(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let source = unsafe { reference(a)? };
        let target = unsafe { reference(b)? };
        if source.ne.contains(&0) {
            if !target.ne.contains(&0) {
                return Err("empty REPEAT source requires an empty output".into());
            }
        } else {
            // Preserve the frozen short-circuit order, including signed
            // extents. INT64_MIN % -1 is source UB and has no success result.
            for (&extent, &wanted) in source.ne.iter().zip(&target.ne) {
                let remainder = wanted
                    .checked_rem(extent)
                    .ok_or("REPEAT has undefined signed division overflow")?;
                if remainder != 0 {
                    return Err("REPEAT tensor shapes are incompatible".into());
                }
            }
        }
        // The target operand contributes only shape; its dtype, payload,
        // strides, flags, name and alias state are not constructor inputs.
        let mut descriptor = GgmlTensor {
            type_: source.type_,
            ne: target.ne,
            ..GgmlTensor::default()
        };
        let pointer =
            unsafe { reference_mut(context)?.tensor_metadata_duplicate(&mut descriptor)? };
        let result = unsafe { reference_mut(pointer)? };
        result.op = OpCode::REPEAT.id() as i32;
        result.src[0] = a;
        Ok(pointer)
    }
);

ffi!(
    ggml_concat(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
        dim: i32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let axis = usize::try_from(dim).map_err(|_| "negative CONCAT axis")?;
        if axis >= 4 {
            return Err("CONCAT axis is outside 0..4".into());
        }
        let left = unsafe { reference(a)? };
        let right = unsafe { reference(b)? };
        if left.type_ != right.type_ {
            return Err("CONCAT input types differ".into());
        }
        let mut ne = left.ne;
        for (dimension, extent) in ne.iter_mut().enumerate() {
            if dimension == axis {
                *extent = left.ne[dimension]
                    .checked_add(right.ne[dimension])
                    .ok_or("CONCAT has undefined signed extent overflow")?;
            } else if left.ne[dimension] != right.ne[dimension] {
                return Err("CONCAT non-axis dimensions differ".into());
            }
        }
        let mut descriptor = GgmlTensor {
            type_: left.type_,
            ne,
            ..GgmlTensor::default()
        };
        let pointer =
            unsafe { reference_mut(context)?.tensor_metadata_duplicate(&mut descriptor)? };
        let result = unsafe { reference_mut(pointer)? };
        result.op = OpCode::CONCAT.id() as i32;
        result.op_params[0] = dim;
        result.src[0] = a;
        result.src[1] = b;
        Ok(pointer)
    }
);

ffi!(
    ggml_arange(context: *mut GgmlContext, start: f32, stop: f32, step: f32) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let count =
            llama_tensor::arange_steps(start, stop, step).map_err(|error| error.to_string())?;
        let mut descriptor = GgmlTensor {
            type_: 0,
            ne: [count, 1, 1, 1],
            ..GgmlTensor::default()
        };
        let pointer =
            unsafe { reference_mut(context)?.tensor_metadata_duplicate(&mut descriptor)? };
        let result = unsafe { reference_mut(pointer)? };
        result.op = OpCode::ARANGE.id() as i32;
        result.op_params[..3].copy_from_slice(&[
            start.to_bits() as i32,
            stop.to_bits() as i32,
            step.to_bits() as i32,
        ]);
        Ok(pointer)
    }
);

#[cfg(test)]
#[path = "ggml_sequence_tests.rs"]
mod tests;
