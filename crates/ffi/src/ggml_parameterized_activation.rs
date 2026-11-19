//! Literal LEAKY_RELU/XIELU constructors and checked single-worker CPU access.
//! Arithmetic lives in llama-tensor; canonical shadow reads remain live between
//! scalar writes, and foreign publication remains a whole-graph transaction.

use crate::ggml_context::GgmlContext;
use crate::ggml_memory::{GraphMemory, MAX_GRAPH_BYTES, descriptor};
use crate::{GgmlTensor, Result, ffi, reference, reference_mut};
use llama_tensor::{OpCode, TensorDesc, UnaryOp};
use std::ptr;

ffi!(
    ggml_leaky_relu(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        negative_slope: f32,
        inplace: bool,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let context = unsafe { reference_mut(context)? };
        let pointer = if inplace {
            unsafe { context.tensor_metadata_view(a)? }
        } else {
            unsafe { context.tensor_metadata_duplicate(a)? }
        };
        let result = unsafe { reference_mut(pointer)? };
        result.op = OpCode::LEAKY_RELU.id() as i32;
        result.op_params[0] = negative_slope.to_bits() as i32;
        result.src[0] = a;
        Ok(pointer)
    }
);

ffi!(
    ggml_xielu(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        alpha_n: f32,
        alpha_p: f32,
        beta: f32,
        eps: f32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let pointer = unsafe { reference_mut(context)?.tensor_metadata_duplicate(a)? };
        let result = unsafe { reference_mut(pointer)? };
        result.op = OpCode::UNARY.id() as i32;
        result.op_params[0] = UnaryOp::XIELU.id() as i32;
        let parameters = llama_tensor::xielu_constructor_parameters(alpha_n, alpha_p, beta, eps);
        for (word, value) in result.op_params[1..5].iter_mut().zip(parameters) {
            *word = value.to_bits() as i32;
        }
        result.src[0] = a;
        Ok(pointer)
    }
);

fn row_offset(desc: TensorDesc, row: usize, flat: bool) -> Result<usize> {
    if flat {
        return row
            .checked_mul(desc.nb[1])
            .ok_or_else(|| "activation flat row offset overflow".into());
    }
    let rows_per_plane = desc.ne[1]
        .checked_mul(desc.ne[2])
        .ok_or("activation plane extent overflow")?;
    let i3 = row / rows_per_plane;
    let remainder = row % rows_per_plane;
    let i2 = remainder / desc.ne[1];
    let i1 = remainder % desc.ne[1];
    [i1, i2, i3]
        .into_iter()
        .zip(desc.nb[1..].iter().copied())
        .try_fold(0usize, |offset, (index, stride)| {
            index
                .checked_mul(stride)
                .and_then(|part| offset.checked_add(part))
                .ok_or_else(|| "activation row offset overflow".into())
        })
}

/// # Safety
/// Descriptors and their payload owners remain live and exclusively accessible.
/// The memory object was admitted for this graph before entering this dispatcher.
pub(crate) unsafe fn execute_if_needed(
    memory: &mut GraphMemory,
    pointer: *const GgmlTensor,
    tensor: &GgmlTensor,
) -> Result<bool> {
    let leaky = tensor.op == OpCode::LEAKY_RELU.id() as i32;
    let xielu =
        tensor.op == OpCode::UNARY.id() as i32 && tensor.op_params[0] == UnaryOp::XIELU.id() as i32;
    if !leaky && !xielu {
        return Ok(false);
    }
    // The frozen CPU dispatcher skips an empty result before kernel admission.
    if tensor.ne.contains(&0) {
        return Ok(true);
    }
    let source = unsafe { reference(tensor.src[0])? };
    let input = descriptor(source)?;
    let output = descriptor(tensor)?;
    if input.ne != output.ne
        || !crate::ggml_layout::contiguous(source, 1, 4)?
        || !crate::ggml_layout::contiguous(tensor, 1, 4)?
    {
        return Err(
            "parameterized activation requires equal shapes and contiguous_1 layouts".into(),
        );
    }
    let pair = (input.dtype.id(), output.dtype.id());
    let accepted_pair = if leaky {
        // The source chooses both scalar pointer types from src0 alone.
        // A retagged destination still has to satisfy its own contiguity query,
        // the source-width nb[0] assertion and every checked payload bound.
        matches!(pair.0, 0 | 1)
    } else {
        matches!(pair, (0, 0) | (1, 1) | (30, 30) | (1, 0) | (30, 0))
    };
    if !accepted_pair {
        return Err("unsupported frozen parameterized activation type pair".into());
    }
    let input_width = input.dtype.type_size();
    let destination_kind = if leaky { input.dtype } else { output.dtype };
    let output_width = destination_kind.type_size();
    if input.nb[0] != input_width || output.nb[0] != output_width {
        return Err("parameterized activation requires native scalar strides".into());
    }
    let columns = input.ne[0];
    let rows = input.ne[1..].iter().try_fold(1usize, |count, &extent| {
        count
            .checked_mul(extent)
            .ok_or("activation row count overflow")
    })?;
    if columns > i32::MAX as usize || leaky && rows > i32::MAX as usize {
        return Err("parameterized activation exceeds the frozen CPU int loop domain".into());
    }
    // Aliased strides can make a small allocation describe excessive work.
    // Keep the established bounded graph execution limit independently of span.
    let logical_bytes = rows
        .checked_mul(columns)
        .and_then(|count| count.checked_mul(input_width.max(output_width)))
        .ok_or("activation logical byte extent overflow")?;
    if logical_bytes > MAX_GRAPH_BYTES {
        return Err("parameterized activation exceeds the supported graph byte limit".into());
    }
    let parameters =
        std::array::from_fn(|index| f32::from_bits(tensor.op_params[index + 1] as u32));
    let slope = f32::from_bits(tensor.op_params[0] as u32);
    for row in 0..rows {
        let source_row = row_offset(input, row, leaky)?;
        let destination_row = row_offset(output, row, leaky)?;
        if source_row % input_width != 0 || destination_row % output_width != 0 {
            return Err("parameterized activation has a misaligned scalar row".into());
        }
        for column in 0..columns {
            let from = column
                .checked_mul(input_width)
                .and_then(|offset| source_row.checked_add(offset))
                .ok_or("activation source scalar offset overflow")?;
            let to = column
                .checked_mul(output_width)
                .and_then(|offset| destination_row.checked_add(offset))
                .ok_or("activation destination scalar offset overflow")?;
            memory.map_activation_live(
                pointer,
                tensor.src[0],
                from,
                to,
                destination_kind,
                |value| {
                    if leaky {
                        llama_tensor::leaky_relu_scalar(value, slope)
                    } else {
                        llama_tensor::xielu_prepared_scalar(value, parameters)
                    }
                },
            )?;
        }
    }
    Ok(true)
}

#[cfg(test)]
#[path = "ggml_parameterized_activation_tests.rs"]
mod tests;
