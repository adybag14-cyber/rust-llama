//! Typed addition, timestep construction and matrix precision/hint metadata.
//! Constructors inspect metadata only; real nonempty execution is delegated to
//! the shared checked scalar helpers, including the Hadamard hint's own kernel.
use crate::ggml_context::GgmlContext;
use crate::ggml_memory::{GraphMemory, MAX_GRAPH_BYTES, descriptor};
use crate::{GgmlTensor, Result, ffi, reference, reference_mut};
use llama_tensor::{DType, OpCode, TensorDesc};
use std::ptr;
use std::sync::atomic::AtomicBool;

fn add_shape(a: &GgmlTensor, b: &GgmlTensor) -> Result<[i64; 4]> {
    let dtype = DType::from_id(u32::try_from(a.type_).map_err(|_| "negative ADD_CAST input type")?)
        .map_err(|error| error.to_string())?;
    let repeat = if b.ne.contains(&0) {
        a.ne.contains(&0)
    } else {
        a.ne.iter()
            .zip(b.ne)
            .all(|(&large, small)| large.checked_rem(small) == Some(0))
    };
    if a.ne[0] != b.ne[0]
        || !repeat
        || !(dtype.block_size() > 1 || matches!(dtype, DType::F16 | DType::BF16))
    {
        return Err(
            "ADD_CAST requires repeated equal-width rows and packed, F16 or BF16 first operand"
                .into(),
        );
    }
    // The source leaves B's type and the destination conversion to evaluation.
    Ok(a.ne)
}

/// # Safety
/// Context and source descriptors remain live and exclusively accessible.
unsafe fn allocate(
    context: *mut GgmlContext,
    dtype: i32,
    ne: [i64; 4],
    code: OpCode,
    sources: &[*mut GgmlTensor],
) -> Result<*mut GgmlTensor> {
    let mut metadata = GgmlTensor {
        type_: dtype,
        ne,
        ..GgmlTensor::default()
    };
    let result = unsafe { reference_mut(context)?.tensor_metadata_duplicate(&mut metadata)? };
    let value = unsafe { reference_mut(result)? };
    value.op = code.id() as i32;
    value.src[..sources.len()].copy_from_slice(sources);
    Ok(result)
}

ffi!(
    ggml_add_cast(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
        dtype: i32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let ne = add_shape(unsafe { reference(a)? }, unsafe { reference(b)? })?;
        unsafe { allocate(context, dtype, ne, OpCode::ADD, &[a, b]) }
    }
);

ffi!(
    ggml_timestep_embedding(
        context: *mut GgmlContext,
        timesteps: *mut GgmlTensor,
        dimensions: i32,
        max_period: i32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let rows = unsafe { reference(timesteps)? }.ne[0];
        let result = unsafe {
            allocate(
                context,
                0,
                [i64::from(dimensions), rows, 1, 1],
                OpCode::TIMESTEP_EMBEDDING,
                &[timesteps],
            )?
        };
        unsafe { reference_mut(result)? }.op_params[..2].copy_from_slice(&[dimensions, max_period]);
        Ok(result)
    }
);

fn set_word(value: &mut GgmlTensor, index: usize, word: i32) -> Result<()> {
    if value.op != OpCode::MUL_MAT.id() as i32 {
        return Err("matrix precision/hint setters require MUL_MAT metadata".into());
    }
    value.op_params[index] = word;
    Ok(())
}

ffi!(
    ggml_mul_mat_set_prec(tensor: *mut GgmlTensor, precision: i32) -> (),
    (),
    { set_word(unsafe { reference_mut(tensor)? }, 0, precision) }
);
ffi!(
    ggml_mul_mat_set_hint(tensor: *mut GgmlTensor, hint: i32) -> (),
    (),
    { set_word(unsafe { reference_mut(tensor)? }, 1, hint) }
);

fn aligned_outer(desc: TensorDesc, width: usize) -> bool {
    (1..4).all(|axis| desc.ne[axis] <= 1 || desc.nb[axis].is_multiple_of(width))
}

fn alignment(dtype: DType) -> usize {
    match dtype {
        DType::F32 | DType::I32 | DType::Q8_K => 4,
        DType::F64 | DType::I64 => 8,
        DType::I8 | DType::F8_E4M3 | DType::MXFP4 | DType::NVFP4 => 1,
        _ => 2,
    }
}

/// Bound all helper-sized allocations with checked conservative accounting.
/// This is an additional temporary-work limit, separate from shadow storage.
fn scratch_bound(output: TensorDesc, sources: &[TensorDesc]) -> Result<()> {
    // A self-overlapping destination can have a small physical span and a much
    // larger logical result. Charge the dense result, not its publication span.
    let dense =
        TensorDesc::contiguous(output.dtype, output.ne).map_err(|error| error.to_string())?;
    let mut bytes = dense
        .byte_span()
        .map_err(|error| error.to_string())?
        .checked_mul(3)
        .ok_or("typed helper temporary size overflow")?;
    for source in sources {
        bytes = source
            .byte_span()
            .map_err(|error| error.to_string())?
            .checked_mul(2)
            .and_then(|span| bytes.checked_add(span))
            .and_then(|n| {
                source
                    .elements()
                    .ok()
                    .and_then(|elements| elements.checked_mul(40))
                    .and_then(|extra| n.checked_add(extra))
            })
            .ok_or("typed helper temporary size overflow")?;
    }
    if bytes > MAX_GRAPH_BYTES {
        return Err("typed helper temporary work exceeds the graph byte limit".into());
    }
    Ok(())
}

/// Execute the source-defined paths which cannot be represented by the plain
/// F32 ADD / ordinary MUL_MAT Op. All alias/layout checks precede numerical work.
/// # Safety
/// Common GraphMemory admission has validated live source/destination storage.
pub(crate) unsafe fn execute_if_needed(
    memory: &mut GraphMemory,
    pointer: *mut GgmlTensor,
    tensor: &GgmlTensor,
) -> Result<bool> {
    let code = OpCode::from_id(tensor.op as u32);
    let timestep = code == Some(OpCode::TIMESTEP_EMBEDDING);
    let hadamard = code == Some(OpCode::MUL_MAT) && tensor.op_params[1] == 1;
    let typed_add = code == Some(OpCode::ADD) && unsafe { reference(tensor.src[0])? }.type_ != 0;
    if !(timestep || hadamard || typed_add) {
        return Ok(false);
    }
    let output = descriptor(tensor)?;
    let cancel = AtomicBool::new(false);
    if typed_add {
        let a = descriptor(unsafe { reference(tensor.src[0])? })?;
        let b = descriptor(unsafe { reference(tensor.src[1])? })?;
        if output.ne != a.ne
            || output.nb[0] != output.dtype.type_size()
            || !aligned_outer(output, alignment(output.dtype))
        {
            return Err(
                "typed ADD output requires the first operand's shape and contiguous blocks".into(),
            );
        }
        if (a.dtype.block_size() > 1 || a.dtype == DType::F8_E4M3)
            && output.nb.windows(2).any(|pair| pair[0] > pair[1])
        {
            return Err("packed ADD output requires monotonically increasing strides".into());
        }
        for &source in &tensor.src[..2] {
            if memory.overlap_offset(pointer, source)?.is_some() {
                return Err(
                    "typed ADD output/input overlap requires native live-write execution".into(),
                );
            }
        }
        scratch_bound(output, &[a, b])?;
        let a = memory.snapshot(tensor.src[0])?;
        let b = memory.snapshot(tensor.src[1])?;
        let value = llama_tensor::add_cast(&a, &b, output.dtype, &cancel)
            .map_err(|error| error.to_string())?;
        memory.store(pointer, &value)?;
    } else if timestep {
        let a = descriptor(unsafe { reference(tensor.src[0])? })?;
        let dimensions =
            usize::try_from(tensor.op_params[0]).map_err(|_| "negative timestep dimensions")?;
        if output.dtype != DType::F32
            || output.ne != [dimensions, a.ne[0], 1, 1]
            || (dimensions > 1 && output.nb[0] != 4)
            || !aligned_outer(output, 4)
        {
            return Err(
                "TIMESTEP_EMBEDDING requires its exact F32 row shape and scalar output rows".into(),
            );
        }
        if dimensions > 1 && memory.overlap_offset(pointer, tensor.src[0])?.is_some() {
            return Err("timestep output/input overlap requires native live source reads".into());
        }
        scratch_bound(output, &[a])?;
        let value = llama_tensor::timestep_embedding(
            &memory.snapshot(tensor.src[0])?,
            dimensions,
            tensor.op_params[1],
            &cancel,
        )
        .map_err(|error| error.to_string())?;
        memory.store(pointer, &value)?;
    } else {
        // The hinted path reads no left-matrix payload, including NaN values.
        let b = descriptor(unsafe { reference(tensor.src[1])? })?;
        if output.dtype != DType::F32
            || output.ne != b.ne
            || (b.ne[0] > 1 && output.nb[0] != 4)
            || !aligned_outer(output, 4)
        {
            return Err(
                "Hadamard matrix hint requires a complete F32 output row per RHS row".into(),
            );
        }
        if memory.overlap_offset(pointer, tensor.src[1])?.is_some() {
            return Err("Hadamard output/RHS overlap requires native live source reads".into());
        }
        scratch_bound(output, &[b])?;
        let value = llama_tensor::hadamard_rows(&memory.snapshot(tensor.src[1])?, &cancel)
            .map_err(|error| error.to_string())?;
        memory.store(pointer, &value)?;
    }
    Ok(true)
}

#[cfg(test)]
#[path = "ggml_typed_aux_tests.rs"]
mod tests;
