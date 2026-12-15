//! Frozen GGML descriptor queries. No tensor allocation or graph scheduling.
//! Backing-memory transfer remains exclusive to registered handles.
#[cfg(test)]
pub(crate) use crate::user_model::callback::{ggml_nbytes, ggml_nelements};
use crate::{GgmlTensor, ffi, reference, reference_mut};
use llama_tensor::OpCode;

ffi!(ggml_type_size(kind: i32) -> usize, 0, {
    Ok(crate::ggml_metadata::type_layout(kind)?.0)
});
ffi!(ggml_blck_size(kind: i32) -> i64, 0, {
    Ok(crate::ggml_metadata::type_layout(kind)?.1)
});
ffi!(
    ggml_is_contiguous(tensor: *const GgmlTensor) -> bool,
    false,
    { crate::ggml_layout::contiguous(unsafe { reference(tensor)? }, 0, 4) }
);
ffi!(
    ggml_prec_set_acc(tensor: *mut GgmlTensor, precision: i32) -> bool,
    false,
    {
        let tensor = unsafe { reference_mut(tensor)? };
        match OpCode::from_id(tensor.op as u32) {
            Some(OpCode::MUL_MAT | OpCode::MUL_MAT_ID) => tensor.op_params[0] = precision,
            Some(OpCode::FLASH_ATTN_EXT) => tensor.op_params[3] = precision,
            _ => return Ok(false),
        }
        Ok(true)
    }
);
