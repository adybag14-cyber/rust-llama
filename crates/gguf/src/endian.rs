//! Endian-aware GGML tensor payloads.
//!
//! Layouts follow the independent gguf-py/gguf/scripts/gguf_convert_endian.py
//! at ggml-org/llama.cpp 2b4e7f6 (MIT). Widths are the width read by GGML,
//! not necessarily the field's declared C type. In particular, qh is read
//! as a single 32-bit value in the Q5_0 and Q5_1 kernels.
use crate::{Error, Result, invalid};
use llama_quant::DType;
mod wire;
pub use wire::{Summary, convert, convert_file, inspect_file};

#[derive(Clone, Copy)]
enum Layout {
    Bytes,
    Word,
    Half(usize),
    Pair(usize),
    Q5_0,
    Q5_1,
}

fn layout(dtype: DType) -> Result<Layout> {
    use DType::*;
    Ok(match dtype {
        I8 | F8_E4M3 | MXFP4 | NVFP4 => Layout::Bytes,
        I16 | I32 | I64 | F16 | F32 | F64 | BF16 => Layout::Word,
        Q1_0 | Q2_0 | Q4_0 | Q8_0 | IQ4_NL => Layout::Half(0),
        Q4_1 | Q4_K | Q5_K | IQ4_XS => Layout::Pair(0),
        Q5_0 => Layout::Q5_0,
        Q5_1 => Layout::Q5_1,
        Q2_K => Layout::Pair(80),
        Q3_K => Layout::Half(108),
        Q6_K => Layout::Half(208),
        TQ1_0 => Layout::Half(52),
        TQ2_0 => Layout::Half(64),
        PTQ1_0 => Layout::Half(26),
        Q8_1 | Q8_K | IQ2_XXS | IQ2_XS | IQ3_XXS | IQ1_S | IQ3_S | IQ2_S | IQ1_M => {
            return Err(Error::Unsupported(format!(
                "byte order conversion for {dtype:?}"
            )));
        }
    })
}

/// Reverse just the multibyte fields of whole GGML blocks, in either
/// direction. The slice must begin at a block boundary. Unknown layouts
/// and trailing partial blocks fail before any byte is changed.
pub fn swap_blocks(dtype: DType, bytes: &mut [u8]) -> Result<()> {
    let width = dtype.type_size();
    let layout = layout(dtype)?;
    if !bytes.len().is_multiple_of(width) {
        return Err(invalid(format!(
            "partial {dtype:?} block in {} bytes",
            bytes.len()
        )));
    }
    if matches!(layout, Layout::Bytes) {
        return Ok(());
    }
    for block in bytes.chunks_exact_mut(width) {
        match layout {
            Layout::Bytes => {}
            Layout::Word => block.reverse(),
            Layout::Half(i) => block.swap(i, i + 1),
            Layout::Pair(i) => {
                block.swap(i, i + 1);
                block.swap(i + 2, i + 3);
            }
            Layout::Q5_0 => {
                block.swap(0, 1);
                block[2..6].reverse();
            }
            Layout::Q5_1 => {
                block.swap(0, 1);
                block.swap(2, 3);
                block[4..8].reverse();
            }
        }
    }
    Ok(())
}
