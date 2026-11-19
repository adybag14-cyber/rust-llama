//! Pointer-free geometry from the frozen public GGML tensor descriptor.
//!
//! Byte size is the strided span reported by `ggml_nbytes`, rather than the
//! number of logical values. Nonpositive dimensions have an empty span. Raw
//! tensor storage, backend buffers and allocation lifetimes belong to the FFI.

use crate::{Error, Result};
use llama_quant::DType;

fn overflow() -> Error {
    Error::Limit("GGML tensor geometry exceeds the address space".into())
}

/// Copied public dimensions and byte strides, without any borrowed pointers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorGeometry {
    dtype: DType,
    dimensions: [i64; 4],
    strides: [usize; 4],
    bytes: usize,
}

impl TensorGeometry {
    /// Preserve caller-supplied strides. As in the source, adding a descriptor
    /// does not require a contiguous layout or a row divisible by its block.
    pub fn new(dtype: DType, dimensions: [i64; 4], strides: [usize; 4]) -> Result<Self> {
        let mut bytes = 0;
        if dimensions.iter().all(|&value| value > 0) {
            let first = usize::try_from(dimensions[0]).map_err(|_| overflow())?;
            let block = dtype.block_size();
            let start = if block == 1 {
                bytes = dtype.type_size();
                0
            } else {
                bytes = first.checked_mul(strides[0]).ok_or_else(overflow)? / block;
                1
            };
            for index in start..4 {
                let count = usize::try_from(dimensions[index] - 1).map_err(|_| overflow())?;
                bytes = count
                    .checked_mul(strides[index])
                    .and_then(|span| bytes.checked_add(span))
                    .ok_or_else(overflow)?;
            }
        }
        Ok(Self {
            dtype,
            dimensions,
            strides,
            bytes,
        })
    }

    /// The source's set-type operation always reconstructs all four strides,
    /// including when the requested type is unchanged.
    pub fn contiguous(dtype: DType, dimensions: [i64; 4]) -> Result<Self> {
        let block = dtype.block_size() as i64;
        if dimensions[0] % block != 0 {
            return Err(Error::Invalid(
                "tensor row size not divisible by block size of new type".into(),
            ));
        }
        let mut strides = [dtype.type_size(); 4];
        if dimensions.iter().any(|&value| value < 0) {
            // The C expression promotes each signed dimension to size_t for
            // multiplication. These empty-span metadata descriptors never
            // provide payload storage, but their stride bits remain defined.
            strides[1] = strides[0].wrapping_mul((dimensions[0] / block) as usize);
            for index in 2..4 {
                strides[index] = strides[index - 1].wrapping_mul(dimensions[index - 1] as usize);
            }
        } else {
            strides[1] = strides[0]
                .checked_mul(usize::try_from(dimensions[0] / block).map_err(|_| overflow())?)
                .ok_or_else(overflow)?;
            for index in 2..4 {
                strides[index] = strides[index - 1]
                    .checked_mul(usize::try_from(dimensions[index - 1]).map_err(|_| overflow())?)
                    .ok_or_else(overflow)?;
            }
        }
        Self::new(dtype, dimensions, strides)
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }
    pub fn dimensions(&self) -> &[i64; 4] {
        &self.dimensions
    }
    pub fn strides(&self) -> &[usize; 4] {
        &self.strides
    }
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// GGML omits trailing dimensions <= 1, including zero or negative ones.
    pub fn rank(&self) -> usize {
        self.dimensions
            .iter()
            .enumerate()
            .rev()
            .find(|&(index, &value)| index > 0 && value > 1)
            .map_or(1, |(index, _)| index + 1)
    }

    /// Singleton strides need not be canonical. In particular, a one-block
    /// quantized tensor can be contiguous while nb[0] changes its byte span.
    pub fn is_contiguous(&self) -> Result<bool> {
        let block = self.dtype.block_size() as i64;
        let mut next = self.dtype.type_size();
        if self.dimensions[0] != block && self.strides[0] != next {
            return Ok(false);
        }
        if self.dimensions.iter().any(|&value| value < 0) {
            next = next.wrapping_mul((self.dimensions[0] / block) as usize);
            for index in 1..4 {
                if self.dimensions[index] != 1 && self.strides[index] != next {
                    return Ok(false);
                }
                next = next.wrapping_mul(self.dimensions[index] as usize);
            }
        } else {
            next = next
                .checked_mul(usize::try_from(self.dimensions[0] / block).map_err(|_| overflow())?)
                .ok_or_else(overflow)?;
            for index in 1..4 {
                if self.dimensions[index] != 1 && self.strides[index] != next {
                    return Ok(false);
                }
                next = next
                    .checked_mul(usize::try_from(self.dimensions[index]).map_err(|_| overflow())?)
                    .ok_or_else(overflow)?;
            }
        }
        Ok(true)
    }
}
