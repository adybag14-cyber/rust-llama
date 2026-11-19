//! Pure public GGML descriptor queries from the frozen scalar contract.
//!
//! Queries borrow metadata only. Signed extents, short-circuit order and defined
//! size_t wrapping follow the C expressions; source-undefined arithmetic remains
//! a checked error. Constructor and payload validation stay separate.

use crate::ggml_metadata::type_layout;
use crate::{GgmlTensor, Result, ffi, reference};

fn stride_product(stride: usize, extent: i64) -> Result<usize> {
    if usize::BITS >= 64 {
        Ok(stride.wrapping_mul(extent as usize))
    } else {
        // int64_t represents every size_t on 32-bit targets. The multiplication
        // is signed; assignment to size_t happens after that checked product.
        (stride as i64)
            .checked_mul(extent)
            .map(|value| value as usize)
            .ok_or_else(|| "GGML contiguity query has undefined signed overflow".into())
    }
}

/// Check dimensions below `end`, permitting padding in dimensions 1..=relaxed.
/// A single block permits any nb[0]; singleton dimensions permit any stride.
/// Keep the original early returns before divisions or later multiplications.
pub(crate) fn contiguous(tensor: &GgmlTensor, relaxed: usize, end: usize) -> Result<bool> {
    let (mut next, block) = type_layout(tensor.type_)?;
    if tensor.ne[0] != block && tensor.nb[0] != next {
        return Ok(false);
    }
    let blocks = tensor.ne[0]
        .checked_div(block)
        .ok_or("GGML contiguity query has a zero block size")?;
    next = stride_product(next, blocks)?;
    for (index, &extent) in tensor.ne.iter().enumerate().take(end).skip(1) {
        if index > relaxed {
            if extent != 1 && tensor.nb[index] != next {
                return Ok(false);
            }
            next = stride_product(next, extent)?;
        } else {
            next = stride_product(tensor.nb[index], extent)?;
        }
    }
    Ok(true)
}

fn contiguously_allocated(tensor: &GgmlTensor) -> Result<bool> {
    let bytes = crate::ggml_geometry::bytes(tensor)?;
    let count = crate::ggml_geometry::elements(&tensor.ne)?;
    let (size, block) = type_layout(tensor.type_)?;
    if block == 0 {
        return Err("GGML allocation query has a zero block size".into());
    }
    if usize::BITS >= 64 {
        let dense = (count as usize).wrapping_mul(size) / block as usize;
        Ok(bytes == dense)
    } else {
        let dense = count
            .checked_mul(size as i64)
            .and_then(|value| value.checked_div(block))
            .ok_or("GGML allocation query has undefined signed overflow")?;
        // Unlike ggml_row_size, the C expression is compared before a size_t
        // return conversion: its signed int64_t right side must stay signed.
        Ok(bytes as i64 == dense)
    }
}

fn can_repeat(source: &GgmlTensor, destination: &GgmlTensor) -> Result<bool> {
    if source.ne.contains(&0) {
        return Ok(destination.ne.contains(&0));
    }
    for (&extent, &target) in source.ne.iter().zip(&destination.ne) {
        let remainder = target
            .checked_rem(extent)
            .ok_or("GGML repeat query has undefined signed division overflow")?;
        if remainder != 0 {
            return Ok(false);
        }
    }
    Ok(true)
}

ffi!(ggml_element_size(tensor: *const GgmlTensor) -> usize, 0, {
    Ok(type_layout(unsafe { reference(tensor)? }.type_)?.0)
});
ffi!(
    ggml_is_transposed(tensor: *const GgmlTensor) -> bool,
    false,
    {
        let tensor = unsafe { reference(tensor)? };
        Ok(tensor.nb[0] > tensor.nb[1])
    }
);
ffi!(
    ggml_is_permuted(tensor: *const GgmlTensor) -> bool,
    false,
    {
        let tensor = unsafe { reference(tensor)? };
        Ok(tensor.nb.windows(2).any(|pair| pair[0] > pair[1]))
    }
);
ffi!(ggml_is_empty(tensor: *const GgmlTensor) -> bool, false, {
    Ok(unsafe { reference(tensor)? }.ne.contains(&0))
});
ffi!(ggml_is_view(tensor: *const GgmlTensor) -> bool, false, {
    Ok(!unsafe { reference(tensor)? }.view_src.is_null())
});
ffi!(ggml_is_scalar(tensor: *const GgmlTensor) -> bool, false, {
    Ok(unsafe { reference(tensor)? }.ne == [1; 4])
});
ffi!(ggml_is_vector(tensor: *const GgmlTensor) -> bool, false, {
    Ok(unsafe { reference(tensor)? }.ne[1..] == [1; 3])
});
ffi!(ggml_is_matrix(tensor: *const GgmlTensor) -> bool, false, {
    Ok(unsafe { reference(tensor)? }.ne[2..] == [1; 2])
});
ffi!(ggml_is_3d(tensor: *const GgmlTensor) -> bool, false, {
    Ok(unsafe { reference(tensor)? }.ne[3] == 1)
});
ffi!(ggml_n_dims(tensor: *const GgmlTensor) -> i32, 0, {
    let tensor = unsafe { reference(tensor)? };
    for index in (1..4).rev() {
        if tensor.ne[index] > 1 {
            return Ok(index as i32 + 1);
        }
    }
    Ok(1)
});
ffi!(
    ggml_is_contiguous_0(tensor: *const GgmlTensor) -> bool,
    false,
    { contiguous(unsafe { reference(tensor)? }, 0, 4) }
);
ffi!(
    ggml_is_contiguous_1(tensor: *const GgmlTensor) -> bool,
    false,
    { contiguous(unsafe { reference(tensor)? }, 1, 4) }
);
ffi!(
    ggml_is_contiguous_2(tensor: *const GgmlTensor) -> bool,
    false,
    { contiguous(unsafe { reference(tensor)? }, 2, 4) }
);
ffi!(
    ggml_is_contiguous_to_1(tensor: *const GgmlTensor) -> bool,
    false,
    { contiguous(unsafe { reference(tensor)? }, 0, 1) }
);
ffi!(
    ggml_is_contiguous_to_2(tensor: *const GgmlTensor) -> bool,
    false,
    { contiguous(unsafe { reference(tensor)? }, 0, 2) }
);
ffi!(
    ggml_is_contiguous_to_3(tensor: *const GgmlTensor) -> bool,
    false,
    { contiguous(unsafe { reference(tensor)? }, 0, 3) }
);
ffi!(
    ggml_is_contiguously_allocated(tensor: *const GgmlTensor) -> bool,
    false,
    { contiguously_allocated(unsafe { reference(tensor)? }) }
);
ffi!(
    ggml_is_contiguous_channels(tensor: *const GgmlTensor) -> bool,
    false,
    {
        let tensor = unsafe { reference(tensor)? };
        Ok(tensor.nb[0] > tensor.nb[2]
            && tensor.nb[1] > tensor.nb[0]
            && tensor.nb[2] == type_layout(tensor.type_)?.0)
    }
);
ffi!(
    ggml_is_contiguous_rows(tensor: *const GgmlTensor) -> bool,
    false,
    {
        let tensor = unsafe { reference(tensor)? };
        let (size, block) = type_layout(tensor.type_)?;
        Ok(tensor.ne[0] == block || tensor.nb[0] == size)
    }
);
ffi!(
    ggml_are_same_shape(left: *const GgmlTensor, right: *const GgmlTensor) -> bool,
    false,
    { Ok(unsafe { reference(left)? }.ne == unsafe { reference(right)? }.ne) }
);
ffi!(
    ggml_are_same_stride(left: *const GgmlTensor, right: *const GgmlTensor) -> bool,
    false,
    { Ok(unsafe { reference(left)? }.nb == unsafe { reference(right)? }.nb) }
);
ffi!(
    ggml_can_repeat(source: *const GgmlTensor, destination: *const GgmlTensor) -> bool,
    false,
    {
        can_repeat(unsafe { reference(source)? }, unsafe {
            reference(destination)?
        })
    }
);

#[cfg(test)]
#[path = "ggml_layout_domain_tests.rs"]
mod domain_tests;
