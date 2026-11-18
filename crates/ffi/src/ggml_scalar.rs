//! Scalar CPU tensor access for the frozen portable CPU profile.
//!
//! Whole-tensor fills use flattened rows separated by `nb[1]`, as in the
//! original CPU functions; indexed access uses all four strides. These are
//! deliberately different layouts. Payload access retains the existing CPU
//! buffer owner checks and never borrows an entire foreign allocation.

use crate::ggml_context::{GgmlContext, dtype};
use crate::ggml_memory;
use crate::{GgmlTensor, Result, ffi, reference, reference_mut};
use llama_quant::{DType, bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16};
use std::ptr;

#[derive(Clone, Copy)]
enum Scalar {
    I32(i32),
    F32(f32),
}

struct ScalarTensor {
    value: GgmlTensor,
    kind: DType,
    shape: [usize; 4],
    elements: usize,
}

impl ScalarTensor {
    /// # Safety
    /// The descriptor is live and the caller synchronizes its payload. The
    /// descriptor and every view descriptor are disjoint from writable bytes.
    unsafe fn new(pointer: *const GgmlTensor) -> Result<Self> {
        let value = unsafe { *reference(pointer)? };
        let kind = dtype(value.type_)?;
        if !matches!(
            kind,
            DType::I8 | DType::I16 | DType::I32 | DType::F16 | DType::BF16 | DType::F32
        ) {
            return Err("GGML scalar CPU access does not support this tensor type".into());
        }
        let mut shape = [0; 4];
        for (dimension, extent) in shape.iter_mut().zip(value.ne) {
            *dimension = usize::try_from(extent).map_err(|_| "negative GGML scalar extent")?;
        }
        let elements = if shape.contains(&0) {
            0
        } else {
            shape.into_iter().try_fold(1usize, |count, extent| {
                count
                    .checked_mul(extent)
                    .filter(|count| *count <= i64::MAX as usize)
                    .ok_or("GGML scalar element count overflow")
            })?
        };
        Ok(Self {
            value,
            kind,
            shape,
            elements,
        })
    }

    fn width(&self) -> usize {
        self.kind.type_size()
    }

    // Frozen ggml_is_contiguous ignores strides of singleton dimensions,
    // including nb[0]. ND scalar accesses also admit repeated aligned elements
    // (for example nb[0] == 0), so graph-layout validation is not substituted.
    fn contiguous(&self) -> Result<bool> {
        let mut stride = self.width();
        for (extent, actual) in self.shape.into_iter().zip(self.value.nb) {
            if extent != 1 && actual != stride {
                return Ok(false);
            }
            stride = stride
                .checked_mul(extent)
                .ok_or("GGML scalar contiguous stride overflow")?;
        }
        Ok(true)
    }

    fn offset_nd(&self, indices: [i32; 4]) -> Result<usize> {
        let mut offset = 0usize;
        for ((index, extent), stride) in indices.into_iter().zip(self.shape).zip(self.value.nb) {
            let index = usize::try_from(index).map_err(|_| "negative GGML scalar index")?;
            if index >= extent {
                return Err("GGML scalar index exceeds its tensor extent".into());
            }
            offset = offset
                .checked_add(
                    index
                        .checked_mul(stride)
                        .ok_or("GGML scalar stride overflow")?,
                )
                .ok_or("GGML scalar offset overflow")?;
        }
        Ok(offset)
    }

    fn offset_1d(&self, index: i32, integer_api: bool) -> Result<usize> {
        let mut index = usize::try_from(index).map_err(|_| "negative GGML scalar index")?;
        if index >= self.elements {
            return Err("GGML scalar index exceeds its tensor element count".into());
        }
        if self.contiguous()? {
            // This GGML_ASSERT exists only in the contiguous i32 APIs. The
            // f32 APIs use packed scalar addresses even when ne[0] == 1 and
            // the otherwise unused nb[0] differs from the scalar width.
            if integer_api && self.value.nb[0] != self.width() {
                return Err("GGML contiguous i32 access requires the scalar block stride".into());
            }
            return index
                .checked_mul(self.width())
                .ok_or_else(|| "GGML scalar packed offset overflow".into());
        }
        let mut indices = [0; 4];
        for (component, extent) in indices.iter_mut().zip(self.shape) {
            // The element-count check excludes zero extents. Since the public
            // flat index is an int, each nonnegative component fits an int.
            *component = (index % extent) as i32;
            index /= extent;
        }
        self.offset_nd(indices)
    }

    // This private byte descriptor describes the bytes the CPU scalar operation
    // actually addresses, not the graph's logical strided span. In particular,
    // a flattened fill can extend beyond that logical span while remaining
    // within its live physical owner. No public descriptor is changed.
    fn byte_window(&self, bytes: usize) -> Result<GgmlTensor> {
        if bytes > isize::MAX as usize {
            return Err("GGML scalar payload exceeds the pointer range".into());
        }
        if bytes != 0 && self.value.data.is_null() {
            return Err("GGML scalar tensor has no allocated payload".into());
        }
        (self.value.data as usize)
            .checked_add(bytes)
            .ok_or("GGML scalar payload address overflow")?;
        let mut window = self.value;
        window.type_ = DType::I8 as i32;
        window.ne = [bytes as i64, 1, 1, 1];
        window.nb = [1, bytes, bytes, bytes];
        Ok(window)
    }

    fn scalar_window(&self, offset: usize) -> Result<GgmlTensor> {
        let end = offset
            .checked_add(self.width())
            .ok_or("GGML scalar range overflow")?;
        let window = self.byte_window(end)?;
        let address = (window.data as usize)
            .checked_add(offset)
            .ok_or("GGML scalar address overflow")?;
        if !address.is_multiple_of(self.width()) {
            return Err("GGML scalar address is not aligned for its tensor type".into());
        }
        Ok(window)
    }

    /// # Safety
    /// The selected scalar is initialized and belongs to the live foreign
    /// allocation; the inherited memory helper checks any CPU buffer owner.
    unsafe fn read(&self, offset: usize) -> Result<[u8; 4]> {
        let window = self.scalar_window(offset)?;
        let mut bytes = [0; 4];
        unsafe { ggml_memory::read(&window, offset, &mut bytes[..self.width()])? };
        Ok(bytes)
    }

    /// # Safety
    /// The selected scalar is exclusively writable. Only local value bytes
    /// are borrowed, so repeated or partially overlapping views remain valid.
    unsafe fn write(&self, offset: usize, value: Scalar) -> Result<()> {
        let window = self.scalar_window(offset)?;
        let bytes = encode(self.kind, value)?;
        unsafe { ggml_memory::write(&window, offset, &bytes[..self.width()]) }
    }

    /// # Safety
    /// Every flattened row is physically backed, aligned, and exclusively
    /// writable even when the logical descriptor's nb[2]/nb[3] say otherwise.
    unsafe fn fill(&self, value: Scalar) -> Result<()> {
        if self.value.nb[0] != self.width() {
            return Err("GGML scalar fill requires the scalar block stride".into());
        }
        let columns = self.shape[0];
        let rows = self.shape[1..].iter().try_fold(1usize, |count, extent| {
            count
                .checked_mul(*extent)
                .ok_or("GGML scalar row count overflow")
        })?;
        if columns > i32::MAX as usize || rows > i32::MAX as usize {
            return Err("GGML scalar fill dimensions exceed the source int range".into());
        }
        if self.elements > crate::MAX_FOREIGN_ELEMENTS {
            return Err("GGML scalar fill exceeds the supported element limit".into());
        }
        if rows == 0 {
            return Ok(());
        }
        // The C row helper converts its value argument even when columns == 0.
        // With no rows, that conversion is never evaluated.
        let bytes = encode(self.kind, value)?;
        if columns == 0 {
            return Ok(());
        }
        let row_bytes = columns
            .checked_mul(self.width())
            .ok_or("GGML scalar row byte count overflow")?;
        let span = (rows - 1)
            .checked_mul(self.value.nb[1])
            .and_then(|offset| offset.checked_add(row_bytes))
            .ok_or("GGML scalar fill span overflow")?;
        let window = self.byte_window(span)?;
        if !(window.data as usize).is_multiple_of(self.width())
            || rows > 1 && !self.value.nb[1].is_multiple_of(self.width())
        {
            return Err("GGML scalar fill rows are not aligned for their tensor type".into());
        }
        for row in 0..rows {
            let row_offset = row * self.value.nb[1];
            for column in 0..columns {
                // Every offset is within the checked flattened span. The
                // immutable window causes owner validation to cover that
                // complete span before the first store, without a payload
                // snapshot or a mutable borrow of an aliased allocation.
                unsafe {
                    ggml_memory::write(
                        &window,
                        row_offset + column * self.width(),
                        &bytes[..self.width()],
                    )?
                };
            }
        }
        Ok(())
    }
}

fn encode(kind: DType, value: Scalar) -> Result<[u8; 4]> {
    let mut bytes = [0; 4];
    if let Scalar::I32(value) = value {
        match kind {
            DType::I8 => bytes[0] = value as i8 as u8,
            DType::I16 => bytes[..2].copy_from_slice(&(value as i16).to_ne_bytes()),
            DType::I32 => bytes = value.to_ne_bytes(),
            _ => return encode(kind, Scalar::F32(value as f32)),
        }
        return Ok(bytes);
    }
    let Scalar::F32(value) = value else {
        unreachable!("the integer variant returned above")
    };
    match kind {
        DType::I8 | DType::I16 | DType::I32 => {
            // C float-to-integer overflow/nonfinite conversion is undefined.
            // Retain the existing checked conversion instead of emulating it.
            let output = &mut bytes[..kind.type_size()];
            llama_quant::convert_f32_to_integer_into(kind, &[value], output)
                .map_err(|error| error.to_string())?;
            if cfg!(target_endian = "big") {
                output.reverse();
            }
        }
        DType::F16 => bytes[..2].copy_from_slice(&f32_to_f16(value).to_ne_bytes()),
        DType::BF16 => bytes[..2].copy_from_slice(&f32_to_bf16(value).to_ne_bytes()),
        DType::F32 => bytes = value.to_ne_bytes(),
        _ => return Err("GGML scalar CPU access does not support this tensor type".into()),
    }
    Ok(bytes)
}

fn decode_f32(kind: DType, bytes: [u8; 4]) -> Result<f32> {
    Ok(match kind {
        DType::I8 => (bytes[0] as i8) as f32,
        DType::I16 => i16::from_ne_bytes([bytes[0], bytes[1]]) as f32,
        DType::I32 => i32::from_ne_bytes(bytes) as f32,
        DType::F16 => f16_to_f32(u16::from_ne_bytes([bytes[0], bytes[1]])),
        DType::BF16 => bf16_to_f32(u16::from_ne_bytes([bytes[0], bytes[1]])),
        DType::F32 => f32::from_ne_bytes(bytes),
        _ => return Err("GGML scalar CPU access does not support this tensor type".into()),
    })
}

fn decode_i32(kind: DType, bytes: [u8; 4]) -> Result<i32> {
    match kind {
        DType::I8 => Ok((bytes[0] as i8) as i32),
        DType::I16 => Ok(i16::from_ne_bytes([bytes[0], bytes[1]]) as i32),
        DType::I32 => Ok(i32::from_ne_bytes(bytes)),
        _ => {
            let value = decode_f32(kind, bytes)?;
            let mut output = [0; 4];
            llama_quant::convert_f32_to_integer_into(DType::I32, &[value], &mut output)
                .map_err(|error| error.to_string())?;
            Ok(i32::from_le_bytes(output))
        }
    }
}

unsafe fn new_scalar(context: *mut GgmlContext, value: Scalar) -> Result<*mut GgmlTensor> {
    let context = unsafe { reference_mut(context)? };
    if context.no_alloc() {
        return Err("GGML scalar constructor requires an allocating context".into());
    }
    let kind = match value {
        Scalar::I32(_) => DType::I32,
        Scalar::F32(_) => DType::F32,
    };
    let result = unsafe { context.tensor(kind as i32, [1; 4], None, ptr::null_mut(), 0)? };
    // The context owns a fresh, aligned four-byte payload. No fallible numeric
    // conversion remains for these two exact constructor types.
    let tensor = unsafe { ScalarTensor::new(result)? };
    unsafe { tensor.write(0, value)? };
    Ok(result)
}

ffi!(
    ggml_new_i32(context: *mut GgmlContext, value: i32) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { new_scalar(context, Scalar::I32(value)) } }
);
ffi!(
    ggml_new_f32(context: *mut GgmlContext, value: f32) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { new_scalar(context, Scalar::F32(value)) } }
);
ffi!(
    ggml_set_i32(tensor: *mut GgmlTensor, value: i32) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        unsafe { ScalarTensor::new(tensor)?.fill(Scalar::I32(value))? };
        Ok(tensor)
    }
);
ffi!(
    ggml_set_f32(tensor: *mut GgmlTensor, value: f32) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        unsafe { ScalarTensor::new(tensor)?.fill(Scalar::F32(value))? };
        Ok(tensor)
    }
);
ffi!(
    ggml_get_i32_1d(tensor: *const GgmlTensor, index: i32) -> i32,
    0,
    {
        let tensor = unsafe { ScalarTensor::new(tensor)? };
        let offset = tensor.offset_1d(index, true)?;
        decode_i32(tensor.kind, unsafe { tensor.read(offset)? })
    }
);
ffi!(
    ggml_set_i32_1d(tensor: *const GgmlTensor, index: i32, value: i32) -> (),
    (),
    {
        let tensor = unsafe { ScalarTensor::new(tensor)? };
        let offset = tensor.offset_1d(index, true)?;
        unsafe { tensor.write(offset, Scalar::I32(value)) }
    }
);
ffi!(
    ggml_get_i32_nd(tensor: *const GgmlTensor, i0: i32, i1: i32, i2: i32, i3: i32) -> i32,
    0,
    {
        let tensor = unsafe { ScalarTensor::new(tensor)? };
        let offset = tensor.offset_nd([i0, i1, i2, i3])?;
        decode_i32(tensor.kind, unsafe { tensor.read(offset)? })
    }
);
ffi!(
    ggml_set_i32_nd(
        tensor: *const GgmlTensor,
        i0: i32,
        i1: i32,
        i2: i32,
        i3: i32,
        value: i32,
    ) -> (),
    (),
    {
        let tensor = unsafe { ScalarTensor::new(tensor)? };
        let offset = tensor.offset_nd([i0, i1, i2, i3])?;
        unsafe { tensor.write(offset, Scalar::I32(value)) }
    }
);
ffi!(
    ggml_get_f32_1d(tensor: *const GgmlTensor, index: i32) -> f32,
    0.0,
    {
        let tensor = unsafe { ScalarTensor::new(tensor)? };
        let offset = tensor.offset_1d(index, false)?;
        decode_f32(tensor.kind, unsafe { tensor.read(offset)? })
    }
);
ffi!(
    ggml_set_f32_1d(tensor: *const GgmlTensor, index: i32, value: f32) -> (),
    (),
    {
        let tensor = unsafe { ScalarTensor::new(tensor)? };
        let offset = tensor.offset_1d(index, false)?;
        unsafe { tensor.write(offset, Scalar::F32(value)) }
    }
);
ffi!(
    ggml_get_f32_nd(tensor: *const GgmlTensor, i0: i32, i1: i32, i2: i32, i3: i32) -> f32,
    0.0,
    {
        let tensor = unsafe { ScalarTensor::new(tensor)? };
        let offset = tensor.offset_nd([i0, i1, i2, i3])?;
        decode_f32(tensor.kind, unsafe { tensor.read(offset)? })
    }
);
ffi!(
    ggml_set_f32_nd(
        tensor: *const GgmlTensor,
        i0: i32,
        i1: i32,
        i2: i32,
        i3: i32,
        value: f32,
    ) -> (),
    (),
    {
        let tensor = unsafe { ScalarTensor::new(tensor)? };
        let offset = tensor.offset_nd([i0, i1, i2, i3])?;
        unsafe { tensor.write(offset, Scalar::F32(value)) }
    }
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml_storage::CpuBuffer;
    use crate::ggml_types::GgmlInitParams;

    #[test]
    fn noncontiguous_flat_and_nd_indices_select_the_same_address() {
        let value = GgmlTensor {
            type_: DType::F32 as i32,
            ne: [2, 3, 2, 2],
            nb: [8, 32, 128, 512],
            ..GgmlTensor::default()
        };
        // SAFETY: metadata only; the local descriptor is live and no payload
        // operation runs in this address-equivalence check.
        let tensor = unsafe { ScalarTensor::new(&value).unwrap() };
        for i3 in 0..2 {
            for i2 in 0..2 {
                for i1 in 0..3 {
                    for i0 in 0..2 {
                        let flat = i0 + 2 * (i1 + 3 * (i2 + 2 * i3));
                        assert_eq!(
                            tensor.offset_1d(flat, false).unwrap(),
                            tensor.offset_nd([i0, i1, i2, i3]).unwrap()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn singleton_stride_has_the_source_integer_assertion_boundary() {
        let value = GgmlTensor {
            type_: DType::F32 as i32,
            ne: [1, 2, 1, 1],
            nb: [0, 4, 0, 0],
            ..GgmlTensor::default()
        };
        // SAFETY: this check uses only the live local descriptor.
        let tensor = unsafe { ScalarTensor::new(&value).unwrap() };
        assert!(tensor.offset_1d(1, true).is_err());
        assert_eq!(
            tensor.offset_1d(1, false).unwrap(),
            tensor.offset_nd([0, 1, 0, 0]).unwrap()
        );
        assert!(tensor.offset_1d(-1, false).is_err());
        assert!(tensor.offset_nd([0, 2, 0, 0]).is_err());
    }

    #[test]
    fn rejected_numeric_conversion_preserves_the_complete_owner() {
        for kind in [DType::I8, DType::I16, DType::I32] {
            let owner = CpuBuffer::from_bytes(&[0xa5; 128], 128).unwrap();
            let width = kind.type_size();
            let mut value = GgmlTensor {
                type_: kind as i32,
                ne: [4, 2, 1, 1],
                nb: [width, 8 * width, 16 * width, 16 * width],
                ..GgmlTensor::default()
            };
            CpuBuffer::bind_tensor(&owner, &mut value, 32).unwrap();
            // SAFETY: this test exclusively owns the owner and descriptor.
            unsafe {
                let before = owner.snapshot().unwrap();
                let tensor = ScalarTensor::new(&value).unwrap();
                for input in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
                    assert!(tensor.write(0, Scalar::F32(input)).is_err());
                    assert!(tensor.fill(Scalar::F32(input)).is_err());
                    assert_eq!(owner.snapshot().unwrap(), before);
                }
            }
        }
    }

    #[test]
    fn empty_row_iteration_skips_value_conversion_and_constructor_requires_storage() {
        let value = GgmlTensor {
            type_: DType::I32 as i32,
            ne: [4, 0, 1, 1],
            nb: [4, 16, 0, 0],
            ..GgmlTensor::default()
        };
        // SAFETY: zero rows perform no payload access. The separate context is
        // exclusively owned and the constructor must reject before allocation.
        unsafe {
            ScalarTensor::new(&value)
                .unwrap()
                .fill(Scalar::F32(f32::NAN))
                .unwrap();
            let mut context = GgmlContext::new(GgmlInitParams {
                mem_size: 1024,
                mem_buffer: ptr::null_mut(),
                no_alloc: 1,
            })
            .unwrap();
            let before = context.used();
            assert!(new_scalar(&mut *context, Scalar::I32(7)).is_err());
            assert_eq!(context.used(), before);
        }
    }
}
