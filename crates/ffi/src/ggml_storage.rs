//! Owned CPU payloads shared by model tensors and general GGML contexts.
//!
//! The frozen CPU buffer alignment is `TENSOR_ALIGNMENT == 32`. A public tensor
//! borrows its buffer and data pointers; an owning arena/context must keep an
//! `Arc<CpuBuffer>` alive. The handle is the stable Arc allocation address, not a
//! second registry. Byte reads and writes are unsafe because retained foreign
//! payload pointers can bypass Rust borrowing. The caller must synchronize them.

use crate::{GgmlTensor, Result};
use llama_gguf::tensor::TensorGeometry;
use llama_quant::DType;
use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ffi::c_void;
use std::mem::align_of;
use std::ptr::{self, NonNull};
use std::sync::Arc;
use std::sync::atomic::{AtomicI32, Ordering};

pub(crate) const CPU_ALIGNMENT: usize = 32;
const OWNED_ALIGNMENT: usize = 64;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum CpuBufferKind {
    OwnedType,
    MappedType,
}

/// An allocation's address is stable across descriptor and Arc moves.
/// No safe method returns a Rust reference to the payload or changes its bytes.
pub(crate) struct CpuBuffer {
    allocation: NonNull<u8>,
    layout: Option<Layout>,
    len: usize,
    kind: CpuBufferKind,
    usage: AtomicI32,
}

// SAFETY: allocation ownership may move between threads. Access to its bytes is
// exposed only as raw pointers or through unsafe methods requiring exclusive
// mutation/no concurrent mutation. Arc keeps the allocation alive for owners.
unsafe impl Send for CpuBuffer {}
// SAFETY: shared access to metadata is immutable. Unsafe byte access has the
// synchronization contract above; no safe method creates aliased references.
unsafe impl Sync for CpuBuffer {}

impl CpuBuffer {
    pub(crate) fn allocate(bytes: usize, max_bytes: usize) -> Result<Arc<Self>> {
        Self::allocate_with_kind(bytes, max_bytes, CpuBufferKind::OwnedType)
    }

    pub(crate) fn allocate_with_kind(
        bytes: usize,
        max_bytes: usize,
        kind: CpuBufferKind,
    ) -> Result<Arc<Self>> {
        if bytes > max_bytes {
            return Err("CPU buffer byte limit exceeded".into());
        }
        // Rust allocation APIs require a nonzero layout. Logical zero-length
        // buffers still have a stable, aligned address and expose zero bytes.
        let layout = Layout::from_size_align(bytes.max(1), OWNED_ALIGNMENT)
            .map_err(|_| "CPU buffer allocation size overflow".to_string())?;
        // SAFETY: layout is nonzero and valid. Null is handled without dereference.
        let allocation = NonNull::new(unsafe { alloc_zeroed(layout) })
            .ok_or_else(|| "CPU buffer allocation failed".to_string())?;
        Ok(Arc::new(Self {
            allocation,
            layout: Some(layout),
            len: bytes,
            kind,
            usage: AtomicI32::new(0),
        }))
    }

    /// # Safety
    /// Pointer owns no Rust allocation. The caller keeps the aligned bytes live
    /// and synchronizes all accesses until every buffer/tensor borrow is gone.
    pub(crate) unsafe fn mapped(pointer: *mut u8, bytes: usize) -> Result<Arc<Self>> {
        if !(pointer as usize).is_multiple_of(CPU_ALIGNMENT)
            || bytes > isize::MAX as usize
            || pointer.is_null() && bytes != 0
        {
            return Err("mapped CPU buffer needs a live 32-byte-aligned payload".into());
        }
        (pointer as usize)
            .checked_add(bytes)
            .ok_or("mapped CPU buffer address overflow")?;
        Ok(Arc::new(Self {
            allocation: NonNull::new(pointer).unwrap_or_else(NonNull::dangling),
            layout: None,
            len: bytes,
            kind: CpuBufferKind::MappedType,
            usage: AtomicI32::new(0),
        }))
    }

    #[cfg(test)]
    pub(crate) fn from_bytes(bytes: &[u8], max_bytes: usize) -> Result<Arc<Self>> {
        let buffer = Self::allocate(bytes.len(), max_bytes)?;
        // SAFETY: the new allocation has not been exposed to any other owner.
        unsafe { buffer.write(0, bytes)? };
        Ok(buffer)
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn data(&self) -> *mut u8 {
        if self.len == 0 {
            ptr::null_mut()
        } else {
            self.allocation.as_ptr()
        }
    }

    pub(crate) fn kind(&self) -> CpuBufferKind {
        self.kind
    }
    pub(crate) fn usage(&self) -> i32 {
        self.usage.load(Ordering::Relaxed)
    }
    pub(crate) fn set_usage(&self, value: i32) {
        self.usage.store(value, Ordering::Relaxed);
    }

    /// # Safety
    /// The complete allocation is exclusive, including retained foreign pointers.
    pub(crate) unsafe fn fill(&self, offset: usize, bytes: usize, value: u8) -> Result<()> {
        let pointer = self.range_pointer(offset, bytes)?;
        if bytes != 0 {
            unsafe { ptr::write_bytes(pointer, value, bytes) };
        }
        Ok(())
    }

    /// Borrowed opaque handle. A caller must not free this borrowed reference.
    /// A public owned-buffer constructor must separately transfer an Arc count.
    pub(crate) fn handle(buffer: &Arc<Self>) -> *mut c_void {
        Arc::as_ptr(buffer).cast_mut().cast()
    }

    /// Point an already initialized descriptor at a checked range of this buffer.
    /// The descriptor borrows the allocation: retain an owner for its lifetime.
    /// Views keep their existing view metadata; their source must remain alive.
    pub(crate) fn bind_tensor(
        buffer: &Arc<Self>,
        tensor: &mut GgmlTensor,
        offset: usize,
    ) -> Result<()> {
        let bytes = tensor_nbytes(tensor)?;
        let pointer = buffer.range_pointer(offset, bytes)?;
        tensor.data = pointer.cast();
        tensor.buffer = Self::handle(buffer);
        Ok(())
    }

    fn range_pointer(&self, offset: usize, bytes: usize) -> Result<*mut u8> {
        let end = offset
            .checked_add(bytes)
            .ok_or_else(|| "CPU buffer range overflow".to_string())?;
        if end > self.len {
            return Err("CPU buffer range exceeds its allocation".into());
        }
        // SAFETY: offset is within the allocation, or its one-past endpoint.
        Ok(unsafe { self.allocation.as_ptr().add(offset) })
    }

    /// Copy without exposing a borrowed slice into foreign-visible storage.
    ///
    /// # Safety
    /// No thread or callback may write the source allocation during this call.
    /// The destination must not overlap the source range.
    pub(crate) unsafe fn read(&self, offset: usize, destination: &mut [u8]) -> Result<()> {
        let source = self.range_pointer(offset, destination.len())?;
        reject_overlap(source, destination.as_ptr(), destination.len())?;
        // SAFETY: range is checked; the caller supplies an exclusive destination
        // and synchronization. reject_overlap establishes memcpy's precondition.
        unsafe { ptr::copy_nonoverlapping(source, destination.as_mut_ptr(), destination.len()) };
        Ok(())
    }

    /// # Safety
    /// The caller has exclusive access to the destination payload range, including
    /// retained raw pointers. Source bytes must not overlap the destination.
    pub(crate) unsafe fn write(&self, offset: usize, source: &[u8]) -> Result<()> {
        let destination = self.range_pointer(offset, source.len())?;
        reject_overlap(source.as_ptr(), destination, source.len())?;
        // SAFETY: bounds and overlap are checked; exclusivity belongs to caller.
        unsafe { ptr::copy_nonoverlapping(source.as_ptr(), destination, source.len()) };
        Ok(())
    }

    /// # Safety
    /// No thread or callback may mutate the payload until the copy completes.
    pub(crate) unsafe fn snapshot(&self) -> Result<Vec<u8>> {
        let mut result = Vec::new();
        result
            .try_reserve_exact(self.len)
            .map_err(|_| "CPU buffer snapshot allocation failed".to_string())?;
        result.resize(self.len, 0);
        // SAFETY: fresh destination does not alias, synchronization is caller's.
        unsafe { self.read(0, &mut result)? };
        Ok(result)
    }

    /// Compare a retained snapshot without allocating on unchanged decode paths.
    ///
    /// # Safety
    /// No thread or callback may mutate this allocation or the expected bytes
    /// until the comparison completes, including through retained raw pointers.
    pub(crate) unsafe fn equals(&self, expected: &[u8]) -> Result<bool> {
        if expected.len() != self.len {
            return Ok(false);
        }
        if self.len == 0 {
            return Ok(true);
        }
        // SAFETY: allocation is initialized, live, and bounded by its checked
        // Layout. The caller excludes every writer for this temporary borrow.
        let actual = unsafe { std::slice::from_raw_parts(self.data(), self.len) };
        Ok(actual == expected)
    }

    fn payload_offset(&self, tensor: &GgmlTensor, bytes: usize) -> Result<usize> {
        if tensor.data.is_null() {
            return Err("GGML tensor has no allocated payload".into());
        }
        let offset = (tensor.data as usize)
            .checked_sub(self.data() as usize)
            .ok_or_else(|| "GGML tensor payload precedes its CPU buffer".to_string())?;
        self.range_pointer(offset, bytes)?;
        Ok(offset)
    }
}

impl Drop for CpuBuffer {
    fn drop(&mut self) {
        // SAFETY: this is the last owning Arc; allocation/layout are unchanged
        // since allocate. Borrowed foreign pointers must no longer be in use.
        if let Some(layout) = self.layout {
            unsafe { dealloc(self.allocation.as_ptr(), layout) };
        }
    }
}

fn reject_overlap(source: *const u8, destination: *const u8, bytes: usize) -> Result<()> {
    let source = source as usize;
    let destination = destination as usize;
    let source_end = source
        .checked_add(bytes)
        .ok_or_else(|| "CPU source address overflow".to_string())?;
    let destination_end = destination
        .checked_add(bytes)
        .ok_or_else(|| "CPU destination address overflow".to_string())?;
    if bytes != 0 && source < destination_end && destination < source_end {
        return Err("overlapping CPU buffer copy ranges".into());
    }
    Ok(())
}

pub(crate) fn align_offset(offset: usize) -> Result<usize> {
    offset
        .checked_add(CPU_ALIGNMENT - 1)
        .map(|value| value & !(CPU_ALIGNMENT - 1))
        .ok_or_else(|| "CPU buffer aligned offset overflow".to_string())
}

/// Storage span for valid descriptors, including view holes. The shared GGUF
/// geometry implements frozen ggml_nbytes arithmetic. Allocation callers also
/// require nonnegative dimensions and complete quantization blocks.
pub(crate) fn tensor_nbytes(tensor: &GgmlTensor) -> Result<usize> {
    let id = u32::try_from(tensor.type_).map_err(|_| "negative GGML tensor type".to_string())?;
    let dtype = DType::from_id(id).map_err(|error| error.to_string())?;
    let mut ne = [0usize; 4];
    for (out, &dimension) in ne.iter_mut().zip(&tensor.ne) {
        *out = usize::try_from(dimension)
            .map_err(|_| "negative or unrepresentable GGML tensor dimension".to_string())?;
    }
    if ne.contains(&0) {
        return Ok(0);
    }
    // The frozen single-block exception permits any nb[0]. This helper
    // retains the declared ggml_nbytes span; checked tensor execution
    // separately requires the full physical block through byte_span.
    if !ne[0].is_multiple_of(dtype.block_size())
        || ne[0] != dtype.block_size() && tensor.nb[0] < dtype.type_size()
    {
        return Err("invalid GGML tensor block geometry".into());
    }
    TensorGeometry::new(dtype, tensor.ne, tensor.nb)
        .map(|geometry| geometry.bytes())
        .map_err(|error| error.to_string())
}

/// # Safety
/// The tensor and its optional view source are live descriptors from this
/// library. The selected handle borrows a live CpuBuffer Arc allocation.
pub(crate) unsafe fn tensor_buffer<'a>(tensor: &GgmlTensor) -> Result<&'a CpuBuffer> {
    let buffer = if tensor.view_src.is_null() {
        tensor.buffer
    } else {
        if !(tensor.view_src as usize).is_multiple_of(align_of::<GgmlTensor>()) {
            return Err("misaligned GGML view source".into());
        }
        // SAFETY: descriptor lifetime belongs to the caller's foreign contract.
        unsafe { (*tensor.view_src).buffer }
    };
    if buffer.is_null() || !(buffer as usize).is_multiple_of(align_of::<CpuBuffer>()) {
        return Err("null or misaligned GGML CPU buffer handle".into());
    }
    // SAFETY: only live handles from CpuBuffer::handle are accepted by contract.
    Ok(unsafe { &*buffer.cast::<CpuBuffer>() })
}

/// Source memset accepts a zero-byte operation before requiring an allocation.
/// # Safety
/// Foreign descriptor/handle lifetimes and exclusive payload access apply.
pub(crate) unsafe fn tensor_fill(
    tensor: &GgmlTensor,
    value: u8,
    offset: usize,
    bytes: usize,
) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    let buffer = unsafe { tensor_buffer(tensor)? };
    let span = tensor_nbytes(tensor)?;
    if offset.checked_add(bytes).is_none_or(|end| end > span) {
        return Err("GGML tensor memset exceeds its byte span".into());
    }
    let base = buffer.payload_offset(tensor, span)?;
    unsafe { buffer.fill(base + offset, bytes, value) }
}

/// Copy into a tensor through the shared owner used by every CPU API.
///
/// # Safety
/// Foreign tensor/view/handle lifetimes and exclusive payload access apply.
/// Source must not overlap the destination tensor range.
pub(crate) unsafe fn tensor_set(tensor: &GgmlTensor, offset: usize, source: &[u8]) -> Result<()> {
    // SAFETY: forwarded live-owner contract.
    let buffer = unsafe { tensor_buffer(tensor)? };
    if source.is_empty() {
        return Ok(());
    }
    let span = tensor_nbytes(tensor)?;
    if offset
        .checked_add(source.len())
        .is_none_or(|end| end > span)
    {
        return Err("GGML tensor write exceeds its byte span".into());
    }
    let base = buffer.payload_offset(tensor, span)?;
    // SAFETY: both tensor span and owning allocation range are checked; caller
    // supplies exclusive access and a valid source, write rejects overlap.
    unsafe { buffer.write(base + offset, source) }
}

/// # Safety
/// Foreign tensor/view/handle lifetimes apply. No concurrent payload writes are
/// allowed, and the exclusive destination must not overlap the source range.
pub(crate) unsafe fn tensor_get(
    tensor: &GgmlTensor,
    offset: usize,
    destination: &mut [u8],
) -> Result<()> {
    // SAFETY: forwarded live-owner contract.
    let buffer = unsafe { tensor_buffer(tensor)? };
    if destination.is_empty() {
        return Ok(());
    }
    let span = tensor_nbytes(tensor)?;
    if offset
        .checked_add(destination.len())
        .is_none_or(|end| end > span)
    {
        return Err("GGML tensor read exceeds its byte span".into());
    }
    let base = buffer.payload_offset(tensor, span)?;
    // SAFETY: both descriptor span and owner range were checked. Caller supplies
    // an exclusive destination and no concurrent writers; read rejects overlap.
    unsafe { buffer.read(base + offset, destination) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_tensor() -> GgmlTensor {
        GgmlTensor {
            type_: 0,
            ne: [3, 2, 1, 1],
            nb: [4, 16, 32, 32],
            ..GgmlTensor::default()
        }
    }

    #[test]
    fn aligned_owner_survives_arc_moves_and_copies_only_checked_ranges() {
        let buffer = CpuBuffer::from_bytes(&[0x5a; 96], 96).unwrap();
        assert_eq!(buffer.len(), 96);
        assert_eq!(buffer.data() as usize % CPU_ALIGNMENT, 0);
        let handle = CpuBuffer::handle(&buffer);
        let retained = Arc::clone(&buffer);
        drop(buffer);
        assert_eq!(CpuBuffer::handle(&retained), handle);
        let mut tensor = f32_tensor();
        assert_eq!(tensor_nbytes(&tensor).unwrap(), 28);
        CpuBuffer::bind_tensor(&retained, &mut tensor, 32).unwrap();
        // SAFETY: this test owns the buffer and has no concurrent/raw users.
        unsafe {
            tensor_set(&tensor, 24, &[1, 2, 3, 4]).unwrap();
            let before = retained.snapshot().unwrap();
            assert!(retained.equals(&before).unwrap());
            assert!(!retained.equals(&before[..95]).unwrap());
            assert_eq!(&before[56..60], &[1, 2, 3, 4]);
            assert!(before[..56].iter().all(|&byte| byte == 0x5a));
            assert!(before[60..].iter().all(|&byte| byte == 0x5a));
            assert!(tensor_set(&tensor, 25, &[0; 4]).is_err());
            assert!(tensor_set(&tensor, usize::MAX, &[0]).is_err());
            assert_eq!(retained.snapshot().unwrap(), before);
            retained.write(0, &[0x5b]).unwrap();
            assert!(!retained.equals(&before).unwrap());
        }
    }

    #[test]
    fn view_and_edited_payload_address_are_checked_against_the_same_owner() {
        let buffer = CpuBuffer::from_bytes(&[7; 64], 64).unwrap();
        let mut parent = Box::new(f32_tensor());
        CpuBuffer::bind_tensor(&buffer, &mut parent, 0).unwrap();
        let mut view = GgmlTensor {
            type_: 0,
            ne: [2, 1, 1, 1],
            nb: [4, 8, 8, 8],
            view_src: &mut *parent,
            view_offs: 4,
            ..GgmlTensor::default()
        };
        CpuBuffer::bind_tensor(&buffer, &mut view, 4).unwrap();
        let mut output = [0; 8];
        // SAFETY: owner, descriptors and output all remain live and exclusive.
        unsafe {
            tensor_get(&view, 0, &mut output).unwrap();
            assert_eq!(output, [7; 8]);
            view.data = buffer.data().add(60).cast();
            assert!(tensor_get(&view, 0, &mut output).is_err());
            assert_eq!(output, [7; 8]);
        }
    }

    #[test]
    fn checked_span_includes_block_stride_and_rejects_overflow() {
        let mut tensor = GgmlTensor {
            type_: 2,
            ne: [32, 2, 1, 1],
            nb: [20, 32, 64, 64],
            ..GgmlTensor::default()
        };
        assert_eq!(tensor_nbytes(&tensor).unwrap(), 52);
        tensor.ne[0] = 31;
        assert!(tensor_nbytes(&tensor).is_err());
        tensor.ne = [32, i64::MAX, i64::MAX, 1];
        assert!(tensor_nbytes(&tensor).is_err());
        assert!(align_offset(usize::MAX).is_err());
        assert!(CpuBuffer::allocate(65, 64).is_err());
    }
}
