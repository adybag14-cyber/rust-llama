//! Context-owned public descriptors and their checked metadata memory pool.
//!
//! Tensor descriptors live in the caller-visible pool at the frozen object
//! offsets. Backend payload ownership remains separate from a no-alloc context.

use crate::ggml::GgmlGraph;
use crate::ggml_storage::{CpuBuffer, tensor_nbytes};
use crate::ggml_types::GgmlInitParams;
use crate::{GgmlTensor, Result, boolean, reference};
use llama_quant::DType;
use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::{self, NonNull};
use std::sync::Arc;

const MEM_ALIGN: usize = 16;
const OBJECT_BYTES: usize = 32;

#[repr(C)]
struct ObjectHeader {
    offset: usize,
    size: usize,
    next: *mut ObjectHeader,
    kind: i32,
    padding: [u8; 4],
}

enum Pool {
    Owned(Arc<CpuBuffer>),
    Borrowed(NonNull<u8>),
}
impl Pool {
    fn data(&self) -> *mut u8 {
        match self {
            Self::Owned(owner) => owner.data(),
            Self::Borrowed(pointer) => pointer.as_ptr(),
        }
    }
}

/// Opaque C handle. A context is exclusively owned, including during getters.
/// Every descriptor and graph becomes invalid when its context is reset/freed.
pub struct GgmlContext {
    pool: Pool,
    size: usize,
    used: usize,
    no_alloc: bool,
    last: *mut ObjectHeader,
    tensors: Vec<*mut GgmlTensor>,
    // Public opaque pointers must survive growth of the ownership vector.
    #[allow(clippy::vec_box)]
    graphs: Vec<Box<UnsafeCell<GgmlGraph>>>,
}

fn align(value: usize, alignment: usize) -> Result<usize> {
    value
        .checked_add(alignment - 1)
        .map(|value| value & !(alignment - 1))
        .ok_or_else(|| "GGML context alignment overflow".into())
}

pub(crate) fn dtype(value: i32) -> Result<DType> {
    DType::from_id(u32::try_from(value).map_err(|_| "negative GGML tensor type")?)
        .map_err(|error| error.to_string())
}

pub(crate) fn contiguous_strides(kind: DType, ne: [i64; 4]) -> Result<[usize; 4]> {
    let mut shape = [0usize; 4];
    let mut elements = 1i64;
    for (target, dimension) in shape.iter_mut().zip(ne) {
        *target = usize::try_from(dimension).map_err(|_| "negative GGML tensor dimension")?;
        elements = elements
            .checked_mul(dimension)
            .ok_or_else(|| "GGML tensor element count exceeds INT64_MAX".to_string())?;
    }
    let n1 = kind
        .row_bytes(shape[0])
        .map_err(|error| error.to_string())?;
    let n2 = n1
        .checked_mul(shape[1])
        .ok_or("GGML tensor row size overflow")?;
    let n3 = n2
        .checked_mul(shape[2])
        .ok_or("GGML tensor plane size overflow")?;
    n3.checked_mul(shape[3])
        .ok_or("GGML tensor payload size overflow")?;
    Ok([kind.type_size(), n1, n2, n3])
}

/// Geometry evaluated by the frozen constructor on the qualified 64-bit ABI.
/// These are descriptor and allocation words, not executable payload admission.
fn metadata_constructor_geometry(kind: i32, ne: [i64; 4]) -> Result<([usize; 4], usize)> {
    if usize::BITS != 64 {
        return Err("GGML metadata construction requires the qualified 64-bit ABI".into());
    }
    let (size, block) = crate::ggml_metadata::type_layout(kind)?;
    if block <= 0 {
        return Err("GGML metadata construction has an undefined zero block size".into());
    }
    // C deliberately skips dimensions <= 1, including zero and negatives.
    // Its strict assertion is stronger than merely checking the product.
    let mut current = ne[0];
    for &extent in &ne[1..] {
        if extent > 1 {
            if i64::MAX / extent <= current {
                return Err(
                    "GGML metadata construction fails the source element-count assertion".into(),
                );
            }
            current = current
                .checked_mul(extent)
                .ok_or("GGML metadata construction has undefined signed element-count overflow")?;
        }
    }
    if ne[0] % block != 0 {
        return Err("GGML metadata construction needs a complete output quantization row".into());
    }
    // ggml_row_size multiplies after promotion to size_t, then divides.
    // The contiguous stride instead divides the signed extent first.
    let mut allocation = size.wrapping_mul(ne[0] as usize) / block as usize;
    for &extent in &ne[1..] {
        allocation = allocation.wrapping_mul(extent as usize);
    }
    let mut strides = [size; 4];
    strides[1] = size.wrapping_mul((ne[0] / block) as usize);
    strides[2] = strides[1].wrapping_mul(ne[1] as usize);
    strides[3] = strides[2].wrapping_mul(ne[2] as usize);
    Ok((strides, allocation))
}

impl GgmlContext {
    /// # Safety
    /// A non-null mem_buffer must provide exclusive, 16-byte-aligned access to
    /// mem_size bytes until the context is freed. The library never frees it.
    pub(crate) unsafe fn new(params: GgmlInitParams) -> Result<Box<Self>> {
        crate::ggml_time::initialize()?;
        let no_alloc = boolean(params.no_alloc)?;
        let requested = if params.mem_size == 0 {
            MEM_ALIGN
        } else {
            params.mem_size
        };
        if requested > isize::MAX as usize {
            return Err("GGML context pool exceeds the pointer address range".into());
        }
        let (pool, size) = if params.mem_buffer.is_null() {
            let size = align(requested, MEM_ALIGN)?;
            (
                Pool::Owned(CpuBuffer::allocate(size, isize::MAX as usize)?),
                size,
            )
        } else {
            if !(params.mem_buffer as usize).is_multiple_of(MEM_ALIGN) {
                return Err("GGML context memory pool is not 16-byte aligned".into());
            }
            (
                Pool::Borrowed(NonNull::new(params.mem_buffer.cast()).expect("checked pool")),
                requested,
            )
        };
        Ok(Box::new(Self {
            pool,
            size,
            used: 0,
            no_alloc,
            last: ptr::null_mut(),
            tensors: Vec::new(),
            graphs: Vec::new(),
        }))
    }

    pub(crate) fn no_alloc(&self) -> bool {
        self.no_alloc
    }

    pub(crate) fn set_no_alloc(&mut self, value: bool) {
        self.no_alloc = value;
    }

    pub(crate) fn memory(&self) -> *mut c_void {
        self.pool.data().cast()
    }

    pub(crate) fn memory_size(&self) -> usize {
        self.size
    }

    pub(crate) fn used(&self) -> usize {
        self.used
    }

    pub(crate) fn tensors(&self) -> &[*mut GgmlTensor] {
        &self.tensors
    }

    pub(crate) fn reset(&mut self) {
        self.graphs.clear();
        self.tensors.clear();
        self.used = 0;
        self.last = ptr::null_mut();
    }

    /// A work buffer occupies a context object even when its payload is empty.
    /// It does not enter tensor enumeration and ignores the no-allocation flag.
    pub(crate) fn work_buffer(&mut self, bytes: usize) -> Result<*mut c_void> {
        self.reserve_object(2, bytes).map(|pointer| pointer.cast())
    }

    fn reserve_object(&mut self, kind: i32, payload: usize) -> Result<*mut u8> {
        if size_of::<ObjectHeader>() != OBJECT_BYTES || size_of::<GgmlTensor>() != 336 {
            return Err("GGML context pool requires the qualified 64-bit C layout".into());
        }
        let payload = align(payload, MEM_ALIGN)?;
        let offset = self
            .used
            .checked_add(OBJECT_BYTES)
            .ok_or("GGML object offset overflow")?;
        let end = offset
            .checked_add(payload)
            .ok_or("GGML object extent overflow")?;
        if end > self.size {
            return Err("GGML context memory pool has insufficient space".into());
        }
        // SAFETY: the pool is aligned and exclusive, and both ranges were checked.
        let object = unsafe { self.pool.data().add(self.used).cast::<ObjectHeader>() };
        unsafe {
            ptr::write(
                object,
                ObjectHeader {
                    offset,
                    size: payload,
                    next: ptr::null_mut(),
                    kind,
                    padding: [0; 4],
                },
            );
            if !self.last.is_null() {
                (*self.last).next = object;
            }
        }
        self.last = object;
        self.used = end;
        // SAFETY: offset addresses the checked object payload inside this pool.
        Ok(unsafe { self.pool.data().add(offset) })
    }

    /// Duplicate type and dimensions with the frozen constructor's metadata
    /// arithmetic. A fresh payload, if requested, must fit this actual pool.
    /// Negative or wrapped descriptor words remain unusable by the unchanged
    /// checked execution path. Source strides and payload are never inspected.
    /// # Safety
    /// The source is a live descriptor and this context is exclusively owned.
    pub(crate) unsafe fn tensor_metadata_duplicate(
        &mut self,
        source: *mut GgmlTensor,
    ) -> Result<*mut GgmlTensor> {
        let source = unsafe { reference(source)? };
        let (strides, bytes) = metadata_constructor_geometry(source.type_, source.ne)?;
        let mut value = GgmlTensor {
            type_: source.type_,
            ne: source.ne,
            nb: strides,
            ..GgmlTensor::default()
        };
        let embedded = if self.no_alloc { 0 } else { bytes };
        let payload = size_of::<GgmlTensor>()
            .checked_add(embedded)
            .ok_or("GGML metadata tensor allocation overflow")?;
        self.tensors
            .try_reserve(1)
            .map_err(|_| "GGML tensor metadata allocation failed")?;
        let pointer = self.reserve_object(0, payload)?.cast::<GgmlTensor>();
        if embedded != 0 {
            // SAFETY: the bounded reservation contains these embedded bytes.
            value.data = unsafe { pointer.add(1).cast() };
        }
        unsafe { ptr::write(pointer, value) };
        self.tensors.push(pointer);
        Ok(pointer)
    }

    /// Allocate a metadata-only alias using the frozen view constructor rules.
    /// Signed dimensions and unsigned span words follow the original queries;
    /// no payload is read or written. Execution admission remains separate.
    /// # Safety
    /// The source and its optional base are live descriptors. If base data is
    /// non-null, the offset pointer stays within its actual allocation or one
    /// past it, as required by C. The caller excludes concurrent mutation.
    pub(crate) unsafe fn tensor_metadata_view(
        &mut self,
        source: *mut GgmlTensor,
    ) -> Result<*mut GgmlTensor> {
        let first = unsafe { reference(source)? };
        // The source evaluates its constructor count/row checks even for a
        // view or a no-allocation context; its dense size is not the view span.
        metadata_constructor_geometry(first.type_, first.ne)?;
        let bytes = crate::ggml_geometry::bytes(first)?;
        let (base_pointer, offset) = if first.view_src.is_null() {
            (source, 0)
        } else {
            // The frozen constructor flattens exactly one view level.
            (first.view_src, first.view_offs)
        };
        let base = unsafe { reference(base_pointer)? };
        if bytes != 0 {
            let base_bytes = crate::ggml_geometry::bytes(base)?;
            // This source comparison is unsigned, including its addition.
            // A null base payload still permits a purely descriptive offset.
            if bytes.wrapping_add(offset) > base_bytes {
                return Err("GGML metadata view exceeds its declared base span".into());
            }
        }
        let data = if base.data.is_null() {
            ptr::null_mut()
        } else {
            (base.data as usize)
                .checked_add(offset)
                .ok_or("GGML metadata view address overflow")?;
            // Forming an empty view may exceed a declared span. The pointer
            // remains raw and is never dereferenced during construction.
            base.data.cast::<u8>().wrapping_add(offset).cast()
        };
        let name_end = first
            .name
            .iter()
            .position(|&value| value == 0)
            .ok_or("unterminated GGML tensor name")?;
        let mut value = GgmlTensor {
            type_: first.type_,
            ne: first.ne,
            nb: first.nb,
            view_src: base_pointer,
            view_offs: offset,
            data,
            ..GgmlTensor::default()
        };
        value.name[..name_end].copy_from_slice(&first.name[..name_end]);
        for (index, &byte) in b" (view)".iter().enumerate() {
            if name_end + index >= value.name.len() - 1 {
                break;
            }
            value.name[name_end + index] = byte as _;
        }
        // Finish every source, name, address and span check before pool mutation.
        self.tensors
            .try_reserve(1)
            .map_err(|_| "GGML tensor metadata allocation failed")?;
        let pointer = self
            .reserve_object(0, size_of::<GgmlTensor>())?
            .cast::<GgmlTensor>();
        unsafe { ptr::write(pointer, value) };
        self.tensors.push(pointer);
        Ok(pointer)
    }

    /// Construct a strided public view without reading its payload. Arithmetic
    /// follows the frozen 64-bit metadata constructor, including unsigned wrap.
    /// # Safety
    /// Source/base descriptors and any borrowed payload remain live. A non-null
    /// base plus the combined offset addresses that allocation or one past it.
    /// This context and its descriptors are exclusively accessible throughout.
    pub(crate) unsafe fn tensor_metadata_strided_view(
        &mut self,
        source: *mut GgmlTensor,
        ne: [i64; 4],
        strides: [usize; 4],
        relative_offset: usize,
    ) -> Result<*mut GgmlTensor> {
        let first = unsafe { *reference(source)? };
        let (dense, _) = metadata_constructor_geometry(first.type_, ne)?;
        if first.nb[0] != dense[0] || strides[0] != dense[0] {
            return Err("strided view requires contiguous source blocks on axis zero".into());
        }
        let (base_pointer, offset) = if first.view_src.is_null() {
            (source, relative_offset)
        } else {
            // C flattens exactly one level and adds these size_t words.
            (
                first.view_src,
                relative_offset.wrapping_add(first.view_offs),
            )
        };
        let base = unsafe { *reference(base_pointer)? };
        let mut value = GgmlTensor {
            type_: first.type_,
            ne,
            nb: strides,
            op: llama_tensor::OpCode::VIEW.id() as i32,
            view_src: base_pointer,
            view_offs: offset,
            ..GgmlTensor::default()
        };
        let bytes = crate::ggml_geometry::bytes(&value)?;
        if bytes != 0 && bytes.wrapping_add(offset) > crate::ggml_geometry::bytes(&base)? {
            return Err("GGML metadata view exceeds its declared base span".into());
        }
        if !base.data.is_null() {
            (base.data as usize)
                .checked_add(offset)
                .ok_or("GGML metadata view address overflow")?;
            value.data = base.data.cast::<u8>().wrapping_add(offset).cast();
        }
        let name_end = first
            .name
            .iter()
            .position(|&byte| byte == 0)
            .ok_or("unterminated GGML tensor name")?;
        value.name[..name_end].copy_from_slice(&first.name[..name_end]);
        for (index, &byte) in b" (view)".iter().enumerate() {
            if name_end + index >= value.name.len() - 1 {
                break;
            }
            value.name[name_end + index] = byte as _;
        }
        // Parameters retain the requested relative offset, not the flattened
        // base offset. The constructor's existing ABI guard requires 64 bits.
        let offset_bytes = relative_offset.to_ne_bytes();
        value.op_params[0] = i32::from_ne_bytes(offset_bytes[..4].try_into().expect("size_t word"));
        value.op_params[1] = i32::from_ne_bytes(offset_bytes[4..].try_into().expect("size_t word"));
        value.src[0] = source;
        self.tensors
            .try_reserve(1)
            .map_err(|_| "GGML tensor metadata allocation failed")?;
        let pointer = self
            .reserve_object(0, size_of::<GgmlTensor>())?
            .cast::<GgmlTensor>();
        unsafe { ptr::write(pointer, value) };
        self.tensors.push(pointer);
        Ok(pointer)
    }

    /// # Safety
    /// Any view source is a live descriptor whose payload remains valid for the
    /// new view. This context has exclusive access to its metadata pool.
    pub(crate) unsafe fn tensor(
        &mut self,
        kind: i32,
        ne: [i64; 4],
        strides: Option<[usize; 4]>,
        mut source: *mut GgmlTensor,
        mut offset: usize,
    ) -> Result<*mut GgmlTensor> {
        let kind_value = dtype(kind)?;
        let contiguous = contiguous_strides(kind_value, ne)?;
        let mut value = GgmlTensor {
            type_: kind,
            ne,
            nb: strides.unwrap_or(contiguous),
            ..GgmlTensor::default()
        };
        let bytes = tensor_nbytes(&value)?;
        let mut data = ptr::null_mut();
        if !source.is_null() {
            // SAFETY: live source and its optional normalized base are promised.
            let first = unsafe { reference(source)? };
            if !first.view_src.is_null() {
                offset = offset
                    .checked_add(first.view_offs)
                    .ok_or("GGML view offset overflow")?;
                source = first.view_src;
            }
            let base = unsafe { reference(source)? };
            if base.type_ != kind {
                return Err("GGML view cannot reinterpret its source tensor type".into());
            }
            if bytes != 0
                && offset
                    .checked_add(bytes)
                    .ok_or("GGML view extent overflow")?
                    > tensor_nbytes(base)?
            {
                return Err("GGML view exceeds its source storage".into());
            }
            if !base.data.is_null() {
                // Source permits zero-sized views outside the source span. A
                // wrapping raw pointer is valid to form, never to dereference.
                (base.data as usize)
                    .checked_add(offset)
                    .ok_or("GGML view address overflow")?;
                data = base.data.cast::<u8>().wrapping_add(offset).cast();
            }
            value.view_src = source;
            value.view_offs = offset;
        }
        let embedded = if source.is_null() && !self.no_alloc {
            bytes
        } else {
            0
        };
        let payload = size_of::<GgmlTensor>()
            .checked_add(embedded)
            .ok_or("GGML tensor allocation overflow")?;
        self.tensors
            .try_reserve(1)
            .map_err(|_| "GGML tensor metadata allocation failed")?;
        let pointer = self.reserve_object(0, payload)?.cast::<GgmlTensor>();
        value.data = if embedded == 0 {
            data
        } else {
            // SAFETY: the object includes the complete embedded payload.
            unsafe { pointer.add(1).cast() }
        };
        // SAFETY: fresh aligned storage, with no descriptor or payload alias yet.
        unsafe { ptr::write(pointer, value) };
        self.tensors.push(pointer);
        Ok(pointer)
    }

    pub(crate) fn graph(
        &mut self,
        graph: GgmlGraph,
        source_bytes: usize,
    ) -> Result<*mut GgmlGraph> {
        self.graphs
            .try_reserve(1)
            .map_err(|_| "GGML graph owner allocation failed")?;
        self.reserve_object(1, source_bytes)?;
        let graph = Box::new(UnsafeCell::new(graph));
        let pointer = graph.get();
        self.graphs.push(graph);
        Ok(pointer)
    }
}
