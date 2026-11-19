//! Owned GGUF headers with the frozen C context's ordering and byte views.
//!
//! Empty builders and parsed buffers own their metadata and tensor descriptors.
//! They do not implement the separate GGML allocation/context interfaces.
//! Numeric C views use initialized eight-byte-aligned storage; string views
//! include a terminator. Borrowed views expire on context mutation or release.

use crate::tensor::TensorGeometry;
use crate::writer::NativeTensorDescriptor;
use crate::{Endian, Error, Limits, RawGguf, RawTensorInfo, RawValue, Result};
use std::io::{self, Cursor, Read, Seek};
use std::ptr;

const HEADER_BYTES: usize = 24;
const ALIGNMENT: usize = 32;

fn limit(message: &str) -> Error {
    Error::Limit(message.into())
}
fn invalid(message: &str) -> Error {
    Error::Invalid(message.into())
}
fn reserve<T>(values: &mut Vec<T>, additional: usize) -> Result<()> {
    values
        .try_reserve_exact(additional)
        .map_err(|_| limit("metadata allocation failed"))
}
fn copy_bytes(bytes: &[u8]) -> Result<Vec<u8>> {
    let mut result = Vec::new();
    reserve(&mut result, bytes.len())?;
    result.extend_from_slice(bytes);
    Ok(result)
}
fn prefix(bytes: &[u8]) -> &[u8] {
    &bytes[..bytes
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(bytes.len())]
}
fn c_bytes(bytes: &[u8], limits: &Limits) -> Result<Vec<u8>> {
    let bytes = prefix(bytes);
    if bytes.len() > limits.max_string_bytes {
        return Err(limit("metadata string exceeds byte limit"));
    }
    let mut result = copy_bytes(bytes)?;
    reserve(&mut result, 1)?;
    result.push(0);
    Ok(result)
}

/// The byte width of a numeric GGUF scalar, including its one-byte bool.
pub fn numeric_width(kind: u32) -> Result<usize> {
    match kind {
        0 | 1 | 7 => Ok(1),
        2 | 3 => Ok(2),
        4..=6 => Ok(4),
        10..=12 => Ok(8),
        _ => Err(invalid("GGUF type is not numeric")),
    }
}

/// Decode a copied native-endian C array without interpreting unaligned bytes
/// as Rust references. Noncanonical bool bytes and nested arrays are rejected.
pub fn numeric_array(kind: u32, bytes: &[u8], count: usize, limits: &Limits) -> Result<RawValue> {
    if count > limits.max_array_values {
        return Err(limit("metadata array exceeds element limit"));
    }
    let width = numeric_width(kind)?;
    let length = count
        .checked_mul(width)
        .ok_or_else(|| limit("metadata array byte count overflow"))?;
    if bytes.len() != length {
        return Err(invalid("metadata array has incorrect byte length"));
    }
    let mut values = Vec::new();
    reserve(&mut values, count)?;
    for item in bytes.chunks_exact(width) {
        let value = match kind {
            0 => RawValue::U8(item[0]),
            1 => RawValue::I8(item[0] as i8),
            2 => RawValue::U16(u16::from_ne_bytes(item.try_into().expect("checked width"))),
            3 => RawValue::I16(i16::from_ne_bytes(item.try_into().expect("checked width"))),
            4 => RawValue::U32(u32::from_ne_bytes(item.try_into().expect("checked width"))),
            5 => RawValue::I32(i32::from_ne_bytes(item.try_into().expect("checked width"))),
            6 => RawValue::F32(f32::from_ne_bytes(item.try_into().expect("checked width"))),
            7 => RawValue::Bool(match item[0] {
                0 => false,
                1 => true,
                _ => return Err(invalid("C bool array element must be 0 or 1")),
            }),
            10 => RawValue::U64(u64::from_ne_bytes(item.try_into().expect("checked width"))),
            11 => RawValue::I64(i64::from_ne_bytes(item.try_into().expect("checked width"))),
            12 => RawValue::F64(f64::from_ne_bytes(item.try_into().expect("checked width"))),
            _ => return Err(invalid("GGUF type is not numeric")),
        };
        values.push(value);
    }
    Ok(RawValue::Array {
        element_type: kind,
        values,
    })
}

// A byte view of this allocation has no inter-block padding: each aligned
// block contains exactly eight initialized bytes and has size/alignment eight.
// No unsafe conversion to a Rust byte slice is needed anywhere in this crate.
#[derive(Clone, Copy)]
#[repr(C, align(8))]
struct AlignedBlock([u8; 8]);

struct NativeBytes {
    blocks: Vec<AlignedBlock>,
    length: usize,
}
impl NativeBytes {
    fn new(length: usize) -> Result<Self> {
        let count = length
            .checked_add(7)
            .ok_or_else(|| limit("metadata native storage overflow"))?
            / 8;
        let mut blocks = Vec::new();
        reserve(&mut blocks, count)?;
        blocks.resize(count, AlignedBlock([0; 8]));
        Ok(Self { blocks, length })
    }
    fn put(&mut self, offset: usize, bytes: &[u8]) {
        for (index, &byte) in bytes.iter().enumerate() {
            let index = offset + index;
            self.blocks[index / 8].0[index % 8] = byte;
        }
    }
    fn pointer(&self) -> *const u8 {
        if self.length == 0 {
            ptr::null()
        } else {
            self.blocks.as_ptr().cast()
        }
    }
    fn scalar<const N: usize>(&self) -> Result<[u8; N]> {
        if self.length != N {
            return Err(invalid("metadata scalar has incorrect byte width"));
        }
        Ok(std::array::from_fn(|index| {
            self.blocks[index / 8].0[index % 8]
        }))
    }
}

/// One ordered entry. The key owns one additional NUL; string C views are
/// separate from the complete wire values so embedded NULs survive a rewrite.
pub struct MetadataEntry {
    key: Vec<u8>,
    value: RawValue,
    native: Option<NativeBytes>,
    strings: Vec<Vec<u8>>,
    wire_bytes: usize,
    value_count: usize,
}
impl MetadataEntry {
    fn new(mut key: Vec<u8>, mut value: RawValue, limits: &Limits, project: bool) -> Result<Self> {
        if project {
            key.truncate(prefix(&key).len());
        }
        if key.len() > limits.max_string_bytes {
            return Err(limit("metadata key exceeds byte limit"));
        }
        let (value_bytes, value_count) = normalize_value(&mut value, limits, project)?;
        let wire_bytes = key
            .len()
            .checked_add(12)
            .and_then(|bytes| bytes.checked_add(value_bytes))
            .ok_or_else(|| limit("metadata entry size overflow"))?;
        reserve(&mut key, 1)?;
        key.push(0);
        let native = native_bytes(&value)?;
        let mut strings = Vec::new();
        match &value {
            RawValue::String(bytes) => {
                reserve(&mut strings, 1)?;
                strings.push(c_bytes(bytes, limits)?);
            }
            RawValue::Array {
                element_type: 8,
                values,
            } => {
                reserve(&mut strings, values.len())?;
                for value in values {
                    let RawValue::String(bytes) = value else {
                        return Err(invalid(
                            "normalized string array has incorrect element type",
                        ));
                    };
                    strings.push(c_bytes(bytes, limits)?);
                }
            }
            _ => {}
        }
        Ok(Self {
            key,
            value,
            native,
            strings,
            wire_bytes,
            value_count,
        })
    }
    fn wire_key(&self) -> &[u8] {
        &self.key[..self.key.len() - 1]
    }
    fn try_clone(&self, limits: &Limits) -> Result<Self> {
        Self::new(
            copy_bytes(self.wire_key())?,
            clone_value(&self.value)?,
            limits,
            false,
        )
    }
    pub fn key_c_bytes(&self) -> &[u8] {
        &self.key
    }
    /// Retained wire value, including complete byte strings and typed arrays.
    pub fn value(&self) -> &RawValue {
        &self.value
    }
    pub fn kind(&self) -> u32 {
        self.value.type_id()
    }
    pub fn element_kind(&self) -> u32 {
        match &self.value {
            RawValue::Array { element_type, .. } => *element_type,
            value => value.type_id(),
        }
    }
    pub fn array_kind(&self) -> Result<u32> {
        match &self.value {
            RawValue::Array { element_type, .. } => Ok(*element_type),
            _ => Err(invalid("metadata value is not an array")),
        }
    }
    pub fn elements(&self) -> usize {
        match &self.value {
            RawValue::Array { values, .. } => values.len(),
            _ => 1,
        }
    }
    pub fn numeric_pointer(&self) -> Result<*const u8> {
        self.native
            .as_ref()
            .map(NativeBytes::pointer)
            .ok_or_else(|| invalid("metadata string has no numeric byte view"))
    }
    pub fn scalar_pointer(&self) -> Result<*const u8> {
        if self.elements() != 1 {
            return Err(invalid("metadata value does not have one element"));
        }
        self.numeric_pointer()
    }
    pub fn scalar<const N: usize>(&self, kind: u32) -> Result<[u8; N]> {
        if self.element_kind() != kind || self.elements() != 1 {
            return Err(invalid("metadata scalar getter type or count mismatch"));
        }
        self.native
            .as_ref()
            .ok_or_else(|| invalid("metadata value is a string"))?
            .scalar()
    }
    pub fn string_c_bytes(&self, index: usize) -> Result<&[u8]> {
        if self.element_kind() != 8 {
            return Err(invalid("metadata value is not a string"));
        }
        self.strings
            .get(index)
            .map(Vec::as_slice)
            .ok_or_else(|| invalid("metadata string index out of bounds"))
    }
    pub fn scalar_string_c_bytes(&self) -> Result<&[u8]> {
        if self.elements() != 1 {
            return Err(invalid("metadata value does not have one element"));
        }
        self.string_c_bytes(0)
    }
}

fn normalize_scalar(value: &mut RawValue, limits: &Limits, project: bool) -> Result<usize> {
    match value {
        RawValue::String(bytes) | RawValue::ByteString(bytes) => {
            let length = if project {
                prefix(bytes).len()
            } else {
                bytes.len()
            };
            if length > limits.max_string_bytes {
                return Err(limit("metadata string exceeds byte limit"));
            }
            bytes.truncate(length);
            // Normalize ByteString to the one owned native string form.
            let bytes = std::mem::take(bytes);
            *value = RawValue::String(bytes);
            length
                .checked_add(8)
                .ok_or_else(|| limit("metadata string size overflow"))
        }
        RawValue::Array { .. } => Err(invalid("nested GGUF metadata arrays are unsupported")),
        value => numeric_width(value.type_id()),
    }
}
fn normalize_value(value: &mut RawValue, limits: &Limits, project: bool) -> Result<(usize, usize)> {
    if let RawValue::Array {
        element_type,
        values,
    } = value
    {
        if *element_type != 8 {
            numeric_width(*element_type)?;
        }
        if values.len() > limits.max_array_values {
            return Err(limit("metadata array exceeds element limit"));
        }
        let mut size = 12usize;
        for value in values.iter_mut() {
            if value.type_id() != *element_type {
                return Err(invalid("metadata array has mixed element types"));
            }
            size = size
                .checked_add(normalize_scalar(value, limits, project)?)
                .ok_or_else(|| limit("metadata array size overflow"))?;
            if size as u64 > limits.max_metadata_bytes {
                return Err(limit("metadata array exceeds byte budget"));
            }
        }
        Ok((
            size,
            values
                .len()
                .checked_add(1)
                .ok_or_else(|| limit("metadata array value count overflow"))?,
        ))
    } else {
        Ok((normalize_scalar(value, limits, project)?, 1))
    }
}
fn write_native(storage: &mut NativeBytes, offset: usize, value: &RawValue) {
    match value {
        RawValue::U8(value) => storage.put(offset, &value.to_ne_bytes()),
        RawValue::I8(value) => storage.put(offset, &value.to_ne_bytes()),
        RawValue::U16(value) => storage.put(offset, &value.to_ne_bytes()),
        RawValue::I16(value) => storage.put(offset, &value.to_ne_bytes()),
        RawValue::U32(value) => storage.put(offset, &value.to_ne_bytes()),
        RawValue::I32(value) => storage.put(offset, &value.to_ne_bytes()),
        RawValue::F32(value) => storage.put(offset, &value.to_ne_bytes()),
        RawValue::Bool(value) => storage.put(offset, &[u8::from(*value)]),
        RawValue::U64(value) => storage.put(offset, &value.to_ne_bytes()),
        RawValue::I64(value) => storage.put(offset, &value.to_ne_bytes()),
        RawValue::F64(value) => storage.put(offset, &value.to_ne_bytes()),
        _ => unreachable!("normalized numeric scalar"),
    }
}
fn native_bytes(value: &RawValue) -> Result<Option<NativeBytes>> {
    let (kind, count) = match value {
        RawValue::Array {
            element_type,
            values,
        } => (*element_type, values.len()),
        value => (value.type_id(), 1),
    };
    if kind == 8 {
        return Ok(None);
    }
    let width = numeric_width(kind)?;
    let length = count
        .checked_mul(width)
        .ok_or_else(|| limit("metadata native storage size overflow"))?;
    let mut storage = NativeBytes::new(length)?;
    match value {
        RawValue::Array { values, .. } => {
            for (index, value) in values.iter().enumerate() {
                write_native(&mut storage, index * width, value);
            }
        }
        value => write_native(&mut storage, 0, value),
    }
    Ok(Some(storage))
}
fn clone_value(value: &RawValue) -> Result<RawValue> {
    Ok(match value {
        RawValue::String(bytes) => RawValue::String(copy_bytes(bytes)?),
        RawValue::ByteString(bytes) => RawValue::ByteString(copy_bytes(bytes)?),
        RawValue::Array {
            element_type,
            values,
        } => {
            let mut copied = Vec::new();
            reserve(&mut copied, values.len())?;
            for value in values {
                copied.push(clone_value(value)?);
            }
            RawValue::Array {
                element_type: *element_type,
                values: copied,
            }
        }
        value => value.clone(),
    })
}

/// An owned descriptor with exact native geometry and no payload pointer.
pub struct TensorEntry {
    name: Vec<u8>,
    geometry: TensorGeometry,
    offset: usize,
}
impl TensorEntry {
    fn new(info: RawTensorInfo, limits: &Limits) -> Result<Self> {
        let name = c_bytes(info.native_name(), limits)?;
        let mut dimensions = [1; 4];
        for (destination, &value) in dimensions.iter_mut().zip(&info.dimensions) {
            *destination =
                i64::try_from(value).map_err(|_| invalid("tensor dimension exceeds INT64_MAX"))?;
        }
        let offset = usize::try_from(info.offset)
            .map_err(|_| limit("tensor offset exceeds address space"))?;
        let geometry = TensorGeometry::contiguous(info.dtype, dimensions)?;
        if geometry.bytes() as u64 != info.byte_len {
            return Err(invalid(
                "parsed tensor geometry disagrees with its byte span",
            ));
        }
        Ok(Self {
            name,
            geometry,
            offset,
        })
    }
    fn try_clone(&self, limits: &Limits) -> Result<Self> {
        Ok(Self {
            name: c_bytes(&self.name, limits)?,
            geometry: self.geometry,
            offset: self.offset,
        })
    }
    fn wire_bytes(&self) -> usize {
        24 + self.name.len() - 1 + 8 * self.geometry.rank()
    }
    pub fn name_c_bytes(&self) -> &[u8] {
        &self.name
    }
    pub fn dimensions(&self) -> &[i64; 4] {
        self.geometry.dimensions()
    }
    pub fn dtype(&self) -> crate::DType {
        self.geometry.dtype()
    }
    pub fn offset(&self) -> usize {
        self.offset
    }
    pub fn size(&self) -> usize {
        self.geometry.bytes()
    }
    pub fn geometry(&self) -> &TensorGeometry {
        &self.geometry
    }
}

/// A native GGUF header owner, independent of the C++ opaque object layout.
pub struct MetadataContext {
    entries: Vec<MetadataEntry>,
    tensors: Vec<TensorEntry>,
    limits: Limits,
    wire_bytes: usize,
    value_count: usize,
    version: u32,
    alignment: usize,
    data_offset: usize,
}
impl Default for MetadataContext {
    fn default() -> Self {
        Self::new()
    }
}
impl MetadataContext {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            tensors: Vec::new(),
            limits: Limits::default(),
            wire_bytes: HEADER_BYTES,
            value_count: 0,
            version: 3,
            alignment: ALIGNMENT,
            data_offset: 0,
        }
    }
    pub fn with_limits(limits: Limits) -> Result<Self> {
        if limits.max_metadata_bytes < ALIGNMENT as u64 {
            return Err(limit("metadata byte budget cannot hold an empty header"));
        }
        Ok(Self {
            limits,
            ..Self::new()
        })
    }
    /// Own a validated buffer header without allocating or borrowing any GGML
    /// context, tensor or payload. Both native `no_alloc` values take this path
    /// when the caller supplies no GGML context-output pointer.
    pub fn from_buffer(bytes: &[u8]) -> Result<Self> {
        Self::from_buffer_with_limits(bytes, Limits::default())
    }
    pub fn from_buffer_with_limits(bytes: &[u8], limits: Limits) -> Result<Self> {
        if cfg!(target_endian = "big") {
            return Err(Error::Unsupported(
                "native GGUF buffer contexts require a little-endian host".into(),
            ));
        }
        let raw = RawGguf::read_header(Cursor::new(bytes), limits.clone())?;
        if raw.endian != Endian::Little {
            return Err(Error::Unsupported(
                "native GGUF buffer endianness differs from the host".into(),
            ));
        }
        if raw.data_offset > bytes.len() as u64 {
            return Err(invalid(
                "GGUF buffer is missing data-section alignment padding",
            ));
        }
        Self::from_raw_header(raw, limits, 0)
    }
    /// Own a native header while retaining the frozen scalar/chunk source reads.
    /// Offsets passed to `source` are relative to this GGUF's start. `origin` is
    /// added only to the reported data offset, for a FILE with a nonzero start.
    /// A zero maximum denotes an empty source; a zero chunk cap means unlimited.
    pub fn from_source<F>(source: F, max_chunk: usize, maximum: u64, origin: u64) -> Result<Self>
    where
        F: FnMut(u64, &mut [u8]) -> io::Result<usize>,
    {
        Self::from_source_with_limits(source, max_chunk, maximum, origin, Limits::default())
    }
    pub fn from_source_with_limits<F>(
        source: F,
        max_chunk: usize,
        maximum: u64,
        origin: u64,
        limits: Limits,
    ) -> Result<Self>
    where
        F: FnMut(u64, &mut [u8]) -> io::Result<usize>,
    {
        if cfg!(target_endian = "big") {
            return Err(Error::Unsupported(
                "native GGUF source contexts require a little-endian host".into(),
            ));
        }
        let reader = crate::source::SourceReader::new(source, max_chunk, maximum);
        let raw = RawGguf::read_native_header(reader, limits.clone())?;
        Self::from_raw_header(raw, limits, origin)
    }
    fn from_raw_header<R: Read + Seek>(
        mut raw: RawGguf<R>,
        limits: Limits,
        origin: u64,
    ) -> Result<Self> {
        let data_offset = origin
            .checked_add(raw.data_offset)
            .ok_or_else(|| limit("GGUF absolute data offset overflow"))?;
        let mut result = Self {
            entries: Vec::new(),
            tensors: Vec::new(),
            limits,
            wire_bytes: HEADER_BYTES,
            value_count: 0,
            version: raw.version,
            alignment: raw.alignment as usize,
            data_offset: usize::try_from(data_offset)
                .map_err(|_| limit("GGUF data offset exceeds address space"))?,
        };
        reserve(&mut result.entries, raw.metadata_order.len())?;
        for key in raw.metadata_order {
            let value = raw
                .metadata
                .remove(&key)
                .ok_or_else(|| invalid("parsed metadata order lost its value"))?;
            let entry = MetadataEntry::new(key, value, &result.limits, false)?;
            result.wire_bytes = result
                .wire_bytes
                .checked_add(entry.wire_bytes)
                .ok_or_else(|| limit("loaded metadata size overflow"))?;
            result.value_count = result
                .value_count
                .checked_add(entry.value_count)
                .ok_or_else(|| limit("loaded metadata value count overflow"))?;
            result.entries.push(entry);
        }
        reserve(&mut result.tensors, raw.tensors.len())?;
        for tensor in raw.tensors {
            let tensor = TensorEntry::new(tensor, &result.limits)?;
            result.wire_bytes = result
                .wire_bytes
                .checked_add(tensor.wire_bytes())
                .ok_or_else(|| limit("loaded tensor directory size overflow"))?;
            result.tensors.push(tensor);
        }
        result.checked_size(result.wire_bytes)?;
        Ok(result)
    }
    fn checked_size(&self, wire_bytes: usize) -> Result<usize> {
        let size = wire_bytes
            .checked_add(self.alignment - 1)
            .map(|size| size / self.alignment * self.alignment)
            .ok_or_else(|| limit("metadata context aligned size overflow"))?;
        if size as u64 > self.limits.max_metadata_bytes {
            return Err(limit("metadata context exceeds byte budget"));
        }
        Ok(size)
    }
    fn try_clone(&self) -> Result<Self> {
        let mut entries = Vec::new();
        reserve(&mut entries, self.entries.len())?;
        for entry in &self.entries {
            entries.push(entry.try_clone(&self.limits)?);
        }
        let mut tensors = Vec::new();
        reserve(&mut tensors, self.tensors.len())?;
        for tensor in &self.tensors {
            tensors.push(tensor.try_clone(&self.limits)?);
        }
        Ok(Self {
            entries,
            tensors,
            limits: self.limits.clone(),
            wire_bytes: self.wire_bytes,
            value_count: self.value_count,
            version: self.version,
            alignment: self.alignment,
            data_offset: self.data_offset,
        })
    }
    pub fn limits(&self) -> &Limits {
        &self.limits
    }
    pub fn version(&self) -> u32 {
        self.version
    }
    pub fn alignment(&self) -> usize {
        self.alignment
    }
    pub fn data_offset(&self) -> usize {
        self.data_offset
    }
    pub fn entries(&self) -> &[MetadataEntry] {
        &self.entries
    }
    pub fn tensors(&self) -> &[TensorEntry] {
        &self.tensors
    }
    pub fn tensor(&self, index: usize) -> Result<&TensorEntry> {
        self.tensors
            .get(index)
            .ok_or_else(|| invalid("tensor index out of bounds"))
    }
    pub fn find_tensor(&self, name: &[u8]) -> Option<usize> {
        let name = prefix(name);
        self.tensors
            .iter()
            .position(|tensor| prefix(&tensor.name) == name)
    }
    /// Append a copied native descriptor. Caller payload ownership is separate.
    /// Validation and allocation failures leave all existing entries intact.
    pub fn add_tensor(&mut self, name: &[u8], geometry: TensorGeometry) -> Result<usize> {
        let name = prefix(name);
        if name.len() >= 64 {
            return Err(invalid("GGML tensor name must terminate within 64 bytes"));
        }
        if self.find_tensor(name).is_some() {
            return Err(invalid("duplicate tensor name"));
        }
        if self.tensors.len() >= self.limits.max_tensors {
            return Err(limit("metadata context exceeds tensor count budget"));
        }
        let offset = match self.tensors.last() {
            Some(previous) => self.next_tensor_offset(previous.offset(), previous.size())?,
            None => 0,
        };
        let entry = TensorEntry {
            name: c_bytes(name, &self.limits)?,
            geometry,
            offset,
        };
        let wire_bytes = self
            .wire_bytes
            .checked_add(entry.wire_bytes())
            .ok_or_else(|| limit("tensor directory size overflow"))?;
        self.checked_size(wire_bytes)?;
        reserve(&mut self.tensors, 1)?;
        let index = self.tensors.len();
        self.tensors.push(entry);
        self.wire_bytes = wire_bytes;
        Ok(index)
    }
    fn next_tensor_offset(&self, offset: usize, size: usize) -> Result<usize> {
        let padded = size
            .checked_add(self.alignment - 1)
            .map(|value| value / self.alignment * self.alignment)
            .ok_or_else(|| limit("tensor aligned size overflow"))?;
        offset
            .checked_add(padded)
            .ok_or_else(|| limit("tensor data offset overflow"))
    }
    /// Reset the selected tensor's strides, then update every following offset.
    /// Its own offset and all earlier tensor descriptors remain unchanged.
    pub fn set_tensor_type(&mut self, name: &[u8], dtype: crate::DType) -> Result<usize> {
        let index = self
            .find_tensor(name)
            .ok_or_else(|| invalid("tensor not found"))?;
        let geometry = TensorGeometry::contiguous(dtype, *self.tensors[index].dimensions())?;
        let mut offsets = Vec::new();
        reserve(&mut offsets, self.tensors.len() - index - 1)?;
        let mut offset = self.tensors[index].offset();
        let mut size = geometry.bytes();
        for tensor in &self.tensors[index + 1..] {
            offset = self.next_tensor_offset(offset, size)?;
            offsets.push(offset);
            size = tensor.size();
        }
        self.tensors[index].geometry = geometry;
        for (tensor, offset) in self.tensors[index + 1..].iter_mut().zip(offsets) {
            tensor.offset = offset;
        }
        Ok(index)
    }
    pub fn entry(&self, index: usize) -> Result<&MetadataEntry> {
        self.entries
            .get(index)
            .ok_or_else(|| invalid("metadata key index out of bounds"))
    }
    pub fn find(&self, key: &[u8]) -> Option<usize> {
        let key = prefix(key);
        self.entries
            .iter()
            .position(|entry| prefix(&entry.key) == key)
    }
    pub fn remove(&mut self, key: &[u8]) -> Option<usize> {
        let index = self.find(key)?;
        let entry = self.entries.remove(index);
        self.wire_bytes -= entry.wire_bytes;
        self.value_count -= entry.value_count;
        Some(index)
    }
    pub fn set(&mut self, key: &[u8], value: RawValue) -> Result<()> {
        let key = prefix(key);
        if key.is_empty() {
            return Err(invalid("GGUF metadata key must not be empty"));
        }
        if key == b"general.alignment"
            && !matches!(&value, RawValue::U32(value) if value.is_power_of_two())
        {
            return Err(invalid(
                "general.alignment must be a nonzero power-of-two u32",
            ));
        }
        let entry = MetadataEntry::new(copy_bytes(key)?, value, &self.limits, true)?;
        let previous = self.find(key);
        let old_wire = previous.map_or(0, |index| self.entries[index].wire_bytes);
        let old_values = previous.map_or(0, |index| self.entries[index].value_count);
        let new_wire = (self.wire_bytes - old_wire)
            .checked_add(entry.wire_bytes)
            .ok_or_else(|| limit("metadata context size overflow"))?;
        let new_values = (self.value_count - old_values)
            .checked_add(entry.value_count)
            .ok_or_else(|| limit("metadata context value count overflow"))?;
        let new_entries = self
            .entries
            .len()
            .checked_add(usize::from(previous.is_none()))
            .ok_or_else(|| limit("metadata context entry count overflow"))?;
        if new_entries > self.limits.max_metadata_entries
            || new_values > self.limits.max_total_values
        {
            return Err(limit("metadata context exceeds entry or value budget"));
        }
        self.checked_size(new_wire)?;
        if previous.is_none() {
            reserve(&mut self.entries, 1)?;
        }
        if let Some(index) = previous {
            self.entries.remove(index);
        }
        self.entries.push(entry);
        self.wire_bytes = new_wire;
        self.value_count = new_values;
        Ok(())
    }
    /// Copy values in source order, removing then appending matching keys.
    /// A bounded allocation/validation failure leaves the destination intact.
    pub fn copy_from(&mut self, source: &Self) -> Result<()> {
        // A nonempty wire key can expose an empty C prefix when loaded. The
        // frozen setters assert on that prefix; reject before cloning or setting.
        if source
            .entries
            .iter()
            .any(|entry| prefix(&entry.key).is_empty())
        {
            return Err(invalid("GGUF metadata key must not be empty"));
        }
        // Destination wire strings, tensor descriptors and physical layout are
        // copied losslessly. Only incoming values pass through native setters.
        let mut next = self.try_clone()?;
        for entry in &source.entries {
            next.set(&entry.key, clone_value(&entry.value)?)?;
        }
        *self = next;
        Ok(())
    }
    pub fn metadata_size(&self) -> usize {
        self.wire_bytes.div_ceil(self.alignment) * self.alignment
    }
    pub fn metadata_bytes(&self) -> Result<Vec<u8>> {
        if cfg!(target_endian = "big") {
            return Err(Error::Unsupported(
                "native C metadata serialization requires a little-endian host".into(),
            ));
        }
        let mut metadata = Vec::new();
        reserve(&mut metadata, self.entries.len())?;
        for entry in &self.entries {
            metadata.push((entry.wire_key(), &entry.value));
        }
        let mut tensors = Vec::new();
        reserve(&mut tensors, self.tensors.len())?;
        for tensor in &self.tensors {
            tensors.push(NativeTensorDescriptor {
                name: prefix(&tensor.name),
                geometry: &tensor.geometry,
                offset: tensor.offset as u64,
            });
        }
        let mut bytes = Vec::new();
        reserve(&mut bytes, self.metadata_size())?;
        crate::writer::native_context_header(
            &mut bytes,
            &metadata,
            &tensors,
            &self.limits,
            self.version,
            self.alignment as u32,
        )?;
        if bytes.len() != self.metadata_size() {
            return Err(invalid(
                "native metadata writer size disagrees with context",
            ));
        }
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_view_storage_has_no_padding_and_fixed_alignment() {
        assert_eq!(std::mem::size_of::<AlignedBlock>(), 8);
        assert_eq!(std::mem::align_of::<AlignedBlock>(), 8);
        let mut context = MetadataContext::new();
        context
            .set(b"value", RawValue::F64(f64::from_bits(0x7ff8123456789abc)))
            .unwrap();
        let entry = context.entry(0).unwrap();
        assert!((entry.numeric_pointer().unwrap() as usize).is_multiple_of(8));
        assert_eq!(
            entry.scalar::<8>(12).unwrap(),
            0x7ff8123456789abc_u64.to_ne_bytes()
        );
    }

    #[test]
    fn failed_replacement_and_copy_preserve_the_destination() {
        let limits = Limits {
            max_metadata_entries: 2,
            max_total_values: 3,
            ..Limits::default()
        };
        let mut destination = MetadataContext::with_limits(limits).unwrap();
        destination.set(b"first", RawValue::U32(1)).unwrap();
        destination
            .set(b"second", RawValue::String(b"owned".to_vec()))
            .unwrap();
        let before = destination.metadata_bytes().unwrap();
        assert!(
            destination
                .set(
                    b"first",
                    RawValue::Array {
                        element_type: 4,
                        values: vec![RawValue::U32(1), RawValue::U32(2), RawValue::U32(3)]
                    }
                )
                .is_err()
        );
        assert_eq!(destination.metadata_bytes().unwrap(), before);
        let mut source = MetadataContext::new();
        source.set(b"second", RawValue::U8(3)).unwrap();
        source.set(b"third", RawValue::U8(4)).unwrap();
        assert!(destination.copy_from(&source).is_err());
        assert_eq!(destination.metadata_bytes().unwrap(), before);
    }

    #[test]
    fn malformed_array_and_reserved_alignment_are_checked() {
        let mut context = MetadataContext::new();
        for value in [
            RawValue::U32(0),
            RawValue::U32(3),
            RawValue::I32(32),
            RawValue::Array {
                element_type: 4,
                values: vec![RawValue::U32(32)],
            },
        ] {
            assert!(context.set(b"general.alignment", value).is_err());
        }
        assert!(numeric_array(7, &[0, 2], 2, context.limits()).is_err());
        assert!(numeric_array(9, &[], 0, context.limits()).is_err());
        assert!(numeric_array(12, &[0; 7], 1, context.limits()).is_err());
        assert!(
            context
                .set(
                    b"mixed",
                    RawValue::Array {
                        element_type: 4,
                        values: vec![RawValue::U32(1), RawValue::I32(2)]
                    }
                )
                .is_err()
        );
        assert!(context.entries().is_empty());
    }
}
