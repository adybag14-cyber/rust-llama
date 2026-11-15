//! Owned, bounded GGUF shard loading following frozen llama-model-loader.cpp.
//! Secondary metadata never replaces or augments the primary model metadata.

use crate::{
    Endian, Error, HeaderUsage, Limits, RawGguf, RawValue, Result, TensorInfo, Value, invalid,
    model_metadata,
};
use std::{
    collections::BTreeMap,
    ffi::OsString,
    fs::File,
    io::{self, Cursor, Read, Seek, SeekFrom},
    path::{Path, PathBuf},
};

#[derive(Debug, Clone)]
pub struct ShardLimits {
    /// Maximum simultaneously owned files. This is an explicit resource limit,
    /// not a restriction of the GGUF UINT16 split-count field.
    pub max_shards: usize,
    /// Retained raw primary metadata plus its model C-prefix projection, and
    /// subsidiary metadata while its header is checked. This is a conservative
    /// owned-payload/collection budget, separate from parser wire/read-ahead
    /// limits; it is not a process RSS or recoverable-OOM guarantee.
    pub max_metadata_storage_bytes: usize,
    /// Header bytes, metadata entries/values and tensor descriptors are charged
    /// cumulatively across the complete set. String, array and payload-read
    /// limits still apply to each individual object/read.
    pub gguf: Limits,
}
impl Default for ShardLimits {
    fn default() -> Self {
        Self {
            max_shards: 1024,
            max_metadata_storage_bytes: 512 * 1024 * 1024,
            gguf: Limits::default(),
        }
    }
}

/// File-specific layout. Tensor offsets are always relative to this file's
/// data_offset, and scalar payloads use this file's endian.
#[derive(Debug, Clone)]
pub struct ShardInfo {
    pub path: PathBuf,
    pub version: u32,
    pub endian: Endian,
    pub alignment: u32,
    pub data_offset: u64,
    pub file_len: u64,
    pub tensor_count: usize,
    pub header_usage: HeaderUsage,
}

/// A GGUF stream starts at its supplied origin, including alignment padding.
/// This owns the parsed file handle; it never reopens the display path.
struct FileRegion {
    file: File,
    origin: u64,
}
impl FileRegion {
    fn new(mut file: File, origin: u64) -> Result<Self> {
        let length = file.seek(SeekFrom::End(0))?;
        if origin > length || length > i64::MAX as u64 {
            return Err(invalid(
                "GGUF file origin or length exceeds the seekable region",
            ));
        }
        file.seek(SeekFrom::Start(origin))?;
        Ok(Self { file, origin })
    }
}
impl Read for FileRegion {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        self.file.read(output)
    }
}
impl Seek for FileRegion {
    fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
        let relative = match position {
            SeekFrom::Start(value) => i128::from(value),
            SeekFrom::Current(value) => {
                i128::from(self.file.stream_position()?) - i128::from(self.origin)
                    + i128::from(value)
            }
            SeekFrom::End(value) => {
                i128::from(self.file.seek(SeekFrom::End(0))?) - i128::from(self.origin)
                    + i128::from(value)
            }
        };
        let absolute = i128::from(self.origin) + relative;
        if relative < 0 || absolute > i128::from(i64::MAX) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "seek outside the bounded GGUF file region",
            ));
        }
        self.file.seek(SeekFrom::Start(absolute as u64))?;
        Ok(relative as u64)
    }
}
/// Sources stay owned for the complete lifetime of the parsed shard. In-memory
/// construction never writes model data to a temporary file or reopens a path.
enum OwnedSource {
    File(FileRegion),
    Memory(Cursor<Vec<u8>>),
}
impl Read for OwnedSource {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::File(file) => file.read(output),
            Self::Memory(bytes) => bytes.read(output),
        }
    }
}
impl Seek for OwnedSource {
    fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
        match self {
            Self::File(file) => file.seek(position),
            Self::Memory(bytes) => bytes.seek(position),
        }
    }
}
fn read_file(path: &Path, limits: Limits) -> Result<RawGguf<OwnedSource>> {
    RawGguf::read(
        OwnedSource::File(FileRegion::new(File::open(path)?, 0)?),
        limits,
    )
}

struct Shard {
    info: ShardInfo,
    file: RawGguf<OwnedSource>,
}

/// A complete validated model-file set, retaining the handles that were parsed.
/// No tensor payload is loaded until requested. Construction is transactional:
/// any malformed/missing shard drops all staged handles and returns an error.
pub struct GgufSet {
    metadata: BTreeMap<String, Value>,
    metadata_storage_bytes: usize,
    metadata_storage_limit: usize,
    shards: Vec<Shard>,
    tensors: Vec<TensorInfo>,
    tensor_shards: Vec<usize>,
    by_name: Vec<usize>,
    usage: HeaderUsage,
    file_bytes: u64,
    tensor_bytes: u64,
    tensor_elements: u64,
}

type ExplicitSplits<'path, 'resolver> = (usize, &'resolver dyn Fn(usize) -> Option<&'path Path>);

impl GgufSet {
    /// Open the primary file and discover siblings using the frozen filename
    /// suffix when its UINT16 split.count exceeds one.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_limits(path, ShardLimits::default())
    }

    pub fn open_with_limits(path: impl AsRef<Path>, limits: ShardLimits) -> Result<Self> {
        Self::load(path.as_ref(), None, limits)
    }

    /// Open an explicitly ordered list. As in the frozen C API, an empty list
    /// fails. If the primary count is absent/zero/one, later paths are ignored.
    pub fn open_splits<P: AsRef<Path>>(paths: &[P]) -> Result<Self> {
        Self::open_splits_with_limits(paths, ShardLimits::default())
    }

    pub fn open_splits_with_limits<P: AsRef<Path>>(
        paths: &[P],
        limits: ShardLimits,
    ) -> Result<Self> {
        let first = paths
            .first()
            .ok_or_else(|| invalid("list of GGUF splits is empty"))?;
        let resolve = |index: usize| paths.get(index).map(AsRef::as_ref);
        Self::load(first.as_ref(), Some((paths.len(), &resolve)), limits)
    }

    /// Parse one owned file from an explicit byte origin. GGUF data alignment
    /// and offsets are relative to that origin. The file may have an arbitrary
    /// prefix and trailing bytes; tensor reads use this same retained handle.
    ///
    /// This is the anonymous single-stream loader used by the native FILE*
    /// entry points. Split discovery is intentionally unavailable: split keys
    /// remain metadata, but do not cause other paths to be opened.
    /// The primary display path is empty. The caller owns no handle after this
    /// call, including when construction returns an error.
    pub fn from_file_at(file: File, origin: u64) -> Result<Self> {
        Self::from_file_at_with_limits(file, origin, ShardLimits::default())
    }

    pub fn from_file_at_with_limits(file: File, origin: u64, limits: ShardLimits) -> Result<Self> {
        if limits.max_shards == 0 {
            return Err(Error::Limit("maximum GGUF shard count is zero".into()));
        }
        Self::from_source(OwnedSource::File(FileRegion::new(file, origin)?), limits)
    }

    /// Parse one complete, owned in-memory GGUF stream without filesystem I/O.
    /// The byte vector is moved into the source and retained until this set is
    /// dropped. The same bounded header and tensor-range validation used for
    /// files applies. Split fields remain metadata and do not open other files.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        Self::from_bytes_with_limits(bytes, ShardLimits::default())
    }

    pub fn from_bytes_with_limits(bytes: Vec<u8>, limits: ShardLimits) -> Result<Self> {
        Self::from_source(OwnedSource::Memory(Cursor::new(bytes)), limits)
    }

    fn from_source(source: OwnedSource, limits: ShardLimits) -> Result<Self> {
        if limits.max_shards == 0 {
            return Err(Error::Limit("maximum GGUF shard count is zero".into()));
        }
        let file = RawGguf::read(source, limits.gguf)?;
        let mut set = Self::new(&file, limits.max_metadata_storage_bytes, 1)?;
        set.append(Path::new(""), file)?;
        set.index_names()?;
        Ok(set)
    }

    fn new(
        first: &RawGguf<OwnedSource>,
        metadata_storage_limit: usize,
        count: usize,
    ) -> Result<Self> {
        let (metadata, metadata_storage_bytes) =
            model_metadata::project(first, metadata_storage_limit)?;
        let mut set = Self {
            metadata,
            metadata_storage_bytes,
            metadata_storage_limit,
            shards: Vec::new(),
            tensors: Vec::new(),
            tensor_shards: Vec::new(),
            by_name: Vec::new(),
            usage: HeaderUsage::default(),
            file_bytes: 0,
            tensor_bytes: 0,
            tensor_elements: 0,
        };
        set.shards
            .try_reserve_exact(count)
            .map_err(|_| Error::Limit("GGUF shard owners allocation".into()))?;
        Ok(set)
    }

    fn index_names(&mut self) -> Result<()> {
        self.by_name
            .try_reserve_exact(self.tensors.len())
            .map_err(|_| Error::Limit("unified tensor name index allocation".into()))?;
        self.by_name.extend(0..self.tensors.len());
        self.by_name.sort_unstable_by(|&left, &right| {
            self.tensors[left].name.cmp(&self.tensors[right].name)
        });
        for pair in self.by_name.windows(2) {
            if self.tensors[pair[0]].name == self.tensors[pair[1]].name {
                return Err(invalid(format!(
                    "tensor {} is duplicated across GGUF splits",
                    self.tensors[pair[0]].name
                )));
            }
        }
        Ok(())
    }

    fn load<'a>(
        first_path: &Path,
        explicit: Option<ExplicitSplits<'a, '_>>,
        limits: ShardLimits,
    ) -> Result<Self> {
        if limits.max_shards == 0 {
            return Err(Error::Limit("maximum GGUF shard count is zero".into()));
        }
        let first = read_file(first_path, limits.gguf.clone())?;
        let declared_count = u16_key(&first, "split.count", Some(0))?;
        let count = usize::from(declared_count).max(1);
        if count > limits.max_shards {
            return Err(Error::Limit(format!(
                "model declares {count} GGUF shards, exceeding {}",
                limits.max_shards
            )));
        }
        let prefix = if declared_count > 1 {
            if u16_key(&first, "split.no", None)? != 0 {
                return Err(invalid(
                    "model must be loaded with the first split (split.no=0)",
                ));
            }
            if let Some((given, _)) = explicit {
                // Deliberately no UINT16 narrowing: the source's cast can wrap
                // for oversized lists; that is not a safe input convention.
                if given != count {
                    return Err(invalid(format!(
                        "explicit split count {given} differs from declared {count}"
                    )));
                }
                None
            } else {
                Some(split_prefix(first_path, 0, declared_count)?)
            }
        } else {
            None
        };

        let mut set = Self::new(&first, limits.max_metadata_storage_bytes, count)?;
        set.append(first_path, first)?;
        for index in 1..count {
            let path = match explicit {
                Some((_, resolve)) => copy_path(
                    resolve(index).ok_or_else(|| invalid("explicit split path is missing"))?,
                )?,
                None => split_path(
                    prefix
                        .as_deref()
                        .ok_or_else(|| invalid("missing split filename prefix"))?,
                    index,
                    declared_count,
                )?,
            };
            let remaining = remaining_limits(&limits.gguf, set.usage)?;
            let file = read_file(&path, remaining)?;
            model_metadata::within_budget(
                model_metadata::add(set.metadata_storage_bytes, file.model_metadata_storage()?)?,
                set.metadata_storage_limit,
            )?;
            // This is the ONLY subsidiary model metadata field consulted by
            // the original loader. In particular split.count, total, arch,
            // tokenizer and other primary metadata must not be merged.
            if usize::from(u16_key(&file, "split.no", None)?) != index {
                return Err(invalid(format!("split.no differs from expected {index}")));
            }
            set.append(&path, file)?;
        }
        set.index_names()?;
        if declared_count > 1 {
            let expected = match set.metadata.get("split.tensors.count") {
                Some(Value::I32(value)) if *value >= 0 => *value as usize,
                Some(Value::I32(_)) => return Err(invalid("split.tensors.count is negative")),
                Some(_) => return Err(invalid("split.tensors.count must be INT32")),
                None => return Err(invalid("missing split.tensors.count")),
            };
            if expected != set.tensors.len() {
                return Err(invalid(format!(
                    "split.tensors.count={expected}, but {} tensors were found",
                    set.tensors.len()
                )));
            }
        }
        Ok(set)
    }

    fn append(&mut self, path: &Path, mut file: RawGguf<OwnedSource>) -> Result<()> {
        let shard_index = self.shards.len();
        self.usage = add_usage(self.usage, file.header_usage())?;
        self.file_bytes = self
            .file_bytes
            .checked_add(file.file_len)
            .ok_or_else(|| invalid("aggregate GGUF file size overflow"))?;
        self.tensors
            .try_reserve(file.tensors.len())
            .map_err(|_| Error::Limit("unified tensor descriptors allocation".into()))?;
        self.tensor_shards
            .try_reserve(file.tensors.len())
            .map_err(|_| Error::Limit("unified tensor origins allocation".into()))?;
        for tensor in &file.tensors {
            self.tensor_bytes = self
                .tensor_bytes
                .checked_add(tensor.byte_len)
                .ok_or_else(|| invalid("aggregate tensor byte count overflow"))?;
            self.tensor_elements = self
                .tensor_elements
                .checked_add(tensor.elements()? as u64)
                .ok_or_else(|| invalid("aggregate tensor element count overflow"))?;
        }
        let info = ShardInfo {
            path: copy_path(path)?,
            version: file.version,
            endian: file.endian,
            alignment: file.alignment,
            data_offset: file.data_offset,
            file_len: file.file_len,
            tensor_count: file.tensors.len(),
            header_usage: file.header_usage(),
        };
        self.tensor_shards
            .extend(std::iter::repeat_n(shard_index, file.tensors.len()));
        self.tensors.append(&mut file.take_model_tensors()?);
        // Secondary headers have already been validated and charged. Retain
        // only primary metadata and file-specific layout, as the source does.
        if shard_index != 0 {
            file.discard_model_metadata();
        }
        self.shards.push(Shard { info, file });
        Ok(())
    }

    /// Model getter view: first original-order C-prefix key wins; string
    /// values and string-array elements use their C prefixes. Non-UTF-8 string
    /// payloads are ByteString. Non-UTF-8 keys remain in raw_metadata().
    pub fn metadata(&self) -> &BTreeMap<String, Value> {
        &self.metadata
    }
    /// Complete original primary wire metadata, including NUL suffixes and
    /// non-UTF-8 keys/values. Subsidiary fields are never merged.
    pub fn raw_metadata(&self) -> &BTreeMap<Vec<u8>, RawValue> {
        &self.shards[0].file.metadata
    }
    /// Complete primary key bytes in original serialized order.
    pub fn raw_metadata_order(&self) -> impl Iterator<Item = &[u8]> {
        self.shards[0].file.metadata_order()
    }
    /// First original-order primary field with the requested C-string prefix.
    pub fn raw_metadata_native(&self, key: &[u8]) -> Option<&RawValue> {
        self.shards[0].file.metadata_native(key)
    }
    /// Conservative retained raw/projection charge, for aggregating consumers.
    pub fn metadata_storage_bytes(&self) -> usize {
        self.metadata_storage_bytes
    }
    pub fn metadata_storage_limit(&self) -> usize {
        self.metadata_storage_limit
    }
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }
    pub fn primary_path(&self) -> &Path {
        &self.shards[0].info.path
    }
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }
    pub fn shard_info(&self, index: usize) -> Option<&ShardInfo> {
        self.shards.get(index).map(|shard| &shard.info)
    }
    pub fn header_usage(&self) -> HeaderUsage {
        self.usage
    }
    /// Sum of the actual file lengths, including every header and padding.
    pub fn file_bytes(&self) -> u64 {
        self.file_bytes
    }
    /// Sum of stored tensor payload lengths, excluding headers and padding.
    pub fn tensor_bytes(&self) -> u64 {
        self.tensor_bytes
    }
    pub fn tensor_elements(&self) -> u64 {
        self.tensor_elements
    }
    fn tensor_index(&self, name: &str) -> Option<usize> {
        self.by_name
            .binary_search_by(|&index| self.tensors[index].name.as_str().cmp(name))
            .ok()
            .map(|index| self.by_name[index])
    }
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor_index(name).map(|index| &self.tensors[index])
    }
    pub fn tensor_shard(&self, name: &str) -> Option<usize> {
        self.tensor_index(name)
            .map(|index| self.tensor_shards[index])
    }
    pub fn tensor_endian(&self, name: &str) -> Option<Endian> {
        self.tensor_shard(name)
            .map(|index| self.shards[index].info.endian)
    }
    /// Read a bounded byte range of one tensor without allocating the full payload.
    /// The source shard is the same owned handle whose header was validated.
    pub fn read_tensor_range(&mut self, name: &str, offset: u64, out: &mut [u8]) -> Result<()> {
        let index = self
            .tensor_index(name)
            .ok_or_else(|| invalid(format!("missing tensor {name}")))?;
        let shard = &mut self.shards[self.tensor_shards[index]].file;
        shard.read_model_range(&self.tensors[index], offset, out)
    }
    pub fn read_tensor(&mut self, name: &str) -> Result<Vec<u8>> {
        let index = self
            .tensor_index(name)
            .ok_or_else(|| invalid(format!("missing tensor {name}")))?;
        let shard = &mut self.shards[self.tensor_shards[index]].file;
        shard.read_model_tensor(&self.tensors[index])
    }
    pub fn read_f32(&mut self, name: &str) -> Result<Vec<f32>> {
        let index = self
            .tensor_index(name)
            .ok_or_else(|| invalid(format!("missing tensor {name}")))?;
        let shard = &mut self.shards[self.tensor_shards[index]].file;
        shard.read_model_f32(&self.tensors[index])
    }
}

fn u16_key(file: &RawGguf<OwnedSource>, key: &str, default: Option<u16>) -> Result<u16> {
    match file.metadata_native(key.as_bytes()) {
        Some(RawValue::U16(value)) => Ok(*value),
        Some(_) => Err(invalid(format!("{key} must be UINT16"))),
        None => default.ok_or_else(|| invalid(format!("missing {key}"))),
    }
}

fn add_usage(a: HeaderUsage, b: HeaderUsage) -> Result<HeaderUsage> {
    let overflow = || Error::Limit("cumulative GGUF header accounting overflow".into());
    Ok(HeaderUsage {
        bytes: a.bytes.checked_add(b.bytes).ok_or_else(overflow)?,
        metadata_entries: a
            .metadata_entries
            .checked_add(b.metadata_entries)
            .ok_or_else(overflow)?,
        metadata_values: a
            .metadata_values
            .checked_add(b.metadata_values)
            .ok_or_else(overflow)?,
        tensors: a.tensors.checked_add(b.tensors).ok_or_else(overflow)?,
    })
}
fn remaining_limits(limits: &Limits, used: HeaderUsage) -> Result<Limits> {
    let exhausted = || Error::Limit("cumulative GGUF header budget".into());
    Ok(Limits {
        max_metadata_bytes: limits
            .max_metadata_bytes
            .checked_sub(used.bytes)
            .ok_or_else(exhausted)?,
        max_total_values: limits
            .max_total_values
            .checked_sub(used.metadata_values)
            .ok_or_else(exhausted)?,
        max_tensors: limits
            .max_tensors
            .checked_sub(used.tensors)
            .ok_or_else(exhausted)?,
        max_metadata_entries: limits
            .max_metadata_entries
            .checked_sub(used.metadata_entries)
            .ok_or_else(exhausted)?,
        ..limits.clone()
    })
}

fn copy_path(path: &Path) -> Result<PathBuf> {
    let mut result = OsString::new();
    result
        .try_reserve_exact(path.as_os_str().len())
        .map_err(|_| Error::Limit("GGUF path allocation".into()))?;
    result.push(path.as_os_str());
    Ok(result.into())
}
fn split_path(prefix: &Path, index: usize, count: u16) -> Result<PathBuf> {
    let suffix = format!("-{:05}-of-{count:05}.gguf", index + 1);
    let mut path = copy_path(prefix)?.into_os_string();
    path.try_reserve_exact(suffix.len())
        .map_err(|_| Error::Limit("GGUF split path allocation".into()))?;
    path.push(suffix);
    Ok(path.into())
}
fn split_prefix(path: &Path, index: usize, count: u16) -> Result<PathBuf> {
    let suffix = format!("-{:05}-of-{count:05}.gguf", index + 1);
    strip_suffix(path, &suffix)
        .ok_or_else(|| invalid(format!("invalid split filename: {}", path.display())))?
}

#[cfg(unix)]
fn strip_suffix(path: &Path, suffix: &str) -> Option<Result<PathBuf>> {
    use std::os::unix::ffi::{OsStrExt, OsStringExt};
    let original = path.as_os_str().as_bytes();
    let prefix = original.strip_suffix(suffix.as_bytes())?;
    if prefix.is_empty() {
        return None;
    }
    let mut bytes = Vec::new();
    if bytes.try_reserve_exact(prefix.len()).is_err() {
        return Some(Err(Error::Limit("GGUF split prefix allocation".into())));
    }
    bytes.extend_from_slice(prefix);
    Some(Ok(OsString::from_vec(bytes).into()))
}
#[cfg(windows)]
fn strip_suffix(path: &Path, suffix: &str) -> Option<Result<PathBuf>> {
    use std::os::windows::ffi::{OsStrExt, OsStringExt};
    let mut encoded = Vec::new();
    if encoded.try_reserve_exact(path.as_os_str().len()).is_err() {
        return Some(Err(Error::Limit("GGUF split prefix allocation".into())));
    }
    encoded.extend(path.as_os_str().encode_wide());
    let n = encoded.len().checked_sub(suffix.len())?;
    if n == 0
        || !encoded[n..]
            .iter()
            .copied()
            .eq(suffix.bytes().map(u16::from))
    {
        return None;
    }
    Some(Ok(OsString::from_wide(&encoded[..n]).into()))
}
#[cfg(not(any(unix, windows)))]
fn strip_suffix(path: &Path, suffix: &str) -> Option<Result<PathBuf>> {
    let prefix = path.to_str()?.strip_suffix(suffix)?;
    if prefix.is_empty() {
        None
    } else {
        Some(copy_path(Path::new(prefix)))
    }
}
