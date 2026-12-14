//! Header-only local GGUF model statistics, following the gguf-bpw utility
//! introduced in ggml-org/llama.cpp 627f1d7. MIT license.
//!
//! The effective weight size is the sum of encoded payload bytes divided by
//! the sum of logical element counts. Neither metadata nor alignment padding
//! is model data. Use `Report::read_bytes` for actual Rust reader traffic,
//! not the size of the Python utility's larger prefetch windows.
use super::*;
use llama_quant::DType;
use std::{cmp::Reverse, collections::HashSet};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Totals {
    pub tensors: usize,
    pub weights: u64,
    pub bytes: u64,
}

impl Totals {
    pub fn bits_per_weight(&self) -> Option<f64> {
        (self.weights != 0).then(|| 8.0 * self.bytes as f64 / self.weights as f64)
    }
    fn add(&mut self, weights: u64, bytes: u64) -> Result<()> {
        self.weights = checked_add(self.weights, weights)?;
        self.bytes = checked_add(self.bytes, bytes)?;
        self.tensors = self.tensors.checked_add(1).ok_or_else(overflow)?;
        Ok(())
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Report {
    pub shards: usize,
    pub total: Totals,
    /// Descending payload size, stable for ties in model tensor order.
    pub by_type: Vec<(DType, Totals)>,
    /// Includes header alignment, excludes payload and read-ahead.
    pub header_bytes: u64,
    /// Bytes returned by Read, including bounded header read-ahead.
    pub read_bytes: u64,
    pub file_bytes: u64,
}

fn overflow() -> Error {
    Error::Limit("GGUF weight statistics overflow".into())
}
fn checked_add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b).ok_or_else(overflow)
}

struct Meter {
    inner: File,
    bytes: u64,
}
impl Read for Meter {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.bytes = self
            .bytes
            .checked_add(n as u64)
            .ok_or_else(|| io::Error::other("GGUF byte counter overflow"))?;
        Ok(n)
    }
}
impl Seek for Meter {
    fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
        self.inner.seek(position)
    }
}
fn open(path: &Path, limits: Limits) -> Result<RawGguf<Meter>> {
    if !path.is_file() {
        return Err(invalid(format!(
            "expected a local GGUF file: {}",
            path.display()
        )));
    }
    let inner = File::open(path)?;
    if !inner.metadata()?.is_file() {
        return Err(invalid("GGUF input is not a regular file"));
    }
    RawGguf::read(Meter { inner, bytes: 0 }, limits)
}

impl Report {
    fn append(&mut self, file: RawGguf<Meter>, seen: &mut HashSet<Vec<u8>>) -> Result<()> {
        self.file_bytes = checked_add(self.file_bytes, file.file_len)?;
        self.header_bytes = checked_add(self.header_bytes, file.data_offset)?;
        self.read_bytes = checked_add(self.read_bytes, file.reader.bytes)?;
        self.shards = self.shards.checked_add(1).ok_or_else(overflow)?;
        seen.try_reserve(file.tensors.len())
            .map_err(|_| overflow())?;
        for t in file.tensors {
            let n = u64::try_from(t.elements()?).map_err(|_| overflow())?;
            if !seen.insert(t.name) {
                return Err(invalid("duplicate tensor across GGUF shards"));
            }
            self.total.add(n, t.byte_len)?;
            if let Some((_, totals)) = self.by_type.iter_mut().find(|(ty, _)| *ty == t.dtype) {
                totals.add(n, t.byte_len)?;
            } else {
                self.by_type.push((
                    t.dtype,
                    Totals {
                        tensors: 1,
                        weights: n,
                        bytes: t.byte_len,
                    },
                ));
            }
        }
        Ok(())
    }
}

/// Inspect one local file or discover the siblings of any standard numbered
/// split. The given shard is read once. At most one other header is owned
/// concurrently; all files share a cumulative parse budget. Unknown tensor
/// types, inconsistent splits and truncated data are errors, not estimates.
pub fn measure(path: impl AsRef<Path>, single: bool) -> Result<Report> {
    let path = path.as_ref();
    let limits = ShardLimits::default();
    let given = open(path, limits.gguf.clone())?;
    let count = if single {
        1
    } else {
        u16_key(&given, "split.count", Some(1))?.max(1)
    };
    if usize::from(count) > limits.max_shards {
        return Err(Error::Limit(format!("declared {count} GGUF shards")));
    }
    let index = if count > 1 {
        usize::from(u16_key(&given, "split.no", None)?)
    } else {
        0
    };
    if index >= usize::from(count) {
        return Err(invalid("split.no out of range"));
    }
    let prefix = if count > 1 {
        Some(split_prefix(path, index, count)?)
    } else {
        None
    };
    let mut usage = given.header_usage();
    let mut given = Some(given);
    let mut seen = HashSet::new();
    let mut report = Report::default();
    let mut expected = None;
    for number in 0..usize::from(count) {
        let file = if number == index {
            given
                .take()
                .ok_or_else(|| invalid("repeated input shard"))?
        } else {
            let sibling = split_path(
                prefix
                    .as_deref()
                    .ok_or_else(|| invalid("missing split prefix"))?,
                number,
                count,
            )?;
            let file = open(&sibling, remaining_limits(&limits.gguf, usage)?)?;
            usage = add_usage(usage, file.header_usage())?;
            file
        };
        if count > 1 {
            if usize::from(u16_key(&file, "split.no", None)?) != number
                || u16_key(&file, "split.count", Some(count))? != count
            {
                return Err(invalid(format!(
                    "inconsistent metadata for shard {}",
                    number + 1
                )));
            }
            if let Some(value) = file.metadata_native(b"split.tensors.count") {
                let RawValue::I32(n) = value else {
                    return Err(invalid("split.tensors.count must be INT32"));
                };
                let n = usize::try_from(*n).map_err(|_| invalid("negative split.tensors.count"))?;
                if expected.replace(n).is_some_and(|previous| previous != n) {
                    return Err(invalid("conflicting split.tensors.count"));
                }
            }
        }
        report.append(file, &mut seen)?;
    }
    if expected.is_some_and(|n| n != report.total.tensors) {
        return Err(invalid("split.tensors.count differs from actual tensors"));
    }
    report.by_type.sort_by_key(|(_, t)| Reverse(t.bytes));
    Ok(report)
}
