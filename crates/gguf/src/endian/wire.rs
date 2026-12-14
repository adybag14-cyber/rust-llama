//! Streaming conversion keeps payload blocks packed. Header values guide
//! byte swaps but are never reserialized: offsets, key order, noncanonical
//! booleans, float bit patterns, raw strings and padding stay intact.
use super::{layout, swap_blocks};
use crate::{Endian, Error, Limits, RawGguf, RawValue, Result, invalid};
use llama_quant::DType;
use std::{
    fs::{self, File, OpenOptions},
    io::{self, BufReader, BufWriter, Read, Seek, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Summary {
    pub source: Endian,
    pub target: Endian,
    pub tensors: usize,
    pub bytes: u64,
}

fn inspect<R: Read + Seek>(file: &RawGguf<R>, target: Endian) -> Result<Summary> {
    if target != file.endian {
        for tensor in &file.tensors {
            layout(tensor.dtype)?;
            if !tensor
                .byte_len
                .is_multiple_of(tensor.dtype.type_size() as u64)
            {
                return Err(invalid("tensor contains a partial block"));
            }
        }
    }
    Ok(Summary {
        source: file.endian,
        target,
        tensors: file.tensors.len(),
        bytes: file.file_len,
    })
}

struct Transfer<R, W: Write> {
    reader: BufReader<R>,
    writer: BufWriter<W>,
    buffer: Vec<u8>,
    offset: u64,
}

impl<R: Read, W: Write> Transfer<R, W> {
    fn advance(&mut self, n: usize) -> Result<()> {
        self.offset = self
            .offset
            .checked_add(n as u64)
            .ok_or_else(|| invalid("byte offset overflow"))?;
        Ok(())
    }
    fn word<const N: usize>(&mut self) -> Result<()> {
        let mut bytes = [0; N];
        self.reader.read_exact(&mut bytes)?;
        bytes.reverse();
        self.writer.write_all(&bytes)?;
        self.advance(N)
    }
    fn copy(&mut self, mut length: u64, dtype: Option<DType>) -> Result<()> {
        let width = dtype.map_or(1, DType::type_size);
        let capacity = self.buffer.len() / width * width;
        if capacity == 0 || !length.is_multiple_of(width as u64) {
            return Err(invalid("invalid endian transfer width"));
        }
        while length > 0 {
            let n = length.min(capacity as u64) as usize;
            let buf = &mut self.buffer[..n];
            self.reader.read_exact(buf)?;
            if let Some(dtype) = dtype {
                swap_blocks(dtype, buf)?;
            }
            self.writer.write_all(buf)?;
            self.advance(n)?;
            length -= n as u64;
        }
        Ok(())
    }
    fn through(&mut self, end: u64) -> Result<()> {
        self.copy(
            end.checked_sub(self.offset)
                .ok_or_else(|| invalid("overlapping byte ranges"))?,
            None,
        )
    }
    fn string(&mut self, s: &[u8]) -> Result<()> {
        self.word::<8>()?;
        self.copy(s.len() as u64, None)
    }
    fn value(&mut self, v: &RawValue) -> Result<()> {
        use crate::MetadataValue::*;
        match v {
            U8(_) | I8(_) | Bool(_) => self.word::<1>(),
            U16(_) | I16(_) => self.word::<2>(),
            U32(_) | I32(_) | F32(_) => self.word::<4>(),
            U64(_) | I64(_) | F64(_) => self.word::<8>(),
            String(s) | ByteString(s) => self.string(s),
            Array { values, .. } => {
                self.word::<4>()?;
                self.word::<8>()?;
                for item in values {
                    self.value(item)?;
                }
                Ok(())
            }
        }
    }
}

fn rewrite<R: Read + Seek, W: Write>(
    mut file: RawGguf<R>,
    out: W,
    target: Endian,
) -> Result<Summary> {
    // Parsing checks physical length, descriptor order and every tensor span.
    // Check *all* layouts before writing even the magic to the destination.
    let info = inspect(&file, target)?;
    let end_of_directory = file.reader.stream_position()?;
    file.reader.rewind()?;
    let mut buffer = Vec::new();
    const CHUNK: usize = 256 * 1024;
    buffer
        .try_reserve_exact(CHUNK)
        .map_err(|_| Error::Limit("endian transfer buffer".into()))?;
    buffer.resize(CHUNK, 0);
    let mut stream = Transfer {
        reader: BufReader::with_capacity(65536, file.reader),
        writer: BufWriter::with_capacity(65536, out),
        buffer,
        offset: 0,
    };
    if info.source != target {
        stream.copy(4, None)?; // "GGUF"
        stream.word::<4>()?; // version
        stream.word::<8>()?; // tensors
        stream.word::<8>()?; // metadata entries
        for name in &file.metadata_order {
            stream.string(name)?;
            stream.word::<4>()?;
            stream.value(
                file.metadata
                    .get(name)
                    .ok_or_else(|| invalid("missing ordered metadata"))?,
            )?;
        }
        for t in &file.tensors {
            stream.string(&t.name)?;
            stream.word::<4>()?; // rank
            for _ in &t.dimensions {
                stream.word::<8>()?;
            }
            stream.word::<4>()?; // storage type
            stream.word::<8>()?; // payload offset
        }
        if stream.offset != end_of_directory {
            return Err(invalid("directory length changed during conversion"));
        }
        for t in &file.tensors {
            let start = file
                .data_offset
                .checked_add(t.offset)
                .ok_or_else(|| invalid("payload offset overflow"))?;
            stream.through(start)?;
            stream.copy(t.byte_len, Some(t.dtype))?;
        }
    }
    stream.through(info.bytes)?;
    stream.writer.flush()?;
    Ok(info)
}

/// Convert a single GGUF file or shard. Source and destination must be
/// distinct and the source must remain unchanged. For a filesystem output,
/// prefer convert_file, which cannot publish a partial file on write failure.
pub fn convert<R: Read + Seek, W: Write>(input: R, output: W, target: Endian) -> Result<Summary> {
    rewrite(RawGguf::read(input, Limits::default())?, output, target)
}

fn open(path: &Path) -> Result<File> {
    if !path.is_file() {
        return Err(invalid(format!(
            "expected a local GGUF file: {}",
            path.display()
        )));
    }
    let file = File::open(path)?;
    if !file.metadata()?.is_file() {
        return Err(invalid("not a regular file"));
    }
    Ok(file)
}

/// Check the complete directory, declared spans and endian support without
/// allocating or dequantizing any weight tensor.
pub fn inspect_file(input: impl AsRef<Path>, target: Endian) -> Result<Summary> {
    inspect(
        &RawGguf::read(open(input.as_ref())?, Limits::default())?,
        target,
    )
}

struct Staged(PathBuf);
impl Drop for Staged {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// Publish a new file via a sibling hard link, never following or replacing
/// an existing destination. An identical requested byte order copies exactly.
/// The destination filesystem must support hard links.
pub fn convert_file(
    input: impl AsRef<Path>,
    output: impl AsRef<Path>,
    target: Endian,
) -> Result<Summary> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let input = open(input.as_ref())?;
    let before = input.metadata()?;
    let parsed = RawGguf::read(&input, Limits::default())?;
    inspect(&parsed, target)?;
    let output = output.as_ref();
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .canonicalize()?;
    let dst = parent.join(
        output
            .file_name()
            .ok_or_else(|| invalid("missing output filename"))?,
    );
    match dst.symlink_metadata() {
        Ok(_) => return Err(io::Error::new(io::ErrorKind::AlreadyExists, "output exists").into()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.into()),
    }
    for _ in 0..64 {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp = parent.join(format!(".gguf-endian-{}-{n}.tmp", std::process::id()));
        if tmp == dst {
            continue;
        }
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let file = match options.open(&tmp) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        };
        let guard = Staged(tmp);
        let mut dstfile = file;
        let info = rewrite(parsed, &mut dstfile, target)?;
        let after = input.metadata()?;
        if info.bytes != dstfile.metadata()?.len()
            || info.bytes != before.len()
            || info.bytes != after.len()
            || before.modified().ok() != after.modified().ok()
        {
            return Err(invalid("file changed during conversion"));
        }
        dstfile.sync_all()?;
        drop(dstfile);
        // Atomic create-if-absent, even with a concurrent creator. Drop
        // removes only our unique staging name, never the user's output.
        fs::hard_link(&guard.0, &dst)?;
        return Ok(info);
    }
    Err(Error::Limit("temporary filename collisions".into()))
}
