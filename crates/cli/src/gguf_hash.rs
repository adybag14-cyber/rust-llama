//! Native Rust port of the frozen examples/gguf-hash program.
//! Hashes tensor payloads in descriptor order, excluding metadata and padding.
#![forbid(unsafe_code)]

use llama_digest::{Sha1, Sha256, Xxh64, hex};
use llama_gguf::{Endian, Limits, RawGguf};
use llama_platform_loader::native_args::label_bytes;
use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const MANIFEST_LIMIT: u64 = 32 * 1024 * 1024;
const MANIFEST_ROWS_LIMIT: usize = 1_000_000;
const LLAMA_NAMESPACE: [u8; 16] = [
    0xef, 0x00, 0x12, 0x06, 0xda, 0xdc, 0x5f, 0x6d, 0xa1, 0x5f, 0x33, 0x59, 0xe5, 0x77, 0xd4, 0xe5,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Algorithm {
    Xxh64,
    Sha1,
    Sha256,
    Uuid,
}
impl Algorithm {
    fn label(self) -> &'static str {
        match self {
            Self::Xxh64 => "xxh64",
            Self::Sha1 => "sha1",
            Self::Sha256 => "sha256",
            Self::Uuid => "uuid",
        }
    }
    fn parse(bytes: &[u8]) -> Option<Self> {
        match bytes {
            b"xxh64" => Some(Self::Xxh64),
            b"sha1" => Some(Self::Sha1),
            b"sha256" => Some(Self::Sha256),
            b"uuid" => Some(Self::Uuid),
            _ => None,
        }
    }
    fn index(self) -> usize {
        self as usize
    }
}

#[derive(Default)]
struct Options {
    enabled: [bool; 4],
    no_layer: bool,
    input: PathBuf,
    manifest: Option<PathBuf>,
}
enum Action {
    Help,
    Hash(Options),
}

fn usage(out: &mut impl Write, executable: &OsStr) -> io::Result<()> {
    out.write_all(b"\nusage: ")?;
    out.write_all(&label_bytes(executable)?)?;
    writeln!(out, " [options] GGUF_IN\n\nHash a GGUF file\noptions:")?;
    for line in [
        "  -h, --help              show this help message and exit",
        "      --xxh64             use xxh64 hash",
        "      --sha1              use sha1 hash",
        "      --sha256            use sha256 hash",
        "      --all               use all hash",
        "      --no-layer          exclude per layer hash",
        "      --uuid              generate UUIDv5 ID",
        "  -c, --check <manifest>  verify against a manifest",
    ] {
        writeln!(out, "{line}")?;
    }
    writeln!(out)
}

fn parse(args: &[OsString]) -> Result<Action, Vec<u8>> {
    let mut options = Options::default();
    let mut index = 0;
    // Preserve the source parser's long-option-only loop and ignored trailing
    // arguments. Its advertised -h/-c forms are actually interpreted as paths.
    while let Some(raw) = args.get(index) {
        let native = label_bytes(raw).map_err(|error| format!("error: {error}").into_bytes())?;
        if !native.starts_with(b"--") {
            break;
        }
        let arg: Vec<u8> = native
            .iter()
            .map(|&byte| if byte == b'_' { b'-' } else { byte })
            .collect();
        match arg.as_slice() {
            b"--help" => return Ok(Action::Help),
            b"--xxh64" => options.enabled[0] = true,
            b"--sha1" => options.enabled[1] = true,
            b"--sha256" => options.enabled[2] = true,
            b"--uuid" => options.enabled[3] = true,
            b"--all" => options.enabled[..3].fill(true),
            b"--no-layer" => options.no_layer = true,
            b"--check" => {
                index += 1;
                let path = args.get(index).ok_or_else(|| {
                    [b"error: invalid parameter for argument:".as_slice(), &arg].concat()
                })?;
                options.manifest = (!path.is_empty()).then(|| PathBuf::from(path));
            }
            _ => return Err([b"error: unknown argument: ".as_slice(), &arg].concat()),
        }
        index += 1;
    }
    options.input = args
        .get(index)
        .ok_or_else(|| b"error: bad arguments".to_vec())?
        .into();
    Ok(Action::Hash(options))
}

struct Manifest {
    present: [bool; 4],
    entries: BTreeMap<(Algorithm, Vec<u8>), Vec<u8>>,
}
impl Manifest {
    fn read(file: File) -> io::Result<Self> {
        // On Unix an ifstream can open a directory, but its getline loop yields
        // no fields. Preserve the original unknown-format result after a
        // successful open; platforms that reject open keep exit code five.
        if file.metadata()?.is_dir() {
            return Ok(Self {
                present: [false; 4],
                entries: BTreeMap::new(),
            });
        }
        let mut bytes = Vec::new();
        file.take(MANIFEST_LIMIT + 1).read_to_end(&mut bytes)?;
        if bytes.len() as u64 > MANIFEST_LIMIT {
            return Err(io::Error::other("manifest exceeds the 32 MiB limit"));
        }
        // The frozen Windows ifstream opens in text mode: the first Ctrl-Z
        // terminates its input. Unix streams retain that byte as ordinary data.
        #[cfg(windows)]
        if let Some(end) = bytes.iter().position(|&byte| byte == 0x1a) {
            bytes.truncate(end);
        }
        let mut result = Self {
            present: [false; 4],
            entries: BTreeMap::new(),
        };
        for (row, line) in bytes.split_inclusive(|&b| b == b'\n').enumerate() {
            if row >= MANIFEST_ROWS_LIMIT {
                return Err(io::Error::other("manifest exceeds the row limit"));
            }
            let mut fields = line
                .split(|byte| matches!(*byte, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r'))
                .filter(|field| !field.is_empty());
            if let Some(algorithm) = fields.next().and_then(Algorithm::parse) {
                result.present[algorithm.index()] = true;
                if let (Some(hash), Some(name)) = (fields.next(), fields.next()) {
                    result
                        .entries
                        .entry((algorithm, name.to_vec()))
                        .or_insert_with(|| hash.to_vec());
                }
            }
        }
        Ok(result)
    }
    fn verify(&self, algorithm: Algorithm, digest: &str, name: &[u8]) -> Verification {
        // The frozen UUID branch looks up the sha256 field, not uuid. This
        // observable quirk is retained so source-generated manifests compare.
        let lookup = if algorithm == Algorithm::Uuid {
            Algorithm::Sha256
        } else {
            algorithm
        };
        match self.entries.get(&(lookup, name.to_vec())) {
            None => Verification::NotFound,
            Some(hash) if hash == digest.as_bytes() => Verification::Ok,
            Some(_) => Verification::Mismatch,
        }
    }
}

#[derive(Clone, Copy)]
enum Verification {
    NotFound,
    Mismatch,
    Ok,
}
impl Verification {
    fn label(self) -> &'static str {
        match self {
            Self::NotFound => "Not Found",
            Self::Mismatch => "Mismatch",
            Self::Ok => "Ok",
        }
    }
}
#[derive(Default)]
struct Verified {
    found: bool,
    mismatch: bool,
}
impl Verified {
    fn add(&mut self, value: Verification) {
        self.found |= !matches!(value, Verification::NotFound);
        self.mismatch |= matches!(value, Verification::Mismatch);
    }
}

struct Hashes {
    xxh64: Option<Xxh64>,
    sha1: Option<Sha1>,
    sha256: Option<Sha256>,
    uuid: Option<Sha1>,
}
impl Hashes {
    fn new(enabled: [bool; 4]) -> Self {
        Self {
            xxh64: enabled[0].then(Xxh64::default),
            sha1: enabled[1].then(Sha1::new),
            sha256: enabled[2].then(Sha256::new),
            uuid: enabled[3].then(|| {
                let mut hash = Sha1::new();
                hash.update(&LLAMA_NAMESPACE);
                hash
            }),
        }
    }
    fn update(&mut self, chunk: &[u8], sha1_prefix_len: usize) {
        if let Some(hash) = &mut self.xxh64 {
            hash.update(chunk);
        }
        if let Some(hash) = &mut self.sha256 {
            hash.update(chunk);
        }
        if let Some(hash) = &mut self.sha1 {
            hash.update(&chunk[..sha1_prefix_len]);
        }
        if let Some(hash) = &mut self.uuid {
            hash.update(&chunk[..sha1_prefix_len]);
        }
    }
    fn finish(self) -> Vec<(Algorithm, String)> {
        let mut result = Vec::with_capacity(4);
        if let Some(hash) = self.xxh64 {
            result.push((Algorithm::Xxh64, format!("{:016x}", hash.finish())));
        }
        if let Some(hash) = self.sha1 {
            result.push((Algorithm::Sha1, hex(&hash.finish())));
        }
        if let Some(hash) = self.sha256 {
            result.push((Algorithm::Sha256, hex(&hash.finish())));
        }
        if let Some(hash) = self.uuid {
            let mut bytes = hash.finish();
            bytes[6] = (bytes[6] & 0x0f) | 0x50;
            bytes[8] = (bytes[8] & 0x3f) | 0x80;
            let digits = hex(&bytes[..16]);
            result.push((
                Algorithm::Uuid,
                format!(
                    "{}-{}-{}-{}-{}",
                    &digits[..8],
                    &digits[8..12],
                    &digits[12..16],
                    &digits[16..20],
                    &digits[20..]
                ),
            ));
        }
        result
    }
}

fn print_hash(
    out: &mut impl Write,
    algorithm: Algorithm,
    digest: &str,
    name: &[u8],
    manifest: Option<&Manifest>,
    verified: &mut Verified,
) -> io::Result<()> {
    write!(out, "{:<8}  {}  ", algorithm.label(), digest)?;
    out.write_all(name)?;
    if let Some(manifest) = manifest {
        let value = manifest.verify(algorithm, digest, name);
        verified.add(value);
        write!(out, "  -  {}", value.label())?;
    }
    writeln!(out)
}

// The frozen model opener interprets narrow argv bytes as UTF-8 on Windows;
// its manifest ifstream instead uses the Windows ANSI code page. Preserve
// successful source lookups, including best-fit argument mappings. A fallback
// to the supplied native path is a safe extension only after that lookup fails.
fn open_model(path: &Path) -> io::Result<File> {
    #[cfg(windows)]
    {
        let label = label_bytes(path.as_os_str())?;
        if let Ok(source_path) = std::str::from_utf8(&label)
            && let Ok(file) = File::open(source_path)
        {
            return Ok(file);
        }
    }
    File::open(path)
}

fn open_manifest(path: &Path) -> io::Result<File> {
    #[cfg(windows)]
    {
        let source_path =
            llama_platform_loader::native_args::windows_narrow_path(path.as_os_str())?;
        if let Ok(file) = File::open(source_path) {
            return Ok(file);
        }
    }
    File::open(path)
}

fn hash_model(
    options: &Options,
    manifest: Option<&Manifest>,
    out: &mut impl Write,
) -> Result<u8, Box<dyn std::error::Error>> {
    let mut file = open_model(&options.input)?;
    let descriptors = {
        let gguf = RawGguf::read(&mut file, Limits::default())?;
        let native = if cfg!(target_endian = "little") {
            Endian::Little
        } else {
            Endian::Big
        };
        if gguf.endian != native {
            return Err("frozen hash tool only accepts native-endian GGUF".into());
        }
        // The original context first creates an I8 tensor holding the entire
        // padded payload. Its name is observable through ggml_get_tensor.
        let alignment = u64::from(gguf.alignment);
        let mut blob_len = 0u64;
        for tensor in &gguf.tensors {
            let padded = tensor
                .byte_len
                .checked_add(alignment - 1)
                .ok_or("padded tensor length overflows")?
                & !(alignment - 1);
            blob_len = blob_len
                .checked_add(padded)
                .ok_or("tensor blob length overflows")?;
        }
        if gguf
            .data_offset
            .checked_add(blob_len)
            .ok_or("tensor blob end overflows")?
            > gguf.file_len
        {
            return Err("tensor blob is missing its final alignment padding".into());
        }
        // First matching native C-string name wins, including the internal
        // blob and wire names containing NUL or colliding prefixes.
        let mut first = BTreeMap::new();
        first.insert(b"GGUF tensor data binary blob".as_slice(), (0u64, blob_len));
        for tensor in &gguf.tensors {
            first
                .entry(tensor.native_name())
                .or_insert((tensor.offset, tensor.byte_len));
        }
        let mut records = Vec::new();
        records.try_reserve_exact(gguf.tensors.len())?;
        let mut total = 16u64;
        for tensor in &gguf.tensors {
            let (offset, byte_len) = first[tensor.native_name()];
            total = total
                .checked_add(byte_len)
                .ok_or("hash payload length overflows")?;
            if total > u64::MAX / 8 {
                return Err("hash payload exceeds the SHA bit-count limit".into());
            }
            records.push((
                tensor.native_name().to_vec(),
                gguf.data_offset
                    .checked_add(offset)
                    .ok_or("tensor offset overflows")?,
                byte_len,
            ));
        }
        records
    };
    let mut all = Hashes::new(options.enabled);
    let mut layer_verified = Verified::default();
    let mut model_verified = Verified::default();
    let mut buffer = [0u8; 65536];
    let filename = label_bytes(options.input.as_os_str())?;
    for (name, offset, byte_len) in descriptors {
        let mut layer_enabled = options.enabled;
        layer_enabled[3] = false;
        if options.no_layer {
            layer_enabled.fill(false);
        }
        let mut layer = Hashes::new(layer_enabled);
        // Original SHA1Update/SHA1 take uint32_t. Length truncation happens per
        // tensor, including UUID input; chunking must not accidentally repair it.
        let sha1_len = u64::from(byte_len as u32);
        let read_len = if options.enabled[0] || options.enabled[2] {
            byte_len
        } else {
            sha1_len
        };
        file.seek(SeekFrom::Start(offset))?;
        let mut processed = 0;
        while processed < read_len {
            let count = (read_len - processed).min(buffer.len() as u64) as usize;
            file.read_exact(&mut buffer[..count])?;
            let sha1_count = sha1_len.saturating_sub(processed).min(count as u64) as usize;
            all.update(&buffer[..count], sha1_count);
            layer.update(&buffer[..count], sha1_count);
            processed += count as u64;
        }
        let mut label = Vec::with_capacity(filename.len() + 1 + name.len());
        label.extend_from_slice(&filename);
        label.push(b':');
        label.extend_from_slice(&name);
        for (algorithm, digest) in layer.finish() {
            print_hash(
                out,
                algorithm,
                &digest,
                &label,
                manifest,
                &mut layer_verified,
            )?;
        }
    }
    for (algorithm, digest) in all.finish() {
        print_hash(
            out,
            algorithm,
            &digest,
            &filename,
            manifest,
            &mut model_verified,
        )?;
    }
    if manifest.is_none() {
        return Ok(0);
    }
    if !model_verified.found && !layer_verified.found {
        return Ok(3);
    }
    // The frozen tool returns generic failure (1), never enum value Mismatch (2).
    Ok(u8::from(layer_verified.mismatch || model_verified.mismatch))
}

fn print_path(out: &mut impl Write, path: &Path) -> io::Result<()> {
    out.write_all(&label_bytes(path.as_os_str())?)
}
fn execute(mut options: Options, out: &mut impl Write) -> Result<u8, Box<dyn std::error::Error>> {
    let manifest = if let Some(path) = &options.manifest {
        let file = match open_manifest(path) {
            Ok(file) => file,
            Err(_) => {
                write!(out, "ERROR cannot open manifest ")?;
                print_path(out, path)?;
                return Ok(5);
            }
        };
        let manifest = Manifest::read(file)?;
        if !manifest.present.iter().any(|&present| present) {
            write!(
                out,
                "ERROR manifest does not have any known hash format in "
            )?;
            print_path(out, path)?;
            return Ok(4);
        }
        write!(out, "manifest  ")?;
        print_path(out, path)?;
        for algorithm in [
            Algorithm::Sha256,
            Algorithm::Sha1,
            Algorithm::Xxh64,
            Algorithm::Uuid,
        ] {
            if manifest.present[algorithm.index()] {
                write!(out, "  {}", algorithm.label())?;
            }
        }
        writeln!(out)?;
        if !options.enabled.iter().any(|&enabled| enabled) {
            for algorithm in [
                Algorithm::Sha256,
                Algorithm::Sha1,
                Algorithm::Xxh64,
                Algorithm::Uuid,
            ] {
                if manifest.present[algorithm.index()] {
                    options.enabled[algorithm.index()] = true;
                    break;
                }
            }
        }
        Some(manifest)
    } else {
        None
    };
    if !options.enabled.iter().any(|&enabled| enabled) {
        options.enabled[0] = true;
    }
    let code = hash_model(&options, manifest.as_ref(), out)?;
    if let Some(path) = &options.manifest {
        write!(out, "\nVerification results for ")?;
        print_path(out, path)?;
        writeln!(
            out,
            " - {}",
            match code {
                0 => "Success",
                1 => "Failure",
                3 => "Manifest Missing Entry",
                _ => "?",
            }
        )?;
    }
    Ok(code)
}

fn run(mut out: impl Write, mut err: impl Write) -> ExitCode {
    let mut args = std::env::args_os();
    let executable = args.next().unwrap_or_else(|| "llama-gguf-hash".into());
    let args: Vec<_> = args.collect();
    let action = match parse(&args) {
        Ok(action) => action,
        Err(message) => {
            let _ = err.write_all(&message);
            let _ = err.write_all(b"\n");
            let _ = usage(&mut out, &executable);
            return ExitCode::FAILURE;
        }
    };
    let result = match action {
        Action::Help => usage(&mut out, &executable).map(|_| 0).map_err(Into::into),
        Action::Hash(options) => execute(options, &mut out),
    };
    match result {
        Ok(code) => ExitCode::from(code),
        Err(error) => {
            let _ = writeln!(err, "error: {error}");
            ExitCode::FAILURE
        }
    }
}

fn main() -> ExitCode {
    #[cfg(all(windows, target_env = "msvc"))]
    let mut out = llama_platform_loader::native_stdio::stdout();
    #[cfg(all(windows, target_env = "msvc"))]
    let mut err = llama_platform_loader::native_stdio::stderr();
    #[cfg(not(all(windows, target_env = "msvc")))]
    let mut out = io::stdout().lock();
    #[cfg(not(all(windows, target_env = "msvc")))]
    let mut err = io::stderr().lock();

    let result = run(&mut out, &mut err);
    // Rust process termination must not leave the CRT-owned output buffered,
    // including the early parser-error/help paths.
    let output_failed = if let Err(error) = out.flush() {
        let _ = writeln!(err, "error: {error}");
        true
    } else {
        false
    };
    if err.flush().is_err() || output_failed {
        ExitCode::FAILURE
    } else {
        result
    }
}
