//! Profile-specific original IQ1 chunks and preservation of the existing
//! UCRT reference-row APIs. Expected bytes come only from pinned originals.
use super::*;
use std::ffi::CStr;
use std::path::Path;

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, count: usize) -> &'a [u8] {
        let end = self.at.checked_add(count).unwrap();
        assert!(end <= self.bytes.len());
        let result = &self.bytes[self.at..end];
        self.at = end;
        result
    }

    fn word(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().unwrap())
    }

    fn wide(&mut self) -> u64 {
        u64::from_le_bytes(self.take(8).try_into().unwrap())
    }

    fn blob(&mut self, maximum: usize) -> &'a [u8] {
        let size = self.word() as usize;
        assert!(size <= maximum);
        self.take(size)
    }
}

struct Guarded {
    words: Vec<u64>,
    length: usize,
}

impl Guarded {
    fn new(payload: &[u8], guard: u8) -> Self {
        let mut owner = Self {
            words: vec![u64::from_ne_bytes([guard; 8]); (payload.len() + 32).div_ceil(8)],
            length: payload.len(),
        };
        // SAFETY: the initialized, aligned owner has a sixteen-byte prefix and
        // at least sixteen bytes after this disjoint immutable input copy.
        unsafe {
            ptr::copy_nonoverlapping(payload.as_ptr(), owner.pointer(), payload.len());
        }
        owner
    }

    fn pointer(&mut self) -> *mut u8 {
        // SAFETY: every guarded owner contains at least thirty-two bytes.
        unsafe { self.words.as_mut_ptr().cast::<u8>().add(16) }
    }

    fn payload(&self) -> &[u8] {
        // SAFETY: u64 has no padding; every byte and the full payload is live.
        unsafe { std::slice::from_raw_parts(self.words.as_ptr().cast::<u8>().add(16), self.length) }
    }

    fn check_guards(&self, guard: u8) {
        // SAFETY: these are initialized bytes inside the owned u64 allocation.
        let bytes = unsafe {
            std::slice::from_raw_parts(self.words.as_ptr().cast::<u8>(), self.words.len() * 8)
        };
        assert!(bytes[..16].iter().all(|byte| *byte == guard));
        assert!(bytes[16 + self.length..].iter().all(|byte| *byte == guard));
    }
}

fn no_error(label: &str) {
    let error = unsafe { CStr::from_ptr(crate::llama_rust_last_error()) };
    assert!(error.is_empty(), "{label}: {}", error.to_string_lossy());
}

struct Case<'a> {
    name: &'a str,
    dtype: DType,
    weighted: bool,
    source: &'a [u8],
    importance: &'a [u8],
    before: &'a [u8],
    after: &'a [u8],
    row_bytes: usize,
    returned: usize,
}

fn record<'a>(reader: &mut Reader<'a>) -> Case<'a> {
    let name = std::str::from_utf8(reader.blob(96)).unwrap();
    let dtype = DType::from_id(reader.word()).unwrap();
    assert!(matches!(dtype, DType::IQ1_S | DType::IQ1_M));
    let pattern = reader.word();
    let seed = reader.word();
    let weighted = reader.word();
    assert!(pattern < 8 && weighted <= 1);
    assert_eq!(seed, pattern + dtype.id());
    assert!(dtype != DType::IQ1_S || weighted == 1);
    assert_eq!(
        name,
        format!("iq1-{}-ties-{pattern}-weights-{weighted}", dtype.id())
    );
    assert_eq!(reader.word(), 512);
    assert_eq!(reader.word(), 2);
    assert_eq!(reader.word(), 1);
    let returned = usize::try_from(reader.wide()).unwrap();
    let source = reader.blob(8192);
    let importance = reader.blob(2048);
    let before = reader.blob(448);
    let after = reader.blob(448);
    let row_bytes = dtype.row_bytes(512).unwrap();
    assert_eq!(returned, 2 * row_bytes);
    assert_eq!(source.len(), 8192);
    assert_eq!(importance.len(), if weighted == 0 { 0 } else { 2048 });
    assert_eq!(before.len(), 4 * row_bytes);
    assert_eq!(after.len(), before.len());
    assert!(before.iter().all(|byte| *byte == 0x5a));
    Case {
        name,
        dtype,
        weighted: weighted != 0,
        source,
        importance,
        before,
        after,
        row_bytes,
        returned,
    }
}

fn fixture(msvc: bool) -> Vec<u8> {
    let (name, sha) = if msvc {
        (
            "ggml-quantize-iq1-msvc.bin",
            "e6ad95c6554b40e9ffe6f7d59c8dc44e4ceab8c1b3e8d19356238644247723f4",
        )
    } else {
        (
            "ggml-quantize-iq1-gnu.bin",
            "42b9bb5394e70c36ad1b62421ea68011df6f9d12c9e3a7895536ff1266a2c203",
        )
    };
    let bytes = std::fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name),
    )
    .unwrap();
    assert_eq!(bytes.len(), 252_020);
    assert_eq!(llama_conformance::digest::sha256(&bytes), sha);
    bytes
}

fn start(bytes: &[u8]) -> Reader<'_> {
    let mut reader = Reader { bytes, at: 0 };
    assert_eq!(reader.take(8), b"GGIQCH01");
    assert_eq!(reader.word(), 24);
    reader
}

#[test]
fn native_iq1_chunks_match_every_byte_of_the_24_profile_originals() {
    let bytes = fixture(cfg!(target_env = "msvc"));
    let mut reader = start(&bytes);
    let mut names = std::collections::BTreeSet::new();
    let (mut source_bytes, mut importance_bytes, mut destination_bytes) = (0, 0, 0);
    unsafe {
        crate::llama_rust_clear_error();
        ggml_quantize_free();
    }
    no_error("initial IQ1 free");
    for _ in 0..24 {
        let case = record(&mut reader);
        assert!(names.insert(case.name));
        source_bytes += case.source.len();
        importance_bytes += case.importance.len();
        destination_bytes += case.after.len();
        let mut source = Guarded::new(case.source, 0xa5);
        let source_before = source.words.clone();
        let mut destination = Guarded::new(case.before, 0xc3);
        let mut weights = case.weighted.then(|| Guarded::new(case.importance, 0x6d));
        let weights_before = weights.as_ref().map(|value| value.words.clone());
        let weight_pointer = weights.as_mut().map_or(ptr::null(), |value| {
            value.pointer().cast::<f32>().cast_const()
        });
        unsafe { crate::llama_rust_clear_error() };
        let returned = unsafe {
            ggml_quantize_chunk(
                case.dtype.id() as i32,
                source.pointer().cast(),
                destination.pointer().cast(),
                512,
                2,
                512,
                weight_pointer,
            )
        };
        no_error(case.name);
        assert_eq!(returned, case.returned, "{} returned byte count", case.name);
        assert_eq!(
            destination.payload(),
            case.after,
            "{} entire original destination",
            case.name
        );
        assert_eq!(
            source.words, source_before,
            "{} immutable complete source owner",
            case.name
        );
        if let Some(owner) = weights {
            assert_eq!(
                owner.words,
                weights_before.unwrap(),
                "{} immutable complete importance owner",
                case.name
            );
        }
        destination.check_guards(0xc3);
    }
    unsafe { ggml_quantize_free() };
    no_error("final IQ1 free");
    assert_eq!(
        (
            names.len(),
            source_bytes,
            importance_bytes,
            destination_bytes
        ),
        (24, 196_608, 32_768, 10_368)
    );
    assert_eq!(reader.at, bytes.len());
}

#[test]
fn standalone_iq1_reference_rows_retain_all_24_original_ucrt_results() {
    let bytes = fixture(true);
    let mut reader = start(&bytes);
    for _ in 0..24 {
        let case = record(&mut reader);
        let values: Vec<_> = case
            .source
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_bits(u32::from_le_bytes(*word)))
            .collect();
        let weights: Vec<_> = case
            .importance
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_bits(u32::from_le_bytes(*word)))
            .collect();
        for row in 0..2 {
            let input = &values[(row + 1) * 512..(row + 2) * 512];
            let encoded = if case.weighted {
                llama_quant::quantize_with_weights(case.dtype, input, &weights)
            } else {
                llama_quant::quantize(case.dtype, input)
            }
            .unwrap();
            assert_eq!(
                encoded,
                &case.after[(row + 1) * case.row_bytes..(row + 2) * case.row_bytes],
                "{} reference row {row} retains UCRT policy",
                case.name
            );
        }
    }
    assert_eq!(reader.at, bytes.len());
}
