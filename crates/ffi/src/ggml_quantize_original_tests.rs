//! Exact, immutable observations from both frozen scalar base providers.
//! All query, parameter, input and destination fields are packed losslessly;
//! no expected encoded payload is produced by a Rust quantizer.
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

#[test]
fn frozen_original_chunk_corpus_preserves_all_bytes_and_lifecycle_outputs() {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ggml-quantize-original.bin");
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(bytes.len(), 516_288);
    assert_eq!(
        llama_conformance::digest::sha256(&bytes),
        "0b2647074dd1c56c38575115a067a1ef50b51bc4ecaef9d8d34521bd2f3d11db"
    );
    let mut reader = Reader {
        bytes: &bytes,
        at: 0,
    };
    assert_eq!(reader.take(8), b"GGQCH001");
    assert_eq!(reader.word(), 48);
    assert_eq!(reader.word(), 95);
    assert_eq!(reader.word(), 88);
    unsafe {
        crate::llama_rust_clear_error();
        ggml_quantize_free();
    }
    no_error("initial free");
    for _ in 0..48 {
        let kind = reader.word() as i32;
        let required = reader.word();
        assert!(required <= 1);
        unsafe {
            ggml_quantize_init(kind);
            ggml_quantize_init(kind);
        }
        no_error("repeated raw-enum init");
        assert_eq!(
            unsafe { ggml_quantize_requires_imatrix(kind) },
            required != 0
        );
        no_error("imatrix query");
    }
    let (
        mut zero_rows,
        mut scalar_ieee,
        mut source_bytes,
        mut importance_bytes,
        mut destination_bytes,
    ) = (0, 0, 0, 0, 0);
    let mut kinds = std::collections::BTreeSet::new();
    let mut names = std::collections::BTreeSet::new();
    for observation in 0..95 {
        if observation == 88 {
            unsafe {
                ggml_quantize_free();
                ggml_quantize_free();
            }
            no_error("two frees before automatic initialization");
        }
        let name = std::str::from_utf8(reader.blob(96)).unwrap();
        assert!(names.insert(name));
        let kind = reader.word() as i32;
        let dtype = chunk_type(kind).unwrap();
        kinds.insert(kind);
        let columns = reader.word() as usize;
        let rows = reader.word() as usize;
        let start_row = reader.word() as usize;
        let weight_mode = reader.word();
        let input_mode = reader.word();
        let seed = reader.word();
        let expected_return = usize::try_from(reader.wide()).unwrap();
        assert!(columns > 0 && columns <= 512 && matches!(rows, 0 | 2));
        assert_eq!(start_row, 1);
        assert!(weight_mode <= 2 && input_mode <= 1 && seed <= 46);
        let row_bytes = dtype.row_bytes(columns).unwrap();
        assert_eq!(expected_return, rows * row_bytes);
        let source = reader.blob(8192);
        let importance = reader.blob(2048);
        let before = reader.blob(4096);
        let after = reader.blob(4096);
        assert_eq!(source.len(), (start_row + rows + 1) * columns * 4);
        assert_eq!(
            importance.len(),
            if weight_mode == 0 { 0 } else { columns * 4 }
        );
        assert_eq!(before.len(), (start_row + rows + 1) * row_bytes);
        assert_eq!(after.len(), before.len());
        assert!(before.iter().all(|byte| *byte == 0x5a));
        zero_rows += usize::from(rows == 0);
        scalar_ieee += usize::from(input_mode == 1);
        source_bytes += source.len();
        importance_bytes += importance.len();
        destination_bytes += after.len();
        let mut source_owner = Guarded::new(source, 0xa5);
        let source_initial = source_owner.words.clone();
        let mut output_owner = Guarded::new(before, 0xc3);
        let mut weight_owner = (weight_mode != 0).then(|| Guarded::new(importance, 0x6d));
        let weight_initial = weight_owner.as_ref().map(|owner| owner.words.clone());
        let weights = weight_owner.as_mut().map_or(ptr::null(), |owner| {
            owner.pointer().cast::<f32>().cast_const()
        });
        unsafe { crate::llama_rust_clear_error() };
        let returned = unsafe {
            ggml_quantize_chunk(
                kind,
                source_owner.pointer().cast(),
                output_owner.pointer().cast(),
                (start_row * columns) as i64,
                rows as i64,
                columns as i64,
                weights,
            )
        };
        no_error(name);
        assert_eq!(returned, expected_return, "{name}: returned bytes");
        assert_eq!(
            output_owner.payload(),
            after,
            "{name}: complete destination including preserved prefix/suffix"
        );
        assert_eq!(
            source_owner.words, source_initial,
            "{name}: complete source owner"
        );
        if let Some(owner) = weight_owner {
            assert_eq!(
                owner.words,
                weight_initial.unwrap(),
                "{name}: complete importance owner"
            );
        }
        output_owner.check_guards(0xc3);
    }
    unsafe { ggml_quantize_free() };
    no_error("final free");
    assert_eq!(
        (kinds.len(), names.len(), zero_rows, scalar_ieee),
        (29, 95, 29, 4)
    );
    assert_eq!(
        (source_bytes, importance_bytes, destination_bytes),
        (382_112, 47_376, 39_694)
    );
    assert_eq!(reader.at, bytes.len());
}
