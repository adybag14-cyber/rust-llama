//! Complete independent files from the frozen Mamba-1 converter.
//!
//! F32 A_log uses a separately supplied numerical provider in the original.
//! The Rust implementation compares complete original files with exact hashes,
//! including all 67 prepared-F32 conversions and the retained F16 cases.
use llama_checkpoint::{Value as Json, json};
use llama_conformance::digest;
use llama_convert::{Conversion, Error, Limits, Options, OutputType, codec::SourceProfile};
use std::{fs, path::PathBuf};

fn field<'a>(value: &'a Json, key: &str) -> &'a Json {
    value.as_object().unwrap().get(key).unwrap()
}
fn text(value: &Json) -> &str {
    value.as_text().unwrap().as_str().unwrap()
}
fn number(value: &Json) -> u64 {
    let Json::Number(value) = value else {
        panic!("integer")
    };
    value.as_integer().unwrap().as_u64().unwrap()
}
fn flag(value: &Json) -> bool {
    let Json::Bool(value) = value else {
        panic!("boolean")
    };
    *value
}
fn array(value: &Json) -> &[Json] {
    value.as_array().unwrap()
}
fn blob<'a>(payload: &'a [u8], record: &Json) -> &'a [u8] {
    let offset = number(field(record, "offset")) as usize;
    let length = number(field(record, "bytes")) as usize;
    let bytes = &payload[offset..offset + length];
    assert_eq!(digest::sha256(bytes), text(field(record, "sha256")));
    bytes
}

struct Fixtures {
    manifest: Json,
    payload: Vec<u8>,
    root: PathBuf,
    expected_cases: usize,
}
impl Fixtures {
    fn load(label: &str) -> Self {
        Self::load_set(label, "pipeline", 251)
    }
    fn load_set(label: &str, stem: &str, expected_cases: usize) -> Self {
        let source =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mamba-conversion");
        let manifest = json::parse(
            &fs::read(source.join(format!("{stem}.json"))).unwrap(),
            llama_checkpoint::Limits::default(),
        )
        .unwrap();
        let payload = fs::read(source.join(format!("{stem}.bin"))).unwrap();
        let expected = field(&manifest, "payload");
        assert_eq!(payload.len() as u64, number(field(expected, "bytes")));
        assert_eq!(digest::sha256(&payload), text(field(expected, "sha256")));
        let root = std::env::temp_dir().join(format!(
            "rust-llama-mamba-conversion-{label}-{}",
            std::process::id()
        ));
        fs::create_dir(&root).expect("fresh Mamba test directory");
        Self {
            manifest,
            payload,
            root,
            expected_cases,
        }
    }
    fn cases(&self) -> &[Json] {
        let host = if cfg!(windows) { "windows" } else { "linux" };
        let cases = array(field(field(&self.manifest, "profiles"), host));
        assert_eq!(cases.len(), self.expected_cases);
        cases
    }
    fn prepare(&self, case: &Json) -> llama_convert::Result<Conversion> {
        self.prepare_with_limits(case, Limits::default())
    }
    fn prepare_with_limits(
        &self,
        case: &Json,
        limits: Limits,
    ) -> llama_convert::Result<Conversion> {
        self.prepare_with_profile(case, limits, SourceProfile::current())
    }
    fn prepare_with_profile(
        &self,
        case: &Json,
        limits: Limits,
        profile: SourceProfile,
    ) -> llama_convert::Result<Conversion> {
        let directory = self.root.join(text(field(case, "name"))).join("model");
        fs::create_dir_all(&directory).unwrap();
        for file in array(field(case, "input_files")) {
            let path = directory.join(text(field(file, "path")));
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, blob(&self.payload, file)).unwrap();
        }
        Conversion::prepare(
            directory,
            Options {
                output_type: OutputType::parse(text(field(case, "ftype"))).unwrap(),
                source_profile: Some(profile),
                vocab_only: flag(field(case, "vocab_only")),
                fuse_qkv: flag(field(case, "fuse_qkv")),
                model_name: match field(case, "model_name") {
                    Json::Null => None,
                    value => Some(text(value).to_owned()),
                },
                ..Options::default()
            },
            limits,
        )
    }
    fn output(&self, case: &Json, conversion: &Conversion, bytes: &[u8]) {
        let name = text(field(case, "name"));
        let expected = field(case, "output");
        assert_eq!(
            bytes.len() as u64,
            conversion.summary().bytes,
            "{name}: planned bytes"
        );
        assert_eq!(
            bytes.len() as u64,
            number(field(expected, "bytes")),
            "{name}: original length"
        );
        let actual = digest::sha256(bytes);
        if actual != text(field(expected, "sha256")) {
            fs::write(self.root.join(name).join("rust-mismatch.gguf"), bytes).unwrap();
        }
        assert_eq!(
            actual,
            text(field(expected, "sha256")),
            "{name}: complete original file"
        );
    }
    fn cleanup(self) {
        fs::remove_dir_all(self.root).unwrap();
    }
}

#[test]
fn frozen_mamba_native_rust_complete_files() {
    let fixture = Fixtures::load("native");
    let (mut accepted, mut rejected, mut provider_cases, mut bytes) = (0, 0, 0, 0u64);
    let (mut tensor_files, mut vocabulary_files) = (0, 0);
    for case in fixture.cases() {
        let name = text(field(case, "name"));
        let original_accepted = text(field(case, "status")) == "accepted";
        if original_accepted && flag(field(case, "requires_f32_vml")) {
            provider_cases += 1;
        }
        let result = fixture.prepare(case).and_then(|conversion| {
            let mut output = Vec::new();
            conversion.write_to(&mut output)?;
            Ok((conversion, output))
        });
        if original_accepted {
            let (conversion, output) = result.unwrap_or_else(|e| panic!("{name}: {e}"));
            fixture.output(case, &conversion, &output);
            accepted += 1;
            bytes += output.len() as u64;
            if flag(field(case, "vocab_only")) {
                vocabulary_files += 1;
            } else {
                tensor_files += 1;
            }
        } else {
            assert!(
                result.is_err(),
                "{name}: original rejected but Rust accepted"
            );
            rejected += 1;
        }
    }
    assert_eq!(
        (accepted, rejected, provider_cases, bytes),
        (187, 64, 67, 48_561_959)
    );
    assert_eq!((tensor_files, vocabulary_files), (74, 113));
    eprintln!(
        "Mamba native Rust: {accepted} complete original files ({tensor_files} with tensors, {vocabulary_files} vocabulary-only), {rejected} original rejections, {bytes} exact bytes; {provider_cases} prepared-F32 files included"
    );
    fixture.cleanup();
}

#[test]
fn mamba_unqualified_f32_profile_precedes_output() {
    let fixture = Fixtures::load("portable-f32-profile");
    let mut count = 0;
    for case in fixture.cases() {
        if text(field(case, "status")) != "accepted" || !flag(field(case, "requires_f32_vml")) {
            continue;
        }
        let name = text(field(case, "name"));
        let conversion = fixture
            .prepare_with_profile(case, Limits::default(), SourceProfile::PortableFinite)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let mut output = b"caller-owned prefix".to_vec();
        assert!(
            matches!(conversion.write_to(&mut output), Err(Error::Unsupported(_))),
            "{name}"
        );
        assert_eq!(
            output, b"caller-owned prefix",
            "{name}: profile check before header output"
        );
        if count == 0 {
            let publication = fixture.root.join("publication");
            fs::create_dir(&publication).unwrap();
            let path = publication.join("unpublished.gguf");
            assert!(conversion.write_file(&path).is_err());
            assert!(
                !path.exists(),
                "unqualified profile must not publish a file"
            );
            let existing = publication.join("existing.gguf");
            let sentinel = b"existing destination must survive";
            fs::write(&existing, sentinel).unwrap();
            assert!(conversion.write_file(&existing).is_err());
            assert_eq!(fs::read(&existing).unwrap(), sentinel);
            let remaining: Vec<_> = fs::read_dir(&publication)
                .unwrap()
                .map(|entry| entry.unwrap().file_name())
                .collect();
            assert_eq!(
                remaining,
                [std::ffi::OsString::from("existing.gguf")],
                "failed publication removes only its owned staging file"
            );
        }
        count += 1;
    }
    assert_eq!(count, 67);
    eprintln!(
        "Mamba unqualified-profile checks: {count} source-accepted F32 cases, no output mutation"
    );
    fixture.cleanup();
}

#[test]
fn mamba_tied_comparison_streams_with_bounded_working_memory() {
    let fixture = Fixtures::load("tied-bounds");
    let case = fixture
        .cases()
        .iter()
        .find(|case| text(field(case, "name")) == "mamba-tied-head")
        .unwrap();
    // The independent original case contains two equal 40,960-byte F32
    // embedding tensors and omits output.weight, leaving 22 tensors. Planning
    // can compare all 10,240 values with just one scalar per owned buffer.
    let conversion = fixture
        .prepare_with_limits(
            case,
            Limits {
                max_working_bytes: 16,
                ..Limits::default()
            },
        )
        .unwrap();
    assert_eq!(conversion.summary().tensors, 22);
    drop(conversion);
    assert!(matches!(
        fixture.prepare_with_limits(
            case,
            Limits {
                max_working_bytes: 15,
                ..Limits::default()
            }
        ),
        Err(Error::Limit(_))
    ));
    assert!(matches!(
        fixture.prepare_with_limits(
            case,
            Limits {
                max_tensor_input_bytes: 40_959,
                ..Limits::default()
            }
        ),
        Err(Error::Limit(_))
    ));
    fixture.cleanup();
}

#[test]
fn frozen_mamba_recovery_tying_and_rank_boundaries() {
    let fixture = Fixtures::load_set("recovery", "recovery", 12);
    let (mut accepted, mut rejected, mut bytes) = (0, 0, 0u64);
    for case in fixture.cases() {
        let name = text(field(case, "name"));
        assert!(!flag(field(case, "requires_f32_vml")));
        let result = fixture.prepare(case).and_then(|conversion| {
            let mut output = Vec::new();
            conversion.write_to(&mut output)?;
            Ok((conversion, output))
        });
        if text(field(case, "status")) == "accepted" {
            let (conversion, output) = result.unwrap_or_else(|error| panic!("{name}: {error}"));
            fixture.output(case, &conversion, &output);
            assert_eq!(
                conversion.summary().tensors as u64,
                number(field(case, "tensor_count")),
                "{name}: original tied-head decision"
            );
            accepted += 1;
            bytes += output.len() as u64;
        } else {
            assert!(
                result.is_err(),
                "{name}: original rejected but Rust accepted"
            );
            rejected += 1;
        }
    }
    assert_eq!((accepted, rejected, bytes), (11, 1, 802_304));
    eprintln!(
        "Mamba recovery original cases: {accepted} complete original files, {rejected} original rejection, {bytes} exact bytes; 8 tying and 4 rank requests"
    );
    fixture.cleanup();
}
