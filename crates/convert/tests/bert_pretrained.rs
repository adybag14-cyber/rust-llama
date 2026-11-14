//! Unchanged public BGE HF weights and the frozen independent BERT runtime.
use llama_behavior::json::{self, Value};
use llama_conformance::digest::hash_reader;
use llama_convert::{Conversion, Limits, Options, OutputType};
use llama_inference::{Model, Pooling};
use std::{fs, path::PathBuf};

fn field<'a>(value: &'a Value, name: &str) -> &'a Value {
    value.get(name).unwrap()
}
fn array(value: &Value) -> &[Value] {
    value.as_array().unwrap()
}
fn text(value: &Value) -> &str {
    value.as_str().unwrap()
}
fn number(value: &Value) -> u64 {
    value.as_u64().unwrap()
}
fn host() -> &'static str {
    if cfg!(all(
        target_arch = "x86_64",
        target_os = "linux",
        target_env = "gnu"
    )) {
        "linux"
    } else {
        "windows"
    }
}
fn reference() -> Value {
    json::parse(include_str!(
        "fixtures/bert-conversion/pretrained-reference.json"
    ))
    .unwrap()
}
fn verify_file(path: &std::path::Path, identity: &Value) {
    let (bytes, hash) = hash_reader(fs::File::open(path).unwrap()).unwrap();
    assert_eq!(
        bytes,
        number(field(identity, "bytes")),
        "{}",
        path.display()
    );
    assert_eq!(hash, text(field(identity, "sha256")), "{}", path.display());
}

#[test]
#[ignore = "requires pinned BGE HF files in LLAMA_TEST_BERT_HF and a fresh LLAMA_TEST_BERT_HF_OUTPUT directory"]
fn frozen_bert_pretrained_complete_conversions() {
    let input =
        PathBuf::from(std::env::var_os("LLAMA_TEST_BERT_HF").expect("set LLAMA_TEST_BERT_HF"));
    let output = PathBuf::from(
        std::env::var_os("LLAMA_TEST_BERT_HF_OUTPUT").expect("set LLAMA_TEST_BERT_HF_OUTPUT"),
    );
    let reference = reference();
    assert_eq!(
        input.file_name().unwrap(),
        text(field(&reference, "model_directory_name")),
        "the source derives general.name from this directory name"
    );
    for file in array(field(&reference, "input_files")) {
        verify_file(&input.join(text(field(file, "path"))), file);
    }
    fs::create_dir_all(output.parent().unwrap()).unwrap();
    fs::create_dir(&output).expect("fresh output directory");
    let mut total = 0;
    for case in array(field(field(&reference, "profiles"), host())) {
        let mode = text(field(case, "mode"));
        let conversion = Conversion::prepare(
            &input,
            Options {
                output_type: OutputType::parse(mode).unwrap(),
                ..Options::default()
            },
            Limits::default(),
        )
        .unwrap_or_else(|e| panic!("{mode}: {e}"));
        let path = output.join(format!("{mode}.gguf"));
        fs::write(&path, b"prepublication sentinel").unwrap();
        conversion.write_file(&path).unwrap();
        verify_file(&path, field(case, "output"));
        assert_eq!(
            conversion.summary().tensors as u64,
            number(field(case, "tensor_count"))
        );
        total += number(field(field(case, "output"), "bytes"));
        eprintln!(
            "BGE {mode}: exact original file, {} tensors",
            conversion.summary().tensors
        );
    }
    for file in array(field(&reference, "input_files")) {
        verify_file(&input.join(text(field(file, "path"))), file);
    }
    assert_eq!(total, 171_854_080);
    assert!(fs::read_dir(&output).unwrap().all(|v| {
        !v.unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with(".rust-llama-convert-")
    }));
}

fn compare(actual: &[f32], expected: &Value, compared: &mut usize) {
    let expected = array(expected);
    assert_eq!(actual.len(), expected.len());
    for (&actual, expected) in actual.iter().zip(expected) {
        let expected = expected.as_f64().unwrap() as f32;
        assert!(actual.is_finite() && expected.is_finite());
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "embedding value {}: {actual:?} versus {expected:?}",
            *compared
        );
        *compared += 1;
    }
}

#[test]
#[ignore = "requires Rust-converted pinned F16 BGE in LLAMA_TEST_CONVERTED_BERT; run in release"]
fn frozen_converted_bert_exact_embeddings() {
    let path = PathBuf::from(
        std::env::var_os("LLAMA_TEST_CONVERTED_BERT").expect("set LLAMA_TEST_CONVERTED_BERT"),
    );
    let manifest = reference();
    let runtime = field(field(&manifest, "runtime"), host());
    verify_file(&path, field(runtime, "model"));
    assert_eq!(
        number(field(
            field(runtime, "historical_comparison"),
            "equal_f32_bits"
        )),
        13_056
    );
    let raw = if host() == "linux" {
        include_str!("../../../fixtures/inference/bert-bge-gnu-reference.json")
    } else {
        include_str!("../../../fixtures/inference/bert-bge-reference.json")
    };
    assert_eq!(
        llama_conformance::digest::sha256(raw.as_bytes()),
        text(field(field(runtime, "historical_reference"), "sha256"))
    );
    let expected = json::parse(raw).unwrap();
    let model = Model::load(&path).unwrap();
    assert!(model.supports_embeddings());
    assert!(!model.supports_generation());
    assert_eq!(model.embedding_dimensions(), 384);
    assert_eq!(model.context_length(), 512);
    assert_eq!(model.default_embedding_pooling(), Some(Pooling::First));
    let mut compared = 0;
    let cases = array(field(&expected, "cases"));
    assert_eq!(cases.len(), 3);
    for case in cases {
        let prompt = text(field(case, "prompt"));
        let ids: Vec<_> = array(field(case, "tokens"))
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        assert_eq!(model.tokenize(prompt, true).unwrap(), ids, "{prompt:?}");
        let raw = model.embed_tokens(&ids, Pooling::None, &|| false).unwrap();
        assert!(raw.pooled.is_none());
        let rows = array(field(case, "embeddings"));
        assert_eq!(raw.tokens.len(), rows.len());
        for (actual, expected) in raw.tokens.iter().zip(rows) {
            compare(actual, expected, &mut compared);
        }
        for (name, pooling) in [
            ("mean", Pooling::Mean),
            ("first", Pooling::First),
            ("last", Pooling::Last),
        ] {
            let result = model.embed_tokens(&ids, pooling, &|| false).unwrap();
            assert_eq!(result.tokens, raw.tokens);
            compare(
                result.pooled.as_ref().unwrap(),
                field(field(case, "pooling"), name),
                &mut compared,
            );
        }
    }
    assert_eq!(compared, 13_056);
    eprintln!(
        "{} converted BGE: {compared} exact F32 values, 25 token vectors, nine pooled vectors",
        host()
    );
}
