//! Independent frozen C API results; shared framing also covers the remaining families.
#[path = "support/native_corpus.rs"]
mod native_corpus;
use llama_behavior::json;
use llama_gguf::{Gguf, Limits, Value as MetadataValue};
use llama_tokenizer::{Error, Tokenizer};
use native_corpus::{array, compare, field};
use std::{io::Cursor, path::PathBuf};
const SYNTHETIC: &[u8] = include_bytes!("../../../fixtures/tokenizer/bpe/synthetic-bpe.gguf");
const GPT2: &[u8] = include_bytes!("../../../fixtures/tokenizer/bpe/ggml-vocab-gpt-2.gguf");
#[test]
fn all_64_profiles_99_aliases_and_source_session_options() {
    let reference = json::parse(include_str!(
        "../../../fixtures/tokenizer/bpe/synthetic-reference.json"
    ))
    .unwrap();
    assert_eq!(array(field(&reference, "variants")).len(), 111);
    assert_eq!(compare(&reference, SYNTHETIC), (18_381, 23_754));
    eprintln!(
        "BPE: 64 profiles / 99 metadata aliases plus 12 configuration/session variants; 23,754 native cases and 18,381 exact vocabulary records"
    );
}
#[test]
fn complete_original_gpt2_vocabulary_and_real_merge_corpus() {
    let reference = json::parse(include_str!(
        "../../../fixtures/tokenizer/bpe/vocabulary-reference.json"
    ))
    .unwrap();
    let model = &array(field(&reference, "models"))[0];
    assert_eq!(field(model, "name").as_str(), Some("gpt-2"));
    assert_eq!(compare(model, GPT2), (50_257, 364));
    eprintln!(
        "frozen GPT-2: all 50,257 vocabulary records, 364 exact token/piece/detokenize cases"
    );
}
#[test]
fn malformed_utf8_and_byte_truncation_match_all_tokenizer_families() {
    let bpe = json::parse(include_str!(
        "../../../fixtures/tokenizer/bpe/raw-bpe-reference.json"
    ))
    .unwrap();
    let spm = json::parse(include_str!(
        "../../../fixtures/tokenizer/bpe/raw-spm-reference.json"
    ))
    .unwrap();
    let wpm = json::parse(include_str!(
        "../../../fixtures/tokenizer/bpe/raw-wpm-reference.json"
    ))
    .unwrap();
    let (_, a) = compare(&bpe, SYNTHETIC);
    let (_, b) = compare(
        &spm,
        include_bytes!("../../../fixtures/inference/ggml-vocab-llama-spm.gguf"),
    );
    let (_, c) = compare(
        &wpm,
        include_bytes!("../../../fixtures/tokenizer/ggml-vocab-bert-bge.gguf"),
    );
    assert_eq!((a, b, c), (17_514, 2_502, 2_502));
    eprintln!(
        "raw-byte input: 22,518 native cases, including all 256 bytes, malformed/surrogate UTF-8, special fragments and 40-byte DRY cut points"
    );
}
#[test]
fn unsupported_profiles_and_source_rejected_settings_fail_explicitly() {
    let mut metadata = Gguf::read(Cursor::new(SYNTHETIC), Limits::default())
        .unwrap()
        .metadata;
    metadata.insert(
        "tokenizer.ggml.pre".into(),
        MetadataValue::String("unported_future_profile".into()),
    );
    assert!(matches!(
        Tokenizer::from_metadata(&metadata),
        Err(Error::Unsupported(_))
    ));
    metadata.insert(
        "tokenizer.ggml.pre".into(),
        MetadataValue::String("gpt-2".into()),
    );
    metadata.insert(
        "tokenizer.ggml.metaspace.prepend_scheme".into(),
        MetadataValue::String("always".into()),
    );
    assert!(matches!(
        Tokenizer::from_metadata(&metadata),
        Err(Error::Unsupported(_))
    ));
    metadata.remove("tokenizer.ggml.metaspace.prepend_scheme");
    metadata.remove("tokenizer.ggml.merges");
    assert!(matches!(
        Tokenizer::from_metadata(&metadata),
        Err(Error::Invalid(_))
    ));
    metadata.insert(
        "tokenizer.ggml.pre".into(),
        MetadataValue::String("kimi-k2".into()),
    );
    assert!(Tokenizer::from_metadata(&metadata).is_ok());
}
#[test]
#[ignore = "full 99-profile original GPT-2 merge corpus; run explicitly for tokenizer changes"]
fn original_gpt2_merges_across_all_99_metadata_aliases() {
    let reference = json::parse(include_str!(
        "../../../fixtures/tokenizer/bpe/gpt2-profiles-reference.json"
    ))
    .unwrap();
    assert_eq!(compare(&reference, GPT2), (0, 18_018));
}
#[test]
#[ignore = "requires LLAMA_TEST_BPE_VOCAB_DIR containing the original frozen source models directory"]
fn every_original_bpe_vocabulary_and_merge_corpus() {
    let path = PathBuf::from(
        std::env::var_os("LLAMA_TEST_BPE_VOCAB_DIR")
            .expect("set LLAMA_TEST_BPE_VOCAB_DIR to the frozen source models directory"),
    );
    let reference = json::parse(include_str!(
        "../../../fixtures/tokenizer/bpe/vocabulary-reference.json"
    ))
    .unwrap();
    let mut vocab = 0;
    let mut cases = 0;
    for model in array(field(&reference, "models")) {
        let input = std::fs::read(path.join(field(model, "file").as_str().unwrap())).unwrap();
        let (v, c) = compare(model, &input);
        vocab += v;
        cases += c;
    }
    assert_eq!(array(field(&reference, "models")).len(), 14);
    assert_eq!(cases, 5_096);
    eprintln!(
        "all 14 original BPE vocabularies: {vocab} exact vocabulary records and {cases} native token/piece/detokenization cases"
    );
}

#[test]
fn ambiguous_special_inference_and_metadata_override_precedence() {
    let reference = json::parse(include_str!(
        "../../../fixtures/tokenizer/bpe/special-order-reference.json"
    ))
    .unwrap();
    let model = include_bytes!("../../../fixtures/tokenizer/bpe/special-order.gguf");
    assert_eq!(compare(&reference, model), (5_680, 40));
    eprintln!(
        "native EOT/FIM inference: all 51 candidate spellings, 10 variants, 5680 attribute/piece/EOG records, metadata sentinel and deprecated-key precedence"
    );
}

/// The 4a32c88f and 261cd49c upstream tokenizer sources agree. Keep
/// these captures separate from the older profile and alias counts.
#[test]
fn upstream_profiles_gpt2_merges_and_special_partitions() {
    use llama_conformance::digest::sha256;
    use std::fmt::Write;
    let reference = json::parse(include_str!(
        "../../../fixtures/tokenizer/bpe/gpt2-profiles-reference.json"
    ))
    .unwrap();
    let mut inputs: Vec<_> = array(field(&reference, "cases"))
        .iter()
        .filter(|case| {
            !field(case, "add_special").as_bool().unwrap()
                && !field(case, "parse_special").as_bool().unwrap()
        })
        .map(|case| field(case, "prompt").as_str().unwrap())
        .collect();
    inputs.extend([
        "12345678901234567",
        "abc 123456 abc",
        "e\u{301}cole de\u{301}ja\u{300} vu",
        "A\u{30a} e\u{301} \u{1100}\u{1161}\u{11a8} \u{ac00}",
        "\u{9fa5}\u{9fa6}\u{4e00}\u{30ff}\u{3100}\u{303f}\u{3040}",
        "ab\u{3099}c \u{3099}d",
        " Hello World  Hello World\tHello",
        " \u{4e2d}\u{6587}\u{3042}\u{30ab} Latin\u{4eba}",
        "ABC!//\r\n/abc",
        "\u{ac00}\u{b098} \u{d55c}\u{ad6d} 1234",
        "000\u{660}\u{661}\u{662}\u{663}",
        "we've wished he'd bring I'll, can't",
        "a!   \r\n   \r   b ",
        "\u{301}\u{302}A\u{301} a Q\u{323}\u{301}",
        "X <|endoftext|> 1234567",
        "123456789\u{ff10}\u{ff11}\u{ff12}\u{ff13}\u{ff14}",
    ]);
    assert_eq!(inputs.len(), 107);
    let mut metadata = Gguf::read(Cursor::new(GPT2), Limits::default())
        .unwrap()
        .metadata;
    for (profile, digest) in [
        (
            "inkling2",
            "11113b181954b5ac42627e081e20ef4f0508680ce6377546fcd804c1cce69b77",
        ),
        (
            "raon",
            "a16f37581ef61f1f10e9df6af7699d7b9eab6be0378a19fd012c9c948d747fd6",
        ),
        (
            "bilge",
            "11113b181954b5ac42627e081e20ef4f0508680ce6377546fcd804c1cce69b77",
        ),
        (
            "domyn-edge",
            "7c4b7cc6799f3254b6ac0f05c588825101687574a71ef3777e7896465e1e8df7",
        ),
    ] {
        metadata.insert(
            "tokenizer.ggml.pre".into(),
            MetadataValue::String(profile.into()),
        );
        let tokenizer = Tokenizer::from_metadata(&metadata).unwrap();
        let mut text = String::new();
        for input in &inputs {
            for add in [false, true] {
                for parse in [false, true] {
                    for (i, id) in tokenizer
                        .tokenize_bytes(input.as_bytes(), add, parse)
                        .unwrap()
                        .iter()
                        .enumerate()
                    {
                        if i != 0 {
                            text.push(',');
                        }
                        write!(&mut text, "{id}").unwrap();
                    }
                    text.push('\n');
                }
            }
        }
        assert_eq!(sha256(text.as_bytes()), digest, "{profile}");
    }
}
