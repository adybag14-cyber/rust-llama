//! Reuse the unchanged independent native encoder corpus for real rank-model
//! execution. HTTP pair formatting/JSON use their separate original captures.
#![cfg(any(
    all(target_os = "windows", target_arch = "x86_64", target_env = "msvc"),
    all(target_os = "linux", target_arch = "x86_64", target_env = "gnu"),
))]

use llama_behavior::json::{self, Value};
use llama_server::{
    CancellationToken, EmbeddingOptions, InferenceProvider, Pooling, RuntimeProvider,
};
use std::path::PathBuf;

#[cfg(target_os = "windows")]
const CORPUS: &str = include_str!("../../../fixtures/ffi/encoder/windows-msvc.json");
#[cfg(target_os = "linux")]
const CORPUS: &str = include_str!("../../../fixtures/ffi/encoder/linux-gnu.json");

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/ffi/encoder")
        .join(name)
}

fn field<'a>(value: &'a Value, name: &str) -> &'a Value {
    value.get(name).unwrap()
}

#[test]
fn real_classifier_first_output_uses_original_reference_without_normalization() {
    let corpus = json::parse(CORPUS).unwrap();
    for model in [
        "rank-full.gguf",
        "rank-one.gguf",
        "rank-no-bias.gguf",
        "rank-dense-only.gguf",
    ] {
        let name = format!("{model}:pool4");
        let case = field(&corpus, "cases")
            .as_array()
            .unwrap()
            .iter()
            .find(|case| field(field(case, "input"), "name").as_str() == Some(name.as_str()))
            .expect("unchanged original rank corpus case");
        let input = field(case, "input");
        let operation = &field(input, "ops").as_array().unwrap()[0];
        let tokens: Vec<i32> = field(operation, "tokens")
            .as_array()
            .unwrap()
            .iter()
            .map(|value| i32::try_from(value.as_i64().unwrap()).unwrap())
            .collect();
        let expected = field(case, "expected");
        assert_eq!(field(expected, "model_loaded").as_bool(), Some(true));
        let event = &field(expected, "events").as_array().unwrap()[0];
        assert_eq!(field(event, "rc").as_i64(), Some(0));
        let sequence = field(field(event, "outputs"), "sequences")
            .as_array()
            .unwrap()
            .iter()
            .find(|sequence| field(sequence, "id").as_i64() == Some(0))
            .unwrap();
        let words = field(sequence, "embedding").as_array().unwrap();
        let reference = f32::from_bits(u32::try_from(words[0].as_u64().unwrap()).unwrap());
        for normalization in [-1, 0, 1, 2, 9] {
            let provider = RuntimeProvider::load(fixture(model))
                .unwrap()
                .with_embeddings(EmbeddingOptions {
                    pooling: Some(Pooling::Rank),
                    normalization,
                })
                .unwrap();
            assert_eq!(provider.embedding_info().unwrap().dimensions, words.len());
            assert_eq!(provider.rerank_info().unwrap().context_length, 8);
            let score = provider.rerank(&tokens, &CancellationToken::new()).unwrap();
            // Preserve the original encoder test's pre-existing synthetic
            // tolerance. The new HTTP corpus records exact same-profile bits
            // independently; this is an older reusable component witness.
            let error = (f64::from(score) - f64::from(reference)).abs();
            assert!(
                error <= 2e-6 + 2e-6 * f64::from(reference).abs(),
                "{model}: {score} != {reference}"
            );
        }
    }
}

#[test]
fn rank_availability_is_separate_from_embedding_and_cancellation_is_honored() {
    let provider = RuntimeProvider::load(fixture("rank-full.gguf")).unwrap();
    assert_eq!(provider.rerank_info().unwrap_err().status, 501);
    assert_eq!(
        provider.rerank_info().unwrap_err().kind,
        "not_supported_error"
    );
    let provider = provider
        .with_embeddings(EmbeddingOptions {
            pooling: Some(Pooling::Mean),
            normalization: 2,
        })
        .unwrap();
    assert_eq!(provider.rerank_info().unwrap_err().status, 501);
    let provider = provider
        .with_embeddings(EmbeddingOptions {
            pooling: Some(Pooling::Rank),
            normalization: 2,
        })
        .unwrap();
    let cancel = CancellationToken::new();
    cancel.cancel();
    assert_eq!(
        provider
            .rerank(&[101, 104, 105, 102], &cancel)
            .unwrap_err()
            .status,
        499
    );
    assert!(provider.rerank_tokens("hello", "world", 4).is_err());
    assert!(
        provider
            .rerank(&[101; 9], &CancellationToken::new())
            .is_err()
    );
}
