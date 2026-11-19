//! Complete-vocabulary bounded comparison and exact greedy replay of independently
//! captured frozen-original OLMo2 models. Exact learned RMS normalization rows
//! are covered by the model-runtime unit test using the same original captures.
#![cfg(all(
    target_arch = "x86_64",
    any(
        all(target_os = "windows", target_env = "msvc"),
        all(target_os = "linux", target_env = "gnu"),
    )
))]

#[path = "../examples/olmo2_check.rs"]
#[allow(dead_code)]
mod original;

use std::{fs, path::Path};

struct Case {
    name: &'static str,
    model_bytes: u64,
    model_sha256: &'static str,
    msvc_bytes: u64,
    msvc_sha256: &'static str,
    gnu_bytes: u64,
    gnu_sha256: &'static str,
}

// These rows are generated solely from the two successful, hash-pinned
// original capture reports and their common input manifest.
include!("data/olmo2_original_cases.rs");

#[test]
fn frozen_original_complete_model_cache_schedules() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/inference/olmo2");
    let profile = if cfg!(target_env = "msvc") {
        "msvc"
    } else {
        "gnu"
    };
    assert_eq!(CASES.len(), 40);
    for case in CASES {
        let model = root.join("models").join(format!("{}.gguf", case.name));
        let reference = root
            .join(profile)
            .join(format!("{}.reference.bin", case.name));
        let (reference_bytes, reference_sha256) = if profile == "msvc" {
            (case.msvc_bytes, case.msvc_sha256)
        } else {
            (case.gnu_bytes, case.gnu_sha256)
        };
        assert_eq!(
            fs::metadata(&model).unwrap().len(),
            case.model_bytes,
            "{} input size",
            case.name
        );
        assert_eq!(
            fs::metadata(&reference).unwrap().len(),
            reference_bytes,
            "{} capture size",
            case.name
        );
        original::replay(&[
            "olmo2_check".into(),
            model.to_str().unwrap().into(),
            case.model_sha256.into(),
            reference.to_str().unwrap().into(),
            reference_sha256.into(),
            profile.into(),
        ])
        .unwrap_or_else(|error| panic!("{} {profile}: {error}", case.name));
    }
}
