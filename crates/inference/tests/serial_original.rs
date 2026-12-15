//! Activate only with the complete successful original package and generated pins.
#![cfg(all(
    target_arch = "x86_64",
    any(
        all(target_os = "windows", target_env = "msvc"),
        all(target_os = "linux", target_env = "gnu"),
    )
))]
#[path = "../examples/serial_check.rs"]
#[allow(dead_code)]
mod original;
use std::{fs, path::Path};

#[allow(dead_code)]
struct Case {
    name: &'static str,
    architecture: &'static str,
    architecture_id: usize,
    model_bytes: u64,
    model_sha256: &'static str,
    msvc_logits_bytes: u64,
    msvc_logits_sha256: &'static str,
    msvc_rope_bytes: u64,
    msvc_rope_sha256: &'static str,
    gnu_logits_bytes: u64,
    gnu_logits_sha256: &'static str,
    gnu_rope_bytes: u64,
    gnu_rope_sha256: &'static str,
}
include!("data/serial_original_cases.rs");

#[test]
fn frozen_original_all_nine_families_complete_vocabulary_and_cache_schedules() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/inference/serial");
    let profile = if cfg!(target_env = "msvc") {
        "msvc"
    } else {
        "gnu"
    };
    assert_eq!(CASES.len(), 119);
    for case in CASES {
        let model = root.join("models").join(format!("{}.gguf", case.name));
        let logits = root.join(profile).join(format!("{}.logits.bin", case.name));
        let (bytes, sha) = if profile == "msvc" {
            (case.msvc_logits_bytes, case.msvc_logits_sha256)
        } else {
            (case.gnu_logits_bytes, case.gnu_logits_sha256)
        };
        assert_eq!(
            fs::metadata(&model).unwrap().len(),
            case.model_bytes,
            "{} model length",
            case.name
        );
        assert_eq!(
            fs::metadata(&logits).unwrap().len(),
            bytes,
            "{} logits length",
            case.name
        );
        original::replay(&[
            "serial_check".into(),
            model.to_str().unwrap().into(),
            case.model_sha256.into(),
            logits.to_str().unwrap().into(),
            sha.into(),
            profile.into(),
        ])
        .unwrap_or_else(|error| panic!("{} {profile}: {error}", case.name));
    }
}
