//! Replay complete, independently captured Qwen2-MoE original fixtures.
//! Expectations and host tables come only from the admitted original reports.
#![cfg(all(
    target_arch = "x86_64",
    any(
        all(target_os = "windows", target_env = "msvc"),
        all(target_os = "linux", target_env = "gnu"),
    )
))]

#[path = "../examples/qwen2moe_check.rs"]
#[allow(dead_code)]
mod original;

use std::{collections::BTreeSet, fs, path::Path};

struct Case {
    name: &'static str,
    model_bytes: u64,
    model_sha256: &'static str,
    reference_bytes: u64,
    reference_sha256: &'static str,
}

#[cfg(target_env = "msvc")]
include!("data/qwen2moe_original_msvc_cases.rs");
#[cfg(target_env = "gnu")]
include!("data/qwen2moe_original_gnu_cases.rs");

#[test]
fn frozen_original_expert_stages_and_cache_schedules() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/inference/qwen2moe");
    let host = if cfg!(target_env = "msvc") {
        "msvc"
    } else {
        "gnu"
    };
    assert_eq!(PROFILE, host, "case table matches the compiled host");
    assert_eq!(CASES.len(), 21, "the complete admitted Qwen2-MoE corpus");
    assert_eq!(
        CASES
            .iter()
            .map(|case| case.name)
            .collect::<BTreeSet<_>>()
            .len(),
        21,
        "every admitted case occurs once"
    );
    assert_eq!(
        CASES.iter().map(|case| case.reference_bytes).sum::<u64>(),
        858_800
    );
    for case in CASES {
        let model = root.join("models").join(format!("{}.gguf", case.name));
        let reference = root.join(host).join(format!("{}.reference.bin", case.name));
        for (path, expected_bytes) in [
            (&model, case.model_bytes),
            (&reference, case.reference_bytes),
        ] {
            let metadata = fs::symlink_metadata(path).unwrap();
            assert!(
                metadata.file_type().is_file(),
                "{} must be a regular fixture",
                path.display()
            );
            assert_eq!(
                metadata.len(),
                expected_bytes,
                "{} fixture size",
                path.display()
            );
        }
        original::replay(&[
            "qwen2moe_check".into(),
            model.to_str().unwrap().into(),
            case.model_sha256.into(),
            reference.to_str().unwrap().into(),
            case.reference_sha256.into(),
            host.into(),
        ])
        .unwrap_or_else(|error| panic!("{} {host}: {error}", case.name));
    }
}
