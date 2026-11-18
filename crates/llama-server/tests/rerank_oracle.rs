//! Ordinary, non-ignored replay of every independently captured original case.
//! Every native target consumes its corresponding sealed original profile.
#![cfg(any(
    all(target_os = "windows", target_arch = "x86_64", target_env = "msvc"),
    all(target_os = "linux", target_arch = "x86_64", target_env = "gnu"),
))]

#[path = "support/rerank_oracle.rs"]
mod oracle;

use llama_behavior::json::{self, Value};
use std::path::Path;

#[cfg(target_os = "windows")]
const RECORD: &[u8] = include_bytes!("../../../fixtures/server/rerank/windows-msvc.json");
#[cfg(target_os = "windows")]
const RECORD_SHA256: &str = "b09f55d4564f22a7cd379d1722a27b12c9793a7ac85aeefa9809d57bf1c277c3";
#[cfg(target_os = "linux")]
const RECORD: &[u8] = include_bytes!("../../../fixtures/server/rerank/linux-gnu.json");
#[cfg(target_os = "linux")]
const RECORD_SHA256: &str = "0d176dddb18c846faa80c31c54b1ff9f25c5e23929a6a8fb6c3bb02dc49c6b46";

#[test]
fn corresponding_original_profile_replays_every_rerank_and_tokenizer_case() {
    let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/ffi/encoder");
    let report = oracle::replay(RECORD, RECORD_SHA256, &models).unwrap();
    assert_eq!(report.get("case_count").and_then(Value::as_u64), Some(142));
    assert_eq!(
        report.get("rerank_http_cases").and_then(Value::as_u64),
        Some(135)
    );
    assert_eq!(
        report
            .get("tokenizer_component_cases")
            .and_then(Value::as_u64),
        Some(7)
    );
    assert_eq!(
        report.get("failed").and_then(Value::as_u64),
        Some(0),
        "{}",
        json::stringify(&report).unwrap(),
    );
}
