//! Ordinary, non-ignored replay of every independently captured original case.
//! Each supported native target consumes its corresponding portable profile.
//! Only machine-local directory prefixes were replaced; see docs/RERANKING.md.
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
const RECORD_SHA256: &str = "8299f587e3f2ed301f2c764499da2aea0614c0233593c35b6a9377d4babd83ee";
#[cfg(target_os = "linux")]
const RECORD: &[u8] = include_bytes!("../../../fixtures/server/rerank/linux-gnu.json");
#[cfg(target_os = "linux")]
const RECORD_SHA256: &str = "d0f092918c1056ec8b2627f24fa86556b3448d786d628b1516baaa2925cfa3d9";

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
