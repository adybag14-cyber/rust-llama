//! Frozen executable comparisons: expected output comes from the unmodified
//! C++ utility, not from the Rust hashes or GGUF writer.
use llama_behavior::json::{self, Value};
use std::{fs, path::PathBuf, process::Command};

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/gguf-hash")
}
fn unhex(text: &str) -> Vec<u8> {
    assert!(text.len().is_multiple_of(2));
    text.as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| {
            let nibble = |b: u8| match b {
                b'0'..=b'9' => b - b'0',
                b'a'..=b'f' => b - b'a' + 10,
                _ => panic!("invalid fixture hex"),
            };
            (nibble(pair[0]) << 4) | nibble(pair[1])
        })
        .collect()
}
fn replace(bytes: &[u8], from: &[u8], to: &[u8]) -> Vec<u8> {
    let mut result = Vec::new();
    let mut cursor = 0;
    while cursor < bytes.len() {
        if bytes[cursor..].starts_with(from) {
            result.extend_from_slice(to);
            cursor += from.len();
        } else {
            result.push(bytes[cursor]);
            cursor += 1;
        }
    }
    result
}

#[test]
fn frozen_executable_manifest_and_payload_contract() {
    let input = fs::read_to_string(fixtures().join("original-windows.json")).unwrap();
    let cases = json::parse(&input).unwrap();
    let cases = cases.as_array().unwrap();
    assert!(
        cases.len() == 144,
        "the complete independent cohort must run"
    );
    let executable = env!("CARGO_BIN_EXE_llama-gguf-hash");
    for (index, case) in cases.iter().enumerate() {
        let args: Vec<_> = case
            .get("args")
            .and_then(Value::as_array)
            .unwrap()
            .iter()
            .map(|s| s.as_str().unwrap())
            .collect();
        let output = Command::new(executable)
            .args(&args)
            .current_dir(fixtures())
            .output()
            .unwrap();
        assert_eq!(
            output.status.code().map(i64::from),
            case.get("exit").and_then(Value::as_i64),
            "case {index}: {args:?}; stderr {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = replace(
            &replace(&output.stdout, b"\r\n", b"\n"),
            executable.as_bytes(),
            b"<EXE>",
        );
        let stderr = replace(
            &replace(&output.stderr, b"\r\n", b"\n"),
            executable.as_bytes(),
            b"<EXE>",
        );
        assert_eq!(
            stdout,
            unhex(case.get("stdout_hex").and_then(Value::as_str).unwrap()),
            "stdout case {index}: {args:?}"
        );
        assert_eq!(
            stderr,
            unhex(case.get("stderr_hex").and_then(Value::as_str).unwrap()),
            "stderr case {index}: {args:?}"
        );
    }
}

#[test]
fn broken_and_missing_models_fail_cleanly() {
    let executable = env!("CARGO_BIN_EXE_llama-gguf-hash");
    for path in [
        "does-not-exist.gguf",
        "empty.manifest.txt",
        "complete.manifest.txt",
    ] {
        let output = Command::new(executable)
            .arg(path)
            .current_dir(fixtures())
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1), "{path}");
        assert!(output.stderr.starts_with(b"error:"), "{path}");
    }
}

#[test]
fn metadata_and_alignment_are_excluded_from_model_identity() {
    let executable = env!("CARGO_BIN_EXE_llama-gguf-hash");
    let run = |name: &str| {
        let output = Command::new(executable)
            .args(["--all", "--uuid", "--no-layer", name])
            .current_dir(fixtures())
            .output()
            .unwrap();
        assert!(output.status.success());
        replace(&output.stdout, name.as_bytes(), b"<FILE>")
    };
    assert_eq!(run("all-types.gguf"), run("metadata-changed.gguf"));
    assert_ne!(run("all-types.gguf"), run("reverse.gguf"));
}

#[test]
fn complete_blob_padding_and_manifest_resource_bounds_are_checked() {
    use std::time::{SystemTime, UNIX_EPOCH};
    let dir = std::env::temp_dir().join(format!(
        "rust-llama-hash-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&dir).unwrap();
    let malformed = dir.join("missing-padding.gguf");
    let mut bytes = fs::read(fixtures().join("all-types.gguf")).unwrap();
    bytes.pop();
    fs::write(&malformed, bytes).unwrap();
    let exe = env!("CARGO_BIN_EXE_llama-gguf-hash");
    let result = Command::new(exe).arg(&malformed).output().unwrap();
    assert_eq!(result.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&result.stderr).contains("padding"));
    let oversized = dir.join("oversized.txt");
    fs::File::create(&oversized)
        .unwrap()
        .set_len(32 * 1024 * 1024 + 1)
        .unwrap();
    let result = Command::new(exe)
        .arg("--check")
        .arg(&oversized)
        .arg(fixtures().join("all-types.gguf"))
        .output()
        .unwrap();
    assert_eq!(result.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&result.stderr).contains("manifest exceeds"));
    let too_many_lines = dir.join("too-many-lines.txt");
    fs::write(&too_many_lines, vec![b'\n'; 1_000_001]).unwrap();
    let result = Command::new(exe)
        .arg("--check")
        .arg(&too_many_lines)
        .arg(fixtures().join("all-types.gguf"))
        .output()
        .unwrap();
    assert_eq!(result.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&result.stderr).contains("row limit"));
    fs::remove_dir_all(dir).unwrap();
}
