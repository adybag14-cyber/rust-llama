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

#[cfg(unix)]
#[test]
fn frozen_unix_raw_arguments_paths_and_executable_name() {
    use std::ffi::OsString;
    use std::os::unix::{ffi::OsStringExt, fs::symlink};
    use std::time::{SystemTime, UNIX_EPOCH};

    struct Directory(PathBuf);
    impl Drop for Directory {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let directory = Directory(std::env::temp_dir().join(format!(
        "rust-llama-hash-raw-{}-{}",
        std::process::id(),
        SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
    )));
    fs::create_dir(&directory.0).unwrap();
    let document =
        json::parse(&fs::read_to_string(fixtures().join("raw-unix-arguments.json")).unwrap())
            .unwrap();
    for input in document.get("inputs").and_then(Value::as_array).unwrap() {
        let name = unhex(input.get("name_hex").and_then(Value::as_str).unwrap());
        assert!(!name.iter().any(|byte| matches!(byte, b'/' | b'\\' | 0)));
        let contents = if let Some(source) = input.get("source").and_then(Value::as_str) {
            assert_eq!(source, "all-types.gguf");
            fs::read(fixtures().join(source)).unwrap()
        } else {
            unhex(input.get("bytes_hex").and_then(Value::as_str).unwrap())
        };
        fs::write(directory.0.join(OsString::from_vec(name)), contents).unwrap();
    }
    let original_executable = PathBuf::from(env!("CARGO_BIN_EXE_llama-gguf-hash"));
    let alias = directory.0.join(OsString::from_vec(b"hash-\xff".to_vec()));
    symlink(&original_executable, &alias).unwrap();
    let cases = document.get("cases").and_then(Value::as_array).unwrap();
    assert_eq!(cases.len(), 7);
    for (index, case) in cases.iter().enumerate() {
        let arguments: Vec<_> = case
            .get("args_hex")
            .and_then(Value::as_array)
            .unwrap()
            .iter()
            .map(|arg| OsString::from_vec(unhex(arg.as_str().unwrap())))
            .collect();
        let executable = if case
            .get("raw_executable_alias")
            .and_then(Value::as_bool)
            .unwrap()
        {
            &alias
        } else {
            &original_executable
        };
        let output = Command::new(executable)
            .args(arguments)
            .current_dir(&directory.0)
            .output()
            .unwrap();
        assert_eq!(
            output.status.code().map(i64::from),
            case.get("exit").and_then(Value::as_i64),
            "case {index}"
        );
        for (stream, field) in [
            (&output.stdout, "stdout_hex"),
            (&output.stderr, "stderr_hex"),
        ] {
            assert_eq!(
                replace(stream, executable.as_os_str().as_encoded_bytes(), b"<EXE>"),
                unhex(case.get(field).and_then(Value::as_str).unwrap()),
                "case {index}: {field}"
            );
        }
    }
}

#[test]
fn manifest_directory_retains_the_native_open_and_read_distinction() {
    use std::time::{SystemTime, UNIX_EPOCH};
    let folder = std::env::temp_dir().join(format!(
        "rust-llama-hash-directory-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&folder).unwrap();
    fs::create_dir(folder.join("manifest-dir")).unwrap();
    let document =
        json::parse(&fs::read_to_string(fixtures().join("directory-manifest.json")).unwrap())
            .unwrap();
    let profile = if cfg!(windows) {
        "windows-msvc"
    } else {
        "linux-gnu"
    };
    let expected = document.get("profiles").unwrap().get(profile).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_llama-gguf-hash"))
        .args(["--check", "manifest-dir"])
        .arg(fixtures().join("all-types.gguf"))
        .current_dir(&folder)
        .output()
        .unwrap();
    fs::remove_dir_all(folder).unwrap();
    assert_eq!(
        output.status.code().map(i64::from),
        expected.get("exit_code").and_then(Value::as_i64)
    );
    assert_eq!(
        replace(&output.stdout, b"\r\n", b"\n"),
        unhex(expected.get("stdout_hex").and_then(Value::as_str).unwrap())
    );
    assert_eq!(
        replace(&output.stderr, b"\r\n", b"\n"),
        unhex(expected.get("stderr_hex").and_then(Value::as_str).unwrap())
    );
}

#[test]
fn manifest_c_whitespace_and_native_text_mode_match_original() {
    use std::time::{SystemTime, UNIX_EPOCH};
    struct Directory(PathBuf);
    impl Drop for Directory {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let folder = Directory(std::env::temp_dir().join(format!(
        "rust-llama-hash-manifest-text-{}-{}",
        std::process::id(),
        SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
    )));
    fs::create_dir(&folder.0).unwrap();
    fs::copy(
        fixtures().join("all-types.gguf"),
        folder.0.join("all-types.gguf"),
    )
    .unwrap();
    let document =
        json::parse(&fs::read_to_string(fixtures().join("manifest-native-text.json")).unwrap())
            .unwrap();
    let profile = if cfg!(windows) {
        "windows-msvc"
    } else {
        "linux-gnu"
    };
    let cases = document
        .get("profiles")
        .unwrap()
        .get(profile)
        .unwrap()
        .get("cases")
        .and_then(Value::as_array)
        .unwrap();
    assert_eq!(cases.len(), 5);
    for case in cases {
        let name = case.get("manifest").and_then(Value::as_str).unwrap();
        assert!(!name.contains(['/', '\\']));
        fs::write(
            folder.0.join(name),
            unhex(case.get("manifest_hex").and_then(Value::as_str).unwrap()),
        )
        .unwrap();
        let output = Command::new(env!("CARGO_BIN_EXE_llama-gguf-hash"))
            .args(["--check", name, "all-types.gguf"])
            .current_dir(&folder.0)
            .output()
            .unwrap();
        assert_eq!(
            output.status.code().map(i64::from),
            case.get("exit_code").and_then(Value::as_i64),
            "{name}"
        );
        assert_eq!(
            replace(&output.stdout, b"\r\n", b"\n"),
            unhex(case.get("stdout_hex").and_then(Value::as_str).unwrap()),
            "{name}"
        );
        assert_eq!(
            replace(&output.stderr, b"\r\n", b"\n"),
            unhex(case.get("stderr_hex").and_then(Value::as_str).unwrap()),
            "{name}"
        );
    }
}

#[cfg(windows)]
#[test]
#[ignore = "requires the independently captured Windows ACP-1252 profile"]
fn frozen_windows_ansi_arguments_and_labels() {
    use llama_platform_loader::native_args::{active_windows_code_page, label_bytes};
    use std::time::{SystemTime, UNIX_EPOCH};
    let document =
        json::parse(&fs::read_to_string(fixtures().join("windows-ansi-arguments.json")).unwrap())
            .unwrap();
    assert_eq!(
        u64::from(active_windows_code_page()),
        document.get("code_page").and_then(Value::as_u64).unwrap()
    );
    struct Directory(PathBuf);
    impl Drop for Directory {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let folder = Directory(std::env::temp_dir().join(format!(
        "rust-llama-hash-ansi-{}-{}",
        std::process::id(),
        SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
    )));
    fs::create_dir(&folder.0).unwrap();
    fs::copy(
        fixtures().join("all-types.gguf"),
        folder.0.join("all-types.gguf"),
    )
    .unwrap();
    for input in document.get("inputs").and_then(Value::as_array).unwrap() {
        let name = input.get("name").and_then(Value::as_str).unwrap();
        assert!(!name.contains(['/', '\\']));
        let bytes = if let Some(source) = input.get("source").and_then(Value::as_str) {
            assert_eq!(source, "all-types.gguf");
            fs::read(fixtures().join(source)).unwrap()
        } else {
            unhex(input.get("bytes_hex").and_then(Value::as_str).unwrap())
        };
        fs::write(folder.0.join(name), bytes).unwrap();
    }
    let original = PathBuf::from(env!("CARGO_BIN_EXE_llama-gguf-hash"));
    let alias_name = document.get("alias").and_then(Value::as_str).unwrap();
    assert!(!alias_name.contains(['/', '\\']));
    let alias = folder.0.join(alias_name);
    fs::copy(&original, &alias).unwrap();
    let cases = document.get("cases").and_then(Value::as_array).unwrap();
    assert_eq!(cases.len(), 14);
    for case in cases {
        let name = case.get("name").and_then(Value::as_str).unwrap();
        let aliased = case.get("alias").and_then(Value::as_bool).unwrap();
        let exe = if aliased { &alias } else { &original };
        let arguments: Vec<_> = case
            .get("args")
            .and_then(Value::as_array)
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        let output = Command::new(exe)
            .args(arguments)
            .current_dir(&folder.0)
            .output()
            .unwrap();
        assert_eq!(
            output.status.code().map(i64::from),
            case.get("exit").and_then(Value::as_i64),
            "{name}"
        );
        for (actual, field) in [
            (&output.stdout, "stdout_hex"),
            (&output.stderr, "stderr_hex"),
        ] {
            let (prefix, replacement) = if aliased {
                (
                    label_bytes(folder.0.as_os_str()).unwrap(),
                    b"<DIR>".as_slice(),
                )
            } else {
                (label_bytes(exe.as_os_str()).unwrap(), b"<EXE>".as_slice())
            };
            assert_eq!(
                replace(&replace(actual, b"\r\n", b"\n"), &prefix, replacement),
                unhex(case.get(field).and_then(Value::as_str).unwrap()),
                "{name}/{field}"
            );
        }
    }
}
