//! Exact captured stdout and status from the unmodified frozen tokenizer CLI.
//! The source's model-load diagnostics are retained and hashed in provenance,
//! but this command has its own bounded parser diagnostics.
use llama_behavior::json::{self, Value};
use llama_conformance::digest::sha256;
use std::{
    ffi::OsString,
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::{SystemTime, UNIX_EPOCH},
};
fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}
fn unhex(text: &str) -> Vec<u8> {
    assert!(text.len().is_multiple_of(2));
    text.as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| {
            let digit = |b| match b {
                b'0'..=b'9' => b - b'0',
                b'a'..=b'f' => b - b'a' + 10,
                _ => panic!("invalid hex"),
            };
            digit(pair[0]) * 16 + digit(pair[1])
        })
        .collect()
}
struct Directory(PathBuf);
impl Directory {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "rust-tokenize-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn text<'a>(v: &'a Value, key: &str) -> &'a str {
    v.get(key).and_then(Value::as_str).unwrap()
}
fn command() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_llama-tokenize"));
    for (name, _) in std::env::vars_os() {
        if name.to_string_lossy().starts_with("LLAMA_ARG_") {
            cmd.env_remove(name);
        }
    }
    cmd
}
fn model_path(models: &Value, name: &str) -> PathBuf {
    root().join(text(models.get(name).unwrap(), "path"))
}
fn check_corpus(ansi_only: bool) {
    let profile = if cfg!(windows) {
        "windows-msvc"
    } else {
        "linux-gnu"
    };
    let document = json::parse(
        &fs::read_to_string(root().join(format!("fixtures/tokenize-cli/{profile}.json"))).unwrap(),
    )
    .unwrap();
    let models = document.get("models").unwrap();
    let Value::Object(model_map) = models else {
        panic!("models map")
    };
    for model in model_map.values() {
        let bytes = fs::read(root().join(text(model, "path"))).unwrap();
        assert_eq!(
            bytes.len() as u64,
            model.get("bytes").and_then(Value::as_u64).unwrap()
        );
        assert_eq!(sha256(&bytes), text(model, "sha256"));
    }
    #[cfg(windows)]
    if ansi_only {
        assert_eq!(
            u64::from(llama_platform_loader::native_args::active_windows_code_page()),
            document
                .get("windows_code_page")
                .and_then(Value::as_u64)
                .unwrap()
        );
    }
    let cases = document.get("cases").and_then(Value::as_array).unwrap();
    assert_eq!(cases.len(), 130, "complete independent cohort");
    let directory = Directory::new();
    let mut executed = 0;
    for (index, case) in cases.iter().enumerate() {
        let ansi = case
            .get("requires_windows_ansi")
            .and_then(Value::as_bool)
            .unwrap();
        if cfg!(windows) && ansi != ansi_only {
            continue;
        }
        let name = text(case, "name");
        let cwd = directory.0.join(index.to_string());
        fs::create_dir(&cwd).unwrap();
        let Value::Object(files) = case.get("files").unwrap() else {
            panic!("files map")
        };
        for (path, data) in files {
            assert!(!path.contains(['/', '\\']));
            fs::write(cwd.join(path), unhex(data.as_str().unwrap())).unwrap();
        }
        let mut cmd = command();
        if let Some(model) = case.get("model").and_then(Value::as_str) {
            let path = model_path(models, model);
            if case.get("env_model").and_then(Value::as_bool).unwrap() {
                cmd.env("LLAMA_ARG_MODEL", path);
            } else {
                cmd.arg("-m").arg(path);
            }
        }
        let args: Vec<OsString> = case
            .get("args")
            .and_then(Value::as_array)
            .unwrap()
            .iter()
            .map(|arg| {
                let arg = arg.as_str().unwrap();
                if let Some(model) = arg
                    .strip_prefix("@MODEL:")
                    .and_then(|s| s.strip_suffix('@'))
                {
                    model_path(models, model).into_os_string()
                } else {
                    arg.into()
                }
            })
            .collect();
        let mut child = cmd
            .args(args)
            .current_dir(&cwd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let input = unhex(text(case, "stdin_hex"));
        let write = child.stdin.take().unwrap().write_all(&input);
        if let Err(error) = write {
            assert_eq!(error.kind(), std::io::ErrorKind::BrokenPipe, "{name}");
        }
        let output = child.wait_with_output().unwrap();
        assert_eq!(
            output.status.code().map(i64::from),
            case.get("exit").and_then(Value::as_i64),
            "{name}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            output.stdout,
            unhex(text(case, "stdout_hex")),
            "stdout {name}"
        );
        executed += 1;
    }
    assert_eq!(
        executed,
        if cfg!(windows) {
            if ansi_only { 6 } else { 124 }
        } else {
            130
        }
    );
}
#[test]
fn frozen_redirected_input_output_and_precedence() {
    check_corpus(false);
}
#[cfg(windows)]
#[test]
#[ignore = "requires independently captured Windows active ANSI code page"]
fn frozen_windows_narrow_prompt_arguments() {
    check_corpus(true);
}
#[test]
fn bounded_inputs_fail_before_tokenization() {
    let dir = Directory::new();
    let path = dir.0.join("oversized");
    fs::File::create(&path)
        .unwrap()
        .set_len(4 * 1024 * 1024 + 1)
        .unwrap();
    let output = command()
        .arg("-m")
        .arg(root().join("fixtures/tokenize-cli/models/llama-spm.gguf"))
        .arg("-f")
        .arg(path)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty());
    assert!(String::from_utf8_lossy(&output.stderr).contains("4 MiB"));
}
#[test]
fn invalid_model_fails_without_waiting_for_stdin() {
    let dir = Directory::new();
    let mut child = command()
        .args(["-m", "missing.gguf", "--stdin"])
        .current_dir(&dir.0)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // Keep the input pipe open without supplying EOF. The tool must finish its
    // model error first; a regression would otherwise wait for interactive input.
    let _input = child.stdin.take().unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            assert_eq!(status.code(), Some(1));
            break;
        }
        if std::time::Instant::now() > deadline {
            child.kill().unwrap();
            child.wait().unwrap();
            panic!("waited for stdin before model load");
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}
#[test]
fn help_documents_the_local_command_contract() {
    let output = command().arg("--help").output().unwrap();
    assert_eq!(output.status.code(), Some(0));
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(
        text.contains("--stdin") && text.contains("--no-parse-special") && text.contains("4 MiB")
    );
    assert!(Path::new(env!("CARGO_BIN_EXE_llama-tokenize")).is_file());
}
