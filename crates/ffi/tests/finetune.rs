//! Complete GGUF captures from the original CPU example, outside this tree.
//! The executable must read the local corpus itself; no C/C++ code is invoked.
use llama_conformance::digest::sha256;
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

const MODEL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../fixtures/ffi/native-context-model.gguf"
);
struct Scratch(PathBuf);
impl Scratch {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!("llama-finetune-{tag}-{}", std::process::id()));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn command(model: &Path, output: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_llama-finetune"));
    cmd.arg("-m").arg(model).arg("-o").arg(output).args([
        "-c", "256", "-b", "256", "-ub", "256", "-t", "1", "-tb", "1", "-ngl", "0", "-fa", "off",
    ]);
    cmd
}

// Arithmetic profiles produce different whole-file hashes. Select by
// target before comparing, never accept a match against either profile.
fn check_receipt(name: &str, bytes: &[u8]) {
    let host = if cfg!(all(
        target_os = "windows",
        target_env = "msvc",
        target_arch = "x86_64"
    )) {
        "msvc"
    } else if cfg!(all(
        target_os = "linux",
        target_env = "gnu",
        target_arch = "x86_64"
    )) {
        "gnu"
    } else {
        // No independent hash for this arithmetic profile. The executable
        // and publication checks still run.
        return;
    };
    let table = include_str!("../../../fixtures/ffi/training/cli.tsv");
    let mut records = table
        .lines()
        .skip(1)
        .map(|line| line.split('\t').collect::<Vec<_>>())
        .filter(|f| f[0] == host && f[1] == name);
    let row = records.next().expect("missing original CLI capture");
    assert!(records.next().is_none());
    assert_eq!(bytes.len(), row[2].parse::<usize>().unwrap());
    assert_eq!(sha256(bytes), row[3], "{host}: {name}");
}

#[test]
fn complete_cpu_finetune_files_and_no_overwrite() {
    let dir = Scratch::new("complete");
    let model = Path::new(MODEL);
    let text = "river run fox 12\n".repeat(64);
    let corpus = dir.0.join("text with spaces.txt");
    fs::write(&corpus, &text).unwrap();
    let original = sha256(&fs::read(model).unwrap());
    for (name, flags) in [
        ("adam", &[][..]),
        (
            "sgd",
            &[
                "-opt",
                "sgd",
                "-lr",
                "0.03125",
                "-wd",
                "0.003",
                "-epochs",
                "1",
                "-val-split",
                "0",
            ],
        ),
        (
            "decay",
            &[
                "-lr",
                "0.001",
                "-lr-min",
                "0.000125",
                "-decay-epochs",
                "2",
                "-epochs",
                "3",
                "-wd",
                "0.05",
                "-val-split",
                "0.5",
            ],
        ),
        ("prompt", &["-epochs", "1", "-val-split", "0.5"]),
    ] {
        let target = dir.0.join(format!("{name}.gguf"));
        let mut cmd = command(model, &target);
        if name == "prompt" {
            cmd.arg("-p").arg(&text);
        } else {
            cmd.arg("-f").arg(&corpus);
        }
        let result = cmd.args(flags).output().unwrap();
        assert!(
            result.status.success(),
            "{name}: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        let output = String::from_utf8(result.stdout).unwrap();
        assert!(output.contains("context=256 stride=128"));
        assert!(output.contains("updates=") && output.contains("Saved "));
        let bytes = fs::read(&target).unwrap();
        assert_eq!(bytes.len(), 48256);
        check_receipt(name, &bytes);
        let retry = cmd.output().unwrap();
        assert!(!retry.status.success());
        assert!(String::from_utf8_lossy(&retry.stderr).contains("output exists"));
        assert_eq!(fs::read(&target).unwrap(), bytes);
    }
    assert_eq!(sha256(&fs::read(model).unwrap()), original);
    assert_eq!(fs::read_to_string(&corpus).unwrap(), text);
    assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 5);
}

#[test]
fn malformed_or_short_corpora_do_not_publish() {
    let dir = Scratch::new("bad");
    let corpus = dir.0.join("bad.txt");
    let target = dir.0.join("must-not-exist.gguf");
    for bytes in [b"" as &[u8], b"a", b"x\0y", b"\xff", &[b'z'; 65537]] {
        fs::write(&corpus, bytes).unwrap();
        let result = command(Path::new(MODEL), &target)
            .arg("-f")
            .arg(&corpus)
            .output()
            .unwrap();
        assert!(!result.status.success());
        assert!(!target.exists());
        assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 1);
    }
}

#[test]
#[ignore = "requires the separately distributed stories260K.gguf"]
fn pretrained_finetune_cli() {
    let path = PathBuf::from(
        std::env::var_os("LLAMA_RUST_TRAIN_REFERENCE").expect("set LLAMA_RUST_TRAIN_REFERENCE"),
    );
    assert_eq!(
        sha256(&fs::read(&path).unwrap()),
        "270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d"
    );
    let dir = Scratch::new("pretrained");
    let corpus = dir.0.join("text.txt");
    let target = dir.0.join("trained.gguf");
    fs::write(&corpus, "river run fox 12\n".repeat(64)).unwrap();
    let result = command(&path, &target)
        .arg("-f")
        .arg(corpus)
        .args(["-epochs", "1", "-lr", "0.0005"])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let trained = fs::read(&target).unwrap();
    assert_eq!(trained.len(), 1202400);
    check_receipt("stories", &trained);
}
