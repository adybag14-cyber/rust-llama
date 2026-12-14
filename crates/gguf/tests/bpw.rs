//! GGUF payload density backed by real model headers and numbered splits.
use llama_gguf::{
    ShardLimits,
    bpw::{Totals, measure},
    split::{SplitLimit, SplitOptions, split, split_path},
};
use llama_quant::DType;
use std::{fs, io::Write, path::PathBuf, process::Command};

fn fixture(relative: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures")
        .join(relative)
}

struct Scratch(PathBuf);
impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("gguf-bpw-{name}-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn all_splits_from_a_non_primary_shard_or_just_one_file() {
    let tmp = Scratch::new("split");
    let source = fixture("ffi/native-context-model.gguf");
    let reference = measure(&source, false).unwrap();
    assert_eq!(reference.shards, 1);
    assert_eq!(
        reference.total,
        Totals {
            tensors: 35,
            weights: 4412,
            bytes: 17648
        }
    );
    assert_eq!(reference.header_bytes, 13376);
    assert_eq!(reference.by_type, [(DType::F32, reference.total)]);
    assert_eq!(reference.total.bits_per_weight(), Some(32.0));
    let prefix = tmp.0.join("tiny");
    let info = split(
        &source,
        &prefix,
        SplitOptions {
            limit: SplitLimit::Tensors(9),
            ..Default::default()
        },
        &ShardLimits::default(),
        &mut Vec::new(),
        &mut Vec::new(),
    )
    .unwrap();
    assert_eq!(info.shards, 4);
    for i in 0..4 {
        let part = split_path(&prefix, i, 4).unwrap();
        let all = measure(&part, false).unwrap();
        assert_eq!(all.total, reference.total);
        assert_eq!(all.by_type, reference.by_type);
        assert_eq!(all.shards, 4);
        assert!(all.header_bytes > reference.header_bytes);
        assert!(all.read_bytes <= all.file_bytes);
        let one = measure(&part, true).unwrap();
        assert_eq!(one.shards, 1);
        assert_eq!(one.total.tensors, if i == 3 { 8 } else { 9 });
    }
    let second = split_path(&prefix, 1, 4).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_gguf-bpw"))
        .arg("-sv")
        .arg(&second)
        .output()
        .unwrap();
    assert!(result.status.success());
    let text = String::from_utf8(result.stdout).unwrap();
    assert_eq!(
        text.lines().nth(1).unwrap().split_whitespace().nth(4),
        Some("9")
    );
    fs::remove_file(split_path(&prefix, 0, 4).unwrap()).unwrap();
    assert!(measure(&second, false).is_err());
    assert!(measure(&second, true).is_ok());
}

#[test]
fn bounded_read_mixed_types_and_alignment_padding() {
    let tmp = Scratch::new("mixed");
    let model = tmp.0.join("weights.gguf");
    let mut wire = b"GGUF".to_vec();
    wire.extend(3u32.to_le_bytes());
    wire.extend(3u64.to_le_bytes());
    wire.extend(0u64.to_le_bytes());
    for (name, n, ty, offset) in [
        ("x", 128u64, 143u32, 0u64),
        ("y", 256, 12, 32),
        ("z", 1 << 20, 0, 192),
    ] {
        wire.extend(1u64.to_le_bytes());
        wire.extend(name.as_bytes());
        wire.extend(1u32.to_le_bytes());
        wire.extend(n.to_le_bytes());
        wire.extend(ty.to_le_bytes());
        wire.extend(offset.to_le_bytes());
    }
    let header = wire.len().next_multiple_of(32) as u64;
    let len = header + 192 + (1 << 22);
    let mut file = fs::File::create_new(&model).unwrap();
    file.write_all(&wire).unwrap();
    file.set_len(len).unwrap();
    let info = measure(&model, false).unwrap();
    assert_eq!(info.header_bytes, header);
    assert_eq!(info.file_bytes, len);
    // Magic and version precede the bounded 64 KiB header reader.
    assert!(info.read_bytes >= wire.len() as u64 && info.read_bytes <= 8 + 65536);
    assert_eq!(
        info.total,
        Totals {
            tensors: 3,
            weights: (1 << 20) + 384,
            bytes: (1 << 22) + 172
        }
    );
    assert_eq!(
        info.by_type,
        [
            (
                DType::F32,
                Totals {
                    tensors: 1,
                    weights: 1 << 20,
                    bytes: 1 << 22
                }
            ),
            (
                DType::Q4_K,
                Totals {
                    tensors: 1,
                    weights: 256,
                    bytes: 144
                }
            ),
            (
                DType::PTQ1_0,
                Totals {
                    tensors: 1,
                    weights: 128,
                    bytes: 28
                }
            ),
        ]
    );
    assert_eq!(info.by_type[2].1.bits_per_weight(), Some(1.75));
    file.set_len(len - 1).unwrap();
    assert!(measure(&model, false).is_err());
}

#[test]
fn cli_continues_after_bad_inputs_and_does_not_invent_vocab_only_bpw() {
    let tiny = fixture("ffi/native-context-model.gguf");
    let vocab = fixture("behavior/stories260k-vocab.gguf");
    assert_eq!(
        measure(&vocab, false).unwrap().total.bits_per_weight(),
        None
    );
    let result = Command::new(env!("CARGO_BIN_EXE_gguf-bpw"))
        .args(["--verbose", "https://invalid.example/weights.gguf"])
        .arg(fixture("missing-bpw-file.gguf"))
        .arg(vocab)
        .arg(tiny)
        .output()
        .unwrap();
    assert!(!result.status.success());
    let text = String::from_utf8(result.stdout).unwrap();
    let err = String::from_utf8(result.stderr).unwrap();
    assert!(text.lines().nth(1).unwrap().trim_start().starts_with("- "));
    assert!(text.contains("32.0000") && text.contains("4.41K"));
    assert!(text.contains("F32") && text.contains("100.0%"));
    for note in ["expected a local file", "missing-bpw-file", "no weights"] {
        assert!(err.contains(note), "{err}");
    }
}
