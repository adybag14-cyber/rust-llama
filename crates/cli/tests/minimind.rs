//! Run the shipped commands, including JSON serialization, against a
//! post-freeze model. No weights or network calls in the ordinary test suite.
use llama_behavior::json;
use llama_conformance::digest::{hash_reader, sha256};
use std::{fs::File, path::PathBuf, process::Command};

#[test]
#[ignore = "requires three verified MiniMind-3 conversions, see docs/MINIMIND.md"]
fn published_minimind_logits_and_hidden_states() {
    let root =
        PathBuf::from(std::env::var_os("LLAMA_TEST_MINIMIND_GGUF").expect("see docs/MINIMIND.md"));
    let half_digest = if cfg!(all(target_os = "linux", target_env = "gnu")) {
        "5368c574e4501956ab0d83959aa779f30ce858ed17b0e14fb0a704f691554e26"
    } else {
        "9208bf1bc116168e916fa4b3e1430b8feb33995969d9e28fec90a70caecc6b2f"
    };
    let q8_digest = "15b8d5edcd65d8c4e381a67dfddc1f2821602320687b82d8210a356a28121242";
    for (mode, file_sha, expected) in [
        (
            "f16",
            "a9cd7587c451452aa89010f719ad332b81765c91e3afb4519fe31b001f5e9083",
            half_digest,
        ),
        (
            "q8_0",
            "169a4a319b2e1570051261d336bf4a21cfc03f632b7b8e66de9587c6dbf514ac",
            q8_digest,
        ),
        (
            "fused",
            "652faf75d04945df1dda3a2506db27ddac18f97f7a2fdfbbdb2dd4333cbb2404",
            half_digest,
        ),
    ] {
        let path = root.join(format!("{mode}.gguf"));
        assert_eq!(hash_reader(File::open(&path).unwrap()).unwrap().1, file_sha);
        let mut bytes = Vec::new();
        for (command, key, width) in [("logits", "logits", 6400), ("embed", "embeddings", 768)] {
            let output = Command::new(env!("CARGO_BIN_EXE_rust-llama"))
                .args([command, "-m"])
                .arg(&path)
                .args(["--tokens", "1,4,5,11,3,7,4,15"])
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            let actual = json::parse(std::str::from_utf8(&output.stdout).unwrap()).unwrap();
            let rows = actual.get(key).unwrap().as_array().unwrap();
            assert_eq!(rows.len(), 8);
            for row in rows {
                let values = row.as_array().unwrap();
                assert_eq!(values.len(), width);
                for value in values {
                    bytes.extend((value.as_f64().unwrap() as f32).to_le_bytes());
                }
            }
        }
        assert_eq!(sha256(&bytes), expected, "{mode}");
    }
}
