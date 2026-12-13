//! Optional comparison against independent llama_encode results.
use llama_behavior::json;
use llama_conformance::digest::{hash_reader, sha256};
use std::{fs::File, path::PathBuf, process::Command};

#[test]
#[ignore = "requires three hash-checked BGE conversions; see docs/BERT_CONVERT.md"]
fn published_bge_raw_token_states() {
    let root =
        PathBuf::from(std::env::var_os("LLAMA_TEST_BGE_GGUF").expect("see docs/BERT_CONVERT.md"));
    let (half, q8) = if cfg!(all(target_os = "linux", target_env = "gnu")) {
        (
            "5685832f576f8e51aca1d750b3348ba7533b622001c51f177f8a51883efa2141",
            "866dc8851f6c5bd6aa2c59634af1a1b90ca260b060ee31d701bd07c8281e7f9e",
        )
    } else {
        (
            "8d72b9a6042a757c3abdc47ceb64cf04d85b94567c319fa0215e0b85f26a6ce0",
            "3ff04fc8124c8def7b450e28938b3fe0c95e61f6da44eedc0fe8076b42057e68",
        )
    };
    for (mode, file_sha, expected) in [
        (
            "f16",
            "6e3a2ed054edd54895e1255fb4e9f0c04490d6fb1d0b2e31d0e2a668016cf52b",
            half,
        ),
        (
            "q8_0",
            "132ace2aa3321862a8a06347f2abf3bda578cc01bbcfffdd0b7666cb1f163f31",
            q8,
        ),
        (
            "fused",
            "ce37b083daa21eb8da17d8305d3814c084822f41ff2ece96eaa527e2e7b94cea",
            half,
        ),
    ] {
        let path = root.join(format!("{mode}.gguf"));
        assert_eq!(hash_reader(File::open(&path).unwrap()).unwrap().1, file_sha);
        let output = Command::new(env!("CARGO_BIN_EXE_rust-llama"))
            .args(["embed", "-m"])
            .arg(&path)
            .args(["--tokens", "101,7592,2088,102", "--pooling", "none"])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let json = json::parse(std::str::from_utf8(&output.stdout).unwrap()).unwrap();
        let rows = json.get("embeddings").unwrap().as_array().unwrap();
        assert_eq!(rows.len(), 4);
        let mut bytes = Vec::new();
        for row in rows {
            let values = row.as_array().unwrap();
            assert_eq!(values.len(), 384);
            for value in values {
                bytes.extend_from_slice(&(value.as_f64().unwrap() as f32).to_le_bytes());
            }
        }
        assert_eq!(sha256(&bytes), expected, "{mode}");
    }
}
