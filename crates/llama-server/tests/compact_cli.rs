//! Startup rejects compact-storage option conflicts before opening a listener.
use std::process::Command;

#[test]
fn compact_server_configuration_is_validated_before_model_loading() {
    let cases: &[(&[&str], &str)] = &[
        (
            &["--model", "missing.gguf", "--max-initial-weight-mib", "1"],
            "--max-initial-weight-mib requires --compact-weights",
        ),
        (
            &[
                "--model",
                "missing.gguf",
                "--embeddings",
                "--compact-weights",
            ],
            "--compact-weights requires CPU text generation",
        ),
        (
            &[
                "--model",
                "missing.gguf",
                "--backend",
                "cuda",
                "--compact-weights",
            ],
            "--compact-weights requires CPU text generation",
        ),
        (
            &[
                "--model",
                "missing.gguf",
                "--compact-weights",
                "--max-initial-weight-mib",
                "0",
            ],
            "compact initial weight budget must be positive",
        ),
        (
            &[
                "--model",
                "missing.gguf",
                "--compact-weights",
                "--compact-weights",
            ],
            "--compact-weights may be supplied only once",
        ),
    ];
    for (arguments, message) in cases {
        let output = Command::new(env!("CARGO_BIN_EXE_llama-server"))
            .args(*arguments)
            .output()
            .unwrap();
        assert!(!output.status.success(), "{arguments:?}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains(*message),
            "{arguments:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
