//! Compact storage options must not silently change an unsupported route or
//! backend, and invalid budgets must fail before model IO.
use std::process::Command;

#[test]
fn compact_cli_configuration_is_validated_before_model_loading() {
    let cases: &[(&[&str], &str)] = &[
        (
            &[
                "generate",
                "--model",
                "missing.gguf",
                "--max-initial-weight-mib",
                "1",
            ],
            "--max-initial-weight-mib requires --compact-weights",
        ),
        (
            &["inspect", "--model", "missing.gguf", "--compact-weights"],
            "--compact-weights requires CPU generate or logits",
        ),
        (
            &[
                "generate",
                "--model",
                "missing.gguf",
                "--backend",
                "cuda",
                "--compact-weights",
            ],
            "--compact-weights requires CPU generate or logits",
        ),
        (
            &[
                "generate",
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
                "generate",
                "--model",
                "missing.gguf",
                "--compact-weights",
                "--compact-weights",
            ],
            "duplicate flag --compact-weights",
        ),
    ];
    for (arguments, message) in cases {
        let output = Command::new(env!("CARGO_BIN_EXE_rust-llama"))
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
