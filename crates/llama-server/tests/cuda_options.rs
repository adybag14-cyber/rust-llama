use std::process::Command;

#[test]
fn server_cuda_options_are_explicit_and_checked_before_model_loading() {
    let binary = env!("CARGO_BIN_EXE_llama-server");
    for (args, message) in [
        (vec!["--backend", "other"], "--backend must be cpu or cuda"),
        (vec!["--backend", "cuda"], "--backend cuda requires --model"),
        (
            vec!["--device", "0"],
            "--device and --max-gpu-mib require --backend cuda",
        ),
        (
            vec!["--max-gpu-mib", "32"],
            "--device and --max-gpu-mib require --backend cuda",
        ),
        (
            vec![
                "--backend",
                "cuda",
                "--model",
                "not-a-model.gguf",
                "--embeddings",
            ],
            "--embeddings is not implemented",
        ),
        (
            vec![
                "--backend",
                "cuda",
                "--model",
                "not-a-model.gguf",
                "--device",
                "-1",
            ],
            "CUDA device must be nonnegative",
        ),
        (
            vec![
                "--backend",
                "cuda",
                "--model",
                "not-a-model.gguf",
                "--max-gpu-mib",
                "0",
            ],
            "buffer budget positive",
        ),
        (
            vec!["--backend", "cuda", "--backend", "cpu"],
            "--backend may be supplied only once",
        ),
        (
            vec!["--device", "0", "--device", "1"],
            "--device may be supplied only once",
        ),
        (
            vec!["--max-gpu-mib", "1", "--max-gpu-mib", "2"],
            "--max-gpu-mib may be supplied only once",
        ),
    ] {
        let output = Command::new(binary).args(&args).output().unwrap();
        assert!(!output.status.success(), "{args:?}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains(message),
            "{args:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(output.stdout.is_empty());
    }
    let output = Command::new(binary).arg("--help").output().unwrap();
    assert!(output.status.success());
    let help = String::from_utf8(output.stdout).unwrap();
    for text in [
        "--backend cpu|cuda",
        "persistent worker",
        "F32/F16/Q4_0/Q8_0",
        "HTTP 429",
    ] {
        assert!(help.contains(text), "{text}");
    }
}
