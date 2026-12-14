//! Small-model CPU fine-tuning; see crates/ffi/TRAINING.md.
#![forbid(unsafe_code)]

fn main() -> std::process::ExitCode {
    match llama_ffi::finetune::run(std::env::args_os().skip(1), std::io::stdout().lock()) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("llama-finetune: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}
