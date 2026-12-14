//! Optional independent full-logit captures, without bundling model weights.
//! See docs/CPU_DECODERS_20261214.md for provenance and reproduction.
use llama_conformance::digest::{hash_reader, sha256};
use llama_inference::{LoadOptions, Model};
use llama_model_runtime::{BatchToken, Context, ContextOptions};
use std::{env, error::Error, fs::File, path::Path};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

struct Capture {
    next: [u32; 5],
    msvc: &'static str,
    gnu: &'static str,
}

struct Checkpoint {
    name: &'static str,
    bytes: u64,
    sha: &'static str,
    vocab: usize,
    captures: [Capture; 2],
}

const MSVC: bool = cfg!(all(
    target_os = "windows",
    target_arch = "x86_64",
    target_env = "msvc"
));
const LINUX: bool = cfg!(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu"
));
const MODELS: [Checkpoint; 2] = [
    Checkpoint {
        name: "starcoderbase-1b.Q4_K_M.gguf",
        bytes: 793_436_000,
        sha: "8ff03563f4cc4195841105291d7255e338985da1e32ec9de8d97f116ca8ecd39",
        vocab: 49_152,
        captures: [
            Capture {
                next: [21, 8553, 10613, 44, 6459],
                msvc: "ff4ab41ba3e0a34eb21ba147e0da76278477ed8531c7d39d48d2afc42d91dc7c",
                gnu: "ca6d39f62c381e175dbcdf2728e468fbcc55b0b06735994c646f7027ee79957c",
            },
            Capture {
                next: [284, 415, 310, 610, 225],
                msvc: "6a42ec103f7a46d7fe967a33cffd5b1a9b884df8014dbc7ee441f800b045dcb2",
                gnu: "b1228d74fd6b7efcfcbdf9ec903f3e01b0228a841fb1be28676419f52e8c4fe3",
            },
        ],
    },
    Checkpoint {
        name: "Refact-1_6B-fim.Q4_K_M.gguf",
        bytes: 968_339_232,
        sha: "36f88a5e75743eceb74d31a6ad2f2854389da74662f86204c7ebdbaea0787e1e",
        vocab: 49_216,
        captures: [
            Capture {
                // The originals select different continuations across these two arithmetic profiles.
                next: if MSVC {
                    [30, 461, 322, 225, 203]
                } else {
                    [30, 461, 225, 35, 34]
                },
                msvc: "d682c7665c3181f8e7cc54cc38fcd9d2a14e1037df216f7b25114fde6ba15edb",
                gnu: "f621bc46ab7dd2d0859ae7585d3e2e122dfd861ea5a7c002c9dc8fd6a7f8e982",
            },
            Capture {
                next: [284, 5881, 284, 5950, 312],
                msvc: "522b985c6741d11181cdd0440c24e3f4dde2b42e2273b0594280b5e5dcb51fda",
                gnu: "8af2c12783407eae7181ad2709cac88d408d6f391277c5a274bf87e440500d43",
            },
        ],
    },
];

fn compare(model: &Model, vocab: usize, prompt: &[u32], capture: &Capture) -> Result<()> {
    let mut ctx = Context::new(
        model.runtime_model()?,
        ContextOptions {
            maximum_sequences: 1,
            microbatch_tokens: 512,
            maximum_batch_tokens: 512,
            ..Default::default()
        },
    )?;
    let mut batch: Vec<_> = prompt
        .iter()
        .enumerate()
        .map(|(i, &id)| BatchToken::token(0, i, id))
        .collect();
    let mut bytes = Vec::new();
    for (step, expected) in capture.next.iter().enumerate() {
        let rows = ctx.decode_batch(&batch)?;
        if rows.len() != batch.len() {
            return Err("missing logits".into());
        }
        let mut top = 0;
        for row in rows {
            let logits = row.logits.ok_or("missing logits")?;
            if logits.len() != vocab {
                return Err("wrong vocabulary size".into());
            }
            top = 0;
            for (i, &value) in logits.iter().enumerate() {
                if !value.is_finite() {
                    return Err("nonfinite logit".into());
                }
                if value > logits[top] {
                    top = i
                }
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        if top as u32 != *expected {
            return Err(
                format!("prompt {prompt:?} step {step}: expected {expected}, got {top}").into(),
            );
        }
        batch.clear();
        batch.push(BatchToken::token(0, prompt.len() + step, top as u32));
    }
    let got = sha256(&bytes);
    let expected = if MSVC { capture.msvc } else { capture.gnu };
    if got != expected {
        return Err(format!("prompt {prompt:?}: expected {expected}, got {got}").into());
    }
    println!(
        "  {} logits, next {:?}, SHA-256 {got}",
        bytes.len() / 4,
        capture.next
    );
    Ok(())
}

fn check(dir: &Path, checkpoint: &Checkpoint) -> Result<()> {
    println!("Checking {}", checkpoint.name);
    let path = dir.join(checkpoint.name);
    let file = File::open(&path)?;
    if file.metadata()?.len() != checkpoint.bytes || hash_reader(file)?.1 != checkpoint.sha {
        return Err("unexpected model bytes".into());
    }
    let model = Model::load_with_options(
        path,
        &LoadOptions {
            max_decoded_weight_bytes: usize::try_from(8_u64 << 30)?,
            context_length: 512,
        },
    )?;
    let tokens = model.tokenize("def fibonacci(n):", true)?;
    if tokens != [589, 28176, 34682, 26, 96, 711] {
        return Err(format!("unexpected tokens {tokens:?}").into());
    }
    compare(
        &model,
        checkpoint.vocab,
        &[1, 4, 5, 11, 3, 7, 4, 15],
        &checkpoint.captures[0],
    )?;
    compare(
        &model,
        checkpoint.vocab,
        &tokens.iter().map(|&i| i as u32).collect::<Vec<_>>(),
        &checkpoint.captures[1],
    )
}

fn main() -> Result<()> {
    if !MSVC && !LINUX {
        return Err("captures require x86-64 MSVC or Linux GNU".into());
    }
    let dir = env::args_os().nth(1).ok_or("pass the model directory")?;
    for checkpoint in &MODELS {
        check(Path::new(&dir), checkpoint)?;
    }
    Ok(())
}
