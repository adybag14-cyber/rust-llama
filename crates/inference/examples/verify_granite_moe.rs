//! Whole-checkpoint Granite MoE CPU replay. See docs/ROUTED_CPU.md.
#[path = "support/decoder_capture.rs"]
mod decoder_capture;
#[path = "../tests/support/ssm_profile.rs"]
mod ssm_profile;
use llama_conformance::digest::{hash_reader, sha256};
use llama_inference::{LoadOptions, Model};
use llama_model_runtime::{
    BatchToken, NativeBatchToken, NativeContext, NativeContextOptions, NativeKvType, NativeProfile,
};
use std::{env, error::Error, fs::File, path::Path};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const REFERENCES: &str = include_str!("../../../fixtures/inference/granite-olmoe/pretrained.tsv");

fn main() -> Result<()> {
    let dir = env::args_os().nth(1).ok_or("expected model directory")?;
    let host = ssm_profile::host().ok_or("no exact capture for this host")?;
    let filename = "granite-3.0-1b-a400m-instruct-Q4_K_M.gguf";
    let path = Path::new(&dir).join(filename);
    let (size, digest) = hash_reader(File::open(&path)?)?;
    let key = format!("{filename}\t{size}\t{digest}\t{host}\t");
    let mut records = REFERENCES
        .lines()
        .filter_map(|line| line.strip_prefix(&key));
    let expected = records
        .next()
        .ok_or_else(|| format!("unknown checkpoint/host: {key}"))?;
    assert!(records.next().is_none());
    let m = Model::load_with_options(
        &path,
        &LoadOptions {
            context_length: 512,
            max_decoded_weight_bytes: usize::try_from(8u64 << 30)?,
        },
    )?;
    assert_eq!(m.vocabulary_size(), 49155);
    let bytes = decoder_capture::capture(
        &m,
        [284, 415, 310, 610, 225],
        1024,
        &[589, 28176, 34682, 26, 96, 711],
        if host == "msvc" {
            [308, 32531, 25637, 32531, 25637]
        } else {
            [308, 12745, 12745, 12745, 12745]
        },
    )?;
    assert_eq!(sha256(&bytes), expected, "{key}");
    println!("{filename} {host}: strict 1081410 logits and 8192 hidden values exact");
    let mut native = NativeContext::new_with_profile(
        m.runtime_model()?,
        NativeContextOptions {
            context_tokens: 512,
            maximum_sequences: 1,
            microbatch_tokens: 3,
            maximum_batch_tokens: 512,
            unified: false,
        },
        NativeKvType::F32,
        NativeKvType::F32,
        Default::default(),
        NativeProfile::Frozen,
    )?;
    let input = [1, 4, 5, 11, 3, 7, 4, 15]
        .into_iter()
        .enumerate()
        .map(|(i, token)| NativeBatchToken::from(BatchToken::token(0, i, token)))
        .collect::<Vec<_>>();
    let rows = native.decode_batch(&input)?;
    assert_eq!(rows.len(), 8);
    let raw = rows
        .iter()
        .flat_map(|row| row.logits.as_ref().unwrap())
        .chain(rows.iter().flat_map(|row| row.embedding.as_ref().unwrap()))
        .flat_map(|x| x.to_le_bytes())
        .collect::<Vec<_>>();
    assert_eq!(raw.len(), 8 * 4 * (49155 + 1024));
    assert_eq!(sha256(&raw), sha256(&bytes[..raw.len()]));
    println!("Native F32 microbatches 3+3+2 also reproduced the first eight rows.");
    Ok(())
}
