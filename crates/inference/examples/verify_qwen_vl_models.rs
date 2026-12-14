//! Reproduce the independent text and projected Qwen VL oracles.
//! See docs/QWEN_VL.md. No vision tower or external model download.
#[path = "support/decoder_capture.rs"]
mod decoder_capture;
#[path = "../tests/support/ssm_profile.rs"]
mod ssm_profile;
use llama_conformance::digest::{hash_reader, sha256};
use llama_inference::{LoadOptions, Model};
use llama_model_runtime::{BatchToken, Context, ContextOptions, Input, Model as Decoder};
use std::{env, error::Error, fs::File, path::Path};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const REFERENCES: &str = include_str!("../../../fixtures/inference/qwen-vl/pretrained.tsv");

fn projected(m: &Model) -> Result<Vec<u8>> {
    let runtime = m.runtime_model()?;
    let Decoder::QwenVl(vl) = runtime.as_ref() else {
        return Err("wrong architecture".into());
    };
    let mut batch = Vec::new();
    let mut axes = Vec::new();
    for j in 0..8 {
        let mut row = BatchToken::token(0, j, 0);
        row.input = Input::Embedding(
            (0..vl.projected_width())
                .map(|i| (((j * 23 + i * 11 + 17) % 41) as f32 - 20.) / 64.)
                .collect(),
        );
        batch.push(row);
        axes.push([j, j % 3, j % 2, 0]);
    }
    let mut context = Context::new(runtime, ContextOptions::default())?;
    let rows = context.decode_projected_batch(&batch, &axes, || false)?;
    assert_eq!(rows.len(), 8);
    let mut bytes = Vec::new();
    for row in &rows {
        let values = row.logits.as_ref().ok_or("missing logits")?;
        assert_eq!(values.len(), m.vocabulary_size());
        bytes.extend(values.iter().flat_map(|x| x.to_le_bytes()));
    }
    for row in &rows {
        let values = row.embedding.as_ref().ok_or("missing hidden state")?;
        assert_eq!(values.len(), m.embedding_dimensions());
        bytes.extend(values.iter().flat_map(|x| x.to_le_bytes()));
    }
    Ok(bytes)
}

fn main() -> Result<()> {
    let dir = env::args_os().nth(1).ok_or("expected model directory")?;
    let host = ssm_profile::host().ok_or("no exact capture for this host")?;
    let q2_fixed = if host == "msvc" {
        [4, 3, 4, 15, 4]
    } else {
        [4, 15, 4, 15, 4]
    };
    for (name, width, fixed, greedy) in [
        (
            "Qwen2-VL-2B-Instruct-Q4_K_M.gguf",
            1536,
            q2_fixed,
            [715, 262, 421, 308, 621],
        ),
        (
            "Qwen3VL-2B-Instruct-Q4_K_M.gguf",
            2048,
            [4, 5, 4, 5, 4],
            [198, 262, 421, 308, 2651],
        ),
    ] {
        let path = Path::new(&dir).join(name);
        let (size, digest) = hash_reader(File::open(&path)?)?;
        let key = format!("{name}\t{size}\t{digest}\t{host}\t");
        let mut records = REFERENCES
            .lines()
            .filter_map(|line| line.strip_prefix(&key));
        let (text, emb) = records
            .next()
            .and_then(|line| line.split_once('\t'))
            .ok_or_else(|| format!("unknown checkpoint/host {key}"))?;
        assert!(records.next().is_none());
        let m = Model::load_with_options(
            &path,
            &LoadOptions {
                context_length: 512,
                max_decoded_weight_bytes: usize::try_from(12u64 << 30)?,
            },
        )?;
        assert_eq!(m.vocabulary_size(), 151936);
        let bytes = decoder_capture::capture(&m, greedy, width, &[750, 75698, 1445, 1648], fixed)?;
        assert_eq!(sha256(&bytes), text, "{key} text");
        println!("{name} {host}: text matched");
        assert_eq!(sha256(&projected(&m)?), emb, "{key} projected");
        println!(
            "{name} {host}: 4254208 logits and {} embedding values exact",
            16 * width
        );
    }
    Ok(())
}
