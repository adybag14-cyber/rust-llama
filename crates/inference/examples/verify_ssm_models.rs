//! Optional full checkpoint receipts. See docs/MAMBA2.md for provenance.
#[path = "../tests/support/ssm_profile.rs"]
mod ssm_profile;
use llama_conformance::digest::{hash_reader, sha256};
use llama_inference::{LoadOptions, Model, SsmMath};
use llama_model_runtime::{BatchToken, Context, ContextOptions};
use std::{env, error::Error, fs::File, path::Path};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const REFERENCES: &str = include_str!("../../../fixtures/inference/mamba2/pretrained.tsv");

fn capture(m: &Model, expected: [i32; 5]) -> Result<Vec<u8>> {
    let prompt = m.tokenize("def fibonacci(n):", true)?;
    assert_eq!(prompt, [1545, 5713, 251, 42401, 9, 79, 2262]);
    let mut bytes = Vec::new();
    for (mut ids, want, embeddings) in [
        (vec![1, 4, 5, 11, 3, 7, 4, 15], [187, 187, 4, 5, 11], true),
        (prompt, expected, false),
    ] {
        let mut c = Context::new(
            m.runtime_model()?,
            ContextOptions {
                maximum_sequences: 1,
                microbatch_tokens: 512,
                maximum_batch_tokens: 512,
                ..Default::default()
            },
        )?;
        let mut pos = 0;
        for (step, greedy) in want.into_iter().enumerate() {
            let batch = ids
                .iter()
                .enumerate()
                .map(|(i, n)| BatchToken::token(0, i + pos, *n as u32))
                .collect::<Vec<_>>();
            let rows = c.decode_batch(&batch)?;
            assert_eq!(rows.len(), ids.len());
            pos += ids.len();
            let mut next = 0;
            let mut hidden = Vec::new();
            for row in rows {
                let logits = row.logits.ok_or("missing logits")?;
                assert_eq!(logits.len(), m.vocabulary_size());
                let e = row.embedding.ok_or("missing embedding")?;
                assert_eq!(e.len(), 768);
                for (i, &v) in logits.iter().enumerate() {
                    assert!(v.is_finite());
                    if i == 0 || v > logits[next] {
                        next = i;
                    }
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                if embeddings && step == 0 {
                    hidden.extend(e.iter().flat_map(|x| x.to_le_bytes()));
                }
            }
            bytes.extend(hidden);
            assert_eq!(next as i32, greedy);
            ids = vec![greedy];
        }
    }
    assert_eq!(bytes.len(), 4 * (23 * m.vocabulary_size() + 8 * 768));
    Ok(bytes)
}

fn main() -> Result<()> {
    let dir = env::args_os().nth(1).ok_or("expected model directory")?;
    let host = ssm_profile::host().ok_or("no exact capture for this host")?;
    for (name, vocab, next) in [
        (
            "mamba-130m-hf.f16.gguf",
            50280,
            [187, 50274, 32488, 187, 50274],
        ),
        ("mamba2-130m-f16.gguf", 50288, [187, 50274, 2309, 295, 2462]),
    ] {
        let path = Path::new(&dir).join(name);
        let (size, digest) = hash_reader(File::open(&path)?)?;
        let mut profiles = Vec::new();
        for (math, profile) in [("frozen", SsmMath::Frozen), ("log1p", SsmMath::Log1p)] {
            let key = format!("{name}\t{size}\t{digest}\t{host}\t{math}\t");
            let mut records = REFERENCES
                .lines()
                .filter_map(|line| line.strip_prefix(&key));
            let expected = records
                .next()
                .ok_or_else(|| format!("unrecognized model/host: {key}"))?;
            assert!(records.next().is_none());
            profiles.push((math, profile, key, expected));
        }
        let mut m = Model::load_with_options(
            &path,
            &LoadOptions {
                context_length: 512,
                ..Default::default()
            },
        )?;
        assert_eq!(m.vocabulary_size(), vocab);
        for (math, profile, key, expected) in profiles {
            m.set_ssm_math(profile)?;
            let bytes = capture(&m, next)?;
            assert_eq!(sha256(&bytes), expected, "{key}");
            println!(
                "{name} {host} {math}: {} logits and 6144 embeddings exact",
                23 * vocab
            );
        }
    }
    Ok(())
}
