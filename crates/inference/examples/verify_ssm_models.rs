//! Optional full checkpoint receipts. See docs/{MAMBA2,QWEN35,LFM2}.md for provenance.
#[path = "../tests/support/ssm_profile.rs"]
mod ssm_profile;
use llama_conformance::digest::{hash_reader, sha256};
use llama_inference::{LoadOptions, Model, SsmMath};
use llama_model_runtime::{BatchToken, Context, ContextOptions};
use std::{env, error::Error, fs::File, path::Path};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const REFERENCES: &str = include_str!("../../../fixtures/inference/mamba2/pretrained.tsv");

fn capture(
    m: &Model,
    expected: [i32; 5],
    width: usize,
    ids: &[i32],
    fixed: [i32; 5],
) -> Result<Vec<u8>> {
    let prompt = m.tokenize("def fibonacci(n):", true)?;
    assert_eq!(prompt, ids);
    let mut bytes = Vec::new();
    for (mut ids, want, embeddings) in [
        (vec![1, 4, 5, 11, 3, 7, 4, 15], fixed, true),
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
                assert_eq!(e.len(), width);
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
    assert_eq!(
        bytes.len(),
        4 * ((16 + ids.len()) * m.vocabulary_size() + 8 * width)
    );
    Ok(bytes)
}

fn qwen35(dir: &Path, host: &str, joined: bool) -> Result<()> {
    const QWEN35: &str = include_str!("../../../fixtures/inference/qwen35/pretrained.tsv");
    const JOINED: &str = include_str!("../../../fixtures/inference/qwen35/joined.tsv");
    let (name, reference, greedy) = if joined {
        ("Qwen3.5-0.8B-F16.gguf", JOINED, [198, 262, 413, 307, 2564])
    } else {
        (
            "Qwen3.5-0.8B-Q4_K_M.gguf",
            QWEN35,
            [198, 262, 4071, 198, 262],
        )
    };
    let path = dir.join(name);
    let (size, digest) = hash_reader(File::open(&path)?)?;
    let key = format!("{name}\t{size}\t{digest}\t{host}\t");
    let mut records = reference.lines().filter_map(|line| line.strip_prefix(&key));
    let expected = records
        .next()
        .ok_or_else(|| format!("unrecognized model/host: {key}"))?;
    assert!(records.next().is_none());
    let m = Model::load_with_options(
        &path,
        &LoadOptions {
            context_length: 512,
            max_decoded_weight_bytes: 3 * 1024 * 1024 * 1024,
        },
    )?;
    assert_eq!(m.vocabulary_size(), 248320);
    let bytes = capture(&m, greedy, 1024, &[727, 73111, 1393, 1590], [15; 5])?;
    assert_eq!(sha256(&bytes), expected, "{key}");
    println!("{name} {host}: 4966400 logits and 8192 embedding values exact");
    Ok(())
}

fn lfm2(dir: &Path, host: &str, converted: bool) -> Result<()> {
    type Expected = (&'static str, [i32; 5], [i32; 5]);
    let (reference, models): (&str, &[Expected]) = if converted {
        (
            include_str!("../../../fixtures/inference/lfm2-convert/pretrained.tsv"),
            &[(
                "LFM2-350M-F16.gguf",
                [509, 3919, 1102, 1107, 4303],
                [970, 861, 1288, 817, 26116],
            )],
        )
    } else {
        (
            include_str!("../../../fixtures/inference/lfm2/pretrained.tsv"),
            &[
                (
                    "LFM2-350M-Q4_K_M.gguf",
                    [509, 23540, 769, 7788, 509],
                    [970, 861, 1288, 817, 26116],
                ),
                (
                    "LFM2.5-350M-Q4_K_M.gguf",
                    [32635, 7, 708, 1, 1463],
                    [7, 2, 1, 1463, 1463],
                ),
            ],
        )
    };
    for &(name, fixed, greedy) in models {
        let path = dir.join(name);
        let (size, digest) = hash_reader(File::open(&path)?)?;
        let key = format!("{name}\t{size}\t{digest}\t{host}\t");
        let mut records = reference.lines().filter_map(|line| line.strip_prefix(&key));
        let expected = records
            .next()
            .ok_or_else(|| format!("unrecognized model/host: {key}"))?;
        assert!(records.next().is_none());
        let m = Model::load_with_options(
            &path,
            &LoadOptions {
                context_length: 512,
                max_decoded_weight_bytes: 3 * 1024 * 1024 * 1024,
            },
        )?;

        assert_eq!(m.vocabulary_size(), 65536);
        let bytes = capture(
            &m,
            greedy,
            1024,
            &[1, 3663, 8975, 772, 33551, 8447, 3271],
            fixed,
        )?;
        assert_eq!(sha256(&bytes), expected, "{key}");
        println!("{name} {host}: 1507328 logits and 8192 embedding values exact");
    }
    Ok(())
}

fn main() -> Result<()> {
    let dir = env::args_os().nth(1).ok_or("expected model directory")?;
    let host = ssm_profile::host().ok_or("no exact capture for this host")?;
    if let Some(mode) = env::args_os().nth(2) {
        return match mode.to_str() {
            Some("--lfm2-only") => lfm2(Path::new(&dir), host, false),
            Some("--lfm2-f16") => lfm2(Path::new(&dir), host, true),
            Some("--qwen35-only") => qwen35(Path::new(&dir), host, false),
            Some("--qwen35-f16") => qwen35(Path::new(&dir), host, true),
            _ => Err("unknown mode".into()),
        };
    }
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
            let bytes = capture(
                &m,
                next,
                768,
                &[1545, 5713, 251, 42401, 9, 79, 2262],
                [187, 187, 4, 5, 11],
            )?;
            assert_eq!(sha256(&bytes), expected, "{key}");
            println!(
                "{name} {host} {math}: {} logits and 6144 embeddings exact",
                23 * vocab
            );
        }
    }
    Ok(())
}
