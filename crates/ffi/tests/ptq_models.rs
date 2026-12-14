//! Verify complete original PTQ1_0 checkpoints and all fixed-sequence logits.
//! Model files are private local inputs; see docs/PTQ1_0.md for the receipts.
use llama_conformance::digest::{hash_reader, sha256};
use llama_gguf::{Endian, GgufSet, endian};
use llama_inference::{LoadOptions, Model, Pooling};
use llama_model_quant::{FileType, QuantizeParams, quantize_file};
use llama_model_runtime::{BatchToken, Context, ContextOptions};
use llama_quant::DType;
use std::{
    error::Error,
    fs::{self, File},
    path::{Path, PathBuf},
};

const CAPTURES: &str = include_str!("../../../fixtures/gguf/ptq1/models.tsv");
type Result<T> = std::result::Result<T, Box<dyn Error>>;

struct Scratch(PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

const ENDIAN: &str = include_str!("../../../fixtures/gguf/endian/models.tsv");

fn verify_encoder(path: &Path, profile: usize) -> Result<()> {
    let model = Model::load(path)?;
    let ids = [101, 1996, 3007, 1997, 2605, 2003, 3000, 102];
    let result = model.embed_tokens(&ids, Pooling::None, &|| false)?;
    assert_eq!(result.tokens.len(), ids.len());
    let mut bytes = Vec::new();
    for row in result.tokens {
        assert_eq!(row.len(), 384);
        for v in row {
            assert!(v.is_finite());
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    let expected = match profile {
        8 => "4f8490ee0841a0711d854021ea60071298f95f33e5ece1d646d38e9b357c8462",
        9 => "d02a55f2280b8972608c6014941f5b6b90f9c9f84fed12d4f88057ac907ffb9c",
        _ => return Err("missing BERT embedding profile".into()),
    };
    assert_eq!(sha256(&bytes), expected, "PTQ1_0 BGE embeddings");
    Ok(())
}

fn logits(path: &Path) -> Result<Vec<u8>> {
    let model = Model::load_with_options(
        path,
        &LoadOptions {
            context_length: 512,
            ..Default::default()
        },
    )?;
    let mut ctx = Context::new(
        model.runtime_model()?,
        ContextOptions {
            maximum_sequences: 1,
            maximum_batch_tokens: 512,
            microbatch_tokens: 512,
            ..Default::default()
        },
    )?;
    let mut bytes = Vec::new();
    let ids = [1, 4, 5, 11, 3, 7, 4, 15];
    for (block, prompt) in ids.chunks(3).enumerate() {
        let tokens: Vec<_> = prompt
            .iter()
            .enumerate()
            .map(|(i, &id)| BatchToken::token(0, 3 * block + i, id))
            .collect();
        let rows = ctx.decode_batch(&tokens)?;
        assert_eq!(rows.len(), tokens.len());
        for row in rows {
            for v in row.logits.ok_or("missing logit row")? {
                assert!(v.is_finite());
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    Ok(bytes)
}

#[test]
#[ignore = "set LLAMA_RUST_PTQ_MODELS to the separate public checkpoint directory"]
fn original_ptq1_model_files_and_logits() -> Result<()> {
    let models = PathBuf::from(
        std::env::var_os("LLAMA_RUST_PTQ_MODELS").ok_or("missing LLAMA_RUST_PTQ_MODELS")?,
    );
    let profile = if cfg!(all(
        target_os = "windows",
        target_env = "msvc",
        target_arch = "x86_64"
    )) {
        8
    } else if cfg!(all(
        target_os = "linux",
        target_env = "gnu",
        target_arch = "x86_64"
    )) {
        9
    } else {
        return Err("missing capture for this arithmetic profile".into());
    };
    let tmp = std::env::temp_dir().join(format!("llama-ptq-models-{}", std::process::id()));
    fs::create_dir(&tmp)?;
    let scratch = Scratch(tmp);
    let mut files = 0;
    let mut converted = 0;
    let mut values = 0;
    for row in CAPTURES.lines().skip(1) {
        let f: Vec<_> = row.split('\t').collect();
        assert_eq!(f.len(), 10);
        let input = models.join(f[1]);
        assert_eq!(
            hash_reader(File::open(&input)?)?.1,
            f[2],
            "wrong source {}",
            f[1]
        );
        let output = scratch.0.join(format!("{}.gguf", f[0]));
        let mut opts = QuantizeParams {
            nthread: 1,
            ftype: FileType::PTQ1_0,
            ..Default::default()
        };
        match f[3] {
            "normal" => {}
            "pure" => opts.pure = true,
            "override" => {
                opts.output_tensor_type = Some(DType::PTQ1_0);
                opts.token_embedding_type = Some(DType::PTQ1_0);
            }
            "requantize" => opts.allow_requantize = true,
            _ => return Err("unknown quantizer policy".into()),
        }
        quantize_file(&input, &output, &opts)?;
        let (size, sha) = hash_reader(File::open(&output)?)?;
        assert_eq!(size, f[4].parse::<u64>()?);
        assert_eq!(sha, f[5], "{} GGUF", f[0]);
        let model = GgufSet::open(&output)?;
        assert_eq!(
            model
                .tensors()
                .iter()
                .filter(|t| t.dtype == DType::PTQ1_0)
                .count(),
            f[6].parse::<usize>()?
        );
        if f[7] != "0" {
            let bytes = logits(&output)?;
            assert_eq!(bytes.len(), f[7].parse::<usize>()? * 4);
            assert_eq!(sha256(&bytes), f[profile], "{} logits", f[0]);
            values += bytes.len() / 4;
        }
        if f[0] == "bert" {
            verify_encoder(&output, profile)?;
        }
        // Separate gguf-py runs converted these original quantizer outputs.
        let key = match f[0] {
            "py" => Some("py"),
            "pyp" => Some("pure"),
            "smol" => Some("smolpt"),
            "bert" => Some("bert"),
            _ => None,
        };
        if let Some(key) = key {
            let capture = ENDIAN
                .lines()
                .skip(1)
                .map(|line| line.split('\t').collect::<Vec<_>>())
                .find(|fields| fields[0] == key)
                .ok_or("missing big-endian reference")?;
            assert_eq!(capture[4], sha);
            let big = scratch.0.join(format!("{key}.be.gguf"));
            endian::convert_file(&output, &big, Endian::Big)?;
            assert_eq!(
                hash_reader(File::open(&big)?)?.1,
                capture[5],
                "{key} BE file"
            );
            if key == "bert" {
                verify_encoder(&big, profile)?;
            } else {
                let bytes = logits(&big)?;
                assert_eq!(sha256(&bytes), f[profile], "{key} BE logits");
            }
            converted += 1;
        }
        files += size;
    }
    assert_eq!(converted, 4);
    assert_eq!(files, 180_149_216);
    assert_eq!(values, 2_006_664);
    Ok(())
}
