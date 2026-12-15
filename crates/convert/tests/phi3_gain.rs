//! Replay a strict subset of the original draft Phi3 conversions. This target
//! neither downloads weights nor manufactures reference outputs.
use llama_conformance::digest::sha256;
use llama_convert::{Conversion, Limits, Options, OutputType, codec::SourceProfile};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const INPUTS: &[u8] = include_bytes!("fixtures/phi3-gain/inputs.bin");
const CASES: &str = include_str!("fixtures/phi3-gain/cases.tsv");
const MODEL_NAME: &str = "Tiny phi3 Converter Fixture";

struct Work(PathBuf);
impl Drop for Work {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn materialize(input: &Path, name: &str, row: &[&str]) {
    let offset: usize = row[3].parse().unwrap();
    let len: usize = row[4].parse().unwrap();
    let data = &INPUTS[offset..offset + len];
    assert_eq!(sha256(data), row[5], "{name}");
    fs::write(input.join(name), data).unwrap();
}

#[test]
fn frozen_phi3_normalized_and_raw_scaling_use_distinct_attention_gain() {
    assert_eq!(
        sha256(INPUTS),
        "8feff1b9f6d0ea0a9ab70acd40e49932406f40300c620cee029fded73605a755"
    );
    // Normalize Git checkout line endings, not the original config bytes.
    let recipe = CASES.replace("\r\n", "\n");
    assert_eq!(
        sha256(recipe.as_bytes()),
        "256d0ca3b58f752e04184b2d90d26237f02de470f74d5a43554bc2ceb1807b48"
    );
    let rows: Vec<Vec<_>> = recipe
        .lines()
        .skip(1)
        .map(|s| s.split('\t').collect())
        .collect();
    assert_eq!(rows.len(), 14);
    let dir = std::env::temp_dir().join(format!("rl-gain-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let scratch = Work(dir);
    let mut complete = 0;
    let mut refused = 0;
    let mut bytes = 0;
    let mut cli = 0;
    for row in &rows[..11] {
        let name = row[1];
        let model = scratch.0.join(row[0]).join("model");
        fs::create_dir_all(&model).unwrap();
        materialize(&model, "config.json", row);
        for (key, shared) in [
            "model.safetensors",
            "tokenizer.model",
            "tokenizer_config.json",
        ]
        .into_iter()
        .zip(&rows[11..])
        {
            assert_eq!(shared[1], key);
            materialize(&model, key, shared);
        }
        let result = Conversion::prepare(
            &model,
            Options {
                output_type: OutputType::parse(row[2]).unwrap(),
                model_name: Some(MODEL_NAME.to_owned()),
                source_profile: Some(SourceProfile::current()),
                ..Options::default()
            },
            Limits::default(),
        )
        .and_then(|c| {
            let mut out = Vec::new();
            c.write_to(&mut out)?;
            assert_eq!(out.len() as u64, c.summary().bytes, "{name}");
            Ok(out)
        });
        if row[7] == "-" {
            use llama_convert::Error;
            let err = result.unwrap_err();
            let same_failure = matches!(
                (row[0], &err),
                ("186" | "187", Error::Unsupported("Phi rotary scaling type"))
                    | ("189", Error::Invalid("unpaired LongRoPE long factors"))
                    | (
                        "191",
                        Error::Invalid("LongRoPE requires one divisor per rotary pair")
                    )
                    | ("193", Error::Invalid("Phi divisors need rope_type"))
            );
            assert!(same_failure, "{name}: unexpected refusal: {err}");
            refused += 1;
            continue;
        }
        let output = result.unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(output.len(), row[6].parse::<usize>().unwrap(), "{name}");
        assert_eq!(sha256(&output), row[7], "{name}: complete GGUF");
        if name.ends_with("-yarn") {
            let path = model.parent().unwrap().join("output.gguf");
            let r = Command::new(env!("CARGO_BIN_EXE_convert-hf-to-gguf"))
                .args(["--outtype", row[2], "--model-name", MODEL_NAME, "--outfile"])
                .arg(&path)
                .arg(&model)
                .output()
                .unwrap();
            assert!(
                r.status.success(),
                "{name}: {}",
                String::from_utf8_lossy(&r.stderr)
            );
            assert_eq!(sha256(&fs::read(path).unwrap()), row[7], "{name}: CLI");
            cli += 1;
        }
        complete += 1;
        bytes += output.len();
    }
    assert_eq!((complete, refused, bytes, cli), (6, 5, 379_776, 2));
}
