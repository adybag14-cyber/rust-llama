//! Full-file oracle checks plus round-trips into the real Rust decoder.
use std::{collections::BTreeMap, fs, path::Path};
#[path = "support/spm.rs"]
mod spm;
#[expect(
    dead_code,
    reason = "this capture uses complete_with, not the file-only complete helper"
)]
#[path = "support/convert.rs"]
mod support;

const CASES: [&str; 3] = ["defaults", "wrapped", "state"];
const NAME: &str = "Mamba2Probe";

fn source(folder: &Path, case: &str) {
    fs::create_dir_all(folder).unwrap();
    let (config, width, inner, heads, groups, state, kernel, half, head) = match case {
        "defaults" => (
            r#"{"architectures":["Mamba2ForCausalLM"],"model_type":"mamba2","hidden_size":32,"num_hidden_layers":2,"vocab_size":113}"#,
            32,
            64,
            1,
            1,
            128,
            4,
            false,
            true,
        ),
        "wrapped" => (
            r#"{"architectures":["Mamba2ForCausalLM"],"llm_config":{"dim":32,"num_hidden_layers":2,"vocab_size":125,"mamba_expand":3,"mamba_d_ssm":96,"mamba_d_head":8,"n_groups":4,"state_size":6,"conv_kernel":4,"rms_norm_eps":0.000001}}"#,
            32,
            96,
            12,
            4,
            6,
            4,
            true,
            false,
        ),
        "state" => (
            r#"{"ssm_cfg":{"layer":"Mamba2"},"d_model":32,"n_layer":2,"vocab_size":125,"d_intermediate":0,"attn_layer_idx":[],"d_state":8,"n_groups":2,"head_dim":8,"d_conv":3,"pad_vocab_size_multiple":8}"#,
            32,
            64,
            8,
            2,
            8,
            3,
            true,
            true,
        ),
        _ => panic!("unknown input"),
    };
    fs::write(folder.join("config.json"), config).unwrap();
    fs::write(folder.join("tokenizer.model"), spm::vocabulary(true)).unwrap();
    let prefix = if case == "wrapped" { "model." } else { "" };
    let name = if case == "defaults" {
        "embeddings"
    } else {
        "embedding"
    };
    let channels = inner + 2 * groups * state;
    let mut fields = BTreeMap::from([
        (format!("{prefix}backbone.{name}.weight"), vec![128, width]),
        (format!("{prefix}backbone.norm_f.weight"), vec![width]),
    ]);
    if head {
        fields.insert(format!("{prefix}lm_head.weight"), vec![128, width]);
    }
    for i in 0..2 {
        for (key, shape) in [
            ("norm.weight", vec![width]),
            (
                "mixer.in_proj.weight",
                vec![inner + channels + heads, width],
            ),
            ("mixer.conv1d.weight", vec![channels, 1, kernel]),
            ("mixer.conv1d.bias", vec![channels]),
            ("mixer.dt_bias", vec![heads]),
            ("mixer.A_log", vec![heads]),
            ("mixer.D", vec![heads]),
            ("mixer.norm.weight", vec![inner]),
            ("mixer.out_proj.weight", vec![width, inner]),
        ] {
            fields.insert(format!("{prefix}backbone.layers.{i}.{key}"), shape);
        }
    }
    let mut payload = support::encode(fields.clone(), half);
    let start = 8 + u64::from_le_bytes(payload[..8].try_into().unwrap()) as usize;
    let mut pos = start;
    for (name, shape) in fields {
        let size = shape.iter().product::<usize>() * if half { 2 } else { 4 };
        if name.ends_with(".A_log") && !half {
            // Exact exp(0) avoids assuming a particular vector math library.
            payload[pos..pos + size].fill(0);
        }
        if case == "state" && name == "lm_head.weight" {
            // Mamba-2 keeps a supplied head even if equal to the embedding.
            payload.copy_within(start..start + size, pos);
        }
        pos += size;
    }
    assert_eq!(pos, payload.len());
    fs::write(folder.join("model.safetensors"), payload).unwrap();
}

use llama_convert::{Conversion, Limits, Options};
#[path = "../../inference/tests/support/ssm_profile.rs"]
mod ssm_profile;

#[test]
fn complete_checkpoints_match_the_files_and_original_cpu() {
    use llama_conformance::digest::sha256;
    use llama_gguf::{GgufSet, ShardLimits};
    use llama_inference::{LoadOptions, Model, SsmMath};
    use llama_model_runtime::{BatchToken, Context, ContextOptions};

    let mut decoded = 0;
    support::complete_with(
        include_str!("../../../fixtures/inference/mamba2-convert/reference.tsv"),
        NAME,
        &CASES,
        source,
        |case, mode, raw| {
            if mode == "vocab" {
                return;
            }
            let files = GgufSet::from_bytes(raw.to_vec(), ShardLimits::default()).unwrap();
            let mut model = Model::load_from_gguf(
                files,
                &LoadOptions {
                    context_length: 512,
                    ..Default::default()
                },
            )
            .unwrap();
            let tokens = [1, 4, 5, 11, 3, 7, 4, 15]
                .into_iter()
                .enumerate()
                .map(|(i, id)| BatchToken::token(0, i, id))
                .collect::<Vec<_>>();
            let host = ssm_profile::host();
            for (profile, math) in [("frozen", SsmMath::Frozen), ("log1p", SsmMath::Log1p)] {
                model.set_ssm_math(math).unwrap();
                let mut c = Context::new(model.runtime_model().unwrap(), ContextOptions::default())
                    .unwrap();
                let rows = c.decode_batch(&tokens).unwrap();
                let values = rows
                    .iter()
                    .flat_map(|r| r.logits.as_ref().unwrap())
                    .chain(rows.iter().flat_map(|r| r.embedding.as_ref().unwrap()));
                let words = values
                    .flat_map(|x| {
                        assert!(x.is_finite());
                        x.to_le_bytes()
                    })
                    .collect::<Vec<_>>();
                assert_eq!(words.len(), 4 * 8 * (128 + 32));
                if let Some(host) = host {
                    let key = format!("{case}\t{mode}\t{host}\t{profile}\t");
                    let mut found =
                        include_str!("../../../fixtures/inference/mamba2-convert/cpu.tsv")
                            .lines()
                            .filter_map(|r| r.strip_prefix(&key));
                    assert_eq!(sha256(&words), found.next().unwrap(), "{key}");
                    assert!(found.next().is_none());
                }
                decoded += 1;
            }
        },
    );
    assert_eq!(decoded, 30);
}

#[test]
fn inconsistent_checkpoint_is_rejected_before_output() {
    let tmp = support::Scratch::new();
    let path = tmp.0.join(NAME);
    source(&path, "state");
    let file = path.join("config.json");
    let original = fs::read_to_string(&file).unwrap();
    let rejects =
        || assert!(Conversion::prepare(&path, Options::default(), Limits::default()).is_err());
    for (before, after) in [
        (r#""head_dim":8"#, r#""head_dim":7"#),
        (r#""head_dim":8"#, r#""head_dim":4"#),
        (r#""n_groups":2"#, r#""n_groups":3"#),
        (r#""n_groups":2"#, r#""n_groups":0"#),
        (r#""n_layer":2"#, r#""n_layer":3"#),
        (r#""d_state":8"#, r#""d_state":4294967295"#),
        (r#""d_model":32"#, r#""d_model":4294967295"#),
        (r#""d_model":32"#, r#""d_model":32,"num_heads":4"#),
        (r#""d_model":32"#, r#""d_model":32,"rms_norm":false"#),
        (r#""d_model":32"#, r#""d_model":32,"use_bias":true"#),
        (r#""d_model":32"#, r#""d_model":32,"use_conv_bias":false"#),
        (r#""d_model":32"#, r#""d_model":32,"hidden_act":"relu""#),
        (r#""attn_layer_idx":[]"#, r#""attn_layer_idx":[0]"#),
        (r#""d_intermediate":0"#, r#""d_intermediate":64"#),
        (r#""layer":"Mamba2""#, r#""layer":"Mamba2","d_state":32"#),
        (r#""vocab_size":125"#, r#""vocab_size":113"#),
    ] {
        assert!(original.contains(before));
        fs::write(&file, original.replace(before, after)).unwrap();
        rejects();
    }
    fs::write(&file, original).unwrap();
    // Neither a missing tokenizer nor an arbitrary local file enables
    // the packaged NeoX vocabulary path.
    fs::rename(
        path.join("tokenizer.model"),
        path.join("tokenizer.model.v3"),
    )
    .unwrap();
    rejects();
    fs::remove_file(path.join("tokenizer.model.v3")).unwrap();
    rejects();
    fs::write(path.join("ggml-vocab-gpt-neox.gguf"), b"not a vocabulary").unwrap();
    rejects();
}

#[test]
#[ignore = "requires local pinned Mamba-2 Safetensors and NeoX vocabulary, see docs/MAMBA2.md"]
fn published_mamba2_weights() {
    use llama_conformance::digest::hash_reader;
    use llama_convert::OutputType;
    use std::{fs::File, path::PathBuf};
    let path = PathBuf::from(std::env::var_os("LLAMA_TEST_MAMBA2_HF").expect("see docs/MAMBA2.md"));
    assert_eq!(path.file_name().unwrap(), "mamba2-130m");
    for (name, sha) in [
        (
            "config.json",
            "b4ff95783684446fdaa9633244f7d2f8f9b3809a29f70f24ddb0803f344bc561",
        ),
        (
            "model.safetensors",
            "223b29b7cc482d7d313ffbc3348c33996c6eaf938be2f0d47f4656dac545ed0b",
        ),
        (
            "ggml-vocab-gpt-neox.gguf",
            "ae593a7f9b8bb174ed4f5019e41530463e4dac7aa06e42dee8aa650d2bdac53d",
        ),
    ] {
        assert_eq!(
            hash_reader(File::open(path.join(name)).unwrap()).unwrap().1,
            sha
        );
    }
    let output = Conversion::prepare(
        &path,
        Options {
            model_name: Some("mamba2-130m".into()),
            output_type: OutputType::F16,
            ..Default::default()
        },
        Limits::default(),
    )
    .unwrap();
    let tmp = support::Scratch::new();
    let out = tmp.0.join("reference-check.gguf");
    output
        .write_to(&mut File::create_new(&out).unwrap())
        .unwrap();
    let (bytes, hash) = hash_reader(File::open(out).unwrap()).unwrap();
    assert_eq!(bytes, 337548224);
    assert_eq!(
        hash,
        "fdc0953951c7b47955d35d61d32269f8789bd0a1bd6ff6bccea7d97d06ebe93a"
    );
}
