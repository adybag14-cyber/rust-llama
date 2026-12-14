//! Whole-file Qwen3.5 conversion against a pinned external converter,
//! plus CPU digests from its independent native implementation.
use std::{collections::BTreeMap, fs, path::Path};
#[path = "support/gpt2.rs"]
mod gpt2;
#[allow(dead_code)]
#[path = "support/convert.rs"]
mod support;
const CASES: [&str; 3] = ["dense", "grouped", "periodic"];
const NAME: &str = "HybridProbe";
fn source(folder: &Path, case: &str) {
    fs::create_dir_all(folder).unwrap();
    let (groups, values, delta, tied, half, wrapped) = match case {
        "dense" => (2, 2, vec![true, false], true, false, true),
        "grouped" => (2, 6, vec![false, true, true, false], false, true, true),
        "periodic" => (2, 4, vec![true, false, true], true, false, false),
        _ => panic!("case"),
    };
    let layers = delta.len();
    let list = if case == "periodic" {
        String::new()
    } else {
        let kinds = delta
            .iter()
            .map(|&d| {
                if d {
                    "linear_attention"
                } else {
                    "full_attention"
                }
            })
            .collect::<Vec<_>>();
        format!(r#","layer_types":{kinds:?}"#)
    };
    let text = format!(
        r#"{{"model_type":"qwen3_5_text","hidden_size":32,"intermediate_size":64,"vocab_size":50257,"head_dim":16,"num_attention_heads":4,"num_key_value_heads":2,"rms_norm_eps":1e-6,"hidden_act":"silu","max_position_embeddings":512,"rope_parameters":{{"mrope_interleaved":true,"rope_type":"default","rope_theta":10000000,"partial_rotary_factor":0.5,"mrope_section":[2,1,1]}},"linear_num_key_heads":{groups},"linear_num_value_heads":{values},"linear_key_head_dim":16,"linear_value_head_dim":16,"linear_conv_kernel_dim":4,"num_hidden_layers":{layers},"full_attention_interval":2,"tie_word_embeddings":{tied}{list}}}"#
    );
    let config = if wrapped {
        format!(
            r#"{{"architectures":["Qwen3_5ForConditionalGeneration"],"model_type":"qwen3_5","text_config":{text}}}"#
        )
    } else {
        format!(r#"{{"architectures":["Qwen3_5ForCausalLM"],{}"#, &text[1..])
    };
    fs::write(folder.join("config.json"), config).unwrap();
    gpt2::tokenizer(folder);
    let prefix = if wrapped {
        "model.language_model."
    } else {
        "model."
    };
    let mut fields = BTreeMap::new();
    let mut add =
        |name: String, shape: &[usize]| assert!(fields.insert(name, shape.to_vec()).is_none());
    add(format!("{prefix}embed_tokens.weight"), &[50257, 32]);
    add(format!("{prefix}norm.weight"), &[32]);
    if !tied {
        add("lm_head.weight".into(), &[50257, 32]);
    }
    if wrapped {
        add("model.visual.pos_embed.weight".into(), &[8, 32]);
        add("mtp.layers.0.self_attn.q_proj.weight".into(), &[128, 32]);
    }
    let channels = 16 * (2 * groups + values);
    let inner = 16 * values;
    for (i, linear) in delta.into_iter().enumerate() {
        let mut put = |key: &str, shape: &[usize]| add(format!("{prefix}layers.{i}.{key}"), shape);
        put("input_layernorm.weight", &[32]);
        put("post_attention_layernorm.weight", &[32]);
        put("mlp.gate_proj.weight", &[64, 32]);
        put("mlp.up_proj.weight", &[64, 32]);
        put("mlp.down_proj.weight", &[32, 64]);
        if linear {
            put("linear_attn.A_log", &[values]);
            put("linear_attn.dt_bias", &[values]);
            put("linear_attn.conv1d.weight", &[channels, 1, 4]);
            put("linear_attn.in_proj_qkv.weight", &[channels, 32]);
            put("linear_attn.in_proj_z.weight", &[inner, 32]);
            put("linear_attn.in_proj_a.weight", &[values, 32]);
            put("linear_attn.in_proj_b.weight", &[values, 32]);
            put("linear_attn.norm.weight", &[16]);
            put("linear_attn.out_proj.weight", &[32, inner]);
        } else {
            put("self_attn.q_proj.weight", &[128, 32]);
            put("self_attn.k_proj.weight", &[32, 32]);
            put("self_attn.v_proj.weight", &[32, 32]);
            put("self_attn.o_proj.weight", &[32, 64]);
            put("self_attn.q_norm.weight", &[16]);
            put("self_attn.k_norm.weight", &[16]);
        }
    }
    fs::write(
        folder.join("model.safetensors"),
        support::encode(fields, half),
    )
    .unwrap();
}

use llama_conformance::digest::sha256;
use llama_convert::{Conversion, Limits, Options, OutputType};
#[path = "../../inference/tests/support/ssm_profile.rs"]
mod ssm_profile;

fn convert(dir: &Path, mode: &str) -> llama_convert::Result<Conversion> {
    let options = Options {
        model_name: Some(NAME.into()),
        output_type: match mode {
            "vocab" => OutputType::F32,
            "q8" => OutputType::Q8_0,
            _ => OutputType::parse(mode).unwrap(),
        },
        vocab_only: mode == "vocab",
        ..Default::default()
    };
    Conversion::prepare_without_mtp(dir, options, Limits::default())
}
#[test]
fn whole_files_and_cpu_outputs() {
    use llama_gguf::{GgufSet, ShardLimits};
    use llama_inference::{LoadOptions, Model};
    use llama_model_runtime::{BatchToken, Context, ContextOptions};
    let tmp = support::Scratch::new();
    let tokens = [1, 4, 5, 11, 3, 7, 4, 15]
        .into_iter()
        .enumerate()
        .map(|(i, id)| BatchToken::token(0, i, id))
        .collect::<Vec<_>>();
    let host = ssm_profile::host();
    let table = include_str!("../../../fixtures/inference/qwen35-convert/reference.tsv");
    let cpu = include_str!("../../../fixtures/inference/qwen35-convert/cpu.tsv");
    for case in CASES {
        let path = tmp.0.join(case).join(NAME);
        source(&path, case);
        for mode in ["vocab", "f32", "f16", "bf16", "q8"] {
            let output = convert(&path, mode).unwrap();
            let mut raw = Vec::new();
            output.write_to(&mut raw).unwrap();
            let key = format!("{case}\t{mode}\t{}\t{}", raw.len(), sha256(&raw));
            assert_eq!(table.lines().filter(|&l| l == key).count(), 1, "{key}");
            if mode == "vocab" {
                continue;
            }
            let files = GgufSet::from_bytes(raw, ShardLimits::default()).unwrap();
            let model = Model::load_from_gguf(
                files,
                &LoadOptions {
                    context_length: 512,
                    ..Default::default()
                },
            )
            .unwrap();
            let mut context =
                Context::new(model.runtime_model().unwrap(), ContextOptions::default()).unwrap();
            let rows = context.decode_batch(&tokens).unwrap();
            let values = rows
                .iter()
                .flat_map(|r| r.logits.as_ref().unwrap())
                .chain(rows.iter().flat_map(|r| r.embedding.as_ref().unwrap()));
            let bytes = values
                .flat_map(|x| {
                    assert!(x.is_finite());
                    x.to_le_bytes()
                })
                .collect::<Vec<_>>();
            assert_eq!(bytes.len(), 4 * 8 * (50257 + 32));
            if let Some(host) = host {
                let key = format!("{case}\t{mode}\t{host}\t{}", sha256(&bytes));
                assert_eq!(cpu.lines().filter(|&l| l == key).count(), 1, "{key}");
            }
        }
    }
}
#[test]
fn source_policy_and_inconsistent_geometry_fail_before_writing() {
    let tmp = support::Scratch::new();
    let path = tmp.0.join(NAME);
    source(&path, "dense");
    assert!(Conversion::prepare(&path, Options::default(), Limits::default()).is_err());
    assert!(
        Conversion::prepare_without_mtp(
            &path,
            Options {
                fuse_qkv: true,
                ..Default::default()
            },
            Limits::default()
        )
        .is_err()
    );
    let config = path.join("config.json");
    let original = fs::read_to_string(&config).unwrap();
    for (from, to) in [
        (
            "\"linear_num_value_heads\":2",
            "\"linear_num_value_heads\":3",
        ),
        ("\"linear_num_key_heads\":2", "\"linear_num_key_heads\":0"),
        (
            "\"linear_value_head_dim\":16",
            "\"linear_value_head_dim\":8",
        ),
        (
            "\"tie_word_embeddings\":true",
            "\"tie_word_embeddings\":false",
        ),
        ("\"head_dim\":16", "\"head_dim\":17"),
        ("\"linear_attention\"", "\"full_attention\""),
        ("\"linear_attention\"", "\"unknown\""),
        ("\"mrope_interleaved\":true", "\"mrope_interleaved\":false"),
        ("[2,1,1]", "[0,1,1]"),
        (
            "\"full_attention_interval\":2",
            "\"full_attention_interval\":0",
        ),
        ("\"hidden_size\":32", "\"hidden_size\":4294967295"),
    ] {
        assert!(original.contains(from));
        fs::write(&config, original.replace(from, to)).unwrap();
        assert!(convert(&path, "f16").is_err(), "{from} -> {to}");
    }
    fs::write(&config, original).unwrap();
    let file = path.join("model.safetensors");
    let tensors = fs::read(&file).unwrap();
    // A normalized duplicate or an absent half must not be treated as a
    // legitimate base model plus an omitted MTP branch.
    for (name, rename) in [
        ("in_proj_a.weight", "in_proj_b.weight"),
        ("in_proj_qkv.weight", "in_proj_bad.weight"),
        (
            "model.language_model.layers.0.linear_attn.in_proj_z.weight",
            "model.visual.",
        ),
    ] {
        let at = tensors
            .windows(name.len())
            .position(|v| v == name.as_bytes())
            .unwrap();
        let mut bad = tensors.clone();
        assert!(rename.len() <= name.len());
        bad[at..at + rename.len()].copy_from_slice(rename.as_bytes());
        fs::write(&file, bad).unwrap();
        assert!(convert(&path, "f16").is_err(), "{name}");
    }
}

#[test]
#[ignore = "requires pinned public HF Qwen3.5-0.8B weights and sidecars (docs/QWEN35.md)"]
fn published_qwen35() {
    use llama_conformance::digest::{Sha256, hash_reader, hex};
    use std::{fs::File, io, path::PathBuf};
    #[derive(Default)]
    struct StreamHash(u64, Sha256);
    impl io::Write for StreamHash {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.0 += bytes.len() as u64;
            self.1.update(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let dir = PathBuf::from(std::env::var_os("LLAMA_TEST_QWEN35_HF").expect("see docs/QWEN35.md"));
    assert_eq!(dir.file_name().unwrap(), "Qwen3.5-0.8B");
    let source = File::open(dir.join("model.safetensors-00001-of-00001.safetensors")).unwrap();
    assert_eq!(
        hash_reader(source).unwrap(),
        (
            1746942600,
            "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696".into()
        )
    );
    for (vocab_only, bytes, digest) in [
        (
            true,
            10942908,
            "848675bba3dccd0d163a749c493903f8c087791a2a3b2e7d20c147ee776bccff",
        ),
        (
            false,
            1516742752,
            "2ed47c38825fa519143e69f698ce2d0ff4d7d01eb0f03bf92c9da368308ce947",
        ),
    ] {
        let options = Options {
            vocab_only,
            output_type: OutputType::F16,
            ..Default::default()
        };
        let limits = Limits {
            max_working_bytes: 128 * 1024 * 1024,
            ..Default::default()
        };
        let c = Conversion::prepare_without_mtp(&dir, options, limits).unwrap();
        let mut out = StreamHash::default();
        c.write_to(&mut out).unwrap();
        assert_eq!(c.summary().tensors, if vocab_only { 0 } else { 284 });
        assert_eq!(c.summary().bytes, bytes);
        assert_eq!(out.0, bytes);
        assert_eq!(hex(&out.1.finish()), digest);
    }
}

#[test]
fn cli_streams_large_embeddings_under_a_small_limit() {
    use std::process::Command;
    let tmp = support::Scratch::new();
    let path = tmp.0.join(NAME);
    source(&path, "dense");
    let dest = tmp.0.join("result.gguf");
    let run = |flags: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_convert-hf-to-gguf"))
            .arg(&path)
            .args([
                "--outtype",
                "q8_0",
                "--model-name",
                NAME,
                "--max-working-mib",
                "2",
                "--outfile",
            ])
            .arg(&dest)
            .args(flags)
            .output()
            .unwrap()
    };
    let denied = run(&[]);
    assert!(!denied.status.success() && !dest.exists());
    assert!(String::from_utf8_lossy(&denied.stderr).contains("--no-mtp"));
    let converted = run(&["--no-mtp"]);
    assert!(
        converted.status.success(),
        "{}",
        String::from_utf8_lossy(&converted.stderr)
    );
    let bytes = fs::read(&dest).unwrap();
    let expected = format!("dense\tq8\t{}\t{}", bytes.len(), sha256(&bytes));
    assert!(
        include_str!("../../../fixtures/inference/qwen35-convert/reference.tsv")
            .lines()
            .any(|r| r == expected)
    );
}
