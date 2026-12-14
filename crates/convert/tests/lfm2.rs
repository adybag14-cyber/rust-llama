//! Byte-identical LFM2 HF conversion and independent decoder captures.
use std::{collections::BTreeMap, fs, path::Path};
#[path = "support/gpt2.rs"]
mod gpt2;
#[allow(dead_code)]
#[path = "support/convert.rs"]
mod support;
const CASES: [&str; 3] = ["indexes", "types", "untied"];
const NAME: &str = "LiquidProbe";
fn source(folder: &Path, case: &str) {
    fs::create_dir_all(folder).unwrap();
    let (schedule, kernel, full, half, tied, source, adjust, ffn, heads, groups) = match case {
        "indexes" => (
            r#""full_attn_idxs":[1]"#,
            3,
            vec![false, true],
            false,
            true,
            83,
            true,
            64,
            4,
            2,
        ),
        "types" => (
            r#""layer_types":["full_attention","conv","conv","full_attention"]"#,
            4,
            vec![true, false, false, true],
            true,
            true,
            64,
            false,
            64,
            8,
            2,
        ),
        "untied" => (
            r#""layer_types":["conv","conv","full_attention"]"#,
            2,
            vec![false, false, true],
            false,
            false,
            128,
            true,
            96,
            4,
            1,
        ),
        _ => panic!("wrong synthetic schedule"),
    };
    let layers = full.len();
    let config = format!(
        r#"{{"architectures":["Lfm2ForCausalLM"],"model_type":"lfm2","hidden_size":32,"block_ff_dim":{source},"block_ffn_dim_multiplier":1.0,"block_auto_adjust_ff_dim":{adjust},"block_multiple_of":32,"num_hidden_layers":{layers},"num_attention_heads":{heads},"num_key_value_heads":{groups},"vocab_size":50257,"max_position_embeddings":512,"conv_L_cache":{kernel},"norm_eps":1e-5,"rope_theta":1000000,"conv_bias":false,"tie_word_embeddings":{tied},{schedule}}}"#
    );
    fs::write(folder.join("config.json"), config).unwrap();
    gpt2::tokenizer(folder);
    let mut fields = BTreeMap::new();
    let mut add =
        |name: String, shape: &[usize]| assert!(fields.insert(name, shape.to_vec()).is_none());
    add("model.embed_tokens.weight".into(), &[50257, 32]);
    add("model.embedding_norm.weight".into(), &[32]);
    if !tied {
        add("lm_head.weight".into(), &[50257, 32]);
    }
    for (i, attention) in full.into_iter().enumerate() {
        let mut put =
            |name: &str, dim: &[usize]| add(format!("model.layers.{i}.{name}.weight"), dim);
        put("operator_norm", &[32]);
        put("ffn_norm", &[32]);
        put("feed_forward.w1", &[ffn, 32]);
        put("feed_forward.w2", &[32, ffn]);
        put("feed_forward.w3", &[ffn, 32]);
        if attention {
            let d = 32 / heads;
            put("self_attn.q_proj", &[32, 32]);
            put("self_attn.k_proj", &[groups * d, 32]);
            put("self_attn.v_proj", &[groups * d, 32]);
            put("self_attn.out_proj", &[32, 32]);
            put("self_attn.q_layernorm", &[d]);
            put("self_attn.k_layernorm", &[d]);
        } else {
            put("conv.in_proj", &[96, 32]);
            put("conv.conv", &[32, 1, kernel]);
            put("conv.out_proj", &[32, 32]);
        }
    }
    fs::write(
        folder.join("model.safetensors"),
        support::encode(fields, half),
    )
    .unwrap();
}
use llama_convert::{Conversion, Limits, Options, OutputType};
#[path = "support/hybrid.rs"]
mod hybrid;
use hybrid::StreamHash;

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
    Conversion::prepare(dir, options, Limits::default())
}
#[test]
fn whole_files_and_cpu_outputs() {
    hybrid::check(
        &CASES,
        NAME,
        source,
        convert,
        include_str!("../../../fixtures/inference/lfm2-convert/reference.tsv"),
        include_str!("../../../fixtures/inference/lfm2-convert/cpu.tsv"),
    );
}

#[test]
fn rejects_invalid_lfm_geometry_before_emission() {
    let tmp = support::Scratch::new();
    let path = tmp.0.join(NAME);
    source(&path, "indexes");
    assert!(
        Conversion::prepare(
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
        ("[1]", "[0]"),
        ("[1]", "[1,1]"),
        ("[1]", "[2]"),
        ("[1]", "[4294967295]"),
        ("[1]", "[]"),
        ("\"conv_L_cache\":3", "\"conv_L_cache\":1"),
        ("\"conv_bias\":false", "\"conv_bias\":true"),
        ("\"num_attention_heads\":4", "\"num_attention_heads\":0"),
        ("\"num_key_value_heads\":2", "\"num_key_value_heads\":3"),
        ("\"block_multiple_of\":32", "\"block_multiple_of\":0"),
        (
            "\"block_ffn_dim_multiplier\":1.0",
            "\"block_ffn_dim_multiplier\":1.0e120",
        ),
        ("\"block_ff_dim\":83", "\"block_ff_dim\":4294967295"),
        (
            "\"tie_word_embeddings\":true",
            "\"tie_word_embeddings\":false",
        ),
        ("\"norm_eps\":1e-5", "\"norm_eps\":0"),
    ] {
        let changed = original.replace(from, to);
        assert_ne!(original, changed);
        fs::write(&config, changed).unwrap();
        assert!(convert(&path, "f16").is_err(), "{to}");
    }
    source(&path, "types");
    let types = fs::read_to_string(&config).unwrap();
    for bad in ["unknown", "full_attention"] {
        fs::write(&config, types.replace("conv\"", &format!("{bad}\""))).unwrap();
        assert!(convert(&path, "f16").is_err());
    }
}
#[test]
#[ignore = "requires pinned public HF LFM2-350M weights and sidecars (docs/LFM2.md)"]
fn published_lfm2() {
    use llama_conformance::digest::{hash_reader, hex};
    use std::{fs::File, path::PathBuf};
    let dir = PathBuf::from(std::env::var_os("LLAMA_TEST_LFM2_HF").expect("see docs/LFM2.md"));
    assert_eq!(dir.file_name().unwrap(), "LFM2-350M");
    let source = File::open(dir.join("model.safetensors")).unwrap();
    assert_eq!(
        hash_reader(source).unwrap(),
        (
            708984464,
            "387638dc889ff1a1395c3c2ab9605211e4c7e16f2d375361dd4e423b909a254e".into()
        )
    );
    for (vocab_only, bytes, digest) in [
        (
            true,
            2377742,
            "2b52321b1723861f570cf38367023c41219ac3aa43800af18c75657d287f7c6a",
        ),
        (
            false,
            711485216,
            "97922fd6d8c2a630d48b6ebbb36dcfc3299283a76ebfa92e2f54c22775acfdb3",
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
        let c = Conversion::prepare(&dir, options, limits).unwrap();
        let mut out = StreamHash::default();
        c.write_to(&mut out).unwrap();
        assert_eq!(c.summary().tensors, if vocab_only { 0 } else { 148 });
        assert_eq!(c.summary().bytes, bytes);
        assert_eq!(out.0, bytes);
        assert_eq!(hex(&out.1.finish()), digest);
    }
}
