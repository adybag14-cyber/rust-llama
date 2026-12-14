//! The standard probes use only the repository's existing GPT-2 fixture.
//! No model weights or third-party tokenizer files are fetched by tests.
use llama_conformance::digest::sha256;
use llama_convert::{Conversion, Limits, Options, OutputType};
use std::{collections::BTreeMap, fs, path::Path};
use support::{Scratch, encode};
#[path = "support/gpt2.rs"]
mod gpt2;
#[path = "support/convert.rs"]
mod support;

const CASES: [&str; 2] = ["domynedge-float", "domynedge-half"];
fn source(folder: &Path, case: &str) {
    fs::create_dir_all(folder).unwrap();
    let half = case.ends_with("-half");
    let window = if half {
        r#""window_sizes":[[-1,0],[2,0],[2,0]]"#
    } else {
        r#""sliding_window":3"#
    };
    let json = format!(
        r#"{{"architectures":["DomynEdgeForCausalLM"],"model_type":"domynedge","num_hidden_layers":3,"hidden_size":32,"intermediate_size":32,"num_attention_heads":4,"num_key_value_heads":1,"max_position_embeddings":128,"head_sizes":[16,4,4],"position_layers":["nope","rope","rope"],"rope_parameters":{{"rope_type":"default","rope_theta":10000.0}},"rms_norm_eps":0.000001,"tie_word_embeddings":true,"vocab_size":50257,"bos_token_id":50256,"eos_token_id":50256,{window}}}"#
    );
    fs::write(folder.join("config.json"), json).unwrap();
    gpt2::tokenizer(folder);
    let mut entries = BTreeMap::new();
    entries.insert("model.embed_tokens.weight".into(), vec![50257, 32]);
    entries.insert("model.norm.weight".into(), vec![32]);
    for (i, dim) in [16, 4, 4].into_iter().enumerate() {
        let mut add = |key: &str, shape: &[usize]| {
            entries.insert(format!("model.layers.{i}.{key}.weight"), shape.to_vec());
        };
        for norm in [
            "pre_attention_norm",
            "post_attention_norm",
            "pre_feedforward_norm",
            "post_feedforward_norm",
        ] {
            add(norm, &[32]);
        }
        add("attention.q_proj", &[4 * dim, 32]);
        add("attention.k_proj", &[dim, 32]);
        add("attention.v_proj", &[dim, 32]);
        add("attention.o_proj", &[32, 4 * dim]);
        add("attention.k_norm", &[dim]);
        for proj in ["gate", "up", "down"] {
            add(&format!("feedforward.{proj}_proj"), &[32, 32]);
        }
    }
    fs::write(folder.join("model.safetensors"), encode(entries, half)).unwrap();
}

#[test]
fn complete_domyn_files() {
    support::complete(
        include_str!("../../../fixtures/inference/domynedge-convert/reference.tsv"),
        "DomynProbe",
        &CASES,
        source,
    );
}

#[test]
fn reject_nonuniform_geometry_and_invalid_contexts() {
    let tmp = Scratch::new();
    let folder = tmp.0.join("DomynProbe");
    source(&folder, "domynedge-half");
    let cfg = folder.join("config.json");
    let json = fs::read_to_string(&cfg).unwrap();
    for (old, new) in [
        ("16,4,4", "16,4,8"),
        ("16,4,4", "16,4"),
        ("16,4,4", "16,3,3"),
        (r#""nope","rope""#, r#""mystery","rope""#),
        ("[2,0],[2,0]", "[2,0],[3,0]"),
        ("[2,0],[2,0]", "[2,1],[2,1]"),
    ] {
        let changed = json.replace(old, new);
        assert_ne!(changed, json);
        fs::write(&cfg, changed).unwrap();
        assert!(
            Conversion::prepare(&folder, Options::default(), Limits::default()).is_err(),
            "{new}"
        );
    }
}

#[test]
#[ignore = "requires only the three pinned Domyn Edge tokenizer/config files; no model weights"]
fn published_domyn_edge_vocabulary() {
    let root = std::path::PathBuf::from(
        std::env::var_os("LLAMA_TEST_DOMYN_EDGE_TOKENIZER").expect("see docs/DOMYN_EDGE.md"),
    );
    let tmp = Scratch::new();
    let folder = tmp.0.join("DomynProbe");
    fs::create_dir(&folder).unwrap();
    for (name, hash) in [
        (
            "config.json",
            "75b67a7dd8f987f6cd5018551acdf28d91408057404c13147544eae9a9920314",
        ),
        (
            "tokenizer_config.json",
            "5a7b1abea76179079d928e78e743f138073ff5721cf4fbd5037242cfa6e42e21",
        ),
        (
            "tokenizer.json",
            "b674b69c9a68226dc8ca2a88a161ee1fd917dafc0361c442f8ec3d4073e967d2",
        ),
    ] {
        let bytes = fs::read(root.join(name)).unwrap();
        assert_eq!(sha256(&bytes), hash, "{name}");
        fs::write(folder.join(name), bytes).unwrap();
    }
    let options = Options {
        model_name: Some("DomynProbe".into()),
        vocab_only: true,
        output_type: OutputType::F32,
        ..Default::default()
    };
    let conversion = Conversion::prepare(&folder, options, Limits::default()).unwrap();
    let mut bytes = Vec::new();
    conversion.write_to(&mut bytes).unwrap();
    assert_eq!(bytes.len(), 6998823);
    assert_eq!(
        sha256(&bytes),
        "36b2d3134d287694ad2bd9a77e119ed383c7d30c93ffa00e4eae7d8a973fc5ba"
    );
    let gguf =
        llama_gguf::Gguf::read(std::io::Cursor::new(bytes), llama_gguf::Limits::default()).unwrap();
    let tokenizer = llama_tokenizer::Tokenizer::from_metadata(&gguf.metadata).unwrap();
    assert_eq!(tokenizer.vocabulary_size(), 115272);
    let mut count = 0;
    for row in include_str!("../../../fixtures/inference/domynedge-convert/tokens.tsv")
        .lines()
        .skip(1)
    {
        let [hex, add, parse, ids]: [&str; 4] =
            row.split('\t').collect::<Vec<_>>().try_into().unwrap();
        let input = if hex == "-" {
            Vec::new()
        } else {
            hex.as_bytes()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|digits| u8::from_str_radix(std::str::from_utf8(digits).unwrap(), 16).unwrap())
                .collect()
        };
        let ids: Vec<i32> = if ids == "-" {
            Vec::new()
        } else {
            ids.split(',')
                .map(|id| id.parse::<i32>().unwrap())
                .collect()
        };
        assert_eq!(
            tokenizer
                .tokenize_bytes(&input, add == "1", parse == "1")
                .unwrap(),
            ids,
            "{row}"
        );
        count += 1;
    }
    assert_eq!(count, 64);
}
