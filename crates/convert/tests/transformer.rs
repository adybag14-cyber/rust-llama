//! Synthetic dense checkpoint conversions, independently hashed by the pinned upstream writer.
use std::{collections::BTreeMap, fs, path::Path};
use support::encode;
#[path = "support/gpt2.rs"]
mod gpt2;
#[path = "support/spm.rs"]
mod spm;
#[path = "support/convert.rs"]
mod support;

const CASES: [&str; 12] = [
    "phi2",
    "phi3",
    "phi3-long",
    "phi3-spm",
    "starcoder2",
    "stablelm",
    "stablelm-qk",
    "olmo",
    "olmo2",
    "olmo3",
    "exaone",
    "smollm3",
];

fn source(folder: &Path, case: &str) {
    fs::create_dir_all(folder).unwrap();
    let (arch, mtype, extra) = match case {
        "phi2" => (
            "PhiForCausalLM",
            "phi",
            r#""layer_norm_eps":0.00001,"partial_rotary_factor":0.5"#,
        ),
        "phi3" | "phi3-long" | "phi3-spm" => (
            "Phi3ForCausalLM",
            "phi3",
            r#""rms_norm_eps":0.00001,"original_max_position_embeddings":128,"sliding_window":64"#,
        ),
        "starcoder2" => (
            "Starcoder2ForCausalLM",
            "starcoder2",
            r#""norm_epsilon":0.00001,"sliding_window":64"#,
        ),
        "stablelm" | "stablelm-qk" => (
            "StableLmForCausalLM",
            "stablelm",
            r#""layer_norm_eps":0.00001,"partial_rotary_factor":0.5,"use_parallel_residual":false"#,
        ),
        "olmo" => ("OlmoForCausalLM", "olmo", r#""clip_qkv":0.25"#),
        "olmo2" => ("Olmo2ForCausalLM", "olmo2", r#""rms_norm_eps":0.00001"#),
        "olmo3" => (
            "Olmo3ForCausalLM",
            "olmo3",
            r#""rms_norm_eps":0.00001,"sliding_window":48,"layer_types":["full_attention","sliding_attention"]"#,
        ),
        "exaone" => (
            "ExaoneForCausalLM",
            "exaone",
            r#""layer_norm_epsilon":0.00001,"activation_function":"silu""#,
        ),
        "smollm3" => ("SmolLM3ForCausalLM", "smollm3", r#""rms_norm_eps":0.00001"#),
        _ => panic!(),
    };
    let ln = matches!(mtype, "phi" | "starcoder2" | "stablelm");
    let dense = matches!(mtype, "phi" | "starcoder2");
    let post = matches!(mtype, "olmo2" | "olmo3");
    let kv = if mtype == "phi" { 4 } else { 2 };
    let ff = if mtype == "phi" { 128 } else { 64 };
    let context = if case == "phi3-long" { 512 } else { 128 };
    let rope = match case {
        "phi3-long" => {
            r#"{"rope_type":"longrope","rope_theta":10000.0,"original_max_position_embeddings":128,"long_factor":[1.0,2.0,3.0,4.0],"short_factor":[1.0,1.125,1.25,1.5]}"#
        }
        "phi3" | "phi3-spm" => {
            r#"{"rope_type":"default","rope_theta":10000.0,"original_max_position_embeddings":128}"#
        }
        "phi2" | "stablelm" | "stablelm-qk" => {
            r#"{"rope_type":"default","rope_theta":10000.0,"partial_rotary_factor":0.5}"#
        }
        _ => r#"{"rope_type":"default","rope_theta":10000.0}"#,
    };
    let json = format!(
        r#"{{"architectures":["{arch}"],"model_type":"{mtype}","num_hidden_layers":2,"hidden_size":32,"intermediate_size":{ff},"num_attention_heads":4,"num_key_value_heads":{kv},"max_position_embeddings":{context},"rope_parameters":{rope},"rope_theta":10000.0,"vocab_size":50257,"bos_token_id":50256,"eos_token_id":50256,"tie_word_embeddings":false,{extra}}}"#
    );
    let vocab = if matches!(case, "smollm3" | "phi3-spm") {
        128
    } else {
        50257
    };
    if vocab == 128 {
        let json=json.replace(r#""vocab_size":50257,"bos_token_id":50256,"eos_token_id":50256"#,r#""vocab_size":128,"bos_token_id":2,"eos_token_id":1,"pad_token_id":0,"unk_token_id":3"#);
        fs::write(folder.join("config.json"), json).unwrap();
        fs::write(folder.join("tokenizer.model"), spm::vocabulary(true)).unwrap();
        if case == "phi3-spm" {
            fs::write(
                folder.join("added_tokens.json"),
                r#"{"legacy":119,"overwritten":120,"outside":128}"#,
            )
            .unwrap();
            fs::write(
                folder.join("tokenizer_config.json"),
                r#"{"tokenizer_class":"LlamaTokenizer","added_tokens_decoder":{
                "120":{"content":"\u2581keep","special":false},
                "121":{"content":"<|not-control|>","special":false},
                "122":{"content":"old-control","special":true},
                "123":{"content":"stays-control","special":true}
            }}"#,
            )
            .unwrap();
            fs::write(
                folder.join("tokenizer.json"),
                r#"{"added_tokens":[
                {"id":122,"content":"\u2581final","special":false},
                {"id":124,"content":"<|stop|>","special":true}]}"#,
            )
            .unwrap();
        }
    } else {
        fs::write(folder.join("config.json"), json).unwrap();
        gpt2::tokenizer(folder);
    }
    let mut entries = BTreeMap::new();
    let mut push = |key: &str, shape: &[usize], bias: bool| {
        entries.insert(format!("{key}.weight"), shape.to_vec());
        if bias {
            entries.insert(format!("{key}.bias"), vec![shape[0]]);
        }
    };
    push("model.embed_tokens", &[vocab, 32], false);
    if mtype != "olmo" {
        push(
            if mtype == "phi" {
                "model.final_layernorm"
            } else {
                "model.norm"
            },
            &[32],
            ln,
        );
    }
    push("lm_head", &[vocab, 32], mtype == "phi");
    for i in 0..2 {
        let mut block = |key: &str, shape: &[usize], bias: bool| {
            push(&format!("model.layers.{i}.{key}"), shape, bias)
        };
        if mtype != "olmo" {
            if post {
                block("post_attention_layernorm", &[32], false);
                block("post_feedforward_layernorm", &[32], false);
                block("self_attn.q_norm", &[32], false);
                block("self_attn.k_norm", &[8 * kv], false);
            } else {
                block("input_layernorm", &[32], ln);
                if mtype != "phi" {
                    block("post_attention_layernorm", &[32], ln);
                }
            }
        }
        if case == "stablelm-qk" {
            for (name, count) in [("q", 4), ("k", kv)] {
                for head in 0..count {
                    block(
                        &format!("self_attn.{name}_layernorm.norms.{head}"),
                        &[8],
                        false,
                    );
                }
            }
        }
        if mtype == "phi3" {
            block("self_attn.qkv_proj", &[32 + 16 * kv, 32], false);
        } else {
            block("self_attn.q_proj", &[32, 32], dense);
            block("self_attn.k_proj", &[kv * 8, 32], dense);
            block("self_attn.v_proj", &[kv * 8, 32], dense);
        }
        block(
            if mtype == "phi" {
                "self_attn.dense"
            } else {
                "self_attn.o_proj"
            },
            &[32, 32],
            dense,
        );
        if dense {
            let (up, down) = if mtype == "phi" {
                ("mlp.fc1", "mlp.fc2")
            } else {
                ("mlp.c_fc", "mlp.c_proj")
            };
            block(up, &[ff, 32], true);
            block(down, &[32, ff], true);
        } else {
            if mtype == "phi3" {
                block("mlp.gate_up_proj", &[2 * ff, 32], false);
            } else {
                block("mlp.gate_proj", &[ff, 32], false);
                block("mlp.up_proj", &[ff, 32], false);
            }
            block("mlp.down_proj", &[32, ff], false);
        }
    }
    let half = matches!(case, "phi3" | "olmo3" | "stablelm-qk" | "smollm3");
    fs::write(folder.join("model.safetensors"), encode(entries, half)).unwrap();
}

#[test]
fn complete_dense_decoder_files() {
    support::complete(
        include_str!("../../../fixtures/inference/transformer-convert/reference.tsv"),
        "DecoderProbe",
        &CASES,
        source,
    );
}

#[test]
fn rejects_invalid_decoder_metadata() {
    use llama_convert::{Conversion, Limits, Options};
    for (case, values) in [
        (
            "phi3-long",
            &[
                ("[1.0,2.0,3.0,4.0]", "[1.0,2.0,3.0]"),
                ("[1.0,1.125,1.25,1.5]", "[0.0,1.125,1.25,1.5]"),
                (r#""short_factor""#, r#""another_key""#),
                (r#""longrope""#, r#""unknown""#),
                (
                    r#""original_max_position_embeddings":128"#,
                    r#""original_max_position_embeddings":0"#,
                ),
            ][..],
        ),
        (
            "olmo3",
            &[
                (
                    r#"["full_attention","sliding_attention"]"#,
                    r#"["sliding_attention"]"#,
                ),
                ("full_attention", "some_other_attention"),
            ][..],
        ),
        ("phi2", &[("0.5", "0.375")][..]),
        ("exaone", &[("silu", "gelu")][..]),
    ] {
        let tmp = support::Scratch::new();
        let folder = tmp.0.join("DecoderProbe");
        source(&folder, case);
        let path = folder.join("config.json");
        let config = fs::read_to_string(&path).unwrap();
        for &(from, to) in values {
            let changed = config.replace(from, to);
            assert_ne!(config, changed);
            fs::write(&path, changed).unwrap();
            assert!(
                Conversion::prepare(&folder, Options::default(), Limits::default()).is_err(),
                "{case}/{to}"
            );
        }
    }
}

#[test]
fn stablelm_must_own_complete_per_head_norm_groups() {
    use llama_convert::{Conversion, Limits, Options};
    let tmp = support::Scratch::new();
    let folder = tmp.0.join("DecoderProbe");
    source(&folder, "stablelm-qk");
    for (head, dim) in [(0, 8), (4, 8), (0, 4)] {
        let name = format!("model.layers.1.self_attn.q_layernorm.norms.{head}.weight");
        let data = encode(BTreeMap::from([(name, vec![dim])]), false);
        fs::write(folder.join("model.safetensors"), data).unwrap();
        assert!(Conversion::prepare(&folder, Options::default(), Limits::default()).is_err());
    }
}

#[test]
fn phi3_tokenizer_source_and_overlay_bounds() {
    use llama_convert::{Conversion, Limits, Options};
    for (file, contents) in [
        ("tokenizer_config.json", r#"{}"#),
        (
            "tokenizer_config.json",
            r#"{"tokenizer_class":"LlamaTokenizer","added_tokens_decoder":{"128":{"content":"bad"}}}"#,
        ),
        (
            "tokenizer.json",
            r#"{"added_tokens":[{"id":128,"content":"bad"}]}"#,
        ),
        (
            "tokenizer.json",
            r#"{"added_tokens":[{"id":-129,"content":"bad"}]}"#,
        ),
        ("tokenizer.json", r#"{"added_tokens":[{"id":4}]}"#),
        ("tokenizer.json", r#"{"added_tokens":{}}"#),
        ("tokenizer.model", ""),
    ] {
        let tmp = support::Scratch::new();
        let folder = tmp.0.join("DecoderProbe");
        source(&folder, "phi3-spm");
        let path = folder.join(file);
        if contents.is_empty() {
            fs::remove_file(&path).unwrap();
        } else {
            fs::write(&path, contents).unwrap();
        }
        assert!(
            Conversion::prepare(&folder, Options::default(), Limits::default()).is_err(),
            "{file}: {contents}"
        );
    }
}
