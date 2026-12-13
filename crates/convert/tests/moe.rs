//! Full-file conversion probes. The tokenizer for the Qwen probes comes
//! from the existing pinned GPT-2 conformance fixture; no network access.
use llama_conformance::digest::sha256;
use llama_convert::{Conversion, Limits, Options, OutputType};
use std::{collections::BTreeMap, fs, path::Path};
#[path = "support/convert.rs"]
mod support;
use support::{Scratch, encode, vocabulary};

const CASES: [&str; 6] = [
    "mixtral-float",
    "mixtral-half",
    "qwen2moe-float",
    "qwen2moe-packed",
    "qwen3moe-half",
    "qwen3moe-packed",
];
fn shapes(family: &str, packed: bool, n: usize) -> BTreeMap<String, Vec<usize>> {
    let mut tensors = BTreeMap::new();
    let mut add = |name: String, shape: &[usize]| {
        assert!(tensors.insert(name, shape.to_vec()).is_none());
    };
    let vocab = if family == "mixtral" { 128 } else { 50257 };
    add("model.embed_tokens.weight".into(), &[vocab, 16]);
    add("model.norm.weight".into(), &[16]);
    if family == "qwen2moe" {
        add("lm_head.weight".into(), &[vocab, 16]);
    }
    for layer in 0..2 {
        let mut block = |name: &str, shape: &[usize]| {
            add(format!("model.layers.{layer}.{name}"), shape);
        };
        block("input_layernorm.weight", &[16]);
        block("post_attention_layernorm.weight", &[16]);
        for (attn, width) in [("q", 16), ("k", 8), ("v", 8)] {
            block(&format!("self_attn.{attn}_proj.weight"), &[width, 16]);
            if family == "qwen2moe" {
                block(&format!("self_attn.{attn}_proj.bias"), &[width]);
            }
        }
        block("self_attn.o_proj.weight", &[16, 16]);
        if family == "qwen3moe" {
            block("self_attn.q_norm.weight", &[8]);
            block("self_attn.k_norm.weight", &[8]);
        }
        if family == "mixtral" {
            block("block_sparse_moe.gate.weight", &[n, 16]);
            for expert in 0..n {
                for (j, shape) in [(1, [32, 16]), (2, [16, 32]), (3, [32, 16])] {
                    block(
                        &format!("block_sparse_moe.experts.{expert}.w{j}.weight"),
                        &shape,
                    );
                }
            }
        } else {
            block("mlp.gate.weight", &[n, 16]);
            if packed {
                let suffix = if layer == 0 { "" } else { ".weight" };
                block(&format!("mlp.experts.down_proj{suffix}"), &[n, 16, 32]);
                block(&format!("mlp.experts.gate_up_proj{suffix}"), &[n, 64, 16]);
            } else {
                for expert in 0..n {
                    for (proj, shape) in [("gate", [32, 16]), ("down", [16, 32]), ("up", [32, 16])]
                    {
                        block(&format!("mlp.experts.{expert}.{proj}_proj.weight"), &shape);
                    }
                }
            }
            if family == "qwen2moe" {
                block("mlp.shared_expert_gate.weight", &[1, 16]);
                for (proj, shape) in [("gate", [24, 16]), ("down", [16, 24]), ("up", [24, 16])] {
                    block(&format!("mlp.shared_expert.{proj}_proj.weight"), &shape);
                }
            }
        }
    }
    tensors
}

fn source(folder: &Path, case: &str) {
    fs::create_dir_all(folder).unwrap();
    let (family, variant) = case.split_once('-').unwrap();
    let (arch, model, more) = match family {
        "mixtral" => (
            "MixtralForCausalLM",
            "mixtral",
            r#""num_local_experts":12,"intermediate_size":32,"sliding_window":null,"vocab_size":128,"bos_token_id":2,"eos_token_id":1,"pad_token_id":0,"unk_token_id":3"#,
        ),
        "qwen2moe" => (
            "Qwen2MoeForCausalLM",
            "qwen2_moe",
            r#""num_experts":12,"intermediate_size":64,"moe_intermediate_size":32,"shared_expert_intermediate_size":24,"vocab_size":50257,"bos_token_id":50256,"eos_token_id":50256"#,
        ),
        "qwen3moe" => (
            "Qwen3MoeForCausalLM",
            "qwen3_moe",
            r#""num_experts":12,"intermediate_size":64,"moe_intermediate_size":32,"vocab_size":50257,"bos_token_id":50256,"eos_token_id":50256"#,
        ),
        _ => unreachable!(),
    };
    let tied = family != "qwen2moe";
    let json = format!(
        r#"{{"architectures":["{arch}"],"model_type":"{model}","hidden_size":16,"num_attention_heads":2,"num_key_value_heads":1,"num_hidden_layers":2,"num_experts_per_tok":2,"head_dim":8,"max_position_embeddings":512,"rms_norm_eps":0.000001,"rope_theta":10000.0,"tie_word_embeddings":{tied},{more}}}"#
    );
    fs::write(folder.join("config.json"), json).unwrap();
    if family == "mixtral" {
        fs::write(folder.join("tokenizer.model"), vocabulary(true)).unwrap();
    } else {
        let file = fs::read(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/gpt-conversion/pipeline.bin"),
        )
        .unwrap();
        for (name, start, len) in [
            ("merges.txt", 282, 456318),
            ("tokenizer.json", 585632, 1355256),
            ("vocab.json", 1940914, 1042301),
        ] {
            fs::write(folder.join(name), &file[start..start + len]).unwrap();
        }
        fs::write(
            folder.join("tokenizer_config.json"),
            r#"{"tokenizer_class":"GPT2Tokenizer","model_max_length":1024}"#,
        )
        .unwrap();
    }
    let tensors = shapes(family, variant == "packed", 12);
    fs::write(
        folder.join("model.safetensors"),
        encode(tensors, variant == "half" || variant == "packed"),
    )
    .unwrap();
}

#[test]
fn matches_pinned_converter_whole_files() {
    let tmp = Scratch::new();
    let data = include_str!("../../../fixtures/inference/moe-convert/reference.tsv");
    let mut count = 0;
    for row in data.lines().skip(1) {
        let [case, mode, len, digest]: [&str; 4] =
            row.split('\t').collect::<Vec<_>>().try_into().unwrap();
        assert!(CASES.contains(&case));
        let folder = tmp.0.join(case).join("MoeProbe");
        if !folder.exists() {
            source(&folder, case);
        }
        let output_type = match mode {
            "fused" | "vocab" => OutputType::F32,
            "q8" => OutputType::Q8_0,
            x => OutputType::parse(x).unwrap(),
        };
        let options = Options {
            model_name: Some("MoeProbe".into()),
            output_type,
            vocab_only: mode == "vocab",
            fuse_qkv: mode == "fused",
            ..Default::default()
        };
        let conversion = Conversion::prepare(&folder, options, Limits::default()).unwrap();
        let mut bytes = Vec::new();
        conversion.write_to(&mut bytes).unwrap();
        assert_eq!(bytes.len(), len.parse::<usize>().unwrap(), "{case}/{mode}");
        assert_eq!(sha256(&bytes), digest, "{case}/{mode}");
        count += 1;
    }
    assert_eq!(count, 36);
}

#[test]
fn rejects_missing_noncanonical_and_wrong_shape_experts() {
    let tmp = Scratch::new();
    let path = tmp.0.join("MoeProbe");
    source(&path, "mixtral-float");
    let probe = || Conversion::prepare(&path, Options::default(), Limits::default());
    assert!(probe().is_ok());
    let bad = "model.layers.0.block_sparse_moe.experts.0.w1.weight";
    for mode in 0..4 {
        let mut entries = shapes("mixtral", false, 12);
        let original = entries.remove(bad).unwrap();
        match mode {
            0 => {}
            1 => {
                entries.insert(bad.replace(".0.w1.", ".00.w1."), original);
            }
            2 => {
                entries.insert(bad.into(), vec![16, 32]);
            }
            3 => {
                entries.insert(bad.replace(".0.w1.", ".12.w1."), original);
            }
            _ => unreachable!(),
        }
        fs::write(path.join("model.safetensors"), encode(entries, false)).unwrap();
        assert!(probe().is_err(), "mode {mode}");
    }
}

#[test]
fn rejects_invalid_or_ambiguous_packed_inputs() {
    let tmp = Scratch::new();
    let path = tmp.0.join("MoeProbe");
    source(&path, "qwen3moe-packed");
    let prefix = "model.layers.0.mlp.experts.gate_up_proj";
    for mode in 0..4 {
        let mut entries = shapes("qwen3moe", true, 12);
        match mode {
            0 => {
                entries.insert(prefix.into(), vec![12, 63, 16]);
            }
            1 => {
                entries.insert(format!("{prefix}.weight"), vec![12, 64, 16]);
            }
            2 => {
                entries.insert(
                    "model.layers.0.mlp.experts.1.gate_proj.weight".into(),
                    vec![32, 16],
                );
            }
            3 => {
                entries.remove("model.layers.1.mlp.experts.down_proj.weight");
            }
            _ => unreachable!(),
        }
        fs::write(path.join("model.safetensors"), encode(entries, true)).unwrap();
        assert!(
            Conversion::prepare(&path, Options::default(), Limits::default()).is_err(),
            "mode {mode}"
        );
    }
}
