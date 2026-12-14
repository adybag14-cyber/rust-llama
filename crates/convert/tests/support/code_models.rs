//! Deterministic local Hugging Face inputs. No weights or code from model hubs.
use super::{gpt2, support};
use std::{collections::BTreeMap, fs, path::Path};

pub const CASES: &[&str] = &[
    "falcon",
    "falcon-mqa",
    "starcoder",
    "codeshell",
    "refact",
    "mpt",
    "mpt-pos",
    "jais",
    "jais2",
    "deci",
    "deci-llama3",
    "jais-slope",
];

pub fn source(folder: &Path, case: &str) {
    fs::create_dir_all(folder).unwrap();
    let variant = case;
    let case = match variant {
        "deci-llama3" => "deci",
        "jais-slope" => "jais",
        "mpt-awq" => "mpt-pos",
        _ => variant,
    };
    let (architecture, model_type, config) = match case {
        "falcon" => (
            "FalconForCausalLM",
            "falcon",
            r#""hidden_size":32,"num_hidden_layers":1,"num_attention_heads":4,"num_kv_heads":2,"new_decoder_architecture":true,"rope_theta":12000.0,"layer_norm_epsilon":0.000012"#,
        ),
        "falcon-mqa" => (
            "RWForCausalLM",
            "RefinedWeb",
            r#""hidden_size":32,"n_layer":1,"n_head":4,"layer_norm_epsilon":0.00001"#,
        ),
        "starcoder" => (
            "GPTBigCodeForCausalLM",
            "gpt_bigcode",
            r#""n_positions":512,"n_embd":32,"n_layer":1,"n_head":4,"layer_norm_epsilon":0.00001"#,
        ),
        "codeshell" => (
            "CodeShellForCausalLM",
            "codeshell",
            r#""n_positions":512,"n_embd":32,"n_layer":1,"n_head":4,"num_query_groups":2,"layer_norm_epsilon":0.00001"#,
        ),
        "refact" => (
            "GPTRefactForCausalLM",
            "gpt_refact",
            r#""n_positions":512,"n_embd":32,"n_layer":1,"n_head":4,"layer_norm_epsilon":0.00001"#,
        ),
        "mpt" => (
            "MPTForCausalLM",
            "mpt_custom",
            r#""max_seq_len":512,"d_model":32,"n_layers":1,"n_heads":4,"attn_config":{"attn_type":"multiquery_attention","kv_n_heads":1,"clip_qkv":0.5,"alibi":true,"alibi_bias_max":4}"#,
        ),
        "mpt-pos" => (
            "MPTForCausalLM",
            "mpt",
            r#""max_seq_len":512,"d_model":32,"n_layers":1,"n_heads":4,"attn_config":{"clip_qkv":null,"alibi":false}"#,
        ),
        "jais" => (
            "JAISLMHeadModel",
            "jais",
            r#""n_positions":512,"n_embd":32,"n_inner":64,"n_layer":1,"n_head":4,"layer_norm_epsilon":0.00001,"activation_function":"swiglu","position_embedding_type":"alibi","mup_embeddings_scale":1.25,"mup_output_alpha":0.25,"mup_width_scale":3.0"#,
        ),
        "jais2" => (
            "Jais2ForCausalLM",
            "jais2",
            r#""max_position_embeddings":512,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":8,"layer_norm_eps":0.00001,"rope_theta":10000.0"#,
        ),
        "deci" => (
            "DeciLMForCausalLM",
            "deci",
            r#""max_position_embeddings":512,"hidden_size":32,"intermediate_size":64,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"rms_norm_eps":0.00001,"rope_theta":10000.0"#,
        ),
        _ => panic!("unknown case"),
    };
    let vocab = if case == "deci" { 128256 } else { 50257 };
    let json = format!(
        r#"{{"architectures":["{architecture}"],"model_type":"{model_type}","vocab_size":{vocab},"bos_token_id":50256,"eos_token_id":50256,"tie_word_embeddings":false,{config}}}"#
    );
    let json=match variant{
        "deci-llama3"=>json.replace(r#""rope_theta":10000.0"#, r#""rope_theta":10000.0,"rope_scaling":{"rope_type":"llama3","factor":8.0,"low_freq_factor":1.0,"high_freq_factor":4.0,"original_max_position_embeddings":128}"#),
        "jais-slope"=>json.replace(r#""mup_embeddings_scale":1.25,"mup_output_alpha":0.25,"mup_width_scale":3.0"#,r#""embeddings_scale":0.875,"width_scale":1.125"#),
        _=>json,
    };
    fs::write(folder.join("config.json"), json).unwrap();
    gpt2::tokenizer(folder);
    let mut entries = BTreeMap::new();
    let mut tensor = |key: &str, shape: &[usize], bias: bool| {
        entries.insert(format!("{key}.weight"), shape.to_vec());
        if bias {
            let last = case == "jais" && shape.len() == 2;
            entries.insert(format!("{key}.bias"), vec![shape[usize::from(last)]]);
        }
    };
    let falcon = case.starts_with("falcon");
    let mpt = case.starts_with("mpt");
    let rotary_lm = matches!(case, "jais2" | "deci");
    let ln = !matches!(case, "refact" | "deci") && !mpt;
    let embedding = if falcon {
        "transformer.word_embeddings"
    } else if rotary_lm {
        "model.embed_tokens"
    } else {
        "transformer.wte"
    };
    tensor(embedding, &[vocab, 32], false);
    if matches!(case, "starcoder" | "mpt-pos") {
        tensor("transformer.wpe", &[512, 32], false)
    }
    tensor(
        if rotary_lm {
            "model.norm"
        } else if mpt {
            "transformer.norm_f"
        } else {
            "transformer.ln_f"
        },
        &[32],
        ln,
    );
    tensor("lm_head", &[vocab, 32], false);
    let prefix = if rotary_lm {
        "model.layers.0"
    } else if mpt {
        "transformer.blocks.0"
    } else {
        "transformer.h.0"
    };
    let mut block =
        |key: &str, dims: &[usize], bias: bool| tensor(&format!("{prefix}.{key}"), dims, bias);
    match case {
        "falcon" | "falcon-mqa" => {
            if case == "falcon" {
                block("ln_attn", &[32], true);
                block("ln_mlp", &[32], true);
            } else {
                block("input_layernorm", &[32], true)
            }
            block(
                "self_attention.query_key_value",
                &[if case == "falcon" { 64 } else { 48 }, 32],
                false,
            );
            block("self_attention.dense", &[32, 32], false);
            block("mlp.dense_h_to_4h", &[128, 32], false);
            block("mlp.dense_4h_to_h", &[32, 128], false);
        }
        "codeshell" | "starcoder" | "jais" => {
            block("ln_1", &[32], true);
            block("ln_2", &[32], true);
            if case == "jais" {
                block("attn.c_attn", &[32, 96], true);
                block("mlp.c_fc", &[32, 64], true);
                block("mlp.c_fc2", &[32, 64], true);
                block("mlp.c_proj", &[64, 32], true);
            } else {
                block(
                    "attn.c_attn",
                    &[if case == "starcoder" { 48 } else { 64 }, 32],
                    true,
                );
                block("mlp.c_fc", &[128, 32], true);
                block("mlp.c_proj", &[32, 128], true);
            }
            block("attn.c_proj", &[32, 32], true);
        }
        "refact" => {
            block("ln_1", &[32], false);
            block("ln_2", &[32], false);
            block("attn.q", &[32, 32], false);
            block("attn.kv", &[16, 32], false);
            block("attn.c_proj", &[32, 32], false);
            block("mlp.gate_up_proj", &[512, 32], false);
            block("mlp.c_proj", &[32, 256], false);
        }
        "mpt" | "mpt-pos" => {
            block("norm_1", &[32], false);
            block("norm_2", &[32], false);
            block(
                "attn.Wqkv",
                &[if case == "mpt" { 48 } else { 96 }, 32],
                false,
            );
            block("attn.out_proj", &[32, 32], false);
            block("ffn.up_proj", &[128, 32], false);
            block("ffn.down_proj", &[32, 128], false);
        }
        "jais2" | "deci" => {
            block("input_layernorm", &[32], ln);
            block("post_attention_layernorm", &[32], ln);
            block("self_attn.q_proj", &[32, 32], false);
            block("self_attn.k_proj", &[16, 32], false);
            block("self_attn.v_proj", &[16, 32], false);
            block("self_attn.o_proj", &[32, 32], ln);
            block("mlp.up_proj", &[64, 32], ln);
            if case == "deci" {
                block("mlp.gate_proj", &[64, 32], false)
            }
            block("mlp.down_proj", &[32, 64], ln);
        }
        _ => unreachable!(),
    }
    let half = matches!(
        case,
        "falcon" | "starcoder" | "refact" | "mpt-pos" | "jais2"
    );
    let half = half || variant == "jais-slope";
    let explicit = match variant {
        "mpt-awq" => Some((
            "transformer.blocks.0.ffn.act.scales",
            (0..128)
                .map(|i| 0.5 + (i % 8) as f32 / 8.)
                .collect::<Vec<_>>(),
        )),
        "jais-slope" => {
            entries.insert("transformer.h.0.attn.bias".to_owned(), vec![1, 1, 2, 2]);
            Some((
                "transformer.relative_pe.slopes",
                vec![0.5, 0.25, 0.125, 0.0625],
            ))
        }
        _ => None,
    };
    let data = if let Some((key, values)) = explicit {
        assert!(half);
        let prefix: usize = entries
            .range(..key.to_owned())
            .map(|(_, s)| s.iter().product::<usize>())
            .sum();
        entries.insert(key.to_owned(), vec![values.len()]);
        let mut raw = support::encode(entries, half);
        let start = 8 + u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize + 2 * prefix;
        for (dst, x) in raw[start..].as_chunks_mut::<2>().0.iter_mut().zip(values) {
            dst.copy_from_slice(&llama_quant::f32_to_f16(x).to_le_bytes());
        }
        raw
    } else {
        support::encode(entries, half)
    };
    fs::write(folder.join("model.safetensors"), data).unwrap();
}

#[test]
fn code_model_checkpoints_match_reference_writers_and_decoders() {
    use llama_conformance::digest::sha256;
    use llama_convert::{Conversion, Limits, Options, OutputType};
    let tmp = support::Scratch::new();
    let path = tmp.0.join("converted.gguf");
    let mut rows = include_str!("../../../../fixtures/inference/transformer-convert/code.tsv")
        .lines()
        .skip(1);
    for case in CASES.iter().copied().chain(["falcon-current"]) {
        let folder = tmp.0.join(case).join("CodeProbe");
        source(
            &folder,
            if case == "falcon-current" {
                "falcon"
            } else {
                case
            },
        );
        for mode in ["f32", "f16", "bf16", "q8", "fused", "vocab"] {
            let [name, format, size, digest, words, msvc, gnu]: [&str; 7] = rows
                .next()
                .unwrap()
                .split('\t')
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            assert_eq!((name, format), (case, mode));
            let options = Options {
                model_name: Some("CodeProbe".into()),
                output_type: match mode {
                    "vocab" | "fused" => OutputType::F32,
                    "q8" => OutputType::Q8_0,
                    _ => OutputType::parse(mode).unwrap(),
                },
                vocab_only: mode == "vocab",
                fuse_qkv: mode == "fused",
                ..Default::default()
            };
            let conversion = if case == "falcon-current" {
                Conversion::prepare_with_falcon_rope(&folder, options, Limits::default())
            } else {
                Conversion::prepare(&folder, options, Limits::default())
            }
            .unwrap_or_else(|e| panic!("{case}/{mode}: {e}"));
            let mut bytes = Vec::new();
            conversion.write_to(&mut bytes).unwrap();
            assert_eq!(bytes.len(), size.parse::<usize>().unwrap(), "{case}/{mode}");
            assert_eq!(sha256(&bytes), digest, "{case}/{mode}");
            if mode == "vocab" {
                assert_eq!((words, msvc, gnu), ("0", "-", "-"));
                continue;
            }
            check_outputs(
                &path,
                &bytes,
                case,
                mode,
                words.parse().unwrap(),
                super::profile_digest(msvc, gnu),
            );
        }
    }
    assert!(rows.next().is_none());
}

#[test]
fn reject_malformed_layouts_and_ambiguous_metadata() {
    use llama_convert::{Conversion, Limits, Options};
    let tmp = support::Scratch::new();
    for (i, (case, from, to)) in [
        ("falcon", r#""num_kv_heads":2"#, r#""num_kv_heads":3"#),
        ("falcon", r#""num_kv_heads":2"#, r#""num_kv_heads":1"#),
        (
            "codeshell",
            r#""num_query_groups":2"#,
            r#""num_query_groups":0"#,
        ),
        ("refact", r#""n_head":4"#, r#""n_head":2"#),
        ("jais", "swiglu", "gelu"),
        ("jais", "mup_width_scale", "other_scale"),
        ("mpt", "mpt_custom", "mpt"),
        ("mpt", r#""clip_qkv":0.5"#, r#""clip_qkv":-0.5"#),
        ("jais2", r#""head_dim":8"#, r#""head_dim":7"#),
        ("deci", r#""vocab_size":128256"#, r#""vocab_size":32000"#),
        (
            "deci",
            r#""hidden_size":32"#,
            r#""hidden_size":32,"block_configs":[]"#,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let folder = tmp.0.join(i.to_string());
        source(&folder, case);
        let config = folder.join("config.json");
        let original = fs::read_to_string(&config).unwrap();
        assert_eq!(original.matches(from).count(), 1);
        fs::write(config, original.replace(from, to)).unwrap();
        assert!(
            Conversion::prepare(&folder, Options::default(), Limits::default()).is_err(),
            "{case}: {from}->{to}"
        );
    }
    let folder = tmp.0.join("wrong-family");
    source(&folder, "refact");
    assert!(
        Conversion::prepare_with_falcon_rope(&folder, Options::default(), Limits::default())
            .is_err()
    );
    let mut limits = Limits::default();
    // Ten source tensors expand to twelve; check the output budget too.
    limits.checkpoint.max_tensors = 11;
    assert!(Conversion::prepare(&folder, Options::default(), limits).is_err());
}

fn check_outputs(path: &Path, bytes: &[u8], case: &str, mode: &str, words: usize, digest: &str) {
    use llama_conformance::digest::sha256;
    use llama_inference::{Model, Pooling};
    fs::write(path, bytes).unwrap();
    let model = Model::load(path).unwrap_or_else(|e| panic!("{case}/{mode}: {e}"));
    if mode == "f32" {
        assert!(!model.tokenize("ab", false).unwrap().is_empty())
    }
    let ids = [1, 4, 5, 11, 3, 7, 4, 15];
    let logits = model.logits_for_tokens(&ids).unwrap();
    let embeds = model
        .embed_tokens(&ids, Pooling::None, &|| false)
        .unwrap()
        .tokens;
    assert_eq!((logits.len(), embeds.len()), (8, 8));
    let result = logits
        .into_iter()
        .chain(embeds)
        .flatten()
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<_>>();
    assert_eq!(result.len(), words * 4, "{case}/{mode}");
    assert_eq!(sha256(&result), digest, "{case}/{mode} CPU");
}

// Both original Python writers reject the second mapping of
// blk.0.ffn.act.scales. Check this Rust-only conversion extension against
// their *decoders*, not a fabricated writer oracle.
#[test]
fn mpt_activation_divisors_load_in_both_original_decoders() {
    use llama_convert::{Conversion, Limits, Options, OutputType};
    let tmp = support::Scratch::new();
    let folder = tmp.0.join("CodeProbe");
    source(&folder, "mpt-awq");
    let plan = Conversion::prepare(
        &folder,
        Options {
            model_name: Some("CodeProbe".into()),
            output_type: OutputType::F32,
            ..Options::default()
        },
        Limits::default(),
    )
    .unwrap();
    let mut bytes = Vec::new();
    plan.write_to(&mut bytes).unwrap();
    check_outputs(
        &tmp.0.join("scaled.gguf"),
        &bytes,
        "mpt-awq",
        "f32",
        402312,
        super::profile_digest(
            "c688fd0dc6acc90c4172d82bbd12a58ab272eb35aee582c6527bcb342c313209",
            "0e99bf1762683de2789317232c26a8d1dcf126127c5ddb541d5a233cfd0c774a",
        ),
    );
}
