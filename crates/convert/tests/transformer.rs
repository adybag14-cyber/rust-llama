//! Synthetic dense checkpoint conversions, independently hashed by the pinned upstream writer.
use std::{collections::BTreeMap, fs, path::Path};
use support::encode;
#[path = "support/code_models.rs"]
mod code_models;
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

const SCALED: [&str; 13] = [
    "granite",
    "arcee",
    "minicpm",
    "orion",
    "maincoder",
    "seed_oss",
    "nemotron",
    "ministral3",
    "xverse",
    "ministral3-unit",
    "nemotron-bpe",
    "granite-bpe",
    "minicpm-long",
];

fn source(folder: &Path, case: &str) {
    fs::create_dir_all(folder).unwrap();
    let (arch, mtype, extra) = match case {
        "granite" | "granite-bpe" => (
            "GraniteForCausalLM",
            "granite",
            r#""rms_norm_eps":0.00001,"head_dim":8,"embedding_multiplier":2.5,"residual_multiplier":0.625,"attention_multiplier":0.725,"logits_scaling":1.375"#,
        ),
        "minicpm" | "minicpm-long" => (
            "MiniCPMForCausalLM",
            "minicpm",
            r#""rms_norm_eps":0.00001,"scale_emb":1.875,"scale_depth":1.4,"dim_model_base":12"#,
        ),
        "orion" => ("OrionForCausalLM", "orion", r#""rms_norm_eps":0.00001"#),
        "arcee" => (
            "ArceeForCausalLM",
            "arcee",
            r#""rms_norm_eps":0.00001,"hidden_act":"relu2""#,
        ),
        "maincoder" => (
            "MaincoderForCausalLM",
            "maincoder",
            r#""rms_norm_eps":0.00001,"head_dim":8"#,
        ),
        "seed_oss" => (
            "SeedOssForCausalLM",
            "seed_oss",
            r#""rms_norm_eps":0.00001,"head_dim":8"#,
        ),
        "nemotron" | "nemotron-bpe" => (
            "NemotronForCausalLM",
            "nemotron",
            r#""layer_norm_eps":0.00001,"partial_rotary_factor":0.5"#,
        ),
        "ministral3" | "ministral3-unit" => (
            "Ministral3ForCausalLM",
            "ministral3",
            r#""rms_norm_eps":0.00001,"head_dim":8"#,
        ),
        "xverse" => ("XverseForCausalLM", "xverse", r#""rms_norm_eps":0.00001"#),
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
    let ln = matches!(
        mtype,
        "phi" | "starcoder2" | "stablelm" | "orion" | "nemotron"
    );
    let dense = matches!(mtype, "phi" | "starcoder2");
    let post = matches!(mtype, "olmo2" | "olmo3");
    let kv = if mtype == "phi" { 4 } else { 2 };
    let ff = if mtype == "phi" { 128 } else { 64 };
    let context = if case == "phi3-long" { 512 } else { 128 };
    let rope = match case {
        "phi3-long" | "minicpm-long" => {
            r#"{"rope_type":"longrope","rope_theta":10000.0,"original_max_position_embeddings":128,"long_factor":[1.0,2.0,3.0,4.0],"short_factor":[1.0,1.125,1.25,1.5]}"#
        }
        "phi3" | "phi3-spm" => {
            r#"{"rope_type":"default","rope_theta":10000.0,"original_max_position_embeddings":128}"#
        }
        "ministral3-unit" => {
            r#"{"rope_type":"yarn","rope_theta":10000.0,"original_max_position_embeddings":32,"factor":4.0,"beta_fast":32.0,"beta_slow":1.0,"mscale_all_dim":1.0,"llama_4_scaling_beta":0.125}"#
        }
        "ministral3" => {
            r#"{"rope_type":"yarn","rope_theta":10000.0,"original_max_position_embeddings":32,"factor":4.0,"beta_fast":32.0,"beta_slow":1.0,"mscale_all_dim":0.0,"llama_4_scaling_beta":0.375}"#
        }
        "phi2" | "stablelm" | "stablelm-qk" | "nemotron" | "nemotron-bpe" => {
            r#"{"rope_type":"default","rope_theta":10000.0,"partial_rotary_factor":0.5}"#
        }
        _ => r#"{"rope_type":"default","rope_theta":10000.0}"#,
    };
    let json = format!(
        r#"{{"architectures":["{arch}"],"model_type":"{mtype}","num_hidden_layers":2,"hidden_size":32,"intermediate_size":{ff},"num_attention_heads":4,"num_key_value_heads":{kv},"max_position_embeddings":{context},"rope_parameters":{rope},"rope_theta":10000.0,"vocab_size":50257,"bos_token_id":50256,"eos_token_id":50256,"tie_word_embeddings":false,{extra}}}"#
    );
    let vocab = if matches!(
        case,
        "smollm3"
            | "phi3-spm"
            | "granite"
            | "arcee"
            | "minicpm"
            | "minicpm-long"
            | "orion"
            | "nemotron"
            | "ministral3"
            | "ministral3-unit"
    ) {
        128
    } else {
        50257
    };
    let vocab = if case == "xverse" { 50514 } else { vocab };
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
        let json = json.replace(r#""vocab_size":50257"#, &format!(r#""vocab_size":{vocab}"#));
        fs::write(folder.join("config.json"), json).unwrap();
        gpt2::tokenizer(folder);
        if case == "xverse" {
            // Xverse exports SentencePiece-style tokens, not GPT-2
            // merges. Supply an actual space marker and all byte tokens
            // so the synthetic checkpoint can also tokenize raw text.
            let mut entries = String::from(r#""▁":50257,"#);
            for byte in 0..256 {
                entries.push_str(&format!(r#""<0x{byte:02X}>":{},"#, 50258 + byte));
            }
            for file in ["tokenizer.json", "vocab.json"] {
                let path = folder.join(file);
                let mut raw = fs::read_to_string(&path).unwrap();
                let start = if file == "tokenizer.json" {
                    raw.find(r#""vocab":{"#).unwrap() + 8
                } else {
                    0
                };
                assert_eq!(raw.as_bytes()[start], b'{');
                raw.insert_str(start + 1, &entries);
                fs::write(path, raw).unwrap();
            }
        }
        if case == "granite-bpe" {
            // LlamaModel examines the serialized tokenizer type before
            // falling back from LlamaHfVocab to the GPT-2 backend.
            let path = folder.join("tokenizer.json");
            let raw = fs::read_to_string(&path).unwrap();
            fs::write(
                path,
                raw.replacen(r#""model":{"#, r#""model":{"type":"BPE","#, 1),
            )
            .unwrap();
        }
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
        if case == "maincoder" {
            block("self_attn.q_norm", &[8], false);
            block("self_attn.k_norm", &[8], false);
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
            let with_bias = dense || matches!(case, "granite-bpe" | "nemotron-bpe");
            block("self_attn.q_proj", &[32, 32], with_bias);
            block("self_attn.k_proj", &[kv * 8, 32], with_bias);
            block("self_attn.v_proj", &[kv * 8, 32], with_bias);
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
                if !matches!(mtype, "arcee" | "nemotron") {
                    block("mlp.gate_proj", &[ff, 32], false);
                }
                block("mlp.up_proj", &[ff, 32], false);
            }
            block("mlp.down_proj", &[32, ff], false);
        }
    }
    let half = matches!(
        case,
        "phi3"
            | "olmo3"
            | "stablelm-qk"
            | "smollm3"
            | "minicpm"
            | "maincoder"
            | "nemotron"
            | "arcee"
    );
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

/// Direct C++-compatible execution pads even a requested 128-token
/// context to 256. A strict Rust context deliberately does not.
fn padded_minicpm(model: &llama_inference::Model, ids: &[i32]) -> Vec<u8> {
    use llama_model_runtime::{
        Input, NativeBatchToken, NativeContext, NativeContextOptions, NativeExecutionOptions,
        NativeKvType::F32, NativeProfile::Upstream4a32c88f, OutputSelection,
    };
    let mut ctx = NativeContext::new_with_profile(
        model.runtime_model().unwrap(),
        NativeContextOptions {
            context_tokens: 128,
            maximum_sequences: 1,
            microbatch_tokens: 128,
            maximum_batch_tokens: 128,
            unified: false,
        },
        F32,
        F32,
        NativeExecutionOptions {
            flash_attention: false,
            ..Default::default()
        },
        Upstream4a32c88f,
    )
    .unwrap();
    assert_eq!(ctx.context_tokens_per_sequence(), 256);
    let tokens: Vec<_> = ids
        .iter()
        .enumerate()
        .map(|(i, &id)| NativeBatchToken {
            sequences: vec![0],
            position: i as i32,
            input: Input::Token(id as u32),
            output: OutputSelection::Both,
        })
        .collect();
    let mut logits = Vec::new();
    let mut embeddings = Vec::new();
    for part in tokens.chunks(3) {
        for row in ctx.decode_batch(part).unwrap() {
            logits.extend(row.logits.unwrap());
            embeddings.extend(row.embedding.unwrap());
        }
    }
    logits
        .into_iter()
        .chain(embeddings)
        .flat_map(f32::to_le_bytes)
        .collect()
}

fn profile_digest<'a>(msvc: &'a str, gnu: &'a str) -> &'a str {
    if cfg!(all(
        target_arch = "x86_64",
        target_os = "linux",
        target_env = "gnu"
    )) {
        gnu
    } else {
        msvc
    }
}

#[test]
fn complete_scaled_decoder_files() {
    use llama_conformance::digest::sha256;
    use llama_inference::{Model, Pooling};
    const IDS: [i32; 8] = [1, 4, 5, 11, 3, 7, 4, 15];
    let mut results =
        include_str!("../../../fixtures/inference/transformer-convert/scaled-cpu.tsv")
            .lines()
            .skip(1);
    let tmp = support::Scratch::new();
    let path = tmp.0.join("converted.gguf");
    let mut short =
        include_str!("../../../fixtures/inference/transformer-convert/scaled-short.tsv")
            .lines()
            .skip(1);
    let mut checks = 0;
    support::complete_with(
        include_str!("../../../fixtures/inference/transformer-convert/scaled.tsv"),
        "DecoderProbe",
        &SCALED,
        source,
        |case, mode, bytes| {
            if mode == "vocab" {
                return;
            }
            let [family, format, n, msvc, gnu]: [&str; 5] = results
                .next()
                .unwrap()
                .split('\t')
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            assert_eq!((case, mode), (family, format));
            let digest = profile_digest(msvc, gnu);
            fs::write(&path, bytes).unwrap();
            let model = Model::load(&path).unwrap_or_else(|e| panic!("{case}/{mode}: {e}"));
            if mode == "f32" {
                let input = model.tokenizer().tokenize("ab", false, false).unwrap();
                assert!(!input.is_empty(), "{case}: empty prompt");
            }
            let logits = model.logits_for_tokens(&IDS).unwrap();
            let embeddings = model
                .embed_tokens(&IDS, Pooling::None, &|| false)
                .unwrap()
                .tokens;
            assert_eq!(logits.len(), 8);
            assert_eq!(embeddings.len(), 8);
            let rows = logits
                .into_iter()
                .chain(embeddings)
                .flatten()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>();
            assert_eq!(rows.len(), n.parse::<usize>().unwrap() * 4);
            let direct = if case == "minicpm-long" {
                let [family, format, count, ms, linux]: [&str; 5] = short
                    .next()
                    .unwrap()
                    .split('\t')
                    .collect::<Vec<_>>()
                    .try_into()
                    .unwrap();
                assert_eq!((family, format, count), (case, mode, n));
                let padded = padded_minicpm(&model, &IDS);
                assert_ne!(rows, padded, "{case}/{mode}: context branch lost");
                assert_eq!(
                    sha256(&padded),
                    digest,
                    "{case}/{mode}: native long divisors"
                );
                profile_digest(ms, linux)
            } else {
                digest
            };
            assert_eq!(
                sha256(&rows),
                direct,
                "{case}/{mode}: strict logits and embeddings"
            );
            checks += 1;
        },
    );
    assert_eq!(checks, SCALED.len() * 5);
    assert!(results.next().is_none() && short.next().is_none());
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
        (
            "granite",
            &[
                ("1.375", "0.0"),
                ("logits_scaling", "unrecognized"),
                ("1.375", r#"1.375,"deepstack_layer_map":[0,1]"#),
            ][..],
        ),
        (
            "minicpm",
            &[
                (r#""dim_model_base":12"#, r#""dim_model_base":0"#),
                ("scale_emb", "other"),
                ("scale_depth", "other"),
            ][..],
        ),
        ("nemotron", &[("0.5", "0.375")][..]),
        (
            "minicpm-long",
            &[
                ("long_factor", "missing_factors"),
                ("longrope", "linear"),
                ("1.125", "0.0"),
            ][..],
        ),
        (
            "ministral3",
            &[
                ("yarn", "linear"),
                ("llama_4_scaling_beta", "other"),
                ("mscale_all_dim", "other"),
            ][..],
        ),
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
