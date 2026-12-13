//! Grouped, ungrouped and chat tokenizer variants with independently hashed GGUF outputs.
use std::{collections::BTreeMap, fs, path::Path};
#[path = "support/spm.rs"]
mod spm;
#[path = "support/convert.rs"]
mod support;

fn source(folder: &Path, case: &str) {
    fs::create_dir_all(folder).unwrap();
    let overlays = case == "overlays";
    let kv = if case == "ungrouped" { 4 } else { 2 };
    let config = format!(
        r#"{{"architectures":["InternLM2ForCausalLM"],"model_type":"internlm2","hidden_size":32,"intermediate_size":64,"max_position_embeddings":256,"num_attention_heads":4,"num_key_value_heads":{kv},"num_hidden_layers":2,"rms_norm_eps":1e-5,"rope_theta":10000.0,"vocab_size":128,"bos_token_id":2,"eos_token_id":1,"pad_token_id":0,"unk_token_id":3}}"#
    );
    fs::write(folder.join("config.json"), config).unwrap();
    let mut sp = spm::vocabulary(true);
    if overlays {
        sp.extend_from_slice(&[26, 2, 24, 0]);
        let i = sp.windows(7).position(|x| x == b"word125").unwrap();
        sp[i..i + 7].copy_from_slice(b"[UNUSED");
        fs::write(folder.join("added_tokens.json"), r#"{"[OTHER]":128}"#).unwrap();
        fs::write(folder.join("tokenizer_config.json"),r#"{"added_tokens_decoder":{"127":{"content":"<|im_end|>","special":true},"126":{"content":"foo","special":false}}}"#).unwrap();
        fs::write(
            folder.join("tokenizer.json"),
            r#"{"added_tokens":[{"id":126,"content":"bar","special":true}]}"#,
        )
        .unwrap();
    }
    fs::write(folder.join("tokenizer.model"), sp).unwrap();
    let vocab = 128 + usize::from(overlays);
    let mut tensors = BTreeMap::from([
        (String::from("model.tok_embeddings.weight"), vec![vocab, 32]),
        (String::from("model.norm.weight"), vec![32]),
        (String::from("output.weight"), vec![vocab, 32]),
    ]);
    for layer in 0..2 {
        for (key, shape) in [
            ("attention_norm.weight", vec![32]),
            ("attention.wqkv.weight", vec![32 + 16 * kv, 32]),
            ("attention.wo.weight", vec![32, 32]),
            ("ffn_norm.weight", vec![32]),
            ("feed_forward.w1.weight", vec![64, 32]),
            ("feed_forward.w2.weight", vec![32, 64]),
            ("feed_forward.w3.weight", vec![64, 32]),
        ] {
            tensors.insert(format!("model.layers.{layer}.{key}"), shape);
        }
    }
    fs::write(
        folder.join("model.safetensors"),
        support::encode(tensors, case == "grouped"),
    )
    .unwrap();
}

#[test]
fn complete_internlm2_files() {
    support::complete(
        include_str!("../../../fixtures/inference/internlm2-convert/reference.tsv"),
        "InternProbe",
        &["grouped", "ungrouped", "overlays"],
        source,
    );
}

#[test]
fn rejects_invalid_groups_and_overlays() {
    use llama_convert::{Conversion, Limits, Options};
    let tmp = support::Scratch::new();
    let dir = tmp.0.join("InternProbe");
    source(&dir, "overlays");
    let config = dir.join("config.json");
    let original = fs::read_to_string(&config).unwrap();
    for kv in [0, 1, 3, 4, 8] {
        fs::write(
            &config,
            original.replace(
                r#""num_key_value_heads":2"#,
                &format!(r#""num_key_value_heads":{kv}"#),
            ),
        )
        .unwrap();
        assert!(
            Conversion::prepare(&dir, Options::default(), Limits::default()).is_err(),
            "{kv}"
        );
    }
    fs::write(&config, original).unwrap();
    let mut limits = Limits::default();
    limits.checkpoint.max_tensors = 20;
    assert!(Conversion::prepare(&dir, Options::default(), limits).is_err());
    fs::write(
        dir.join("tokenizer.json"),
        r#"{"added_tokens":[{"id":129,"content":"bad","special":true}]}"#,
    )
    .unwrap();
    assert!(Conversion::prepare(&dir, Options::default(), Limits::default()).is_err());
}
