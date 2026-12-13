//! BERT conversion. Public weights are read only by the explicit opt-in test.
use llama_convert::{Conversion, Limits, Options, OutputType};
use std::fs;
#[path = "support/temp.rs"]
mod support;

#[test]
fn rejects_unverified_wordpiece_pipeline() {
    let tmp = support::Scratch::new();
    let folder = tmp.0.join("BgeProbe");
    fs::create_dir(&folder).unwrap();
    fs::write(folder.join("config.json"),r#"{"model_type":"bert","architectures":["BertModel"],"vocab_size":30522,"type_vocab_size":2,"hidden_size":32,"num_attention_heads":4,"intermediate_size":64,"num_hidden_layers":2,"max_position_embeddings":64,"layer_norm_eps":1e-12}"#).unwrap();
    fs::write(
        folder.join("tokenizer.json"),
        r#"{"model":{"type":"WordPiece","vocab":{"[PAD]":0}}}"#,
    )
    .unwrap();
    let result = Conversion::prepare(
        &folder,
        Options {
            model_name: Some("BgeProbe".into()),
            vocab_only: true,
            output_type: OutputType::F32,
            ..Default::default()
        },
        Limits::default(),
    );
    assert!(matches!(
        result,
        Err(llama_convert::Error::Unsupported(
            "unverified BERT tokenizer profile"
        ))
    ));
}

#[test]
#[ignore = "requires eight hash-pinned BGE files; see docs/BERT_CONVERT.md"]
fn published_bge_encoder_conversion() {
    use llama_conformance::digest::hash_reader;
    use std::{fs::File, path::PathBuf};
    let root =
        PathBuf::from(std::env::var_os("LLAMA_TEST_BGE_HF").expect("see docs/BERT_CONVERT.md"));
    let tmp = support::Scratch::new();
    let folder = tmp.0.join("BgeProbe");
    fs::create_dir_all(folder.join("1_Pooling")).unwrap();
    for (name, digest) in [
        (
            "1_Pooling/config.json",
            "d1caf60c96f5fba2157c0c26b76d80818fad6cf0b8eb5e73ec372ff9818eba5c",
        ),
        (
            "config.json",
            "094f8e891b932f2000c92cfc663bac4c62069f5d8af5b5278c4306aef3084750",
        ),
        (
            "model.safetensors",
            "3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad",
        ),
        (
            "modules.json",
            "84e40c8e006c9b1d6c122e02cba9b02458120b5fb0c87b746c41e0207cf642cf",
        ),
        (
            "special_tokens_map.json",
            "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3",
        ),
        (
            "tokenizer.json",
            "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
        ),
        (
            "tokenizer_config.json",
            "9261e7d79b44c8195c1cada2b453e55b00aeb81e907a6664974b4d7776172ab3",
        ),
        (
            "vocab.txt",
            "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
        ),
    ] {
        let dest = folder.join(name);
        std::io::copy(
            &mut File::open(root.join(name)).unwrap(),
            &mut File::create_new(&dest).unwrap(),
        )
        .unwrap();
        assert_eq!(
            hash_reader(File::open(dest).unwrap()).unwrap().1,
            digest,
            "{name}"
        );
    }
    for (mode, output_type, fuse_qkv, size, digest) in [
        (
            "f16",
            OutputType::F16,
            false,
            67_582_592,
            "6e3a2ed054edd54895e1255fb4e9f0c04490d6fb1d0b2e31d0e2a668016cf52b",
        ),
        (
            "q8_0",
            OutputType::Q8_0,
            false,
            36_688_128,
            "132ace2aa3321862a8a06347f2abf3bda578cc01bbcfffdd0b7666cb1f163f31",
        ),
        (
            "fused",
            OutputType::F16,
            true,
            67_580_064,
            "ce37b083daa21eb8da17d8305d3814c084822f41ff2ece96eaa527e2e7b94cea",
        ),
    ] {
        let target = tmp.0.join(format!("{mode}.gguf"));
        let conversion = Conversion::prepare(
            &folder,
            Options {
                model_name: Some("BgeProbe".into()),
                output_type,
                fuse_qkv,
                ..Default::default()
            },
            Limits::default(),
        )
        .unwrap();
        conversion.write_file(&target).unwrap();
        let (bytes, sha) = hash_reader(File::open(&target).unwrap()).unwrap();
        assert_eq!(bytes, size);
        assert_eq!(sha, digest, "{mode}");
    }
}
