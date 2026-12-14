//! Compare the public MiniMind-3 artifacts. Never download files in a test.
use llama_conformance::digest::sha256;
use llama_convert::{Conversion, Limits, Options, OutputType};
use std::fs;
use support::Scratch;
#[path = "support/temp.rs"]
mod support;

#[test]
#[ignore = "requires only the six pinned MiniMind-3 tokenizer/config files; no model weights"]
fn published_minimind_vocabulary() {
    let root = std::path::PathBuf::from(
        std::env::var_os("LLAMA_TEST_MINIMIND_TOKENIZER").expect("see docs/UPSTREAM_20261213.md"),
    );
    let (_tmp, folder) = checked_sidecars(&root);
    check_vocabulary(&folder);
}

fn checked_sidecars(root: &std::path::Path) -> (Scratch, std::path::PathBuf) {
    let tmp = Scratch::new();
    let folder = tmp.0.join("MiniMindProbe");
    fs::create_dir(&folder).unwrap();
    for (name, hash) in [
        (
            "chat_template.jinja",
            "97c6a9ef3f8d35044f435bb7773f1af160a7328ab6e8d2e9d67702941320a711",
        ),
        (
            "config.json",
            "efcfa39ede9bbb5b64ded2bb90969e4b840f0f9e1e36725d386acb7eca1c6d05",
        ),
        (
            "generation_config.json",
            "3ee3cbe9acb55059b37a4e90bb843812eb86f70c5ebea404f137cd9c80127870",
        ),
        (
            "special_tokens_map.json",
            "f85ecedc16cf0083242e21ac2ef23ac613153b71240c7d2ab61de24f085d2db9",
        ),
        (
            "tokenizer.json",
            "71f32c68cf63a15355a8fc171b7594b3d41870fe0ddb54fc6aefa55f73a4a668",
        ),
        (
            "tokenizer_config.json",
            "04ae7620b9cf93fd2d6fbf94936b0c3c4be65f30cd6ef6fa8741baac986525d1",
        ),
    ] {
        let bytes = fs::read(root.join(name)).unwrap();
        assert_eq!(sha256(&bytes), hash, "{name}");
        fs::write(folder.join(name), bytes).unwrap();
    }
    (tmp, folder)
}

fn check_vocabulary(folder: &std::path::Path) {
    let options = Options {
        model_name: Some("MiniMindProbe".into()),
        vocab_only: true,
        output_type: OutputType::F32,
        ..Default::default()
    };
    let conversion = Conversion::prepare(folder, options, Limits::default()).unwrap();
    let mut bytes = Vec::new();
    conversion.write_to(&mut bytes).unwrap();
    assert_eq!(bytes.len(), 235021);
    assert_eq!(
        sha256(&bytes),
        "d10cba4b30ee35a0ccc0179ffe38aaf64b4bb6a3ee2655a2f95ce55b3270bac8"
    );
    let gguf =
        llama_gguf::Gguf::read(std::io::Cursor::new(bytes), llama_gguf::Limits::default()).unwrap();
    let tokenizer = llama_tokenizer::Tokenizer::from_metadata(&gguf.metadata).unwrap();
    assert_eq!(tokenizer.vocabulary_size(), 6400);
}

#[test]
#[ignore = "requires the pinned MiniMind-3 checkpoint and six tokenizer sidecars"]
fn published_minimind_full_ggufs() {
    use llama_conformance::digest::hash_reader;
    let root = std::path::PathBuf::from(
        std::env::var_os("LLAMA_TEST_MINIMIND_HF").expect("see docs/MINIMIND.md"),
    );
    let (tmp, folder) = checked_sidecars(&root);
    let weights = folder.join("model.safetensors");
    let mut source = fs::File::open(root.join("model.safetensors")).unwrap();
    assert_eq!(source.metadata().unwrap().len(), 127_834_168);
    {
        let mut output = fs::File::create_new(&weights).unwrap();
        assert_eq!(
            std::io::copy(&mut source, &mut output).unwrap(),
            127_834_168
        );
    }
    assert_eq!(
        hash_reader(fs::File::open(&weights).unwrap()).unwrap().1,
        "3adf69402b5d22e693151cabadc12528f923c4ba6bf343738aaf13f0892162e8"
    );
    for (mode, kind, fuse, bytes, expected) in [
        (
            "f16",
            "f16",
            false,
            128093888,
            "a9cd7587c451452aa89010f719ad332b81765c91e3afb4519fe31b001f5e9083",
        ),
        (
            "q8_0",
            "q8_0",
            false,
            68189888,
            "169a4a319b2e1570051261d336bf4a21cfc03f632b7b8e66de9587c6dbf514ac",
        ),
        (
            "fused",
            "f16",
            true,
            128092960,
            "652faf75d04945df1dda3a2506db27ddac18f97f7a2fdfbbdb2dd4333cbb2404",
        ),
    ] {
        let target = tmp.0.join(format!("{mode}.gguf"));
        let conversion = Conversion::prepare(
            &folder,
            Options {
                model_name: Some("MiniMindProbe".into()),
                output_type: OutputType::parse(kind).unwrap(),
                fuse_qkv: fuse,
                ..Default::default()
            },
            Limits::default(),
        )
        .unwrap();
        assert_eq!(conversion.summary().bytes, bytes);
        conversion.write_file(&target).unwrap();
        let (size, digest) = hash_reader(fs::File::open(&target).unwrap()).unwrap();
        assert_eq!(size, bytes);
        assert_eq!(digest, expected, "{mode}");
    }
}
