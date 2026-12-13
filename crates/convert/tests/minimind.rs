//! Compare the public tokenizer only. Never download files in a test.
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
    let options = Options {
        model_name: Some("MiniMindProbe".into()),
        vocab_only: true,
        output_type: OutputType::F32,
        ..Default::default()
    };
    let conversion = Conversion::prepare(&folder, options, Limits::default()).unwrap();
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
