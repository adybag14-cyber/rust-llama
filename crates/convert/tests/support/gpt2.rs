//! The existing, already-pinned synthetic GPT-2 cohort owns these byte ranges.
use std::{fs, path::Path};
pub fn tokenizer(folder: &Path) {
    let file = fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gpt-conversion/pipeline.bin"),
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
