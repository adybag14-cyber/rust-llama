//! Common synthetic HF checkpoint builder and isolated test scratch.
use std::{
    collections::BTreeMap,
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

pub fn vocabulary(prefix: bool) -> Vec<u8> {
    // SentencePiece ModelProto; Piece fields: bytes, F32 score and type.
    let mut result = Vec::new();
    for i in 0..128u8 {
        let (name, kind) = match i {
            0 => ("<pad>".to_owned(), 3),
            1 => ("<eos>".to_owned(), 3),
            2 => ("<bos>".to_owned(), 3),
            3 => ("<unk>".to_owned(), 2),
            4..=29 => (((b'a' + i - 4) as char).to_string(), 1),
            30 if prefix => (String::from("\u{2581}"), 1),
            _ => (format!("word{i}"), 1),
        };
        let mut entry = vec![10, name.len() as u8];
        entry.extend_from_slice(name.as_bytes());
        entry.push(21);
        entry.extend_from_slice(&(-f32::from(i)).to_le_bytes());
        entry.extend_from_slice(&[24, kind]);
        result.extend_from_slice(&[10, entry.len() as u8]);
        result.extend_from_slice(&entry);
    }
    result
}
pub fn encode(tensors: BTreeMap<String, Vec<usize>>, half: bool) -> Vec<u8> {
    let mut payload = Vec::new();
    let mut header = String::from("{");
    let mut seed = 0x41399228u32;
    for (name, shape) in tensors {
        let start = payload.len();
        for _ in 0..shape.iter().product::<usize>() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let value = ((seed >> 16) as i32 - 32768) as f32 / 131072.;
            if half {
                payload.extend_from_slice(&llama_quant::f32_to_f16(value).to_le_bytes());
            } else {
                payload.extend_from_slice(&value.to_le_bytes());
            }
        }
        let dtype = if half { "F16" } else { "F32" };
        header.push_str(&format!(
            r#""{name}":{{"dtype":"{dtype}","shape":{shape:?},"data_offsets":[{start},{}]}},"#,
            payload.len()
        ));
    }
    header.pop();
    header.push('}');
    while !header.len().is_multiple_of(8) {
        header.push(' ');
    }
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    out.extend(payload);
    out
}
pub struct Scratch(pub PathBuf);
impl Scratch {
    pub fn new() -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "llama-convert-synthetic-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
