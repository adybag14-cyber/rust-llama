//! Common synthetic HF checkpoint builder and isolated test scratch.
use std::{
    collections::BTreeMap,
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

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

/// Exercise every mode exactly once for every input. The expected digest
/// covers the complete file including alignment and metadata ordering.
pub fn complete(data: &str, name: &str, cases: &[&str], source: impl Fn(&std::path::Path, &str)) {
    use llama_conformance::digest::sha256;
    use llama_convert::{Conversion, Limits, Options, OutputType};
    let tmp = Scratch::new();
    let mut seen = std::collections::BTreeSet::new();
    for row in data.lines().skip(1) {
        let [case, mode, len, digest]: [&str; 4] =
            row.split('\t').collect::<Vec<_>>().try_into().unwrap();
        assert!(cases.contains(&case));
        assert!(seen.insert((case, mode)));
        let folder = tmp.0.join(case).join(name);
        if !folder.exists() {
            source(&folder, case);
        }
        let output_type = match mode {
            "fused" | "vocab" | "f32" => OutputType::F32,
            "q8" => OutputType::Q8_0,
            "f16" | "bf16" => OutputType::parse(mode).unwrap(),
            _ => panic!("unknown fixture mode {mode}"),
        };
        let options = Options {
            model_name: Some(name.into()),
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
    }
    assert_eq!(seen.len(), cases.len() * 6);
}
