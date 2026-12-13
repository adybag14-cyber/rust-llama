//! Self-contained SentencePiece + Safetensors inputs. Expectations are
//! captured from the external upstream converter, not the Rust writer.
use llama_conformance::digest::sha256;
use llama_convert::{Conversion, Limits, Options, OutputType};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};
fn vocabulary() -> Vec<u8> {
    // SentencePiece ModelProto; Piece fields: bytes, F32 score and type.
    let mut result = Vec::new();
    for i in 0..128u8 {
        let (name, kind) = match i {
            0 => ("<pad>".to_owned(), 3),
            1 => ("<eos>".to_owned(), 3),
            2 => ("<bos>".to_owned(), 3),
            3 => ("<unk>".to_owned(), 2),
            4..=29 => (((b'a' + i - 4) as char).to_string(), 1),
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
fn checkpoint(family: &str, half: bool, extra: usize) -> Vec<u8> {
    let mut tensors = BTreeMap::new();
    let mut add = |name: String, shape: &[usize]| {
        tensors.insert(name, shape.to_vec());
    };
    add("model.embed_tokens.weight".into(), &[128 + extra, 16]);
    add("model.norm.weight".into(), &[16]);
    add("lm_head.weight".into(), &[128, 16]);
    for i in 0..2 {
        let mut block =
            |name: &str, shape: &[usize]| add(format!("model.layers.{i}.{name}.weight"), shape);
        block("input_layernorm", &[16]);
        block("post_attention_layernorm", &[16]);
        if family != "gemma" {
            block("pre_feedforward_layernorm", &[16]);
            block("post_feedforward_layernorm", &[16]);
        }
        if family == "gemma3" {
            block("self_attn.q_norm", &[8]);
            block("self_attn.k_norm", &[8]);
        }
        block("self_attn.q_proj", &[16, 16]);
        block("self_attn.k_proj", &[8, 16]);
        block("self_attn.v_proj", &[8, 16]);
        block("self_attn.o_proj", &[16, 16]);
        block("mlp.gate_proj", &[32, 16]);
        block("mlp.up_proj", &[32, 16]);
        block("mlp.down_proj", &[16, 32]);
    }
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
fn source(folder: &Path, family: &str, half: bool, extra: usize) {
    let (arch, model, more) = match family {
        "gemma" => ("GemmaForCausalLM", "gemma", ""),
        "gemma2" => (
            "Gemma2ForCausalLM",
            "gemma2",
            r#","sliding_window":3,"attn_logit_softcapping":50.0,"final_logit_softcapping":30.0"#,
        ),
        "gemma3" => (
            "Gemma3ForCausalLM",
            "gemma3_text",
            r#","sliding_window":3,"sliding_window_pattern":2,"final_logit_softcapping":30.0,"rope_local_base_freq":10000.0"#,
        ),
        _ => panic!("fixture family"),
    };
    let json = format!(
        r#"{{"architectures":["{arch}"],"model_type":"{model}","hidden_size":16,"intermediate_size":32,"num_attention_heads":2,"num_key_value_heads":1,"num_hidden_layers":2,"head_dim":8,"max_position_embeddings":512,"vocab_size":128,"rms_norm_eps":0.000001,"rope_theta":1000000.0,"bos_token_id":2,"eos_token_id":1,"pad_token_id":0,"unk_token_id":3{more}}}"#
    );
    fs::create_dir_all(folder).unwrap();
    fs::write(folder.join("config.json"), json).unwrap();
    fs::write(folder.join("tokenizer.model"), vocabulary()).unwrap();
    fs::write(
        folder.join("model.safetensors"),
        checkpoint(family, half, extra),
    )
    .unwrap();
}

struct Scratch(PathBuf);
impl Scratch {
    fn new() -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "llama-convert-gemma-{}-{}",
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

#[test]
fn matches_pinned_converter_whole_files() {
    let tmp = Scratch::new();
    let data = include_str!("../../../fixtures/inference/gemma-convert/reference.tsv");
    let mut count = 0;
    for row in data.lines().skip(1) {
        let [case, mode, len, digest]: [&str; 4] =
            row.split('\t').collect::<Vec<_>>().try_into().unwrap();
        let folder = tmp.0.join(case).join("GemmaProbe");
        if !folder.exists() {
            let (family, variant) = case.split_once('-').unwrap();
            source(
                &folder,
                family,
                variant == "half",
                if variant == "extra" { 3 } else { 0 },
            );
        }
        let output_type = match mode {
            "fused" | "vocab" => OutputType::F32,
            "q8" => OutputType::Q8_0,
            x => OutputType::parse(x).unwrap(),
        };
        let options = Options {
            model_name: Some("GemmaProbe".into()),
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
    assert_eq!(count, 42);
}

#[test]
fn invalid_geometry_caps_and_tokenizers_fail_before_publication() {
    let tmp = Scratch::new();
    let folder = tmp.0.join("GemmaProbe");
    source(&folder, "gemma3", false, 0);
    let config = folder.join("config.json");
    let original = fs::read_to_string(&config).unwrap();
    for (old, new) in [
        (r#""vocab_size":128"#, r#""vocab_size":129"#),
        (
            r#""sliding_window":3"#,
            r#""attn_logit_softcapping":1.5,"sliding_window":3"#,
        ),
    ] {
        fs::write(&config, original.replace(old, new)).unwrap();
        assert!(Conversion::prepare(&folder, Options::default(), Limits::default()).is_err());
    }
    fs::write(&config, original).unwrap();
    fs::remove_file(folder.join("tokenizer.model")).unwrap();
    assert!(Conversion::prepare(&folder, Options::default(), Limits::default()).is_err());
}
