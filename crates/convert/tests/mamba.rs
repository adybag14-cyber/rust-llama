//! Mamba-1 HF conversion against full-file upstream digests.
use std::{collections::BTreeMap, fs, path::Path};
#[path = "support/spm.rs"]
mod spm;
#[path = "support/convert.rs"]
mod support;

fn source(folder: &Path, case: &str) {
    fs::create_dir_all(folder).unwrap();
    let falcon = case == "falcon-mamba";
    let half = falcon || case == "mamba-tied";
    let (class, model_type, params) = if falcon {
        (
            "FalconMambaForCausalLM",
            "falcon_mamba",
            r#","conv_kernel":4,"intermediate_size":64,"state_size":8,"time_step_rank":4,"layer_norm_epsilon":0.000001"#,
        )
    } else {
        ("MambaForCausalLM", "mamba", "")
    };
    let config = format!(
        r#"{{"architectures":["{class}"],"model_type":"{model_type}","hidden_size":32,"num_hidden_layers":2,"vocab_size":125,"bos_token_id":2,"eos_token_id":1,"pad_token_id":0,"unk_token_id":3{params}}}"#
    );
    fs::write(folder.join("config.json"), config).unwrap();
    fs::write(folder.join("tokenizer.model"), spm::vocabulary(true)).unwrap();
    let (state, rank) = if falcon { (8, 4) } else { (16, 2) };
    let mut fields = BTreeMap::from([
        (String::from("backbone.embeddings.weight"), vec![128, 32]),
        (String::from("backbone.norm_f.weight"), vec![32]),
        (String::from("lm_head.weight"), vec![128, 32]),
    ]);
    for layer in 0..2 {
        for (key, shape) in [
            ("norm.weight", vec![32]),
            ("mixer.in_proj.weight", vec![128, 32]),
            ("mixer.conv1d.weight", vec![64, 1, 4]),
            ("mixer.conv1d.bias", vec![64]),
            ("mixer.x_proj.weight", vec![rank + 2 * state, 64]),
            ("mixer.dt_proj.weight", vec![64, rank]),
            ("mixer.dt_proj.bias", vec![64]),
            ("mixer.A_log", vec![64, state]),
            ("mixer.D", vec![64]),
            ("mixer.out_proj.weight", vec![32, 64]),
        ] {
            fields.insert(format!("backbone.layers.{layer}.{key}"), shape);
        }
    }
    let mut file = support::encode(fields.clone(), half);
    let start = 8 + u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
    let mut offset = start;
    for (name, shape) in fields {
        let n = shape.iter().product::<usize>() * if half { 2 } else { 4 };
        if name.ends_with(".A_log") && !half {
            let logs = [0f32, -2., 1., 0.5, 2., -1., -3., 0.];
            for (word, x) in file[offset..offset + n]
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(logs.iter().cycle())
            {
                word.copy_from_slice(&x.to_le_bytes());
            }
        }
        if name == "lm_head.weight" && case == "mamba-tied" {
            file.copy_within(start..start + n, offset);
        }
        offset += n;
    }
    assert_eq!(offset, file.len());
    fs::write(folder.join("model.safetensors"), file).unwrap();
}

#[test]
fn complete_mamba_files() {
    support::complete(
        include_str!("../../../fixtures/inference/mamba-convert/reference.tsv"),
        "MambaProbe",
        &["mamba", "mamba-tied", "falcon-mamba"],
        source,
    );
}

#[test]
fn mamba_bounds_and_shape_rejections() {
    use llama_convert::{Conversion, Limits, Options};
    let tmp = support::Scratch::new();
    let dir = tmp.0.join("MambaProbe");
    source(&dir, "mamba-tied");
    let path = dir.join("config.json");
    let original = fs::read_to_string(&path).unwrap();
    for mutation in [
        r#""intermediate_size":65"#,
        r#""pad_vocab_size_multiple":0"#,
        r#""pad_vocab_size_multiple":4294967295"#,
        r#""ssm_cfg":{"layer":"Mamba2"}"#,
        r#""layer_norm_epsilon":-0.01"#,
    ] {
        fs::write(&path, format!("{{{mutation},{}", &original[1..])).unwrap();
        assert!(
            Conversion::prepare(&dir, Options::default(), Limits::default()).is_err(),
            "{mutation}"
        );
    }
    fs::write(&path, original).unwrap();
    let weights = dir.join("model.safetensors");
    let mut file = fs::read(&weights).unwrap();
    let key = b"[64, 1, 4]";
    let i = file.windows(key.len()).position(|x| x == key).unwrap();
    file[i..i + key.len()].copy_from_slice(b"[64, 2, 2]");
    fs::write(&weights, file).unwrap();
    assert!(Conversion::prepare(&dir, Options::default(), Limits::default()).is_err());
}

#[test]
#[ignore = "requires pinned public Mamba-130M HF weights and upstream F16 GGUF; see docs/MAMBA_CONVERT.md"]
fn published_mamba_weights() {
    use llama_conformance::digest::hash_reader;
    use llama_convert::{Conversion, Limits, Options, OutputType};
    use std::{fs::File, io::Read, path::PathBuf};
    let hf =
        PathBuf::from(std::env::var_os("LLAMA_TEST_MAMBA_HF").expect("see docs/MAMBA_CONVERT.md"));
    let reference = PathBuf::from(
        std::env::var_os("LLAMA_TEST_MAMBA_F16_ORACLE").expect("see docs/MAMBA_CONVERT.md"),
    );
    let tmp = support::Scratch::new();
    let folder = tmp.0.join("MambaProbe");
    fs::create_dir(&folder).unwrap();
    for (name, sha) in [
        (
            "config.json",
            "784825b6b6cdde47a1602278db0e66d6764169af4a8e662404701bc636a2686a",
        ),
        (
            "generation_config.json",
            "248fa733db101c19a8e3c2f311a180fdd7c769323ec2873edf7060cec9f5ee32",
        ),
        (
            "tokenizer.json",
            "b074ad869d4f45d1265ca5c9814f78604f3d7e187acc063b15dd232b27585fcf",
        ),
        (
            "tokenizer_config.json",
            "9d7016c33747c6309346e59bd7bf63bfc33c9d9366ecb7e514b3b84dc6b46acb",
        ),
        (
            "model.safetensors",
            "1a5ed29c492ef4d485df3b7c2c8109771696589855b2162ad1ba618b6067cbea",
        ),
    ] {
        let file = folder.join(name);
        std::io::copy(
            &mut File::open(hf.join(name)).unwrap(),
            &mut File::create_new(&file).unwrap(),
        )
        .unwrap();
        assert_eq!(
            hash_reader(File::open(file).unwrap()).unwrap().1,
            sha,
            "{name}"
        );
    }
    let (size, sha) = hash_reader(File::open(&reference).unwrap()).unwrap();
    assert_eq!(size, 261_786_880);
    assert_eq!(
        sha,
        "9802ddaf4297d103f7d9472e5ffef07c3f74c524d8dd0238b4b63d028912264f"
    );
    let file = tmp.0.join("converted.gguf");
    let conversion = Conversion::prepare(
        &folder,
        Options {
            model_name: Some("MambaProbe".into()),
            output_type: OutputType::F16,
            ..Default::default()
        },
        Limits::default(),
    )
    .unwrap();
    conversion.write_file(&file).unwrap();
    assert_eq!(fs::metadata(&file).unwrap().len(), size);
    let gguf = llama_gguf::Gguf::open(&reference).unwrap();
    assert_eq!(gguf.tensors.len(), 242);
    let mut ranges = Vec::new();
    for layer in 0..24 {
        let t = gguf.tensor(&format!("blk.{layer}.ssm_a")).unwrap();
        assert_eq!(t.byte_len, 1536 * 16 * 4);
        ranges.push((gguf.data_offset + t.offset, t.byte_len));
    }
    ranges.sort_unstable();
    ranges.push((size, 0));
    let mut a = File::open(&reference).unwrap();
    let mut b = File::open(&file).unwrap();
    let (mut x, mut y) = (vec![0; 65536], vec![0; 65536]);
    let (mut cursor, mut words, mut mismatches) = (0u64, 0, 0);
    for (offset, count) in ranges {
        for (end, decay) in [(offset, false), (offset + count, true)] {
            assert!(cursor <= end && end <= size);
            while cursor < end {
                let n = (end - cursor).min(x.len() as u64) as usize;
                a.read_exact(&mut x[..n]).unwrap();
                b.read_exact(&mut y[..n]).unwrap();
                if decay {
                    assert!(n.is_multiple_of(4));
                    for (u, v) in x[..n]
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .zip(y[..n].as_chunks::<4>().0)
                    {
                        let d = u32::from_le_bytes(*u).abs_diff(u32::from_le_bytes(*v));
                        assert!(d <= 1, "decay mismatch at word {words}");
                        mismatches += usize::from(d != 0);
                        words += 1;
                    }
                } else {
                    assert!(
                        x[..n] == y[..n],
                        "non-decay bytes differ at offset {cursor}"
                    );
                }
                cursor += n as u64;
            }
        }
    }
    assert_eq!(words, 589_824);
    assert!(mismatches <= 6000, "{mismatches} differing decay words");
    println!(
        "Mamba-130M: {} exact non-decay bytes; {words} decay words, {mismatches} differ by one ULP",
        size - words * 4
    );
}
