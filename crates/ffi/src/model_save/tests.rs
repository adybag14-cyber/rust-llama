//! Original model-saver captures from the frozen source and pinned upstream.
//! Both MSVC and GNU C++ libraries produced the same bytes for these cases.
use super::*;
use llama_conformance::digest::sha256;
use llama_gguf::{Gguf, TensorData};

const CASES: &[(usize, &str, &str)] = &[
    (
        0,
        "24dbf9acce44ec8db1a0c9f59a96dfbe88bc59cfed280c1f682cf72ba57ef45e",
        "5d365e192ae23ad0deadd8985c9aafd3609c299ab132c560fd92a95b7dc90b0a",
    ),
    (
        1,
        "44683b33e44ecc4352fa054b2bc19882c744e2b8399663291a114cd8af719df0",
        "fb88a06f97b322cee684ad10d57d770ff87b04696afd07499ab2735f2cbd3e15",
    ),
    (
        2,
        "212827e4dbfd057fdcd0394e4d48081c8d24e2dddfd0449898104c9c583df73c",
        "7020a604fcaacb33c52902b2cc0a3b07dcab90d51e532010bed3ea82f4cf1ff0",
    ),
    (
        3,
        "f0300b55e129ba2ffade22f0ddaee6776dd011f35ef19a22490828a6fd087294",
        "c57fa702b6743546f23363af33f6ebb4898a17ce58b9ecc7dc22c3d88714cd26",
    ),
    (
        4,
        "9f7eda763d059433ade5ebbab868d89fcf84d48a4fe78f72de3d3d1494297e09",
        "15af306ab0139d57deb834e7032f8c537e3edf5576b65f15c3593cc014fc6b98",
    ),
    (
        5,
        "e213a155cb363630c299d1d548032b92dbc7b1b08ed657a0738700a1e949d8f3",
        "e0d41b1b2074efb81e0d00ce489d020fa20bec02d675029ed565ddf7781dbe0c",
    ),
    (
        6,
        "2afabb05e9e2300523e606111096ef1ac33697efcf7174ac6f748c6e40508afb",
        "04cdf7cb017a7aa4dbfdb61dbd2854a0a67836fd949ddb8cdd203bf27de64156",
    ),
    (
        7,
        "38b61f932f3c5f7dea24e3e87c63dccae8e7a70bf0736f6e26f65774e7fd7124",
        "5ea43f6b0ed92d1f578b192604d919ce62b8b0d33413b9978d52a189fcb4fec2",
    ),
    (
        14,
        "16af1fdbe1a37d9b1b98a3a46f817c2e56fa957b320787dd215e49b457454ff5",
        "adcc06e51ea56774233abe74b8f833ba32f3d603df6077ddcec588d6c9a7e6d0",
    ),
    (
        15,
        "9d5a97c03cb1aa61557b19c1813975940311ef750246f95a1f7b48116c2a1934",
        "387a09677ada3f9c1830984c988ba4467437ea45004a814766ce91559a6b5e5b",
    ),
    (
        16,
        "0680c50c09b5c17b6af154fbee8dd28981352324f902146ac432bb4b177bd8ab",
        "8ca4e0f8be181f29cf3602936c6c4ea28d2a00312152357fea05d26a753d9392",
    ),
    (
        17,
        "92d59fb3af281b4e69258fb18d6f2fe5adb548842f4254d3521e06beb36dac2c",
        "e326a459cc23a48b2bbee480dfbdc811a1921995f4738372e02908bec873ea2d",
    ),
    (
        18,
        "be110bb75a3f2374b9973358555f113f570a68f084eec0950143521edf7818ac",
        "d6c65af5fab44b788bf74b7fc5e5bd722c014175a3b9a60e1f08748c6081a6d6",
    ),
    (
        19,
        "1cf3d07bb15e6eebf05695fac43a7443cfff80c61cbe652f8e7d3b5058d0f7a0",
        "0f5ed01df9ad7e4e7cb51f7374e5ead0d279c572845ff619c44bf11d40b024c8",
    ),
    (
        20,
        "e133b03c5386b103bf535d916f8489e7cf2a2fd6666dd8f88f7c3d7bb8ad1417",
        "5c54a950d5ca52f7b421ebb5b5e6b9e249585235b0690efcc5c392e7a66e6220",
    ),
    (
        21,
        "3e46481c8b0825d23e7a74b45d6262c4acf7ae17275a75363e3e40a75a407f64",
        "a667f7162c4354942c4e8e41a4d34a081f0c426866b6cb19e6016fce26ef15e0",
    ),
];

struct Directory(PathBuf);
impl Directory {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "llama-save-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn variant(path: &Path, case: usize) {
    let source =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/ffi/native-context-model.gguf");
    let mut g = Gguf::open(source).unwrap();
    let mut metadata = g.metadata.clone();
    let mut set = |k: &str, v: Value| {
        metadata.insert(k.into(), v);
    };
    use llama_gguf::MetadataValue::{Bool, F32, String as Text, U32};
    match case {
        4 => {
            set("general.name", Text("alternate".into()));
            set("llama.context_length", U32(1024));
            set("llama.attention.layer_norm_rms_epsilon", F32(0.0001));
            set("llama.rope.freq_base", F32(500000.0));
            set("llama.rope.scaling.original_context_length", U32(256));
            set("llama.rope.scaling.type", Text("linear".into()));
            set("llama.rope.scaling.factor", F32(2.0));
        }
        5 => {
            set("tokenizer.ggml.padding_token_id", U32(0));
            set("tokenizer.ggml.add_eos_token", Bool(true));
            set("tokenizer.ggml.add_bos_token", Bool(false));
            set("tokenizer.ggml.add_space_prefix", Bool(false));
        }
        6 | 7 => set("llama.block_count", U32(if case == 6 { 1 } else { 3 })),
        14 => {
            set("llama.rope.scaling.type", Text("yarn".into()));
            set("llama.rope.scaling.original_context_length", U32(128));
            set("llama.rope.scaling.factor", F32(3.5));
            set("llama.rope.scaling.yarn_attn_factor", F32(1.5));
            set("llama.rope.scaling.yarn_ext_factor", F32(0.625));
            set("llama.rope.scaling.yarn_beta_fast", F32(2.0));
            set("llama.rope.scaling.yarn_beta_slow", F32(0.75));
        }
        15 => {
            set("llama.embedding_length", U32(32));
            set("llama.feed_forward_length", U32(32));
            set("llama.attention.head_count", U32(4));
            set("llama.attention.head_count_kv", U32(2));
            set("llama.rope.dimension_count", U32(8));
            set("general.file_type", U32(7));
        }
        16 | 18 => {
            set("tokenizer.ggml.model", Text("gpt2".into()));
            set("tokenizer.ggml.pre", Text("gpt-2".into()));
            let pairs: &[&str] = if case == 16 {
                &["a b", "b c", "ab c"]
            } else {
                &["a b", "a b", "ab c", "b c", "ab c"]
            };
            set(
                "tokenizer.ggml.merges",
                Value::Array {
                    element_type: 8,
                    values: pairs.iter().map(|&s| Text(s.into())).collect(),
                },
            );
        }
        19 => {
            set("tokenizer.ggml.pre", Text("default".into()));
            for (j, key) in ["fim_pre", "fim_suf", "fim_mid", "eot", "eom"]
                .iter()
                .enumerate()
            {
                set(
                    &format!("tokenizer.ggml.{key}_token_id"),
                    U32(10 + j as u32),
                );
            }
        }
        _ => {}
    }
    let mut arrays = Vec::new();
    for mut t in g.tensors.clone() {
        if (case == 1 && t.name.ends_with(".bias"))
            || (case == 2 && t.name == "output.weight")
            || (case == 6 && t.name.starts_with("blk.1."))
        {
            continue;
        }
        let mut data = g.read_tensor(&t.name).unwrap();
        if (case == 3 && t.dimensions.len() == 2) || (case == 17 && t.dimensions.len() == 1) {
            t.dtype = DType::F16;
            data = data
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|word| llama_quant::f32_to_f16(f32::from_le_bytes(*word)).to_le_bytes())
                .collect();
        } else if case == 15 {
            let rows = if matches!(t.name.as_str(), "token_embd.weight" | "output.weight") {
                512
            } else if t.name.contains(".attn_k.") || t.name.contains(".attn_v.") {
                16
            } else {
                32
            };
            if t.dimensions.len() == 1 {
                t.dimensions = vec![rows];
                data = 1.0f32.to_le_bytes().repeat(rows as usize);
            } else {
                t.dimensions = vec![32, rows];
                if t.name.contains(".attn_output.") {
                    data = (0..1024)
                        .flat_map(|i| {
                            if i % 33 == 0 {
                                1.0f32.to_le_bytes()
                            } else {
                                0.0f32.to_le_bytes()
                            }
                        })
                        .collect();
                } else {
                    t.dtype = DType::Q8_0;
                    data.clear();
                    for row in 0..rows {
                        data.extend([0, 36]);
                        for j in 0..32 {
                            data.push((((32 * row + j) % 13) as i8 - 6) as u8);
                        }
                    }
                }
            }
        }
        if case == 7 && t.name.starts_with("blk.1.") {
            let mut duplicate = t.clone();
            duplicate.name = duplicate.name.replace("blk.1.", "blk.2.");
            arrays.push((duplicate, data.clone()));
        }
        arrays.push((t, data));
    }
    if (20..=21).contains(&case) {
        let mut descriptor = arrays[0].0.clone();
        descriptor.name = "rope_freqs.weight".into();
        descriptor.dimensions = vec![1];
        descriptor.dtype = DType::F32;
        let value = if case == 20 { 1f32 } else { 1.625f32 };
        arrays.push((descriptor, value.to_le_bytes().to_vec()));
    }
    let tensors: Vec<_> = arrays
        .iter()
        .map(|(t, data)| TensorData {
            name: &t.name,
            dimensions: &t.dimensions,
            dtype: t.dtype,
            data,
        })
        .collect();
    llama_gguf::write(fs::File::create(path).unwrap(), &metadata, &tensors).unwrap();
}

struct Loaded(*mut ModelHandle);
impl Loaded {
    fn new(path: &Path, vocab_only: bool) -> Self {
        let name = CString::new(path.to_str().unwrap()).unwrap();
        let model = unsafe {
            model::llama_model_load_from_file(
                name.as_ptr(),
                LlamaModelParams {
                    n_gpu_layers: 0,
                    use_extra_bufts: 0,
                    load_mode: 0,
                    vocab_only: u8::from(vocab_only),
                    ..Default::default()
                },
            )
        };
        assert!(!model.is_null(), "load: {:?}", unsafe {
            CStr::from_ptr(llama_rust_last_error())
        });
        Self(model)
    }
    fn fingerprint(&self) -> u64 {
        let model = unsafe { &*self.0 }
            .data
            .model
            .as_ref()
            .unwrap()
            .runtime_model()
            .unwrap();
        let Model::Llama(llama) = model.as_ref() else {
            panic!()
        };
        llama.fingerprint()
    }
}
impl Drop for Loaded {
    fn drop(&mut self) {
        unsafe { model::llama_model_free(self.0) };
    }
}

#[test]
fn original_complete_files_roundtrip_after_input_removal() {
    let dir = Directory::new();
    let input = dir.0.join("input.gguf");
    let output = dir.0.join("model.gguf");
    let path = CString::new(output.to_str().unwrap()).unwrap();
    for &(case, old, current) in CASES {
        variant(&input, case);
        let loaded = Loaded::new(&input, false);
        fs::remove_file(&input).unwrap();
        unsafe { &*loaded.0 }
            .save_gguf_as(&output, SaveDialect::Frozen)
            .unwrap();
        assert_eq!(sha256(&fs::read(&output).unwrap()), old, "frozen {case}");
        unsafe {
            llama_model_save_to_file(loaded.0, path.as_ptr());
        }
        assert_eq!(
            sha256(&fs::read(&output).unwrap()),
            current,
            "upstream {case}"
        );
        assert_eq!(
            Loaded::new(&output, false).fingerprint(),
            loaded.fingerprint(),
            "reloaded model {case}"
        );
    }
}

#[test]
fn refused_save_and_late_write_failure_preserve_destination() {
    let dir = Directory::new();
    let input = dir.0.join("input.gguf");
    let output = dir.0.join("saved.gguf");
    variant(&input, 0);
    let vocab = Loaded::new(&input, true);
    fs::write(&output, b"original").unwrap();
    let path = CString::new(output.to_str().unwrap()).unwrap();
    unsafe {
        llama_model_save_to_file(vocab.0, path.as_ptr());
        assert!(
            !CStr::from_ptr(llama_rust_last_error())
                .to_bytes()
                .is_empty()
        );
        llama_model_save_to_file(ptr::null(), path.as_ptr());
        assert!(
            !CStr::from_ptr(llama_rust_last_error())
                .to_bytes()
                .is_empty()
        );
    }
    assert!(
        publish(&output, Destination::Replace, |w| {
            w.write_all(b"incomplete").unwrap();
            Err("injected after first write".into())
        })
        .is_err()
    );
    assert_eq!(fs::read(&output).unwrap(), b"original");
    assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 2);
}

#[test]
fn cli_publish_cannot_replace_a_competing_output() {
    let dir = Directory::new();
    let output = dir.0.join("result.gguf");
    let result = publish(&output, Destination::CreateNew, |w| {
        w.write_all(b"trained").unwrap();
        fs::write(&output, b"competitor").unwrap();
        Ok(7)
    });
    assert!(result.is_err());
    assert_eq!(fs::read(&output).unwrap(), b"competitor");
    assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 1);
}

/// Independent scalar heads from the archive and 4a32c88f. This exercises
/// both by-value C parameter structs, not only the safe NativeProfile switch.
#[test]
fn versioned_context_constructors_preserve_flash_precision() {
    use crate::batch::llama_batch_get_one;
    use crate::context::{
        llama_decode, llama_free, llama_get_logits_ith, llama_init_from_model,
        llama_rust_4a32c88f_context_default_params, llama_rust_4a32c88f_init_from_model,
    };
    let dir = Directory::new();
    let input = dir.0.join("versioned.gguf");
    variant(&input, 15);
    assert_eq!(
        sha256(&fs::read(&input).unwrap()),
        "2a923d969bf69177b1529aff2675047b8ead7c0c40e6dd80aaad440f999048df"
    );
    let model = Loaded::new(&input, false);
    for (current, expected) in [
        (
            false,
            "36bd035fe2d6974a847cb1b13270860a3484c77f154e5d5d612e22a2eb5a9434",
        ),
        (
            true,
            "3f506ffde238c0617a86e2980fb7b36e5a48b906bc7bed930265bc32f68b2732",
        ),
    ] {
        let mut bytes = vec![];
        unsafe {
            let mut params = llama_rust_4a32c88f_context_default_params();
            params.n_ctx = 512;
            params.n_batch = 512;
            params.n_ubatch = 512;
            params.n_threads = 1;
            params.n_threads_batch = 1;
            params.flash_attn_type = 1;
            params.pooling_type = 0;
            params.type_k = 1;
            params.type_v = 1;
            let ctx = if current {
                llama_rust_4a32c88f_init_from_model(model.0, params)
            } else {
                llama_init_from_model(model.0, params.into())
            };
            assert!(!ctx.is_null());
            for mut token in [1, 4, 5, 11, 3, 7, 4, 15] {
                let batch = llama_batch_get_one(&mut token, 1);
                assert_eq!(llama_decode(ctx, batch), 0);
                let out = llama_get_logits_ith(ctx, 0);
                assert!(!out.is_null());
                for x in std::slice::from_raw_parts(out, 512) {
                    bytes.extend_from_slice(&x.to_le_bytes());
                }
            }
            llama_free(ctx);
        }
        if cfg!(all(
            target_arch = "x86_64",
            any(
                all(target_os = "linux", target_env = "gnu"),
                all(target_os = "windows", target_env = "msvc")
            )
        )) {
            assert_eq!(sha256(&bytes), expected);
        }
    }
}
