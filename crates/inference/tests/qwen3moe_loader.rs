//! Loader boundaries using the existing pinned original tokenizer metadata.
//! These generated unit inputs are not numerical expected data; independent
//! original GGUF/graph captures are replayed by the qwen3moe_check example.
use llama_conformance::digest::sha256;
use llama_gguf::{Gguf, Limits, TensorData, Value};
use llama_inference::{Error, LoadOptions, Model};
use llama_quant::DType;
use std::{
    collections::BTreeMap,
    fs,
    io::Cursor,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

#[derive(Clone)]
struct Weight {
    name: String,
    shape: Vec<u64>,
    dtype: DType,
    bytes: Vec<u8>,
}
#[derive(Clone)]
struct Spec {
    metadata: BTreeMap<String, Value>,
    weights: Vec<Weight>,
}
impl Spec {
    fn new() -> Self {
        let seed = fs::read(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../fixtures/ffi/native-context-model.gguf"),
        )
        .unwrap();
        assert_eq!(
            sha256(&seed),
            "dc7452afc12432d33ae6f3f17f04d9554ddccbfc3962be06a4be20ac06002d18"
        );
        let mut metadata = Gguf::read(Cursor::new(seed), Limits::default())
            .unwrap()
            .metadata;
        metadata.retain(|key, _| !key.starts_with("llama.") && !key.starts_with("split."));
        metadata.insert(
            "general.architecture".into(),
            Value::String("qwen3moe".into()),
        );
        metadata.insert(
            "general.name".into(),
            Value::String("bounded-qwen3-moe-loader".into()),
        );
        for (key, value) in [
            ("block_count", 2),
            ("context_length", 64),
            ("embedding_length", 4),
            ("feed_forward_length", 13),
            ("expert_feed_forward_length", 6),
            ("expert_count", 4),
            ("expert_used_count", 2),
            ("attention.head_count", 2),
            ("attention.head_count_kv", 1),
            ("attention.key_length", 2),
            ("attention.value_length", 2),
            ("rope.dimension_count", 2),
        ] {
            metadata.insert(format!("qwen3moe.{key}"), Value::U32(value));
        }
        metadata.insert(
            "qwen3moe.attention.layer_norm_rms_epsilon".into(),
            Value::F32(1e-5),
        );
        let mut spec = Self {
            metadata,
            weights: Vec::new(),
        };
        spec.weight("token_embd.weight", &[4, 512], false);
        spec.weight("output_norm.weight", &[4], true);
        for layer in 0..2 {
            for name in ["attn_norm.weight", "ffn_norm.weight"] {
                spec.weight(&format!("blk.{layer}.{name}"), &[4], true);
            }
            for name in ["attn_q_norm.weight", "attn_k_norm.weight"] {
                spec.weight(&format!("blk.{layer}.{name}"), &[2], true);
            }
            for (name, shape) in [
                ("attn_q.weight", vec![4, 4]),
                ("attn_k.weight", vec![4, 2]),
                ("attn_v.weight", vec![4, 2]),
                ("attn_output.weight", vec![4, 4]),
                ("ffn_gate_inp.weight", vec![4, 4]),
                ("ffn_gate_exps.weight", vec![4, 6, 4]),
                ("ffn_up_exps.weight", vec![4, 6, 4]),
                ("ffn_down_exps.weight", vec![6, 4, 4]),
            ] {
                spec.weight(&format!("blk.{layer}.{name}"), &shape, false);
            }
        }
        spec
    }
    fn weight(&mut self, name: &str, shape: &[u64], norm: bool) {
        let count = shape.iter().product::<u64>() as usize;
        let mut bytes = Vec::with_capacity(count * 4);
        for index in 0..count {
            let value = if norm {
                1.0f32
            } else {
                ((index * 7 % 19) as i32 - 9) as f32 / 64.0
            };
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        self.weights.push(Weight {
            name: name.into(),
            shape: shape.into(),
            dtype: DType::F32,
            bytes,
        });
    }
    fn set(&mut self, key: &str, value: Value) {
        self.metadata.insert(format!("qwen3moe.{key}"), value);
    }
    fn write(&self) -> TempModel {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "rust-llama-qwen3moe-{}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        let path = root.join("model.gguf");
        let tensors: Vec<_> = self
            .weights
            .iter()
            .map(|w| TensorData {
                name: &w.name,
                dimensions: &w.shape,
                dtype: w.dtype,
                data: &w.bytes,
            })
            .collect();
        llama_gguf::write(fs::File::create(&path).unwrap(), &self.metadata, &tensors).unwrap();
        TempModel { root, path }
    }
}
struct TempModel {
    root: PathBuf,
    path: PathBuf,
}
impl Drop for TempModel {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}
fn load(spec: &Spec) -> llama_inference::Result<Model> {
    let file = spec.write();
    Model::load_with_options(
        &file.path,
        &LoadOptions {
            context_length: 64,
            max_decoded_weight_bytes: 1 << 20,
        },
    )
}
fn expert_width(model: &Model) -> usize {
    let runtime = model.runtime_model().unwrap();
    let llama_model_runtime::Model::Moe(model) = runtime.as_ref() else {
        panic!("wrong runtime");
    };
    assert_eq!(model.kind(), llama_model_runtime::moe::MoeKind::Qwen3);
    model.config().feed_forward
}

#[test]
fn qwen3moe_loader_explicit_expert_length_and_integer_fallback_preserve_source_precedence() {
    let base = Spec::new();
    for mode in 0..4 {
        let mut spec = base.clone();
        match mode {
            0 => {}
            1 => {
                spec.metadata.remove("qwen3moe.feed_forward_length");
            }
            2 => {
                spec.metadata.remove("qwen3moe.expert_feed_forward_length");
            }
            3 => spec.set("expert_feed_forward_length", Value::U32(0)),
            _ => unreachable!(),
        }
        let model = load(&spec).unwrap();
        assert_eq!(expert_width(&model), 6);
        assert!(model.supports_generation());
        // Current decoders expose hidden rows; don't restore the obsolete
        // generation-only restriction from the draft.
        assert!(model.supports_embeddings());
        assert_eq!(model.embedding_dimensions(), 4);
        let _ = model
            .embed_tokens(&[1, 7, 2], llama_inference::Pooling::Mean, &|| false)
            .unwrap();
        assert_eq!(model.logits_for_tokens(&[1, 7, 2]).unwrap().len(), 3);
    }
}

#[test]
fn qwen3moe_loader_uniform_arrays_and_ignored_source_keys_preserve_the_same_model_identity() {
    let base = Spec::new();
    let expected = load(&base).unwrap().runtime_model().unwrap().fingerprint();
    let mut arrays = base.clone();
    for (key, value) in [
        ("expert_used_count", 2),
        ("expert_feed_forward_length", 6),
        ("feed_forward_length", 13),
        ("attention.head_count", 2),
        ("attention.head_count_kv", 1),
    ] {
        arrays.set(
            key,
            Value::Array {
                element_type: 4,
                values: vec![Value::U32(value); 2],
            },
        );
    }
    assert_eq!(
        load(&arrays)
            .unwrap()
            .runtime_model()
            .unwrap()
            .fingerprint(),
        expected
    );
    let mut ignored = base;
    ignored.set(
        "expert_weights_scale",
        Value::String("not loaded by this architecture".into()),
    );
    ignored.set("swiglu_clamp", Value::F32(0.125));
    ignored.set("expert_group_count", Value::U32(1));
    ignored.set("expert_group_used_count", Value::U32(99));
    assert_eq!(
        load(&ignored)
            .unwrap()
            .runtime_model()
            .unwrap()
            .fingerprint(),
        expected
    );
}

#[test]
fn qwen3moe_loader_invalid_counts_types_and_varying_arrays_fail_before_execution() {
    let base = Spec::new();
    for (key, value) in [
        ("expert_count", Value::U32(0)),
        ("expert_count", Value::U32(1025)),
        ("expert_used_count", Value::U32(0)),
        ("expert_used_count", Value::U32(5)),
        ("expert_group_count", Value::U32(4)),
        ("expert_count", Value::I32(4)),
        (
            "expert_used_count",
            Value::Array {
                element_type: 4,
                values: vec![Value::U32(2)],
            },
        ),
        (
            "expert_used_count",
            Value::Array {
                element_type: 5,
                values: vec![Value::I32(2); 2],
            },
        ),
    ] {
        let mut spec = base.clone();
        spec.set(key, value);
        assert!(
            matches!(load(&spec), Err(Error::Invalid(_))),
            "invalid {key}"
        );
    }
    let mut spec = base.clone();
    spec.metadata
        .remove("qwen3moe.attention.layer_norm_rms_epsilon");
    assert!(matches!(load(&spec), Err(Error::Invalid(_))));
    let mut spec = base;
    spec.set(
        "expert_used_count",
        Value::Array {
            element_type: 4,
            values: vec![Value::U32(2), Value::U32(1)],
        },
    );
    assert!(matches!(load(&spec), Err(Error::Unsupported(_))));
}

#[test]
fn qwen3moe_loader_nonimplemented_metadata_and_extra_tensors_are_checked_boundaries() {
    let base = Spec::new();
    for (key, value) in [
        ("expert_group_count", Value::U32(2)),
        ("attention.causal", Value::Bool(false)),
        ("attention.sliding_window", Value::U32(16)),
        ("attention.value_length", Value::U32(4)),
        ("rope.dimension_count", Value::U32(1)),
        ("rope.scaling.type", Value::String("invalid".into())),
        ("pooling_type", Value::U32(4)),
    ] {
        let mut spec = base.clone();
        spec.set(key, value);
        assert!(
            matches!(load(&spec), Err(Error::Unsupported(_))),
            "unsupported {key}"
        );
    }
    for extra in [
        "blk.0.ffn_up_exps.scale",
        "blk.0.ffn_gate_exps.input_scale",
        "output.bias",
    ] {
        let mut spec = base.clone();
        spec.weight(extra, &[1], false);
        assert!(
            matches!(load(&spec), Err(Error::Unsupported(_))),
            "unconsumed {extra}"
        );
    }
    let mut spec = base.clone();
    let norm = spec
        .weights
        .iter_mut()
        .find(|w| w.name == "blk.0.ffn_norm.weight")
        .unwrap();
    norm.dtype = DType::F16;
    norm.bytes = [0u8, 0x3c].repeat(4);
    assert!(matches!(load(&spec), Err(Error::Unsupported(_))));
    let file = base.write();
    assert!(
        matches!(Model::load_with_options(&file.path, &LoadOptions { context_length: 64,
        max_decoded_weight_bytes: 64 }), Err(Error::Invalid(message)) if message.contains("budget"))
    );
}

#[test]
fn qwen3moe_loader_modern_qwen3moe_pooling_and_linear_scale_remain_usable() {
    let baseline = Spec::new();
    let original = load(&baseline).unwrap();
    assert_eq!(original.default_embedding_pooling(), None);
    let mut scaled = baseline.clone();
    scaled.set("rope.scaling.factor", Value::F32(2.));
    let model = load(&scaled).unwrap();
    assert_ne!(
        model.runtime_model().unwrap().fingerprint(),
        original.runtime_model().unwrap().fingerprint()
    );
    assert_eq!(model.logits_for_tokens(&[1, 7, 2]).unwrap().len(), 3);
    let mut pooled = baseline;
    pooled.set("pooling_type", Value::U32(1));
    let model = load(&pooled).unwrap();
    assert_eq!(
        model.default_embedding_pooling(),
        Some(llama_inference::Pooling::Mean)
    );
    assert_eq!(
        model.logits_for_tokens(&[1, 7, 2]).unwrap(),
        original.logits_for_tokens(&[1, 7, 2]).unwrap()
    );
}
