//! Deterministic GGUF construction is local; expected rows come from a
//! separately built, pinned upstream CPU library, never this Rust decoder.
use llama_conformance::digest::sha256;
use llama_gguf::{TensorData, Value, write};
use llama_inference::{LoadOptions, Model};
use llama_model_runtime::{BatchToken, Context, ContextOptions};
use llama_quant::DType;
use std::{
    collections::BTreeMap,
    fs::{self, OpenOptions},
    io::Write,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

const IDS: [u32; 8] = [1, 4, 5, 11, 3, 7, 4, 15];
const WIDTH: usize = 12;
const VOCAB: usize = 16;
const CASES: [&str; 7] = [
    "gemma",
    "gemma-f16",
    "gemma2",
    "gemma2-default",
    "gemma3",
    "gemma3-period",
    "gemma3-full",
];

struct File(PathBuf);
impl Drop for File {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}
struct Tensor {
    name: String,
    dimensions: Vec<u64>,
    dtype: DType,
    data: Vec<u8>,
}

struct Tiny {
    metadata: BTreeMap<String, Value>,
    tensors: Vec<Tensor>,
}

fn array(element_type: u32, values: impl Iterator<Item = Value>) -> Value {
    Value::Array {
        element_type,
        values: values.collect(),
    }
}
impl Tiny {
    fn new(case: &str) -> Self {
        let arch = case.split('-').next().unwrap();
        let layers = if matches!(case, "gemma3" | "gemma3-period") {
            3
        } else {
            2
        };
        let mut metadata = BTreeMap::from([
            ("general.architecture".into(), Value::String(arch.into())),
            ("general.name".into(), Value::String(case.into())),
            ("tokenizer.ggml.model".into(), Value::String("llama".into())),
            (
                "tokenizer.ggml.tokens".into(),
                array(
                    8,
                    [
                        "<unk>", "<s>", "</s>", "▁", "a", "b", "c", "d", "e", "f", "g", "h", "i",
                        "j", "k", "l",
                    ]
                    .into_iter()
                    .map(|s| Value::String(s.into())),
                ),
            ),
            (
                "tokenizer.ggml.scores".into(),
                array(6, (0..VOCAB).map(|_| Value::F32(-1.0))),
            ),
            (
                "tokenizer.ggml.token_type".into(),
                array(
                    5,
                    [2, 3, 3]
                        .into_iter()
                        .chain(std::iter::repeat_n(1, VOCAB - 3))
                        .map(Value::I32),
                ),
            ),
            ("tokenizer.ggml.add_space_prefix".into(), Value::Bool(false)),
            ("tokenizer.ggml.bos_token_id".into(), Value::U32(1)),
            ("tokenizer.ggml.eos_token_id".into(), Value::U32(2)),
            ("tokenizer.ggml.unknown_token_id".into(), Value::U32(0)),
        ]);
        for (key, value) in [
            ("context_length", 512),
            ("embedding_length", WIDTH as u32),
            ("block_count", layers),
            ("feed_forward_length", 20),
            ("attention.head_count", 2),
            ("attention.head_count_kv", 1),
            ("attention.key_length", 4),
            ("attention.value_length", 4),
            ("rope.dimension_count", 4),
        ] {
            metadata.insert(format!("{arch}.{key}"), Value::U32(value));
        }
        metadata.insert(format!("{arch}.rope.freq_base"), Value::F32(81.0));
        metadata.insert(
            format!("{arch}.attention.layer_norm_rms_epsilon"),
            Value::F32(1e-5),
        );
        if case == "gemma2" || case == "gemma3" {
            metadata.insert(format!("{arch}.attention.sliding_window"), Value::U32(3));
            metadata.insert(format!("{arch}.rope.freq_base_swa"), Value::F32(16.0));
            metadata.insert(format!("{arch}.final_logit_softcapping"), Value::F32(0.75));
        }
        if case == "gemma3-period" {
            metadata.insert(format!("{arch}.attention.sliding_window"), Value::U32(2));
            metadata.insert(
                format!("{arch}.attention.sliding_window_pattern"),
                Value::U32(3),
            );
        }
        if case == "gemma2" {
            metadata.insert(format!("{arch}.attn_logit_softcapping"), Value::F32(0.375));
        }
        if case == "gemma3" {
            metadata.insert(
                format!("{arch}.attention.sliding_window_pattern"),
                array(7, [true, false, true].into_iter().map(Value::Bool)),
            );
        }

        let mut tensors = Vec::new();
        // Exact, platform-independent dyadic entries. Norms are already in
        // GGUF representation; unlike a raw checkpoint, they need no +1.
        let mut state = 0x19ac_20ef_u32;
        let mut tensor = |name: String, dims: &[u64]| {
            let norm = name.ends_with("norm.weight");
            let mut data: Vec<u8> = (0..dims.iter().product::<u64>())
                .flat_map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let raw = ((state >> 24) as i32 - 128) as f32 / 512.0;
                    (raw + if norm { 1.0 } else { 0.0 }).to_le_bytes()
                })
                .collect();
            let half = case == "gemma-f16" && !norm;
            if half {
                data = data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .flat_map(|&word| {
                        llama_quant::f32_to_f16(f32::from_le_bytes(word)).to_le_bytes()
                    })
                    .collect();
            }
            tensors.push(Tensor {
                name,
                dimensions: dims.to_vec(),
                dtype: DType::from_id(u32::from(half)).unwrap(),
                data,
            });
        };
        tensor("token_embd.weight".into(), &[12, 16]);
        tensor("output_norm.weight".into(), &[12]);
        if case == "gemma3" {
            tensor("output.weight".into(), &[12, 16]);
        }
        for layer in 0..layers {
            let mut block =
                |name: &str, dims: &[u64]| tensor(format!("blk.{layer}.{name}.weight"), dims);
            block("attn_norm", &[12]);
            if case == "gemma2" || (case == "gemma3" && layer == 1) {
                block("attn_qkv", &[12, 16]);
            } else {
                block("attn_q", &[12, 8]);
                block("attn_k", &[12, 4]);
                block("attn_v", &[12, 4]);
            }
            if arch == "gemma3" {
                block("attn_q_norm", &[4]);
                block("attn_k_norm", &[4]);
            }
            block("attn_output", &[8, 12]);
            block("ffn_norm", &[12]);
            block("ffn_gate", &[12, 20]);
            block("ffn_up", &[12, 20]);
            block("ffn_down", &[20, 12]);
            if arch != "gemma" {
                block("post_attention_norm", &[12]);
                block("post_ffw_norm", &[12]);
            }
        }
        Self { metadata, tensors }
    }
    fn bytes(&self) -> Vec<u8> {
        let data: Vec<_> = self
            .tensors
            .iter()
            .map(|t| TensorData {
                name: &t.name,
                dimensions: &t.dimensions,
                dtype: t.dtype,
                data: &t.data,
            })
            .collect();
        let mut bytes = Vec::new();
        write(&mut bytes, &self.metadata, &data).unwrap();
        bytes
    }
    fn file(&self) -> File {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "rust-llama-gemma-{}-{}.gguf",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .unwrap();
        f.write_all(&self.bytes()).unwrap();
        File(path)
    }
    fn model(&self) -> Model {
        Model::load(&self.file().0).unwrap()
    }
}

fn batch() -> Vec<BatchToken> {
    IDS.iter()
        .enumerate()
        .map(|(i, &id)| BatchToken::token(0, i, id))
        .collect()
}

#[path = "support/native_profile.rs"]
mod native_profile;

fn capture() -> &'static str {
    native_profile::source_profile(
        include_str!("../../../fixtures/inference/gemma/rows-msvc.tsv"),
        include_str!("../../../fixtures/inference/gemma/rows-gnu.tsv"),
    )
}

#[test]
fn independent_gguf_and_per_token_native_rows() {
    let mut compared = 0;
    let mut exact = 0;
    let mut max_abs = 0f32;
    for case in CASES {
        let tiny = Tiny::new(case);
        let model = tiny.model();
        assert!(model.supports_generation());
        assert_eq!(model.model_id(), case);
        let runtime = model.runtime_model().unwrap();
        assert_eq!(runtime.architecture().name, case.split('-').next().unwrap());
        let mut ctx = Context::new(
            runtime,
            ContextOptions {
                microbatch_tokens: 3,
                ..ContextOptions::default()
            },
        )
        .unwrap();
        let rows = ctx.decode_batch(&batch()).unwrap();
        let digest = sha256(&tiny.bytes());
        let mut seen = [[false; 2]; IDS.len()];
        for row in capture().lines().skip(1) {
            let fields: Vec<_> = row.split('\t').collect();
            assert_eq!(fields.len(), 5);
            if fields[0] != case {
                continue;
            }
            assert_eq!(fields[1], digest, "{case} GGUF identity");
            let pos = fields[2].parse::<usize>().unwrap();
            let (channel, actual, width) = match fields[3] {
                "logits" => (0, rows[pos].logits.as_ref().unwrap(), VOCAB),
                "embedding" => (1, rows[pos].embedding.as_ref().unwrap(), WIDTH),
                _ => panic!("unexpected output channel"),
            };
            assert!(!std::mem::replace(&mut seen[pos][channel], true));
            let expected: Vec<f32> = fields[4]
                .split_whitespace()
                .map(|n| n.parse().unwrap())
                .collect();
            assert_eq!((actual.len(), expected.len()), (width, width));
            for (col, (&got, &want)) in actual.iter().zip(&expected).enumerate() {
                let diff = (got - want).abs();
                assert!(
                    diff <= 3e-5,
                    "{case} {} [{pos},{col}]: {got} vs {want}",
                    fields[3]
                );
                exact += usize::from(got.to_bits() == want.to_bits());
                max_abs = max_abs.max(diff);
                compared += 1;
            }
        }
        assert!(seen.iter().flatten().all(|&ok| ok));
    }
    assert_eq!(compared, CASES.len() * IDS.len() * (VOCAB + WIDTH));
    if cfg!(all(
        target_arch = "x86_64",
        any(
            all(target_os = "windows", target_env = "msvc"),
            all(target_os = "linux", target_env = "gnu")
        )
    )) {
        assert_eq!(
            exact, compared,
            "scalar profile drift: maximum absolute error {max_abs:e}"
        );
    }
    println!("Gemma CPU: {compared} values; {exact} bit-exact; max abs {max_abs:e}");
}

#[test]
fn sliding_window_preserves_rewind_checkpoint_fork_and_atomic_cancel() {
    for case in ["gemma2", "gemma3", "gemma3-period"] {
        let model = Tiny::new(case).model().runtime_model().unwrap();
        let mut ctx = Context::new(model.clone(), ContextOptions::default()).unwrap();
        let source = batch();
        ctx.decode_batch(&source[..4]).unwrap();
        let saved = ctx.save_state().unwrap();
        let before = ctx.reserved_state_bytes();
        let mut count = 0;
        let cancelled = ctx.decode_batch_with_cancel(&source[4..], || {
            count += 1;
            count == 6
        });
        assert!(matches!(
            cancelled,
            Err(llama_model_runtime::Error::Cancelled)
        ));
        assert_eq!(saved, ctx.save_state().unwrap());
        assert_eq!(before, ctx.reserved_state_bytes());
        let output = ctx.decode_batch(&source[4..]).unwrap();
        let end = ctx.save_state().unwrap();
        ctx.truncate_sequence(0, 4).unwrap();
        assert_eq!(ctx.decode_batch(&source[4..]).unwrap(), output);
        assert_eq!(ctx.save_state().unwrap(), end);
        let mut restored = Context::new(model, ContextOptions::default()).unwrap();
        restored.restore_state(&saved).unwrap();
        restored.fork_sequence(0, 1).unwrap();
        assert_eq!(restored.decode_batch(&source[4..]).unwrap(), output);
        let next = restored
            .decode_batch(&[BatchToken::token(1, 4, IDS[4])])
            .unwrap();
        assert_eq!(next[0].logits, output[0].logits);
        assert_eq!(restored.next_position(0), Some(8));
        assert_eq!(restored.next_position(1), Some(5));
        let mut changed = Tiny::new(case);
        let prefix = case.split('-').next().unwrap();
        changed
            .metadata
            .insert(format!("{prefix}.attention.sliding_window"), Value::U32(1));
        let mut other = Context::new(
            changed.model().runtime_model().unwrap(),
            ContextOptions::default(),
        )
        .unwrap();
        assert!(other.restore_state(&saved).is_err());
        assert_eq!(other.sequence_count(), 0);
    }
}

#[test]
fn token_vs_raw_input_scaling_follows_variant() {
    use llama_model_runtime::Input;
    for case in CASES {
        let model = Tiny::new(case).model().runtime_model().unwrap();
        let mut input = model
            .weight("token_embd.weight")
            .unwrap()
            .row(4)
            .unwrap()
            .to_vec();
        // Only Gemma 3 exempts raw embeddings from the graph's sqrt(width).
        if case.starts_with("gemma3") {
            for x in &mut input {
                *x *= (WIDTH as f32).sqrt();
            }
        }
        let mut ctx = Context::new(model, ContextOptions::default()).unwrap();
        let token = BatchToken::token(0, 0, 4);
        let raw = BatchToken {
            sequence: 1,
            input: Input::Embedding(input),
            ..token.clone()
        };
        let out = ctx.decode_batch(&[token, raw]).unwrap();
        assert_eq!(out[0].logits, out[1].logits);
        assert_eq!(out[0].embedding, out[1].embedding);
    }
}

#[test]
fn reject_invalid_metadata_shapes_active_dtypes_and_unconsumed_tensors() {
    for (case, key, value) in [
        ("gemma", "attention.sliding_window", Value::U32(4)),
        ("gemma2", "attention.sliding_window", Value::U32(0)),
        ("gemma2", "attention.sliding_window", Value::U32(u32::MAX)),
        ("gemma2", "attn_logit_softcapping", Value::F32(-0.1)),
        ("gemma2", "final_logit_softcapping", Value::F32(0.0)),
        (
            "gemma3",
            "attention.sliding_window_pattern",
            array(7, [Value::Bool(true)].into_iter()),
        ),
        ("gemma3", "attention.sliding_window_pattern", Value::I32(2)),
        ("gemma3", "rope.freq_base_swa", Value::F32(0.0)),
        ("gemma3", "attention.head_count_kv", Value::U32(3)),
        ("gemma3", "attention.key_length", Value::U32(3)),
        ("gemma3", "attention.value_length_swa", Value::U32(8)),
        ("gemma3", "rope.dimension_count", Value::U32(2)),
        ("gemma3", "attention.causal", Value::Bool(false)),
        ("gemma3", "block_count", Value::U32(513)),
        ("gemma3", "expert_count", Value::U32(2)),
        ("gemma3", "pooling_type", Value::U32(2)),
        (
            "gemma3",
            "attention.layer_norm_rms_epsilon",
            Value::F64(0.5),
        ),
        (
            "gemma3",
            "rope.scaling.type",
            Value::String("unknown".into()),
        ),
    ] {
        let mut tiny = Tiny::new(case);
        tiny.metadata.insert(format!("{case}.{key}"), value);
        assert!(Model::load(&tiny.file().0).is_err(), "{case}.{key}");
    }
    for name in [
        "blk.0.post_ffw_norm.weight",
        "blk.1.attn_q_norm.weight",
        "blk.2.attn_k_norm.weight",
    ] {
        let mut tiny = Tiny::new("gemma3");
        let index = tiny.tensors.iter().position(|t| t.name == name).unwrap();
        let t = &mut tiny.tensors[index];
        t.dtype = DType::from_id(1).unwrap();
        t.data.truncate(t.data.len() / 2);
        assert!(Model::load(&tiny.file().0).is_err());
        tiny.tensors.remove(index);
        assert!(Model::load(&tiny.file().0).is_err());
    }
    let mut tiny = Tiny::new("gemma3");
    tiny.tensors[0].dimensions.reverse();
    assert!(Model::load(&tiny.file().0).is_err());
    tiny.tensors[0].dimensions.reverse();
    tiny.tensors.push(Tensor {
        name: "cls.weight".into(),
        dimensions: vec![1],
        dtype: DType::from_id(0).unwrap(),
        data: vec![0; 4],
    });
    assert!(Model::load(&tiny.file().0).is_err());
}

#[test]
fn memory_admission_and_prompt_generation() {
    use llama_inference::GenerationOptions;
    for case in CASES {
        let tiny = Tiny::new(case);
        let bytes = tiny
            .tensors
            .iter()
            .map(|t| t.dimensions.iter().product::<u64>() as usize * 4)
            .sum::<usize>();
        let mut options = LoadOptions {
            context_length: 8,
            max_decoded_weight_bytes: bytes - 1,
        };
        let file = tiny.file();
        assert!(Model::load_with_options(&file.0, &options).is_err());
        options.max_decoded_weight_bytes = bytes;
        let model = Model::load_with_options(&file.0, &options).unwrap();
        assert_eq!(model.context_length(), 8);
        let predict = GenerationOptions {
            max_tokens: 3,
            ..GenerationOptions::default()
        };
        let stats = model
            .generate("ab", &predict, &|| false, &mut |_| true)
            .unwrap();
        assert_eq!(stats.prompt_tokens, 3);
        assert!(stats.completion_tokens <= 3);
        assert!(
            model
                .generate("abcdefgh", &predict, &|| false, &mut |_| true)
                .is_err()
        );
    }
}
