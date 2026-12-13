//! Deterministic GGUF construction is local; expected rows come from a
//! separately built, pinned upstream CPU library, never this Rust decoder.
use llama_conformance::digest::sha256;
use llama_gguf::{TensorData, Value, write};
use llama_inference::Model;
use llama_model_runtime::{BatchToken, Context, ContextOptions};
use llama_quant::DType;
use std::{
    collections::BTreeMap,
    fs::{self, OpenOptions},
    io::Write,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

pub const IDS: [u32; 8] = [1, 4, 5, 11, 3, 7, 4, 15];
pub const VOCAB: usize = 16;
pub struct File(pub PathBuf);
impl Drop for File {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}
pub struct Tensor {
    pub name: String,
    pub dimensions: Vec<u64>,
    pub dtype: DType,
    pub data: Vec<u8>,
}

pub struct Tiny {
    pub metadata: BTreeMap<String, Value>,
    pub tensors: Vec<Tensor>,
}

pub fn array(element_type: u32, values: impl Iterator<Item = Value>) -> Value {
    Value::Array {
        element_type,
        values: values.collect(),
    }
}
impl Tiny {
    pub fn bytes(&self) -> Vec<u8> {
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
    pub fn file(&self) -> File {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "rust-llama-tiny-{}-{}.gguf",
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
    pub fn model(&self) -> Model {
        Model::load(&self.file().0).unwrap()
    }
}

pub fn batch() -> Vec<BatchToken> {
    IDS.iter()
        .enumerate()
        .map(|(i, &id)| BatchToken::token(0, i, id))
        .collect()
}

pub fn metadata(case: &str) -> BTreeMap<String, Value> {
    let arch = case.split('-').next().unwrap();
    BTreeMap::from([
        ("general.architecture".into(), Value::String(arch.into())),
        ("general.name".into(), Value::String(case.into())),
        ("tokenizer.ggml.model".into(), Value::String("llama".into())),
        (
            "tokenizer.ggml.tokens".into(),
            array(
                8,
                [
                    "<unk>", "<s>", "</s>", "▁", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j",
                    "k", "l",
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
    ])
}
pub fn generator(tensors: &mut Vec<Tensor>, half_weights: bool) -> impl FnMut(String, &[u64]) + '_ {
    // Exact, platform-independent dyadic entries. Norms are already in
    // GGUF representation; unlike a raw checkpoint, they need no +1.
    let mut state = 0x19ac_20ef_u32;
    move |name: String, dims: &[u64]| {
        let norm = name.ends_with("norm.weight");
        let mut data: Vec<u8> = (0..dims.iter().product::<u64>())
            .flat_map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let raw = ((state >> 24) as i32 - 128) as f32 / 512.0;
                (raw + if norm { 1.0 } else { 0.0 }).to_le_bytes()
            })
            .collect();
        let half = half_weights && !norm;
        if half {
            data = data
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|&word| llama_quant::f32_to_f16(f32::from_le_bytes(word)).to_le_bytes())
                .collect();
        }
        tensors.push(Tensor {
            name,
            dimensions: dims.to_vec(),
            dtype: DType::from_id(u32::from(half)).unwrap(),
            data,
        });
    }
}
#[path = "../../../platform-loader/tests/support/gnu_math.rs"]
mod gnu_math;

/// Only five cases differ. The six fields after the name are the four
/// cache layouts, then whole-batch and microbatch pooling respectively.
fn newer_gnu_capture(case: &str) -> Option<[&'static str; 6]> {
    if !gnu_math::newer_gnu_math() {
        return None;
    }
    include_str!("../../../../fixtures/inference/native-decoders/gnu-243-native.tsv")
        .lines()
        .skip(1)
        .filter_map(|row| row.split_once('\t'))
        .find(|(name, _)| *name == case)
        .map(|(_, columns)| {
            columns
                .split('\t')
                .collect::<Vec<_>>()
                .try_into()
                .expect("six GNU reference hashes")
        })
}

pub fn compare(cases: &[&str], factory: fn(&str) -> Tiny, capture: &str) {
    assert_eq!(capture.lines().count(), 1 + cases.len() * IDS.len() * 2);
    let mut total = 0;
    let mut compared = 0;
    let mut exact = 0;
    let mut max_abs = 0f32;
    for &case in cases {
        let tiny = factory(case);
        let width = tiny.metadata[&format!("{}.embedding_length", case.split('-').next().unwrap())]
            .as_u64()
            .unwrap() as usize;
        total += IDS.len() * (VOCAB + width);
        let model = tiny.model();
        assert!(model.supports_generation());
        assert_eq!(model.model_id(), case);
        let runtime = model.runtime_model().unwrap();
        assert_eq!(runtime.architecture().name, case.split('-').next().unwrap());
        let mut ctx = Context::new(
            runtime.clone(),
            ContextOptions {
                microbatch_tokens: 3,
                ..ContextOptions::default()
            },
        )
        .unwrap();
        let rows = ctx.decode_batch(&batch()).unwrap();
        compare_pooling(&model, &rows, case);
        compare_native(runtime, &rows, case);
        let digest = sha256(&tiny.bytes());
        let mut seen = [[false; 2]; IDS.len()];
        let selected = if newer_gnu_capture(case).is_some() {
            include_str!("../../../../fixtures/inference/native-decoders/gnu-243-rows.tsv")
        } else {
            capture
        };
        for row in selected.lines().skip(1) {
            let fields: Vec<_> = row.split('\t').collect();
            assert_eq!(fields.len(), 5);
            if fields[0] != case {
                continue;
            }
            assert_eq!(fields[1], digest, "{case} GGUF identity");
            let pos = fields[2].parse::<usize>().unwrap();
            let (channel, actual, width) = match fields[3] {
                "logits" => (0, rows[pos].logits.as_ref().unwrap(), VOCAB),
                "embedding" => (1, rows[pos].embedding.as_ref().unwrap(), width),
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
    assert_eq!(compared, total);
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
    println!("Decoder CPU: {compared} values; {exact} bit-exact; max abs {max_abs:e}");
}

/// Native microbatches use the same projection weights, but physically
/// different slots, all-row KQ masks and a serialized position map.
fn compare_native(
    runtime: std::sync::Arc<llama_model_runtime::Model>,
    rows: &[llama_model_runtime::TokenOutput],
    case: &str,
) {
    use llama_model_runtime::{NativeBatchToken, NativeContext, NativeContextOptions};
    let tokens = batch()
        .into_iter()
        .map(NativeBatchToken::from)
        .collect::<Vec<_>>();
    let options = NativeContextOptions {
        context_tokens: 512,
        maximum_sequences: 2,
        microbatch_tokens: 3,
        maximum_batch_tokens: 64,
        unified: false,
    };
    use llama_model_runtime::{NativeKvType, NativeProfile};
    let new = || {
        NativeContext::new_with_profile(
            runtime.clone(),
            options.clone(),
            NativeKvType::F32,
            NativeKvType::F32,
            Default::default(),
            NativeProfile::Upstream4a32c88f,
        )
        .unwrap()
    };
    compare_native_profiles(&runtime, case, &tokens);
    let mut native = new();
    assert_eq!(
        native.decode_batch(&tokens).unwrap(),
        rows,
        "{case}: native outputs"
    );
    let mut split = new();
    split.decode_batch(&tokens[..3]).unwrap();
    let state = split.save_native_state(None, 0).unwrap();
    let name = runtime.architecture().name.as_bytes();
    assert_eq!(&state[4..4 + name.len()], name);
    let mut restored = new();
    assert_eq!(
        restored.restore_native_state(&state, None, 0).unwrap(),
        state.len()
    );
    let mut calls = 0;
    assert!(
        restored
            .decode_batch_with_cancel(&tokens[3..], || {
                calls += 1;
                calls >= 4
            })
            .is_err()
    );
    assert_eq!(
        restored.save_native_state(None, 0).unwrap(),
        state,
        "{case}: native cancelled"
    );
    assert_eq!(
        restored.decode_batch(&tokens[3..]).unwrap(),
        split.decode_batch(&tokens[3..]).unwrap(),
        "{case}: native restored"
    );
    assert_eq!(
        restored.save_native_state(None, 0).unwrap(),
        native.save_native_state(None, 0).unwrap(),
        "{case}: native final state"
    );
}

/// The archived library and the pinned update differ on both some YaRN
/// metadata and the online Flash Attention numerator. Keep both oracles.
fn compare_native_profiles(
    runtime: &std::sync::Arc<llama_model_runtime::Model>,
    case: &str,
    tokens: &[llama_model_runtime::NativeBatchToken],
) {
    use llama_model_runtime::{
        NativeContext, NativeContextOptions, NativeExecutionOptions,
        NativeKvType::{F16, F32},
        NativeProfile::{Frozen, Upstream4a32c88f},
    };
    let manifest = if cfg!(all(target_os = "linux", target_env = "gnu")) {
        include_str!("../../../../fixtures/inference/native-decoders/gnu.tsv")
    } else {
        include_str!("../../../../fixtures/inference/native-decoders/msvc.tsv")
    };
    let fields = manifest
        .lines()
        .find_map(|line| {
            line.split_once('\t')
                .filter(|(name, _)| *name == case)
                .map(|(_, row)| row)
        })
        .unwrap();
    let expected: Vec<_> = match newer_gnu_capture(case) {
        Some(hashes) => hashes[..4].to_vec(),
        None => fields.split('\t').collect(),
    };
    let layouts = [
        (Upstream4a32c88f, F16, false),
        (Upstream4a32c88f, F16, true),
        (Frozen, F32, false),
        (Frozen, F16, true),
    ];
    assert_eq!(expected.len(), layouts.len());
    for ((profile, ty, flash_attention), digest) in layouts.into_iter().zip(expected) {
        if digest == "-" {
            assert!(match profile {
                Frozen => case.starts_with("domynedge-") || case == "qwen-half",
                Upstream4a32c88f => flash_attention && case == "domynedge-nonpow2",
            });
            continue;
        }
        let mut ctx = NativeContext::new_with_profile(
            runtime.clone(),
            NativeContextOptions {
                context_tokens: 512,
                maximum_sequences: 1,
                microbatch_tokens: 512,
                maximum_batch_tokens: 512,
                unified: false,
            },
            ty,
            ty,
            NativeExecutionOptions {
                flash_attention,
                ..Default::default()
            },
            profile,
        )
        .unwrap();
        let mut rows = vec![];
        for chunk in tokens.chunks(3) {
            rows.extend(ctx.decode_batch(chunk).unwrap());
        }
        let mut bytes = vec![];
        for logits in [true, false] {
            for row in &rows {
                let values = if logits { &row.logits } else { &row.embedding };
                for number in values.as_ref().unwrap() {
                    assert!(number.is_finite());
                    bytes.extend_from_slice(&number.to_le_bytes());
                }
            }
        }
        if cfg!(all(
            target_arch = "x86_64",
            any(
                all(target_os = "windows", target_env = "msvc"),
                all(target_os = "linux", target_env = "gnu")
            )
        )) {
            assert_eq!(
                sha256(&bytes),
                digest,
                "{case}: {profile:?} cache={ty:?} flash={flash_attention}"
            );
        }
    }
}

/// The complete-sequence API and the native C microbatch view deliberately
/// differ when the same sequence spans several physical graph executions.
fn compare_pooling(model: &Model, expected_rows: &[llama_model_runtime::TokenOutput], case: &str) {
    use llama_model_runtime::{
        NativeBatchToken, NativeContext, NativeContextOptions, NativeExecutionOptions,
        NativeKvType, NativeProfile, Pooling,
    };
    let fields: Vec<_> =
        include_str!("../../../../fixtures/inference/native-decoders/causal-pooling.tsv")
            .lines()
            .find(|line| line.split_once('\t').is_some_and(|(name, _)| name == case))
            .unwrap()
            .split('\t')
            .collect();
    let offset = if cfg!(all(target_os = "linux", target_env = "gnu")) {
        3
    } else {
        1
    };
    let (complete, microbatches) = match newer_gnu_capture(case) {
        Some(hashes) => (hashes[4], hashes[5]),
        None => (fields[offset], fields[offset + 1]),
    };
    let mut bytes = Vec::new();
    let ids = IDS.map(|id| id as i32);
    assert!(model.supports_embeddings());
    let modes = [Pooling::Mean, Pooling::First, Pooling::Last];
    for pooling in modes {
        let encoded = model.embed_tokens(&ids, pooling, &|| false).unwrap();
        assert_eq!(encoded.tokens.len(), expected_rows.len());
        for (got, expected) in encoded.tokens.iter().zip(expected_rows) {
            assert_eq!(got, expected.embedding.as_ref().unwrap(), "{case}");
        }
        bytes.extend(
            encoded
                .pooled
                .unwrap()
                .iter()
                .flat_map(|value| value.to_le_bytes()),
        );
    }
    assert_eq!(sha256(&bytes), complete, "{case} complete pooling");
    bytes.clear();
    // Tuple order is fixed by the upstream C API capture.
    for (sequences, unified, shared, microbatch_tokens) in [
        (1, false, false, 8),
        (1, false, false, 3),
        (2, false, false, 8),
        (2, false, false, 4),
        (2, true, false, 8),
        (2, true, false, 4),
        (2, true, true, 8),
        (2, true, true, 4),
    ] {
        let tokens: Vec<_> = batch()
            .into_iter()
            .enumerate()
            .map(|(i, t)| {
                let mut row = NativeBatchToken::from(t);
                if shared && i < 2 {
                    row.sequences = vec![0, 1];
                } else if sequences > 1 {
                    row.sequences = vec![(i % 2) as i32];
                    row.position = (i / 2) as i32 + i32::from(shared);
                }
                row
            })
            .collect();
        for mode in modes {
            let mut ctx = NativeContext::new_with_profile(
                model.runtime_model().unwrap(),
                NativeContextOptions {
                    context_tokens: 512,
                    maximum_sequences: sequences,
                    microbatch_tokens,
                    maximum_batch_tokens: 512,
                    unified,
                },
                NativeKvType::F32,
                NativeKvType::F32,
                NativeExecutionOptions {
                    embeddings: true,
                    ..Default::default()
                },
                NativeProfile::Upstream4a32c88f,
            )
            .unwrap();
            let decoded = ctx
                .decode_batch_with_pooling(&tokens, mode, || false, |_| Ok(()))
                .unwrap();
            assert_eq!(decoded.sequences.len(), sequences);
            for id in 0..sequences as i32 {
                bytes.extend(
                    decoded.sequences[&id]
                        .iter()
                        .flat_map(|value| value.to_le_bytes()),
                );
            }
        }
    }
    assert_eq!(sha256(&bytes), microbatches, "{case} microbatch pooling");
}
