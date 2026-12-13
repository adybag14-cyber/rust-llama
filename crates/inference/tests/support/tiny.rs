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
        for row in capture.lines().skip(1) {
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
