//! Owned Llama, Qwen2, Qwen3, Mamba-1 and BERT execution in native Rust.
//!
//! Dense and packed quantized matrix paths execute source-derived equations.
//! The strict sequential Context API and the separately bounded NativeContext
//! compatibility cache have distinct state contracts. The latter supports the
//! measured partial C ABI in llama-ffi; neither API claims every architecture,
//! cache type or backend from the frozen source. No original llama/ggml object
//! or external numerical library is linked into this crate.
#![forbid(unsafe_code)]

pub mod adapters;
pub mod bert;
pub mod bloom;
pub mod context;
pub mod falcon;
pub mod fixtures;
pub mod gemma;
pub mod gpt2;
pub mod gptneox;
pub mod llama;
pub mod mamba;
pub mod math;
pub mod mpt;
pub mod olmo;
pub mod olmo2;
pub mod phi;
pub mod phi2;
pub mod phi3;
pub mod qwen2;
pub mod qwen2moe;
pub mod qwen3;
pub mod qwen3moe;
pub mod registry;
pub mod serial;
pub mod starcoder;
pub mod starcoder2;
mod state;
pub mod training;

pub use adapters::{AdapterSet, Lora};
pub use bert::{BertConfig, BertLayer, BertModel, BertWeights, Encoded, Pooling};
pub use bloom::{BloomConfig, BloomLayer, BloomModel, BloomWeights};
pub use context::{
    BatchToken, Context, ContextCheckpoint, ContextOptions, Input, NativeBatchToken, NativeContext,
    NativeContextOptions, NativeExecutionOptions, NativeExecutionStats, NativeKvType, NativeState,
    NativeTrainingBatch, NativeTrainingCache, NativeTrainingOptions, OutputSelection, TokenOutput,
};
pub use falcon::{FalconConfig, FalconLayer, FalconModel, FalconWeights};
pub use fixtures::{SmokeReport, smoke_demo};
pub use gemma::{Gemma2Config, GemmaConfig, GemmaLayer, GemmaModel, GemmaQkv, GemmaWeights};
pub use gpt2::{Gpt2Config, Gpt2Layer, Gpt2Model, Gpt2Weights};
pub use gptneox::{GptNeoXConfig, GptNeoXLayer, GptNeoXModel, GptNeoXWeights};
pub use llama::{LlamaConfig, LlamaLayer, LlamaModel, LlamaWeights};
pub use mamba::{MambaConfig, MambaLayer, MambaModel, MambaWeights};
pub use math::Matrix;
pub use mpt::{MptConfig, MptLayer, MptModel, MptWeights};
pub use olmo::{OlmoConfig, OlmoLayer, OlmoModel, OlmoQkv, OlmoWeights};
pub use olmo2::{Olmo2Config, Olmo2Layer, Olmo2Model, Olmo2Qkv, Olmo2Weights};
pub use phi::{PhiConfig, PhiQkv, PhiRope};
pub use phi2::{Phi2Layer, Phi2Model, Phi2Weights};
pub use phi3::{Phi3Layer, Phi3Model, Phi3Weights};
pub use qwen2::{Qwen2Config, Qwen2Layer, Qwen2Model, Qwen2Qkv, Qwen2Weights};
pub use qwen2moe::{Qwen2MoeConfig, Qwen2MoeLayer, Qwen2MoeModel, Qwen2MoeTrace, Qwen2MoeWeights};
pub use qwen3::{Qwen3Config, Qwen3Layer, Qwen3Model, Qwen3Qkv, Qwen3Weights};
pub use qwen3moe::{Qwen3MoeConfig, Qwen3MoeLayer, Qwen3MoeModel, Qwen3MoeTrace, Qwen3MoeWeights};
pub use serial::{
    SerialConfig, SerialFamily, SerialFfn, SerialLayer, SerialModel, SerialNorm, SerialRope,
    SerialScales, SerialVocabulary, SerialWeights,
};
pub use starcoder::{StarcoderConfig, StarcoderLayer, StarcoderModel, StarcoderWeights};
pub use starcoder2::{
    Starcoder2Config, Starcoder2Layer, Starcoder2Model, Starcoder2Qkv, Starcoder2Weights,
};

use std::fmt;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    Shape(String),
    InvalidConfig(String),
    NonFinite(String),
    InvalidToken { token: u32, vocabulary: usize },
    InvalidPosition { expected: usize, actual: usize },
    ContextFull { maximum: usize },
    InvalidSequence(i32),
    MissingSequence(i32),
    SequenceLimit { maximum: usize },
    SequenceExists(i32),
    UnsupportedArchitecture(String),
    Unsupported(String),
    InvalidAdapter(String),
    InvalidState(String),
    Cancelled,
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape(s) => write!(f, "shape error: {s}"),
            Self::InvalidConfig(s) => write!(f, "invalid configuration: {s}"),
            Self::NonFinite(s) => write!(f, "non-finite value: {s}"),
            Self::InvalidToken { token, vocabulary } => {
                write!(f, "token {token} is outside vocabulary of {vocabulary}")
            }
            Self::InvalidPosition { expected, actual } => {
                write!(f, "expected sequence position {expected}, got {actual}")
            }
            Self::ContextFull { maximum } => write!(f, "context limit {maximum} reached"),
            Self::InvalidSequence(s) => write!(f, "invalid negative sequence id {s}"),
            Self::MissingSequence(s) => write!(f, "sequence {s} does not exist"),
            Self::SequenceLimit { maximum } => write!(f, "sequence limit {maximum} reached"),
            Self::SequenceExists(s) => write!(f, "sequence {s} already exists"),
            Self::UnsupportedArchitecture(s) => write!(
                f,
                "architecture {s} has no executable implementation in this checkpoint"
            ),
            Self::Unsupported(s) => write!(f, "not implemented in this checkpoint: {s}"),
            Self::InvalidAdapter(s) => write!(f, "invalid adapter: {s}"),
            Self::InvalidState(s) => write!(f, "invalid state: {s}"),
            Self::Cancelled => f.write_str("execution cancelled; no sequence changes committed"),
        }
    }
}
impl std::error::Error for Error {}

/// Validated autoregressive model. BERT is exposed separately as an encoder.
#[derive(Debug, Clone)]
pub enum Model {
    Llama(LlamaModel),
    Mamba(MambaModel),
    Olmo(OlmoModel),
    Olmo2(Olmo2Model),
    Serial(SerialModel),
    Qwen2(Qwen2Model),
    Qwen2Moe(Qwen2MoeModel),
    Qwen3(Qwen3Model),
    Qwen3Moe(Qwen3MoeModel),
    Gemma(GemmaModel),
    Gpt2(Gpt2Model),
    Starcoder(StarcoderModel),
    Starcoder2(Starcoder2Model),
    Phi2(Phi2Model),
    Phi3(Phi3Model),
    Bloom(BloomModel),
    Mpt(MptModel),
    Falcon(FalconModel),
    GptNeoX(GptNeoXModel),
}
impl Model {
    pub fn architecture(&self) -> &'static registry::Architecture {
        match self {
            Self::Llama(_) => &registry::ARCHITECTURES[1],
            Self::Mamba(_) => &registry::ARCHITECTURES[60],
            Self::Olmo(_) => &registry::ARCHITECTURES[70],
            Self::Olmo2(_) => &registry::ARCHITECTURES[71],
            Self::Serial(m) => &registry::ARCHITECTURES[m.family().architecture_index()],
            Self::Qwen2(_) => &registry::ARCHITECTURES[24],
            Self::Qwen2Moe(_) => &registry::ARCHITECTURES[25],
            Self::Qwen3(_) => &registry::ARCHITECTURES[28],
            Self::Qwen3Moe(_) => &registry::ARCHITECTURES[29],
            Self::Gemma(m) => {
                &registry::ARCHITECTURES[if m.config().second_generation.is_some() {
                    52
                } else {
                    51
                }]
            }
            Self::Gpt2(_) => &registry::ARCHITECTURES[7],
            Self::Starcoder(_) => &registry::ARCHITECTURES[11],
            Self::Starcoder2(_) => &registry::ARCHITECTURES[59],
            Self::Phi2(_) => &registry::ARCHITECTURES[40],
            Self::Phi3(_) => &registry::ARCHITECTURES[41],
            Self::Bloom(_) => &registry::ARCHITECTURES[21],
            Self::Mpt(_) => &registry::ARCHITECTURES[10],
            Self::Falcon(_) => &registry::ARCHITECTURES[4],
            Self::GptNeoX(_) => &registry::ARCHITECTURES[9],
        }
    }
    pub fn width(&self) -> usize {
        match self {
            Self::Llama(m) => m.config().width,
            Self::Mamba(m) => m.config().width,
            Self::Olmo(m) => m.config().width,
            Self::Olmo2(m) => m.config().width,
            Self::Serial(m) => m.config().width,
            Self::Qwen2(m) => m.config().width,
            Self::Qwen3(m) => m.config().width,
            Self::Qwen3Moe(m) => m.config().attention.width,
            Self::Qwen2Moe(m) => m.config().attention.width,
            Self::Gemma(m) => m.config().width,
            Self::Gpt2(m) => m.config().width,
            Self::Starcoder(m) => m.config().width,
            Self::Starcoder2(m) => m.config().width,
            Self::Phi2(m) => m.config().width,
            Self::Phi3(m) => m.config().width,
            Self::Bloom(m) => m.config().width,
            Self::Mpt(m) => m.config().width,
            Self::Falcon(m) => m.config().width,
            Self::GptNeoX(m) => m.config().width,
        }
    }
    pub fn vocabulary(&self) -> usize {
        match self {
            Self::Llama(m) => m.config().vocabulary,
            Self::Mamba(m) => m.config().vocabulary,
            Self::Olmo(m) => m.config().vocabulary,
            Self::Olmo2(m) => m.config().vocabulary,
            Self::Serial(m) => m.config().vocabulary,
            Self::Qwen2(m) => m.config().vocabulary,
            Self::Qwen3(m) => m.config().vocabulary,
            Self::Qwen3Moe(m) => m.config().attention.vocabulary,
            Self::Qwen2Moe(m) => m.config().attention.vocabulary,
            Self::Gemma(m) => m.config().vocabulary,
            Self::Gpt2(m) => m.config().vocabulary,
            Self::Starcoder(m) => m.config().vocabulary,
            Self::Starcoder2(m) => m.config().vocabulary,
            Self::Phi2(m) => m.config().vocabulary,
            Self::Phi3(m) => m.config().vocabulary,
            Self::Bloom(m) => m.config().vocabulary,
            Self::Mpt(m) => m.config().vocabulary,
            Self::Falcon(m) => m.config().vocabulary,
            Self::GptNeoX(m) => m.config().vocabulary,
        }
    }
    pub fn max_context(&self) -> usize {
        match self {
            Self::Llama(m) => m.config().max_context,
            Self::Mamba(m) => m.config().max_context,
            Self::Olmo(m) => m.config().max_context,
            Self::Olmo2(m) => m.config().max_context,
            Self::Serial(m) => m.config().max_context,
            Self::Qwen2(m) => m.config().max_context,
            Self::Qwen3(m) => m.config().max_context,
            Self::Qwen3Moe(m) => m.config().attention.max_context,
            Self::Qwen2Moe(m) => m.config().attention.max_context,
            Self::Gemma(m) => m.config().max_context,
            Self::Gpt2(m) => m.config().max_context,
            Self::Starcoder(m) => m.config().max_context,
            Self::Starcoder2(m) => m.config().max_context,
            Self::Phi2(m) => m.config().max_context,
            Self::Phi3(m) => m.config().max_context,
            Self::Bloom(m) => m.config().max_context,
            Self::Mpt(m) => m.config().max_context,
            Self::Falcon(m) => m.config().max_context,
            Self::GptNeoX(m) => m.config().max_context,
        }
    }
    pub fn layer_count(&self) -> usize {
        match self {
            Self::Llama(m) => m.layer_count(),
            Self::Mamba(m) => m.layer_count(),
            Self::Olmo(m) => m.layer_count(),
            Self::Olmo2(m) => m.layer_count(),
            Self::Serial(m) => m.layer_count(),
            Self::Qwen2(m) => m.layer_count(),
            Self::Qwen3(m) => m.layer_count(),
            Self::Qwen3Moe(m) => m.layer_count(),
            Self::Qwen2Moe(m) => m.layer_count(),
            Self::Gemma(m) => m.layer_count(),
            Self::Gpt2(m) => m.layer_count(),
            Self::Starcoder(m) => m.layer_count(),
            Self::Starcoder2(m) => m.layer_count(),
            Self::Phi2(m) => m.layer_count(),
            Self::Phi3(m) => m.layer_count(),
            Self::Bloom(m) => m.layer_count(),
            Self::Mpt(m) => m.layer_count(),
            Self::Falcon(m) => m.layer_count(),
            Self::GptNeoX(m) => m.layer_count(),
        }
    }
    pub fn fingerprint(&self) -> u64 {
        match self {
            Self::Llama(m) => m.fingerprint(),
            Self::Mamba(m) => m.fingerprint(),
            Self::Olmo(m) => m.fingerprint(),
            Self::Olmo2(m) => m.fingerprint(),
            Self::Serial(m) => m.fingerprint(),
            Self::Qwen2(m) => m.fingerprint(),
            Self::Qwen3(m) => m.fingerprint(),
            Self::Qwen3Moe(m) => m.fingerprint(),
            Self::Qwen2Moe(m) => m.fingerprint(),
            Self::Gemma(m) => m.fingerprint(),
            Self::Gpt2(m) => m.fingerprint(),
            Self::Starcoder(m) => m.fingerprint(),
            Self::Starcoder2(m) => m.fingerprint(),
            Self::Phi2(m) => m.fingerprint(),
            Self::Phi3(m) => m.fingerprint(),
            Self::Bloom(m) => m.fingerprint(),
            Self::Mpt(m) => m.fingerprint(),
            Self::Falcon(m) => m.fingerprint(),
            Self::GptNeoX(m) => m.fingerprint(),
        }
    }
    pub fn weight(&self, name: &str) -> Option<&Matrix> {
        match self {
            Self::Llama(m) => m.weight(name),
            Self::Mamba(m) => m.weight(name),
            Self::Olmo(m) => m.weight(name),
            Self::Olmo2(m) => m.weight(name),
            Self::Serial(m) => m.weight(name),
            Self::Qwen2(m) => m.weight(name),
            Self::Qwen3(m) => m.weight(name),
            Self::Qwen3Moe(m) => m.weight(name),
            Self::Qwen2Moe(m) => m.weight(name),
            Self::Gemma(m) => m.weight(name),
            Self::Gpt2(m) => m.weight(name),
            Self::Starcoder(m) => m.weight(name),
            Self::Starcoder2(m) => m.weight(name),
            Self::Phi2(m) => m.weight(name),
            Self::Phi3(m) => m.weight(name),
            Self::Bloom(m) => m.weight(name),
            Self::Mpt(m) => m.weight(name),
            Self::Falcon(m) => m.weight(name),
            Self::GptNeoX(m) => m.weight(name),
        }
    }
    pub(crate) fn embedding(&self, token: u32) -> Result<Vec<f32>> {
        match self {
            Self::Llama(m) => m.embedding(token),
            Self::Mamba(m) => m.embedding(token),
            Self::Olmo(m) => m.embedding(token),
            Self::Olmo2(m) => m.embedding(token),
            Self::Serial(m) => m.embedding(token),
            Self::Qwen2(m) => m.embedding(token),
            Self::Qwen3(m) => m.embedding(token),
            Self::Qwen3Moe(m) => m.embedding(token),
            Self::Qwen2Moe(m) => m.embedding(token),
            Self::Gemma(m) => m.embedding(token),
            Self::Gpt2(m) => m.embedding(token),
            Self::Starcoder(m) => m.embedding(token),
            Self::Starcoder2(m) => m.embedding(token),
            Self::Phi2(m) => m.embedding(token),
            Self::Phi3(m) => m.embedding(token),
            Self::Bloom(m) => m.embedding(token),
            Self::Mpt(m) => m.embedding(token),
            Self::Falcon(m) => m.embedding(token),
            Self::GptNeoX(m) => m.embedding(token),
        }
    }
}

pub(crate) fn check_positive(values: &[(&str, usize)]) -> Result<()> {
    for (name, value) in values {
        if *value == 0 || *value > u32::MAX as usize {
            return Err(Error::InvalidConfig(format!(
                "{name} must be in 1..=u32::MAX"
            )));
        }
    }
    Ok(())
}
pub(crate) fn check_epsilon(epsilon: f32) -> Result<()> {
    if epsilon.is_finite() && epsilon > 0.0 {
        Ok(())
    } else {
        Err(Error::InvalidConfig(
            "normalization epsilon must be finite and positive".into(),
        ))
    }
}

pub(crate) fn checked_head_dimension(width: usize, heads: usize) -> Result<usize> {
    check_positive(&[("width", width), ("heads", heads)])?;
    if !width.is_multiple_of(heads) {
        return Err(Error::InvalidConfig(
            "width must divide evenly into attention heads".into(),
        ));
    }
    width
        .checked_div(heads)
        .filter(|value| *value != 0)
        .ok_or_else(|| Error::InvalidConfig("invalid attention head dimension".into()))
}

pub(crate) fn checked_kv_width(width: usize, heads: usize, kv_heads: usize) -> Result<usize> {
    let dimension = checked_head_dimension(width, heads)?;
    check_positive(&[("kv_heads", kv_heads)])?;
    if !heads.is_multiple_of(kv_heads) {
        return Err(Error::InvalidConfig(
            "attention heads must divide evenly into KV groups".into(),
        ));
    }
    kv_heads
        .checked_mul(dimension)
        .ok_or_else(|| Error::InvalidConfig("KV width overflow".into()))
}

/// Stable, non-cryptographic fingerprint used to reject accidental model/state
/// mismatches. This is not an authentication tag or an adversarial identity.
pub(crate) struct Fingerprint(u64);
impl Fingerprint {
    pub fn new() -> Self {
        Self(0xcbf29ce484222325)
    }
    pub fn bytes(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 ^= *byte as u64;
            self.0 = self.0.wrapping_mul(0x100000001b3);
        }
    }
    pub fn usize(&mut self, value: usize) {
        self.bytes(&(value as u64).to_le_bytes());
    }
    pub fn floats(&mut self, values: &[f32]) {
        self.usize(values.len());
        for value in values {
            self.bytes(&value.to_bits().to_le_bytes());
        }
    }
    pub fn matrix(&mut self, matrix: &Matrix) {
        self.usize(matrix.rows());
        self.usize(matrix.cols());
        self.floats(matrix.values());
        // Packed storage changes activation conversion and therefore execution.
        // Distinguish it from identical decoded values in model/state identity.
        if let Some((dtype, bytes)) = matrix.storage_identity() {
            self.bytes(b"packed-matvec-v1");
            self.bytes(&dtype.to_le_bytes());
            self.usize(bytes.len());
            self.bytes(bytes);
        }
    }
    /// Hash the same F32 element stream and packed identity without filling a
    /// compact matrix's decoded cache. Fallible scratch allocation is explicit.
    pub fn try_matrix(&mut self, matrix: &Matrix) -> Result<()> {
        self.usize(matrix.rows());
        self.usize(matrix.cols());
        self.usize(matrix.rows() * matrix.cols());
        matrix.for_each_decoded_chunk(|values| {
            for value in values {
                self.bytes(&value.to_bits().to_le_bytes());
            }
            Ok(())
        })?;
        if let Some((dtype, bytes)) = matrix.storage_identity() {
            self.bytes(b"packed-matvec-v1");
            self.bytes(&dtype.to_le_bytes());
            self.usize(bytes.len());
            self.bytes(bytes);
        }
        Ok(())
    }
    pub fn finish(self) -> u64 {
        self.0
    }
}
