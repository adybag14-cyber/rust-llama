//! Owned Llama, Domyn Edge, Gemma, Qwen2, Qwen3, Qwen3.5, Mamba-1/2 and BERT execution in native Rust.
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
pub mod dense;
pub mod domyn_edge;
pub mod fixtures;
mod pooling;
pub mod transformer;
pub use domyn_edge::{DomynEdgeConfig, DomynEdgeLayer, DomynEdgeModel, DomynEdgeWeights};
pub mod gemma;
pub mod gpt2;
pub mod gptneox;
pub mod lfm2;
pub mod llama;
pub mod mamba;
pub mod mamba2;
pub mod math;
pub mod moe;
pub mod qwen2;
pub mod qwen3;
pub mod qwen35;
pub mod qwen_vl;
pub use qwen_vl::QwenVlModel;
pub mod registry;
mod rope;
mod state;

pub use adapters::{AdapterSet, Lora};
pub use bert::{BertConfig, BertLayer, BertModel, BertWeights, Encoded, Pooling};
pub use bloom::{BloomConfig, BloomLayer, BloomModel, BloomWeights};
pub use context::{
    BatchToken, Context, ContextCheckpoint, ContextOptions, Input, NativeBatchToken, NativeContext,
    NativeContextOptions, NativeExecutionOptions, NativeExecutionStats, NativeGraphStats,
    NativeKvType, NativePooledOutputs, NativeProfile, NativeState, OutputSelection, TokenOutput,
};
pub use dense::{DenseConfig, DenseQkv};
pub use fixtures::{SmokeReport, smoke_demo};
pub use gemma::{GemmaLayer, GemmaModel, GemmaVariant, GemmaWeights, SlidingWindow};
pub use gpt2::{Gpt2Config, Gpt2Layer, Gpt2Model, Gpt2Weights};
pub use gptneox::{GptNeoXConfig, GptNeoXLayer, GptNeoXModel, GptNeoXWeights};
pub use lfm2::{Lfm2Config, Lfm2Layer, Lfm2Model, Lfm2Weights};
pub use llama::{LlamaConfig, LlamaLayer, LlamaModel, LlamaProjectionScales, LlamaWeights};
pub use mamba::{MambaConfig, MambaLayer, MambaModel, MambaWeights, SsmMath};
pub use mamba2::{Mamba2Config, Mamba2Layer, Mamba2Model, Mamba2Weights};
pub use math::Matrix;
pub use moe::{
    Expert, GraniteMoe, MoeConfig, MoeKind, MoeLayer, MoeModel, MoeWeights, SharedExpert,
};
pub use qwen2::{Qwen2Config, Qwen2Layer, Qwen2Model, Qwen2Qkv, Qwen2Weights};
pub use qwen3::{Qwen3Config, Qwen3Layer, Qwen3Model, Qwen3Qkv, Qwen3Weights};
pub use qwen35::{Qwen35Config, Qwen35Layer, Qwen35Model, Qwen35Weights};
pub use rope::{RopeMode, RopeScaling};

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
    Mamba2(Mamba2Model),
    Qwen2(Qwen2Model),
    Qwen3(Qwen3Model),
    Lfm2(Lfm2Model),
    Qwen35(Qwen35Model),
    QwenVl(QwenVlModel),
    Moe(Box<MoeModel>),
    Transformer(Box<transformer::Transformer>),
    DomynEdge(Box<DomynEdgeModel>),
    Gemma(GemmaModel),
    Gpt2(Gpt2Model),
    Bloom(BloomModel),
    GptNeoX(GptNeoXModel),
}
impl Model {
    pub fn architecture(&self) -> &'static registry::Architecture {
        match self {
            Self::Llama(_) => &registry::ARCHITECTURES[1],
            Self::Mamba(_) => &registry::ARCHITECTURES[60],
            Self::Mamba2(_) => &registry::ARCHITECTURES[61],
            Self::Qwen2(_) => &registry::ARCHITECTURES[24],
            Self::Qwen3(_) => &registry::ARCHITECTURES[28],
            Self::Lfm2(m) => m.config().architecture(),
            Self::Qwen35(m) => m.config().family.architecture(),
            Self::QwenVl(m) => m.architecture(),
            Self::Moe(m) => m.kind().architecture(),
            Self::Transformer(m) => m.architecture(),
            Self::DomynEdge(_) => &registry::EXTENSIONS[14],
            Self::Gemma(m) => m.variant().architecture(),
            Self::Gpt2(_) => &registry::ARCHITECTURES[7],
            Self::Bloom(_) => &registry::ARCHITECTURES[21],
            Self::GptNeoX(_) => &registry::ARCHITECTURES[9],
        }
    }
    pub fn width(&self) -> usize {
        match self {
            Self::Llama(m) => m.config().width,
            Self::Mamba(m) => m.config().width,
            Self::Mamba2(m) => m.config().width,
            Self::Qwen2(m) => m.config().width,
            Self::Qwen3(m) => m.config().width,
            Self::Lfm2(m) => m.config().dense.width,
            Self::Qwen35(m) => m.config().dense.width,
            Self::QwenVl(m) => m.language().width(),
            Self::Moe(m) => m.config().width,
            Self::Transformer(m) => m.config().width,
            Self::DomynEdge(m) => m.config().width,
            Self::Gemma(m) => m.config().width,
            Self::Gpt2(m) => m.config().width,
            Self::Bloom(m) => m.config().width,
            Self::GptNeoX(m) => m.config().width,
        }
    }
    pub fn vocabulary(&self) -> usize {
        match self {
            Self::Llama(m) => m.config().vocabulary,
            Self::Mamba(m) => m.config().vocabulary,
            Self::Mamba2(m) => m.config().vocabulary,
            Self::Qwen2(m) => m.config().vocabulary,
            Self::Qwen3(m) => m.config().vocabulary,
            Self::Lfm2(m) => m.config().dense.vocabulary,
            Self::Qwen35(m) => m.config().dense.vocabulary,
            Self::QwenVl(m) => m.language().vocabulary(),
            Self::Moe(m) => m.config().vocabulary,
            Self::Transformer(m) => m.config().vocabulary,
            Self::DomynEdge(m) => m.config().vocabulary,
            Self::Gemma(m) => m.config().vocabulary,
            Self::Gpt2(m) => m.config().vocabulary,
            Self::Bloom(m) => m.config().vocabulary,
            Self::GptNeoX(m) => m.config().vocabulary,
        }
    }
    /// Effective training frequency scale, independent of any local-layer override.
    pub fn rope_frequency_scale_train(&self) -> f32 {
        match self {
            Self::Llama(m) => m.rope.train_scale(),
            Self::Qwen2(m) => m.rope.train_scale(),
            Self::Qwen3(m) => m.rope.train_scale(),
            Self::Lfm2(m) => m.rope.train_scale(),
            Self::Qwen35(m) => m.rope.train_scale(),
            Self::QwenVl(m) => m.language().rope_frequency_scale_train(),
            Self::Moe(m) => m.rope.train_scale(),
            Self::Transformer(m) => m.rope.train_scale(),
            Self::DomynEdge(m) => m.rope.train_scale(),
            Self::Gemma(m) => m.rope.train_scale(),
            Self::GptNeoX(m) => m.rope.train_scale(),
            Self::Mamba(_) | Self::Mamba2(_) | Self::Bloom(_) | Self::Gpt2(_) => 1.,
        }
    }
    pub fn sliding_window(&self) -> Option<usize> {
        match self {
            Self::Transformer(m) => m.policy.sliding.as_ref().map(|w| w.size),
            Self::DomynEdge(m) => Some(m.policy().window),
            Self::Gemma(m) => m.variant().window().map(|w| w.size),
            _ => None,
        }
    }
    pub fn max_context(&self) -> usize {
        match self {
            Self::Llama(m) => m.config().max_context,
            Self::Mamba(m) => m.config().max_context,
            Self::Mamba2(m) => m.config().max_context,
            Self::Qwen2(m) => m.config().max_context,
            Self::Qwen3(m) => m.config().max_context,
            Self::Lfm2(m) => m.config().dense.max_context,
            Self::Qwen35(m) => m.config().dense.max_context,
            Self::QwenVl(m) => m.language().max_context(),
            Self::Moe(m) => m.config().max_context,
            Self::Transformer(m) => m.config().max_context,
            Self::DomynEdge(m) => m.config().max_context,
            Self::Gemma(m) => m.config().max_context,
            Self::Gpt2(m) => m.config().max_context,
            Self::Bloom(m) => m.config().max_context,
            Self::GptNeoX(m) => m.config().max_context,
        }
    }
    pub fn layer_count(&self) -> usize {
        match self {
            Self::Llama(m) => m.layer_count(),
            Self::Mamba(m) => m.layer_count(),
            Self::Mamba2(m) => m.layer_count(),
            Self::Qwen2(m) => m.layer_count(),
            Self::Qwen3(m) => m.layer_count(),
            Self::Lfm2(m) => m.layer_count(),
            Self::Qwen35(m) => m.layer_count(),
            Self::QwenVl(m) => m.language().layer_count(),
            Self::Moe(m) => m.layer_count(),
            Self::Transformer(m) => m.layer_count(),
            Self::DomynEdge(m) => m.layer_count(),
            Self::Gemma(m) => m.layer_count(),
            Self::Gpt2(m) => m.layer_count(),
            Self::Bloom(m) => m.layer_count(),
            Self::GptNeoX(m) => m.layer_count(),
        }
    }
    pub fn fingerprint(&self) -> u64 {
        match self {
            Self::Llama(m) => m.fingerprint(),
            Self::Mamba(m) => m.fingerprint(),
            Self::Mamba2(m) => m.fingerprint(),
            Self::Qwen2(m) => m.fingerprint(),
            Self::Qwen3(m) => m.fingerprint(),
            Self::Lfm2(m) => m.fingerprint(),
            Self::Qwen35(m) => m.fingerprint(),
            Self::QwenVl(m) => m.fingerprint(),
            Self::Moe(m) => m.fingerprint(),
            Self::Transformer(m) => m.fingerprint(),
            Self::DomynEdge(m) => m.fingerprint(),
            Self::Gemma(m) => m.fingerprint(),
            Self::Gpt2(m) => m.fingerprint(),
            Self::Bloom(m) => m.fingerprint(),
            Self::GptNeoX(m) => m.fingerprint(),
        }
    }
    pub fn weight(&self, name: &str) -> Option<&Matrix> {
        match self {
            Self::Llama(m) => m.weight(name),
            Self::Mamba(m) => m.weight(name),
            Self::Mamba2(m) => m.weight(name),
            Self::Qwen2(m) => m.weight(name),
            Self::Qwen3(m) => m.weight(name),
            Self::Lfm2(m) => m.weight(name),
            Self::Qwen35(m) => m.weight(name),
            Self::QwenVl(m) => m.language().weight(name),
            Self::Moe(m) => m.weight(name),
            Self::Transformer(m) => m.weight(name),
            Self::DomynEdge(m) => m.weight(name),
            Self::Gemma(m) => m.weight(name),
            Self::Gpt2(m) => m.weight(name),
            Self::Bloom(m) => m.weight(name),
            Self::GptNeoX(m) => m.weight(name),
        }
    }
    pub(crate) fn embedding(&self, token: u32) -> Result<Vec<f32>> {
        match self {
            Self::Llama(m) => m.embedding(token),
            Self::Mamba(m) => m.embedding(token),
            Self::Mamba2(m) => m.embedding(token),
            Self::Qwen2(m) => m.embedding(token),
            Self::Qwen3(m) => m.embedding(token),
            Self::Lfm2(m) => m.embedding(token),
            Self::Qwen35(m) => m.embedding(token),
            Self::QwenVl(m) => m.language().embedding(token),
            Self::Moe(m) => m.embedding(token),
            Self::Transformer(m) => m.embedding(token),
            Self::DomynEdge(m) => m.embedding(token),
            Self::Gemma(m) => m.embedding(token),
            Self::Gpt2(m) => m.embedding(token),
            Self::Bloom(m) => m.embedding(token),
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
        // Preserve the existing state format byte for byte. Each matrix
        // contributes one element count followed by all decoded words;
        // there is no per-chunk framing.
        self.usize(matrix.rows() * matrix.cols());
        matrix
            .visit_values(|values| {
                for value in values {
                    self.bytes(&value.to_bits().to_le_bytes());
                }
                Ok(())
            })
            .expect("immutable matrix was validated at construction");
        // Packed storage changes activation conversion and therefore execution.
        // Distinguish it from identical decoded values in model/state identity.
        if let Some((dtype, bytes)) = matrix.storage_identity() {
            self.bytes(b"packed-matvec-v1");
            self.bytes(&dtype.to_le_bytes());
            self.usize(bytes.len());
            self.bytes(bytes);
        }
    }
    pub fn finish(self) -> u64 {
        self.0
    }
}
