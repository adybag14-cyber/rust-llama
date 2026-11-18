//! Bounded HTTP/SSE transport over the Rust inference runtime.
//!
//! [`RuntimeProvider`] loads an explicitly supported GGUF through `llama-inference`.
//! The executable connects it with `--model`; without a model, [`UnavailableProvider`]
//! exposes diagnostics and reports unavailable inference. Other embedders can supply
//! their own [`InferenceProvider`].
#![forbid(unsafe_code)]

pub mod client;
pub mod cuda;
mod embedding;
pub mod http;
pub mod provider;
mod rerank;
pub mod runtime;
pub mod server;
pub mod stream;

pub use cuda::{CudaProvider, CudaProviderInfo};
pub use llama_inference::Pooling;
pub use provider::{
    EmbeddingInfo, GenerationRequest, GenerationSummary, InferenceProvider, ModelInfo,
    PreparedGeneration, Prompt, ProviderError, ProviderStatus, RerankInfo, RerankInput, TokenSink,
    UnavailableProvider,
};
pub use runtime::{EmbeddingOptions, RuntimeProvider};
pub use server::{RunningServer, Server, ServerConfig};
pub use stream::CancellationToken;
