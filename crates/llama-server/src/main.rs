use llama_cuda_runtime::Options as CudaOptions;
use llama_inference::LoadOptions;
use llama_server::{
    CudaProvider, EmbeddingOptions, InferenceProvider, Pooling, ProviderStatus, RuntimeProvider,
    Server, ServerConfig, UnavailableProvider,
};
use std::ffi::OsString;
use std::io::{self, BufRead};
use std::path::PathBuf;
use std::sync::Arc;

fn main() {
    if let Err(error) = run() {
        eprintln!("llama-server: {error}");
        std::process::exit(1);
    }
}

fn next_value(
    args: &mut impl Iterator<Item = OsString>,
    flag: &str,
) -> Result<OsString, Box<dyn std::error::Error>> {
    args.next()
        .ok_or_else(|| format!("{flag} needs a value").into())
}

fn text_value(
    args: &mut impl Iterator<Item = OsString>,
    flag: &str,
) -> Result<String, Box<dyn std::error::Error>> {
    next_value(args, flag)?
        .into_string()
        .map_err(|_| format!("{flag} requires valid Unicode text").into())
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut config = ServerConfig::default();
    let mut model_path: Option<PathBuf> = None;
    let mut embeddings = false;
    let mut backend: Option<String> = None;
    let mut device: Option<i32> = None;
    let mut gpu_mib: Option<usize> = None;
    let mut embedding_options = EmbeddingOptions::default();
    let mut load_options = LoadOptions::default();
    let mut compact = false;
    let mut initial_weight_bytes = None;
    let mut args = std::env::args_os().skip(1);
    while let Some(arg) = args.next() {
        let arg = arg
            .to_str()
            .ok_or("Options must be Unicode; the --model path may use native OS encoding")?;
        match arg {
            "--help" | "-h" => {
                println!(
                    "Rust llama-server\n\nUsage: llama-server [--model PATH.gguf] [--bind 127.0.0.1:8080]\n                    [--api-key KEY] [--allow-origin ORIGIN]\n                    [--max-connections N] [--max-generations N]\n                    [--ctx-size N] [--max-weight-mib N]\n                    [--compact-weights] [--max-initial-weight-mib N]\n                    [--backend cpu|cuda] [--device N] [--max-gpu-mib N]\n                    [--embeddings|--reranking] [--pooling model|none|mean|cls|last|rank]\n                    [--embd-normalize N] [--max-embedding-inputs N] [--max-rerank-tokens N]\n\n--model / -m loads an explicitly supported GGUF with the Rust runtime.\n--backend defaults to cpu; cuda uses a persistent worker for supported dense Llama/Qwen2/Qwen3.\nCUDA supports F32/F16/Q4_0/Q8_0 matrices and F32 KV; unsupported formats fail at startup.\n--device selects the CUDA ordinal (default 0); --max-gpu-mib bounds requested buffers (default 8192).\nCUDA permits one active request and caps --max-generations to 1; excess requests receive HTTP 429.\nCUDA embeddings, model offload splitting and continuous batching remain unimplemented.\nLoad failures stop startup; unsupported model features are reported explicitly.\n--ctx-size / -c bounds the context (default 1024, capped at the training context).\n--max-weight-mib bounds the logical decoded F32 weight size (default 2048 MiB).\n--compact-weights selects CPU Gemma/Gemma2 packed storage, with a separate initial retained tensor budget.\n--max-initial-weight-mib sets that compact budget (default 2048 MiB); requires --compact-weights.\nThe decoded-size budget excludes packed storage; the compact initial budget covers retained tensor payload.\nTokenizer, KV state and temporary allocations are additional; neither budget is a process memory limit.\nWithout --model, health and generation report HTTP 503.\nGeneration supports temperature, explicit u32 seed, token limit and stop strings.\nAn omitted seed is 0; the ambient-random seed sentinel is not implemented.\n--embeddings enables embedding routes on supported models.\n--reranking enables text reranking on supported BERT models with rank pooling.\nReranking returns raw classifier scores and never applies embedding normalization.\n--max-embedding-inputs bounds documents; --max-rerank-tokens bounds aggregate pair tokens.\nPooled embeddings use normalization 2 (Euclidean) by default; unpooled vectors remain raw.\nNative routes preserve token-level vectors; /v1/embeddings requires pooling.\nThe server stays running until stdin receives 'quit' or the process exits.\nTLS and the full original protocol/CLI surface are not yet implemented."
                );
                return Ok(());
            }
            "--model" | "-m" => {
                if model_path.is_some() {
                    return Err("--model may be supplied only once".into());
                }
                model_path = Some(PathBuf::from(next_value(&mut args, arg)?));
            }
            "--compact-weights" => {
                if compact {
                    return Err("--compact-weights may be supplied only once".into());
                }
                compact = true;
            }
            "--max-initial-weight-mib" => {
                if initial_weight_bytes.is_some() {
                    return Err("--max-initial-weight-mib may be supplied only once".into());
                }
                initial_weight_bytes = Some(
                    text_value(&mut args, arg)?
                        .parse::<usize>()?
                        .checked_mul(1024 * 1024)
                        .filter(|&bytes| bytes != 0)
                        .ok_or("compact initial weight budget must be positive and fit usize")?,
                );
            }
            "--backend" => {
                if backend.is_some() {
                    return Err("--backend may be supplied only once".into());
                }
                let value = text_value(&mut args, arg)?;
                if !matches!(value.as_str(), "cpu" | "cuda") {
                    return Err("--backend must be cpu or cuda".into());
                }
                backend = Some(value);
            }
            "--device" => {
                if device.is_some() {
                    return Err("--device may be supplied only once".into());
                }
                device = Some(text_value(&mut args, arg)?.parse()?);
            }
            "--max-gpu-mib" => {
                if gpu_mib.is_some() {
                    return Err("--max-gpu-mib may be supplied only once".into());
                }
                gpu_mib = Some(text_value(&mut args, arg)?.parse()?);
            }
            "--ctx-size" | "-c" => {
                load_options.context_length = text_value(&mut args, arg)?.parse()?;
            }
            "--max-weight-mib" => {
                let mib: usize = text_value(&mut args, arg)?.parse()?;
                load_options.max_decoded_weight_bytes = mib
                    .checked_mul(1024 * 1024)
                    .ok_or("--max-weight-mib exceeds the addressable byte range")?;
            }
            "--embeddings" | "--embedding" => embeddings = true,
            "--reranking" | "--rerank" => {
                embeddings = true;
                embedding_options.pooling = Some(Pooling::Rank);
            }
            "--pooling" => {
                let value = text_value(&mut args, arg)?;
                embedding_options.pooling = match value.as_str() {
                    "model" => None,
                    "none" => Some(Pooling::None),
                    "mean" => Some(Pooling::Mean),
                    "cls" => Some(Pooling::First),
                    "last" => Some(Pooling::Last),
                    "rank" => Some(Pooling::Rank),
                    _ => {
                        return Err(
                            "--pooling must be model, none, mean, cls, last, or rank".into()
                        );
                    }
                };
            }
            "--embd-normalize" => {
                embedding_options.normalization = text_value(&mut args, arg)?.parse()?;
            }
            "--bind" => config.bind = text_value(&mut args, arg)?.parse()?,
            "--api-key" => config.api_keys.push(text_value(&mut args, arg)?),
            "--allow-origin" => config.allowed_origins.push(text_value(&mut args, arg)?),
            "--max-connections" => {
                config.max_connections = text_value(&mut args, arg)?.parse()?;
            }
            "--max-generations" => {
                config.max_generations = text_value(&mut args, arg)?.parse()?;
            }
            "--max-rerank-tokens" => {
                config.max_rerank_tokens = text_value(&mut args, arg)?.parse()?;
            }
            "--max-embedding-inputs" => {
                config.max_embedding_inputs = text_value(&mut args, arg)?.parse()?;
            }
            _ => return Err(format!("Unknown argument {arg}; use --help").into()),
        }
    }
    config.validate()?;
    let backend = backend.as_deref().unwrap_or("cpu");
    if backend != "cuda" && (device.is_some() || gpu_mib.is_some()) {
        return Err("--device and --max-gpu-mib require --backend cuda".into());
    }
    if backend == "cuda" && model_path.is_none() {
        return Err("--backend cuda requires --model".into());
    }
    if backend == "cuda" && embeddings {
        return Err("--embeddings is not implemented with --backend cuda".into());
    }
    if device.is_some_and(|n| n < 0) || gpu_mib == Some(0) {
        return Err("CUDA device must be nonnegative and its buffer budget positive".into());
    }
    if embeddings && model_path.is_none() {
        return Err("--embeddings requires --model".into());
    }
    if initial_weight_bytes.is_some() && !compact {
        return Err("--max-initial-weight-mib requires --compact-weights".into());
    }
    if compact && (backend != "cpu" || embeddings) {
        return Err("--compact-weights requires CPU text generation".into());
    }
    if compact && model_path.is_none() {
        return Err("--compact-weights requires --model".into());
    }
    let provider: Arc<dyn InferenceProvider> = match model_path {
        Some(path) if backend == "cuda" => {
            let options = CudaOptions {
                device: device.unwrap_or(0),
                max_device_bytes: gpu_mib
                    .unwrap_or(8192)
                    .checked_mul(1024 * 1024)
                    .ok_or("--max-gpu-mib exceeds the addressable byte range")?,
            };
            let provider = CudaProvider::load_with_options(&path, &load_options, &options)?;
            eprintln!(
                "Loaded Rust CUDA model: {} on {}; {} buffer bytes, {} uploaded bytes; one generation",
                provider.model_id(),
                provider.info().device_name,
                provider.info().allocated_bytes,
                provider.info().uploaded_bytes,
            );
            Arc::new(provider)
        }
        Some(path) => {
            let mut provider = if compact {
                RuntimeProvider::from_model(llama_inference::Model::load_compact_gemma(
                    &path,
                    &load_options,
                    initial_weight_bytes.unwrap_or(2048 * 1024 * 1024),
                )?)
            } else {
                RuntimeProvider::load_with_options(&path, &load_options)?
            };
            if embeddings {
                provider = provider.with_embeddings(embedding_options)?;
            }
            eprintln!("Loaded Rust model: {}", provider.model_id());
            Arc::new(provider)
        }
        None => Arc::new(UnavailableProvider),
    };
    let status = match provider.status() {
        ProviderStatus::Ready => "Rust model runtime ready",
        ProviderStatus::Unavailable(_) => "no model runtime connected",
    };
    let server = Server::new(config, provider)?.spawn()?;
    println!("Listening on http://{}; {status}", server.local_addr());
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for line in io::stdin().lock().lines() {
            match line {
                Ok(line) if line.trim() == "quit" => {
                    let _ = sender.send(());
                    return;
                }
                Err(_) => return,
                _ => {}
            }
        }
        // EOF is normal when launched as a daemon. Do not terminate the listener.
        std::mem::forget(sender);
    });
    let _ = receiver.recv();
    server.shutdown()?;
    Ok(())
}
