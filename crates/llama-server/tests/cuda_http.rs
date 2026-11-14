//! CUDA HTTP acceptance uses previously sealed, independent original C-API
//! captures. The external models are checked by full byte count and SHA-256.
use llama_behavior::json::{self, Value};
use llama_conformance::digest::{hash_reader, sha256};
use llama_cuda_runtime::Options;
use llama_inference::LoadOptions;
use llama_server::{CudaProvider, InferenceProvider, ProviderError, Server, ServerConfig};
use std::{
    fs::{self, File},
    io::{Read, Write},
    net::{SocketAddr, TcpStream},
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/inference")
}
fn doc(path: &Path) -> Value {
    json::parse(&fs::read_to_string(path).unwrap()).unwrap()
}
fn field<'a>(v: &'a Value, name: &str) -> &'a Value {
    v.get(name).unwrap()
}
fn string(v: &Value) -> &str {
    v.as_str().unwrap()
}
fn hex(s: &str) -> Vec<u8> {
    assert_eq!(s.len() % 2, 0);
    s.as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
        .collect()
}
struct Response {
    head: String,
    body: String,
}
impl Response {
    fn json(&self) -> Value {
        json::parse(&self.body).unwrap()
    }
}
fn post(address: SocketAddr, path: &str, body: Value) -> Response {
    let body = json::stringify(&body).unwrap();
    let mut socket = TcpStream::connect(address).unwrap();
    socket
        .set_read_timeout(Some(Duration::from_secs(120)))
        .unwrap();
    socket
        .set_write_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    write!(socket, "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
    let mut bytes = Vec::new();
    socket
        .take(8 * 1024 * 1024)
        .read_to_end(&mut bytes)
        .unwrap();
    let raw = String::from_utf8(bytes).unwrap();
    let (head, body) = raw.split_once("\r\n\r\n").unwrap();
    assert!(head.starts_with("HTTP/1.1 200"), "{raw}");
    Response {
        head: head.to_owned(),
        body: body.to_owned(),
    }
}

fn check(path: PathBuf, reference: Value, identity: (u64, String)) {
    assert_eq!(hash_reader(File::open(&path).unwrap()).unwrap(), identity);
    let provider = Arc::new(
        CudaProvider::load_with_options(
            path,
            &LoadOptions {
                context_length: 128,
                max_decoded_weight_bytes: 3 * 1024 * 1024 * 1024,
            },
            &Options::default(),
        )
        .unwrap(),
    );
    let info = provider.info().clone();
    assert!(info.allocated_bytes > 0 && info.uploaded_bytes > 0);
    assert_eq!(provider.generation_capacity(), Some(1));
    let server = Server::new(
        ServerConfig {
            bind: "127.0.0.1:0".parse().unwrap(),
            generation_timeout: Duration::from_secs(120),
            ..ServerConfig::default()
        },
        provider.clone(),
    )
    .unwrap()
    .spawn()
    .unwrap();
    let mut requests = 0;
    let mut exact_bytes = 0;
    for case in field(&reference, "cases").as_array().unwrap() {
        let expected = hex(string(field(case, "generated_hex")));
        let prompt_tokens = field(case, "tokens").as_array().unwrap().len();
        let generated = field(case, "greedy_tokens").as_array().unwrap().len();
        let eos = field(case, "finished_eog").as_bool().unwrap();
        for (route, stream) in [
            ("/completion", false),
            ("/v1/completions", false),
            ("/v1/completions", true),
        ] {
            let response = post(
                server.local_addr(),
                route,
                Value::object([
                    ("prompt", field(case, "prompt").clone()),
                    ("temperature", 0u64.into()),
                    ("seed", 0u64.into()),
                    ("n_predict", (generated as u64).into()),
                    ("stream", stream.into()),
                ]),
            );
            requests += 1;
            if stream {
                assert!(response.head.contains("text/event-stream"));
                assert!(response.body.ends_with("data: [DONE]\n\n"));
                let mut text = String::new();
                let mut finish = None;
                for line in response
                    .body
                    .lines()
                    .filter_map(|line| line.strip_prefix("data: "))
                {
                    if line == "[DONE]" {
                        continue;
                    }
                    let value = json::parse(line).unwrap();
                    let choice = &field(&value, "choices").as_array().unwrap()[0];
                    text.push_str(field(choice, "text").as_str().unwrap_or(""));
                    if let Some(reason) = field(choice, "finish_reason").as_str() {
                        finish = Some(reason.to_owned());
                    }
                }
                assert_eq!(text.as_bytes(), expected);
                assert_eq!(finish.as_deref(), Some(if eos { "stop" } else { "length" }));
            } else {
                let value = response.json();
                if route == "/completion" {
                    assert_eq!(string(field(&value, "content")).as_bytes(), expected);
                    assert_eq!(
                        field(&value, "tokens_predicted").as_u64(),
                        Some(generated as u64)
                    );
                    assert_eq!(
                        field(&value, "tokens_evaluated").as_u64(),
                        Some(prompt_tokens as u64)
                    );
                    assert_eq!(field(&value, "stopped_eos").as_bool(), Some(eos));
                } else {
                    let choice = &field(&value, "choices").as_array().unwrap()[0];
                    assert_eq!(string(field(choice, "text")).as_bytes(), expected);
                    assert_eq!(
                        string(field(choice, "finish_reason")),
                        if eos { "stop" } else { "length" }
                    );
                    let usage = field(&value, "usage");
                    assert_eq!(
                        field(usage, "prompt_tokens").as_u64(),
                        Some(prompt_tokens as u64)
                    );
                    assert_eq!(
                        field(usage, "completion_tokens").as_u64(),
                        Some(generated as u64)
                    );
                }
            }
            exact_bytes += expected.len();
        }
    }
    server.shutdown().unwrap();
    eprintln!(
        "CUDA HTTP {}: {requests} requests, {exact_bytes} exact original text bytes, info={info:?}",
        provider.model_id()
    );
}
fn qwen2(kind: &str, env: &str) {
    let profile = if cfg!(windows) { "msvc" } else { "gnu" };
    let stem = format!("{kind}-{profile}");
    let root = fixtures().join("qwen2-cuda-pretrained");
    let provenance = doc(&root.join(format!("{stem}-provenance.json")));
    let bytes = fs::read(root.join(format!("{stem}-metadata.json"))).unwrap();
    assert_eq!(
        sha256(&bytes),
        string(field(&provenance, "metadata_sha256"))
    );
    let reference = json::parse(std::str::from_utf8(&bytes).unwrap()).unwrap();
    let model = field(&provenance, "model");
    check(
        std::env::var_os(env).expect(env).into(),
        reference,
        (
            field(model, "bytes").as_u64().unwrap(),
            string(field(model, "sha256")).into(),
        ),
    );
}

#[test]
#[ignore = "requires CUDA and pinned LLAMA_TEST_QWEN2_F16_MODEL"]
fn cuda_http_qwen2_f16_matches_original() {
    qwen2("f16", "LLAMA_TEST_QWEN2_F16_MODEL");
}

#[test]
#[ignore = "requires CUDA and pinned LLAMA_TEST_QWEN2_Q8_MODEL"]
fn cuda_http_qwen2_q8_matches_original() {
    qwen2("q8_0", "LLAMA_TEST_QWEN2_Q8_MODEL");
}

#[test]
#[ignore = "requires CUDA and pinned LLAMA_TEST_QWEN3_MODEL"]
fn cuda_http_qwen3_q8_matches_original() {
    let profile = if cfg!(windows) { "msvc" } else { "gnu" };
    let reference = doc(&fixtures().join(format!("qwen3/pretrained-{profile}-reference.json")));
    let identity = (
        field(&reference, "model_bytes").as_u64().unwrap(),
        string(field(&reference, "model_sha256")).into(),
    );
    check(
        std::env::var_os("LLAMA_TEST_QWEN3_MODEL").unwrap().into(),
        reference,
        identity,
    );
}

#[test]
fn cuda_startup_rejects_invalid_limits_and_unsupported_models_before_driver_execution() {
    let path = fixtures().join("tiny-qwen2-fused-bias.gguf");
    for options in [
        Options {
            device: -1,
            ..Options::default()
        },
        Options {
            max_device_bytes: 0,
            ..Options::default()
        },
        Options {
            max_device_bytes: 1,
            ..Options::default()
        },
    ] {
        assert!(matches!(
            CudaProvider::load_with_options(&path, &LoadOptions::default(), &options),
            Err(ProviderError { status: 400, .. })
        ));
    }
    let mamba = fixtures().join("tiny-mamba-default.gguf");
    assert!(matches!(
        CudaProvider::load_with_options(mamba, &LoadOptions::default(), &Options::default()),
        Err(ProviderError { status: 501, .. })
    ));
}
