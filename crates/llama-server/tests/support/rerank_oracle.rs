//! Replay a separately sealed frozen-original HTTP capture through Rust.
//!
//! Shared by the ordinary corpus test and explicit replay example.
//! The original capture is supplied independently, never regenerated here.
//! HTTP contracts compare exactly except classifier scores, whose existing
//! synthetic encoder error budget was fixed before evaluating this candidate.
//! Original /tokenize cases exercise the tokenizer component directly; this
//! example does not claim the existing /tokenize HTTP option surface is closed.
use llama_behavior::json::{self, Value};
use llama_conformance::digest::{hash_reader, sha256};
use llama_inference::{LoadOptions, Model};
use llama_server::{
    CancellationToken, EmbeddingOptions, GenerationRequest, GenerationSummary, InferenceProvider,
    ModelInfo, Pooling, ProviderError, ProviderStatus, RerankInfo, RerankInput, RuntimeProvider,
    Server, ServerConfig, TokenSink,
};
use std::{
    error::Error,
    fs::File,
    io::{Read, Write},
    net::{SocketAddr, TcpStream},
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const ARCHIVE: &str = "2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122";
const RECORD_LIMIT: usize = 8 * 1024 * 1024;
const RESPONSE_LIMIT: usize = 64 * 1024;
const MODEL_LIMIT: u64 = 1024 * 1024;
const SCORE_ABSOLUTE: f64 = 2e-6;
const SCORE_RELATIVE: f64 = 2e-6;

fn field<'a>(value: &'a Value, name: &str) -> Result<&'a Value> {
    value
        .get(name)
        .ok_or_else(|| format!("missing field {name}").into())
}
fn string(value: &Value) -> Result<&str> {
    value.as_str().ok_or_else(|| "expected string".into())
}
fn array(value: &Value) -> Result<&[Value]> {
    value.as_array().ok_or_else(|| "expected array".into())
}
fn number(value: &Value) -> Result<u64> {
    value
        .as_u64()
        .ok_or_else(|| "expected nonnegative integer".into())
}
fn require(condition: bool, reason: &str) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(reason.into())
    }
}

struct Labeled {
    runtime: RuntimeProvider,
    label: String,
}
impl InferenceProvider for Labeled {
    fn status(&self) -> ProviderStatus {
        self.runtime.status()
    }
    fn models(&self) -> Vec<ModelInfo> {
        vec![ModelInfo {
            id: self.label.clone(),
            owned_by: "oracle-replay".into(),
        }]
    }
    fn generate(
        &self,
        request: &GenerationRequest,
        sink: &mut dyn TokenSink,
        cancel: &CancellationToken,
    ) -> std::result::Result<GenerationSummary, ProviderError> {
        self.runtime.generate(request, sink, cancel)
    }
    fn rerank_info(&self) -> std::result::Result<RerankInfo, ProviderError> {
        self.runtime.rerank_info()
    }
    fn rerank_tokens(
        &self,
        query: &str,
        document: &str,
        limit: usize,
    ) -> std::result::Result<RerankInput, ProviderError> {
        self.runtime.rerank_tokens(query, document, limit)
    }
    fn rerank(
        &self,
        tokens: &[i32],
        cancel: &CancellationToken,
    ) -> std::result::Result<f32, ProviderError> {
        self.runtime.rerank(tokens, cancel)
    }
}

fn post(address: SocketAddr, route: &str, body: &Value) -> Result<(u16, Value)> {
    require(
        !route
            .chars()
            .any(|character| matches!(character, '\r' | '\n' | ' ')),
        "invalid recorded route",
    )?;
    let body = json::stringify(body)?;
    let mut socket = TcpStream::connect(address)?;
    socket.set_read_timeout(Some(Duration::from_secs(10)))?;
    socket.set_write_timeout(Some(Duration::from_secs(5)))?;
    write!(
        socket,
        "POST {route} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )?;
    let mut bytes = Vec::new();
    socket
        .take((RESPONSE_LIMIT + 1) as u64)
        .read_to_end(&mut bytes)?;
    require(
        bytes.len() <= RESPONSE_LIMIT,
        "Rust response exceeded replay limit",
    )?;
    let split = bytes
        .windows(4)
        .position(|part| part == b"\r\n\r\n")
        .ok_or("missing HTTP delimiter")?;
    let head = std::str::from_utf8(&bytes[..split])?;
    let body = &bytes[split + 4..];
    let status = head
        .split_whitespace()
        .nth(1)
        .ok_or("missing HTTP status")?
        .parse()?;
    let mut content_length = None;
    let mut content_type = None;
    for line in head.lines().skip(1) {
        if let Some((key, value)) = line.split_once(':') {
            if key.eq_ignore_ascii_case("content-length") {
                content_length = Some(value.trim().parse::<usize>()?);
            }
            if key.eq_ignore_ascii_case("content-type") {
                content_type = Some(value.trim());
            }
        }
    }
    require(
        content_length == Some(body.len()),
        "incorrect Rust HTTP Content-Length",
    )?;
    require(
        content_type.is_some_and(|value| value.starts_with("application/json")),
        "Rust response is not JSON",
    )?;
    Ok((status, json::parse(std::str::from_utf8(body)?)?))
}

#[derive(Default)]
struct Comparison {
    differences: Vec<String>,
    scores: usize,
    exact_words: usize,
    max_absolute: f64,
    max_relative: f64,
}
impl Comparison {
    fn difference(&mut self, message: String) {
        if self.differences.len() < 8 {
            self.differences.push(message);
        }
    }
    fn values(&mut self, expected: &Value, actual: &Value, path: &str, score: bool) {
        if score {
            let Some(expected) = expected.as_f64().filter(|value| value.is_finite()) else {
                self.difference(format!("{path}: original score is not finite"));
                return;
            };
            let Some(actual) = actual.as_f64().filter(|value| value.is_finite()) else {
                self.difference(format!("{path}: Rust score is not finite"));
                return;
            };
            self.scores += 1;
            self.exact_words +=
                usize::from((expected as f32).to_bits() == (actual as f32).to_bits());
            let absolute = (actual - expected).abs();
            let relative = if expected == 0.0 {
                0.0
            } else {
                absolute / expected.abs()
            };
            self.max_absolute = self.max_absolute.max(absolute);
            self.max_relative = self.max_relative.max(relative);
            if absolute > SCORE_ABSOLUTE + SCORE_RELATIVE * expected.abs() {
                self.difference(format!("{path}: score {actual} != original {expected}"));
            }
            return;
        }
        match (expected, actual) {
            (Value::Object(left), Value::Object(right)) => {
                if left.keys().ne(right.keys()) {
                    self.difference(format!("{path}: object keys differ"));
                }
                for (key, value) in left {
                    if let Some(actual) = right.get(key) {
                        self.values(
                            value,
                            actual,
                            &format!("{path}.{key}"),
                            matches!(key.as_str(), "relevance_score" | "score"),
                        );
                    }
                }
            }
            (Value::Array(left), Value::Array(right)) => {
                if left.len() != right.len() {
                    self.difference(format!(
                        "{path}: array lengths {} != {}",
                        left.len(),
                        right.len()
                    ));
                }
                for (index, (left, right)) in left.iter().zip(right).enumerate() {
                    self.values(left, right, &format!("{path}[{index}]"), false);
                }
            }
            _ if expected == actual => {}
            _ => self.difference(format!("{path}: value differs")),
        }
    }
}

fn original_response(case: &Value) -> Result<(u16, &Value)> {
    let response = field(case, "response")?;
    let raw = string(field(response, "raw_utf8")?)?;
    require(
        raw.len() <= RESPONSE_LIMIT,
        "original response exceeded replay limit",
    )?;
    require(
        raw.len() as u64 == number(field(response, "raw_bytes")?)?,
        "original byte count mismatch",
    )?;
    require(
        sha256(raw.as_bytes()) == string(field(response, "raw_sha256")?)?,
        "original response hash mismatch",
    )?;
    let body = field(response, "body")?;
    require(
        json::parse(raw)? == *body,
        "original raw and parsed response differ",
    )?;
    let status = u16::try_from(number(field(response, "status")?)?)?;
    Ok((status, body))
}

fn model_path(directory: &Path, mode: &Value, pins: &[Value]) -> Result<PathBuf> {
    let original = string(field(mode, "model")?)?;
    let normalized = original.replace('\\', "/");
    let name = normalized
        .rsplit('/')
        .next()
        .ok_or("missing model basename")?;
    require(
        matches!(
            name,
            "rank-full.gguf"
                | "rank-one.gguf"
                | "rank-no-bias.gguf"
                | "rank-dense-only.gguf"
                | "rank-mean-u32.gguf"
        ),
        "unadmitted oracle model",
    )?;
    let pin = pins
        .iter()
        .find(|pin| pin.get("path").and_then(Value::as_str) == Some(original))
        .ok_or("model absent from original input pins")?;
    let path = directory.join(name);
    require(
        path.metadata()?.len() <= MODEL_LIMIT,
        "model exceeds tiny fixture limit",
    )?;
    let (bytes, hash) = hash_reader(File::open(&path)?)?;
    require(
        bytes == number(field(pin, "bytes")?)? && hash == string(field(pin, "sha256")?)?,
        "model bytes do not match original capture",
    )?;
    Ok(path)
}

fn label(mode: &Value) -> Result<String> {
    let argv = array(field(mode, "argv")?)?;
    let position = argv
        .iter()
        .position(|value| value.as_str() == Some("--alias"))
        .ok_or("original alias not recorded")?;
    Ok(string(
        argv.get(position + 1)
            .ok_or("missing original alias argument")?,
    )?
    .to_owned())
}

fn replay_case(model: &Model, address: SocketAddr, case: &Value) -> Result<Value> {
    let (status, expected) = original_response(case)?;
    let route = string(field(case, "path")?)?;
    let body = field(case, "request")?;
    let component = route == "/tokenize";
    let (actual_status, actual) = if component {
        require(
            status == 200,
            "negative tokenizer cases need separate qualification",
        )?;
        let tokens = model.tokenizer().tokenize(
            string(field(body, "content")?)?,
            field(body, "add_special")?
                .as_bool()
                .ok_or("invalid add_special")?,
            field(body, "parse_special")?
                .as_bool()
                .ok_or("invalid parse_special")?,
        )?;
        (
            200,
            Value::object([(
                "tokens",
                Value::Array(tokens.into_iter().map(Value::from).collect()),
            )]),
        )
    } else {
        require(
            matches!(
                route,
                "/rerank" | "/reranking" | "/v1/rerank" | "/v1/reranking"
            ),
            "unexpected original route",
        )?;
        post(address, route, body)?
    };
    let mut comparison = Comparison::default();
    if actual_status != status {
        comparison.difference(format!("HTTP status {actual_status} != original {status}"));
    }
    comparison.values(expected, &actual, "$", false);
    Ok(Value::object([
        ("name", field(case, "name")?.clone()),
        (
            "scope",
            Value::from(if component {
                "tokenizer-component"
            } else {
                "rerank-http"
            }),
        ),
        ("passed", comparison.differences.is_empty().into()),
        ("original_status", u32::from(status).into()),
        ("rust_status", u32::from(actual_status).into()),
        ("scores", (comparison.scores as u64).into()),
        ("exact_f32_words", (comparison.exact_words as u64).into()),
        ("max_absolute_error", Value::Number(comparison.max_absolute)),
        ("max_relative_error", Value::Number(comparison.max_relative)),
        (
            "differences",
            Value::Array(
                comparison
                    .differences
                    .into_iter()
                    .map(Value::from)
                    .collect(),
            ),
        ),
    ]))
}

pub fn replay(bytes: &[u8], supplied_hash: &str, directory: &Path) -> Result<Value> {
    require(bytes.len() <= RECORD_LIMIT, "record exceeds replay limit")?;
    require(sha256(bytes) == supplied_hash, "record SHA256 mismatch")?;
    let record = json::parse_with_limits(
        std::str::from_utf8(bytes)?,
        json::Limits {
            max_bytes: RECORD_LIMIT,
            max_depth: 32,
            max_nodes: 262144,
        },
    )?;
    require(
        number(field(&record, "schema")?)? == 1,
        "unrecognized original schema",
    )?;
    require(
        string(field(&record, "kind")?)? == "frozen-original-rerank-http",
        "wrong original record kind",
    )?;
    require(
        string(field(&record, "source_archive_sha256")?)? == ARCHIVE,
        "wrong frozen source archive",
    )?;
    require(
        string(field(&record, "status")?)? == "passed",
        "original capture did not finish successfully",
    )?;
    require(
        field(&record, "inputs_unchanged")?.as_bool() == Some(true),
        "original inputs changed",
    )?;
    require(
        field(&record, "product_source_mutations")?.as_bool() == Some(false),
        "capture changed product source",
    )?;
    require(
        field(&record, "before")? == field(&record, "after")?,
        "original input identities differ",
    )?;
    require(
        field(&record, "control_before")? == field(&record, "control_after")?,
        "original control identities differ",
    )?;
    let profile = string(field(&record, "profile")?)?;
    let native = if cfg!(all(
        target_os = "windows",
        target_arch = "x86_64",
        target_env = "msvc"
    )) {
        "msvc"
    } else if cfg!(all(
        target_os = "linux",
        target_arch = "x86_64",
        target_env = "gnu"
    )) {
        "gnu"
    } else {
        return Err("native replay requires Windows MSVC or Linux GNU x86_64".into());
    };
    require(
        profile == native,
        "original profile does not match this native replay host",
    )?;
    let modes = array(field(&record, "modes")?)?;
    require(
        !modes.is_empty() && modes.len() <= 5,
        "invalid original mode count",
    )?;
    let pins = array(field(&record, "before")?)?;
    let mut results = Vec::new();
    let mut total = 0_usize;
    let mut failures = 0_usize;
    let mut tokenizer_cases = 0_usize;
    for mode in modes {
        require(
            string(field(mode, "status")?)? == "captured",
            "original mode not captured",
        )?;
        require(
            string(field(field(mode, "cleanup")?, "status")?)? == "passed",
            "original process cleanup failed",
        )?;
        require(
            string(field(mode, "mode")?)? == "rank",
            "unadmitted original mode",
        )?;
        let path = model_path(directory, mode, pins)?;
        let model = Model::load_with_options(
            &path,
            &LoadOptions {
                context_length: 8,
                max_decoded_weight_bytes: 1024 * 1024,
            },
        )?;
        let provider = Arc::new(Labeled {
            runtime: RuntimeProvider::from_model(model.clone()).with_embeddings(
                EmbeddingOptions {
                    pooling: Some(Pooling::Rank),
                    normalization: 2,
                },
            )?,
            label: label(mode)?,
        });
        let server = Server::new(
            ServerConfig {
                bind: "127.0.0.1:0".parse()?,
                max_generations: 1,
                generation_timeout: Duration::from_secs(5),
                ..ServerConfig::default()
            },
            provider,
        )?
        .spawn()?;
        let cases = array(field(mode, "cases")?)?;
        require(
            !cases.is_empty() && cases.len() <= 4096,
            "invalid original case count",
        )?;
        let mut mode_results = Vec::new();
        for case in cases {
            total += 1;
            tokenizer_cases += usize::from(field(case, "path")?.as_str() == Some("/tokenize"));
            let outcome = match replay_case(&model, server.local_addr(), case) {
                Ok(outcome) => outcome,
                Err(error) => Value::object([
                    ("name", field(case, "name")?.clone()),
                    ("passed", false.into()),
                    ("error", Value::from(error.to_string())),
                ]),
            };
            failures += usize::from(outcome.get("passed").and_then(Value::as_bool) != Some(true));
            mode_results.push(outcome);
        }
        server.shutdown()?;
        results.push(Value::object([
            (
                "model",
                path.file_name()
                    .ok_or("missing model name")?
                    .to_string_lossy()
                    .to_string()
                    .into(),
            ),
            ("cases", Value::Array(mode_results)),
        ]));
    }
    require(
        total as u64 == number(field(&record, "case_count")?)?,
        "original case count mismatch",
    )?;
    let report = Value::object([
        ("kind", "rust-rerank-original-replay".into()),
        ("profile", profile.into()),
        ("original_record_sha256", supplied_hash.into()),
        ("source_archive_sha256", ARCHIVE.into()),
        ("case_count", (total as u64).into()),
        ("failed", (failures as u64).into()),
        (
            "rerank_http_cases",
            ((total - tokenizer_cases) as u64).into(),
        ),
        ("tokenizer_component_cases", (tokenizer_cases as u64).into()),
        ("score_absolute_tolerance", Value::Number(SCORE_ABSOLUTE)),
        ("score_relative_tolerance", Value::Number(SCORE_RELATIVE)),
        (
            "tolerance_origin",
            "unchanged synthetic encoder component budget".into(),
        ),
        ("modes", Value::Array(results)),
    ]);
    Ok(report)
}
