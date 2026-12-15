//! Transport/contract tests using an explicitly controlled scoring provider.
//! These do not claim pretrained or native numerical-model parity. The source
//! contract is frozen server-common.cpp/server-context.cpp; model replay uses
//! the separately captured original reranking transcripts.
use llama_behavior::json::{self, Value};
use llama_server::*;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Clone, Copy)]
enum Mode {
    Ready,
    Hold,
    PrepareHold,
    Fail,
    Panic,
    Nonfinite,
}

struct Controlled {
    mode: Mode,
    started: AtomicUsize,
    cancelled: AtomicBool,
    release: AtomicBool,
    tokenized: Mutex<Vec<(String, String)>>,
}

impl Controlled {
    fn new(mode: Mode) -> Arc<Self> {
        Arc::new(Self {
            mode,
            started: AtomicUsize::new(0),
            cancelled: AtomicBool::new(false),
            release: AtomicBool::new(false),
            tokenized: Mutex::new(Vec::new()),
        })
    }
}

impl InferenceProvider for Controlled {
    fn status(&self) -> ProviderStatus {
        ProviderStatus::Ready
    }
    fn models(&self) -> Vec<ModelInfo> {
        vec![ModelInfo {
            id: "controlled-rank".into(),
            owned_by: "test-only".into(),
        }]
    }
    fn generate(
        &self,
        _: &GenerationRequest,
        _: &mut dyn TokenSink,
        _: &CancellationToken,
    ) -> Result<GenerationSummary, ProviderError> {
        Err(ProviderError::unsupported(
            "test provider has no generation",
        ))
    }
    fn rerank_info(&self) -> Result<RerankInfo, ProviderError> {
        Ok(RerankInfo {
            vocabulary_size: 256,
            context_length: 64,
        })
    }
    fn rerank_tokens(
        &self,
        query: &str,
        document: &str,
        _: usize,
    ) -> Result<RerankInput, ProviderError> {
        self.tokenized
            .lock()
            .unwrap()
            .push((query.into(), document.into()));
        if matches!(self.mode, Mode::PrepareHold) {
            let started = Instant::now();
            while !self.release.load(Ordering::SeqCst) {
                if started.elapsed() > Duration::from_secs(5) {
                    return Err(ProviderError::internal("bounded test formatter expired"));
                }
                thread::sleep(Duration::from_millis(2));
            }
        }
        Ok(RerankInput {
            tokens: [1]
                .into_iter()
                .chain(query.bytes().map(i32::from))
                .chain([2])
                .chain(document.bytes().map(i32::from))
                .chain([2])
                .collect(),
            prompt_bytes: query.len() + document.len(),
        })
    }
    fn rerank(&self, tokens: &[i32], cancel: &CancellationToken) -> Result<f32, ProviderError> {
        self.started.fetch_add(1, Ordering::SeqCst);
        match self.mode {
            Mode::Fail => return Err(ProviderError::internal("controlled failure")),
            Mode::Panic => panic!("controlled rerank panic"),
            Mode::Nonfinite => return Ok(f32::NAN),
            Mode::Hold => {
                let started = Instant::now();
                while !self.release.load(Ordering::SeqCst) {
                    if cancel.is_cancelled() {
                        self.cancelled.store(true, Ordering::SeqCst);
                    }
                    if started.elapsed() > Duration::from_secs(5) {
                        return Err(ProviderError::internal("bounded test provider expired"));
                    }
                    thread::sleep(Duration::from_millis(2));
                }
                if cancel.is_cancelled() {
                    return Err(ProviderError::cancelled());
                }
            }
            Mode::Ready | Mode::PrepareHold => {}
        }
        let document = tokens.iter().position(|&id| id == 2).unwrap() + 1;
        Ok(match tokens[document] {
            97 => -3.5,
            98 => 12.0,
            _ => 0.25,
        })
    }
}

fn config() -> ServerConfig {
    ServerConfig {
        bind: "127.0.0.1:0".parse().unwrap(),
        max_generations: 1,
        request_timeout: Duration::from_secs(2),
        generation_timeout: Duration::from_secs(2),
        ..ServerConfig::default()
    }
}

fn raw(address: SocketAddr, method: &str, path: &str, body: &str, auth: &str) -> TcpStream {
    let mut socket = TcpStream::connect(address).unwrap();
    socket
        .set_read_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    socket
        .set_write_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    write!(socket, "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n{auth}Content-Length: {}\r\n\r\n{body}", body.len()).unwrap();
    socket
}

fn read(mut socket: TcpStream) -> (u16, Value) {
    let mut bytes = String::new();
    socket.read_to_string(&mut bytes).unwrap();
    let (headers, body) = bytes.split_once("\r\n\r\n").unwrap();
    assert!(!headers.contains("text/event-stream"));
    let status = headers.split_whitespace().nth(1).unwrap().parse().unwrap();
    let length: usize = headers
        .lines()
        .find_map(|line| line.strip_prefix("Content-Length: "))
        .unwrap()
        .parse()
        .unwrap();
    assert_eq!(length, body.len());
    (status, json::parse(body).unwrap())
}

fn post(address: SocketAddr, path: &str, body: &str) -> (u16, Value) {
    read(raw(address, "POST", path, body, ""))
}

fn wait_for(predicate: impl Fn() -> bool) {
    let started = Instant::now();
    while !predicate() {
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "test condition did not become true"
        );
        thread::sleep(Duration::from_millis(2));
    }
}

#[test]
fn four_aliases_return_raw_scores_and_defined_methods() {
    let provider = Controlled::new(Mode::Ready);
    let server = Server::new(config(), provider.clone())
        .unwrap()
        .spawn()
        .unwrap();
    for path in ["/rerank", "/reranking", "/v1/rerank", "/v1/reranking"] {
        let (status, body) = post(
            server.local_addr(),
            path,
            r#"{"query":"q","documents":["a","b"],"model":"label"}"#,
        );
        assert_eq!(status, 200);
        assert_eq!(body.get("model").unwrap().as_str(), Some("label"));
        assert_eq!(
            body.get("usage")
                .unwrap()
                .get("prompt_tokens")
                .unwrap()
                .as_u64(),
            Some(10)
        );
        let results = body.get("results").unwrap().as_array().unwrap();
        assert_eq!(results[0].get("index").unwrap().as_u64(), Some(1));
        assert_eq!(
            results[0].get("relevance_score").unwrap().as_f64(),
            Some(12.0)
        );
        assert_eq!(
            results[1].get("relevance_score").unwrap().as_f64(),
            Some(-3.5)
        );
        assert_eq!(read(raw(server.local_addr(), "GET", path, "", "")).0, 405);
    }
    assert_eq!(provider.started.load(Ordering::SeqCst), 8);
    server.shutdown().unwrap();
}

#[test]
fn tei_presence_documents_precedence_and_top_zero_still_compute_all() {
    let provider = Controlled::new(Mode::Ready);
    let server = Server::new(config(), provider.clone())
        .unwrap()
        .spawn()
        .unwrap();
    let (status, body) = post(
        server.local_addr(),
        "/rerank",
        r#"{"query":{"text":["q",""]},"documents":[{"text":["a",""]},"b"],"texts":null,"return_text":true,"top_n":1}"#,
    );
    assert_eq!(status, 200);
    let results = body.as_array().unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].get("text").unwrap().as_str(), Some("b"));
    assert_eq!(results[0].get("score").unwrap().as_f64(), Some(12.0));
    assert_eq!(
        provider.tokenized.lock().unwrap().as_slice(),
        [
            ("q".to_owned(), "a".to_owned()),
            ("q".to_owned(), "b".to_owned())
        ]
    );
    let (status, body) = post(
        server.local_addr(),
        "/rerank",
        r#"{"query":"q","documents":["a","b"],"top_n":0}"#,
    );
    assert_eq!(status, 200);
    assert!(body.get("results").unwrap().as_array().unwrap().is_empty());
    assert_eq!(
        body.get("usage")
            .unwrap()
            .get("total_tokens")
            .unwrap()
            .as_u64(),
        Some(10)
    );
    assert_eq!(provider.started.load(Ordering::SeqCst), 4);
    server.shutdown().unwrap();
}

#[test]
fn invalid_and_over_budget_requests_never_execute_the_model() {
    let provider = Controlled::new(Mode::Ready);
    let mut options = config();
    options.max_embedding_inputs = 2;
    options.max_rerank_tokens = 8;
    let server = Server::new(options, provider.clone())
        .unwrap()
        .spawn()
        .unwrap();
    for (request, status) in [
        (r#"{"query":"q","documents":["a","b"]}"#, 413),
        (r#"{"query":"q","documents":["a","b","c"]}"#, 413),
        (r#"{"query":"q","documents":[]}"#, 400),
        (r#"{"query":"q","documents":[{"text":[1]}]}"#, 400),
        (
            r#"{"query":"q","documents":[{"image":"http://unused.example"}]}"#,
            501,
        ),
        (r#"{"query":"q","documents":["a"],"top_n":-1}"#, 400),
    ] {
        assert_eq!(
            post(server.local_addr(), "/rerank", request).0,
            status,
            "{request}"
        );
    }
    assert_eq!(provider.started.load(Ordering::SeqCst), 0);
    server.shutdown().unwrap();
}

#[test]
fn aggregate_prompt_budget_charges_repeated_query_before_model_execution() {
    let provider = Controlled::new(Mode::Ready);
    let mut options = config();
    options.http_limits.max_body_bytes = 80;
    let server = Server::new(options, provider.clone())
        .unwrap()
        .spawn()
        .unwrap();
    let request = format!(
        "{{\"query\":\"{}\",\"documents\":[\"a\",\"b\",\"c\"]}}",
        "q".repeat(32)
    );
    assert!(request.len() <= 80);
    // The wire body fits, but three query/document pairs charge 99 bytes.
    assert_eq!(post(server.local_addr(), "/rerank", &request).0, 413);
    assert_eq!(provider.started.load(Ordering::SeqCst), 0);
    assert_eq!(
        post(
            server.local_addr(),
            "/rerank",
            r#"{"query":"q","documents":["a"]}"#
        )
        .0,
        200
    );
    server.shutdown().unwrap();
}

#[test]
fn authentication_precedes_tokenization_and_execution() {
    let provider = Controlled::new(Mode::Ready);
    let mut options = config();
    options.api_keys.push("secret".into());
    let server = Server::new(options, provider.clone())
        .unwrap()
        .spawn()
        .unwrap();
    assert_eq!(
        post(
            server.local_addr(),
            "/rerank",
            r#"{"query":"q","documents":["a"]}"#
        )
        .0,
        401
    );
    assert!(provider.tokenized.lock().unwrap().is_empty());
    assert_eq!(provider.started.load(Ordering::SeqCst), 0);
    assert_eq!(
        read(raw(
            server.local_addr(),
            "POST",
            "/rerank",
            r#"{"query":"q","documents":["a"]}"#,
            "Authorization: Bearer secret\r\n"
        ))
        .0,
        200
    );
    server.shutdown().unwrap();
}

#[test]
fn failure_panic_nonfinite_and_response_overflow_return_one_error() {
    for mode in [Mode::Fail, Mode::Panic, Mode::Nonfinite] {
        let provider = Controlled::new(mode);
        let server = Server::new(config(), provider).unwrap().spawn().unwrap();
        let (status, body) = post(
            server.local_addr(),
            "/rerank",
            r#"{"query":"q","documents":["a"]}"#,
        );
        assert_eq!(status, 500);
        assert!(body.get("error").is_some());
        server.shutdown().unwrap();
    }
    let mut options = config();
    options.max_response_bytes = 8;
    let server = Server::new(options, Controlled::new(Mode::Ready))
        .unwrap()
        .spawn()
        .unwrap();
    let (status, body) = post(
        server.local_addr(),
        "/rerank",
        r#"{"query":"q","documents":["a"]}"#,
    );
    assert_eq!(status, 413);
    assert!(body.get("error").is_some());
    server.shutdown().unwrap();
}

#[test]
fn timeout_retains_admission_until_cancelled_provider_finishes_cleanup() {
    let provider = Controlled::new(Mode::Hold);
    let mut options = config();
    options.generation_timeout = Duration::from_millis(80);
    let server = Server::new(options, provider.clone())
        .unwrap()
        .spawn()
        .unwrap();
    let request = r#"{"query":"q","documents":["a"]}"#;
    let (status, _) = post(server.local_addr(), "/rerank", request);
    assert_eq!(status, 504);
    wait_for(|| provider.cancelled.load(Ordering::SeqCst));
    assert_eq!(post(server.local_addr(), "/rerank", request).0, 429);
    assert_eq!(provider.started.load(Ordering::SeqCst), 1);
    provider.release.store(true, Ordering::SeqCst);
    let deadline = Instant::now();
    loop {
        let status = post(server.local_addr(), "/rerank", request).0;
        if status == 200 {
            break;
        }
        assert_eq!(status, 429);
        assert!(deadline.elapsed() < Duration::from_secs(2));
        thread::sleep(Duration::from_millis(2));
    }
    server.shutdown().unwrap();
}

#[test]
fn preparation_runs_under_admission_and_stops_between_pairs_after_timeout() {
    let provider = Controlled::new(Mode::PrepareHold);
    let mut options = config();
    options.generation_timeout = Duration::from_millis(80);
    let server = Server::new(options, provider.clone())
        .unwrap()
        .spawn()
        .unwrap();
    let request = r#"{"query":"q","documents":["a","b"]}"#;
    let socket = raw(server.local_addr(), "POST", "/rerank", request, "");
    wait_for(|| provider.tokenized.lock().unwrap().len() == 1);
    assert_eq!(read(socket).0, 504);
    assert_eq!(post(server.local_addr(), "/rerank", request).0, 429);
    assert_eq!(provider.tokenized.lock().unwrap().len(), 1);
    assert_eq!(provider.started.load(Ordering::SeqCst), 0);
    provider.release.store(true, Ordering::SeqCst);
    let deadline = Instant::now();
    loop {
        let status = post(
            server.local_addr(),
            "/rerank",
            r#"{"query":"q","documents":["c"]}"#,
        )
        .0;
        if status == 200 {
            break;
        }
        assert_eq!(status, 429);
        assert!(deadline.elapsed() < Duration::from_secs(2));
        thread::sleep(Duration::from_millis(2));
    }
    // The timed-out request must not format its second pair or score its first.
    assert_eq!(
        provider.tokenized.lock().unwrap().as_slice(),
        [
            ("q".to_owned(), "a".to_owned()),
            ("q".to_owned(), "c".to_owned())
        ]
    );
    assert_eq!(provider.started.load(Ordering::SeqCst), 1);
    server.shutdown().unwrap();
}

#[test]
fn disconnect_cancels_without_releasing_a_live_producer() {
    let provider = Controlled::new(Mode::Hold);
    let server = Server::new(config(), provider.clone())
        .unwrap()
        .spawn()
        .unwrap();
    let request = r#"{"query":"q","documents":["a"]}"#;
    let socket = raw(server.local_addr(), "POST", "/rerank", request, "");
    wait_for(|| provider.started.load(Ordering::SeqCst) == 1);
    drop(socket);
    wait_for(|| provider.cancelled.load(Ordering::SeqCst));
    assert_eq!(post(server.local_addr(), "/rerank", request).0, 429);
    provider.release.store(true, Ordering::SeqCst);
    server.shutdown().unwrap();
}
