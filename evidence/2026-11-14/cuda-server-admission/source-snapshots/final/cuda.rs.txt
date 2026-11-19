//! A persistent CUDA decoder owned exclusively by one worker thread.
//!
//! The HTTP-facing owner contains channels and immutable metadata only. CUDA
//! handles are created, used and destroyed on their original thread, without
//! unsafe Send/Sync promises or a CPU execution fallback.
use crate::provider::{
    ChatMessage, GenerationRequest, GenerationSummary, InferenceProvider, ModelInfo,
    PreparedGeneration, ProviderError, ProviderStatus, TokenSink,
};
use crate::runtime::RuntimeProvider;
use crate::stream::CancellationToken;
use llama_cuda_runtime::{CudaDecoder, Options};
use llama_inference::{LoadOptions, Model};
use std::path::Path;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
    mpsc::{self, Receiver, SyncSender, TrySendError},
};
use std::thread::{self, JoinHandle};
use std::time::Duration;

const CHUNK_BYTES: usize = 16 * 1024;
const POLL: Duration = Duration::from_millis(5);

/// Allocation lengths measured at successful startup. Driver context/module
/// overhead and retained host weights are additional to these buffer counts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaProviderInfo {
    pub device_name: String,
    pub allocated_bytes: usize,
    pub uploaded_bytes: usize,
}

/// CUDA text generation for the decoder's admitted Llama/Qwen2/Qwen3 models.
/// One resident model/session serves one request at a time. Each request resets
/// the logical KV prefix and owns a new sampler. No requests wait in a queue.
pub struct CudaProvider {
    metadata: Arc<RuntimeProvider>,
    worker: Arc<Worker>,
    info: CudaProviderInfo,
}

impl CudaProvider {
    pub fn load_with_options(
        path: impl AsRef<Path>,
        load: &LoadOptions,
        cuda: &Options,
    ) -> Result<Self, ProviderError> {
        let model = Model::load_with_options(path, load).map_err(crate::runtime::map_error)?;
        Self::from_model(model, cuda)
    }

    pub fn from_model(model: Model, cuda: &Options) -> Result<Self, ProviderError> {
        let metadata = Arc::new(RuntimeProvider::from_model(model));
        let runtime = metadata.clone();
        let cuda = cuda.clone();
        let (worker, info) = Worker::start(move || {
            // CudaDecoder is intentionally not Send. Construct it inside its
            // permanent owner thread; only plain startup metadata leaves it.
            let mut decoder =
                CudaDecoder::from_inference_model(runtime.model(), &cuda).map_err(cuda_error)?;
            let statistics = decoder.statistics();
            let info = CudaProviderInfo {
                device_name: decoder.device_name().to_owned(),
                allocated_bytes: statistics.allocated_bytes,
                uploaded_bytes: statistics.uploaded_bytes,
            };
            let generate: Generate = Box::new(move |request, sink, cancel| {
                decoder.reset();
                let result =
                    runtime.generate_with_decoder(request, sink, cancel, Some(&mut decoder));
                decoder.reset();
                result
            });
            Ok((info, generate))
        })?;
        Ok(Self {
            metadata,
            worker: Arc::new(worker),
            info,
        })
    }

    pub fn model_id(&self) -> &str {
        self.metadata.model_id()
    }

    pub fn info(&self) -> &CudaProviderInfo {
        &self.info
    }
}

fn cuda_error(error: llama_cuda_runtime::Error) -> ProviderError {
    match error {
        llama_cuda_runtime::Error::Invalid(message) => ProviderError::invalid(message),
        llama_cuda_runtime::Error::Unsupported(message) => ProviderError::unsupported(message),
        llama_cuda_runtime::Error::Cancelled => ProviderError::cancelled(),
        llama_cuda_runtime::Error::Device(error) => {
            ProviderError::unavailable(format!("CUDA startup failed: {error}"))
        }
    }
}

impl InferenceProvider for CudaProvider {
    fn status(&self) -> ProviderStatus {
        if self.worker.alive.load(Ordering::Acquire) {
            ProviderStatus::Ready
        } else {
            ProviderStatus::Unavailable("CUDA execution worker stopped".into())
        }
    }

    fn generation_capacity(&self) -> Option<usize> {
        Some(1)
    }

    fn models(&self) -> Vec<ModelInfo> {
        self.metadata.models()
    }

    fn validate_generation(&self, request: &GenerationRequest) -> Result<(), ProviderError> {
        self.worker.ready()?;
        // A disconnected HTTP producer may already have released its transport
        // slot while the owner thread is still resetting the decoder. Reject
        // that interval during preflight, before an SSE response is opened.
        if self.worker.busy.load(Ordering::Acquire) {
            return Err(busy());
        }
        self.metadata.validate_generation(request)
    }

    fn prepare_generation(
        &self,
        request: &GenerationRequest,
    ) -> Result<Option<Box<dyn PreparedGeneration>>, ProviderError> {
        self.validate_generation(request)?;
        // Validation can race other servers or direct library calls. The CAS,
        // not that earlier observation, transfers exclusive admission here.
        let busy = self.worker.reserve()?;
        Ok(Some(Box::new(CudaGeneration {
            worker: self.worker.clone(),
            request: request.clone(),
            busy,
        })))
    }

    fn generate(
        &self,
        request: &GenerationRequest,
        sink: &mut dyn TokenSink,
        cancel: &CancellationToken,
    ) -> Result<GenerationSummary, ProviderError> {
        // Direct library callers receive the same preflight as HTTP clients.
        if cancel.is_cancelled() {
            return Err(ProviderError::cancelled());
        }
        self.validate_generation(request)?;
        self.worker.generate(request, sink, cancel)
    }

    fn apply_template(
        &self,
        messages: &[ChatMessage],
        add_assistant: bool,
    ) -> Result<String, ProviderError> {
        self.metadata.apply_template(messages, add_assistant)
    }

    fn tokenize(&self, text: &str, add_special: bool) -> Result<Vec<i32>, ProviderError> {
        self.metadata.tokenize(text, add_special)
    }

    fn detokenize(&self, tokens: &[i32]) -> Result<String, ProviderError> {
        self.metadata.detokenize(tokens)
    }
}

struct CudaGeneration {
    worker: Arc<Worker>,
    request: GenerationRequest,
    busy: Busy,
}
impl PreparedGeneration for CudaGeneration {
    fn generate(
        self: Box<Self>,
        sink: &mut dyn TokenSink,
        cancel: &CancellationToken,
    ) -> Result<GenerationSummary, ProviderError> {
        let Self {
            worker,
            request,
            busy,
        } = *self;
        worker.generate_reserved(&request, sink, cancel, busy)
    }
}

type Generate = Box<
    dyn FnMut(
        &GenerationRequest,
        &mut dyn TokenSink,
        &CancellationToken,
    ) -> Result<GenerationSummary, ProviderError>,
>;
enum Event {
    Text(String),
    Finished(Result<GenerationSummary, ProviderError>, Busy),
}
struct Busy(Arc<AtomicBool>);
impl Drop for Busy {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}
struct Job {
    request: GenerationRequest,
    events: SyncSender<Event>,
    cancel: CancellationToken,
    // The worker retains this reservation after a caller disconnects. A new
    // request cannot reuse the decoder until cancellation/reset has completed.
    busy: Busy,
}
struct CancelOnDrop(Option<CancellationToken>);
impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if let Some(cancel) = &self.0 {
            cancel.cancel();
        }
    }
}
struct Alive(Arc<AtomicBool>);
impl Drop for Alive {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}
struct Worker {
    commands: Option<SyncSender<Job>>,
    thread: Mutex<Option<JoinHandle<()>>>,
    alive: Arc<AtomicBool>,
    busy: Arc<AtomicBool>,
}

fn unavailable() -> ProviderError {
    ProviderError::unavailable("CUDA execution worker stopped")
}
fn busy() -> ProviderError {
    ProviderError::new(429, "server_busy", "CUDA generation is already active")
}

impl Worker {
    fn start<F>(factory: F) -> Result<(Self, CudaProviderInfo), ProviderError>
    where
        F: FnOnce() -> Result<(CudaProviderInfo, Generate), ProviderError> + Send + 'static,
    {
        let (commands, incoming) = mpsc::sync_channel::<Job>(1);
        let (startup, ready) = mpsc::sync_channel(1);
        let alive = Arc::new(AtomicBool::new(false));
        let alive_worker = alive.clone();
        let thread = thread::Builder::new()
            .name("llama-cuda-decoder".into())
            .spawn(move || {
                let alive_guard = Alive(alive_worker);
                let initialized = std::panic::catch_unwind(std::panic::AssertUnwindSafe(factory))
                    .unwrap_or_else(|_| {
                        Err(ProviderError::internal("CUDA startup worker panicked"))
                    });
                let (info, mut generate) = match initialized {
                    Ok(value) => value,
                    Err(error) => {
                        let _ = startup.send(Err(error));
                        return;
                    }
                };
                alive_guard.0.store(true, Ordering::Release);
                if startup.send(Ok(info)).is_err() {
                    return;
                }
                while let Ok(job) = incoming.recv() {
                    let Job {
                        request,
                        events,
                        cancel,
                        busy,
                    } = job;
                    let mut sink = ChannelSink {
                        events: &events,
                        cancel: &cancel,
                    };
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        if cancel.is_cancelled() {
                            Err(ProviderError::cancelled())
                        } else {
                            generate(&request, &mut sink, &cancel)
                        }
                    }))
                    .unwrap_or_else(|_| {
                        Err(ProviderError::internal("CUDA execution worker panicked"))
                    });
                    // Device/runtime failures do not silently reuse a possibly
                    // unhealthy CUDA context. Client errors and cancellation do.
                    let fatal = result
                        .as_ref()
                        .is_err_and(|error| matches!(error.status, 500 | 503));
                    if fatal {
                        alive_guard.0.store(false, Ordering::Release);
                    }
                    // Transfer the reservation with the final result, only after
                    // the decoder is reset. A dropped or cancelled receiver releases
                    // it here; a live caller releases it when receiving completion.
                    let _ = send_event(&events, Event::Finished(result, busy), &cancel);
                    if fatal {
                        break;
                    }
                }
                // The decoder closure is dropped here on its creating thread.
            })
            .map_err(|error| {
                ProviderError::internal(format!("Cannot start CUDA worker: {error}"))
            })?;
        match ready.recv() {
            Ok(Ok(info)) => Ok((
                Self {
                    commands: Some(commands),
                    thread: Mutex::new(Some(thread)),
                    alive,
                    busy: Arc::new(AtomicBool::new(false)),
                },
                info,
            )),
            response => {
                drop(commands);
                let _ = thread.join();
                Err(match response {
                    Ok(Err(error)) => error,
                    _ => unavailable(),
                })
            }
        }
    }

    fn ready(&self) -> Result<(), ProviderError> {
        if self.alive.load(Ordering::Acquire) {
            Ok(())
        } else {
            Err(unavailable())
        }
    }

    fn generate(
        &self,
        request: &GenerationRequest,
        sink: &mut dyn TokenSink,
        cancel: &CancellationToken,
    ) -> Result<GenerationSummary, ProviderError> {
        if cancel.is_cancelled() {
            return Err(ProviderError::cancelled());
        }
        self.generate_reserved(request, sink, cancel, self.reserve()?)
    }

    fn reserve(&self) -> Result<Busy, ProviderError> {
        self.ready()?;
        self.busy
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| busy())?;
        let reservation = Busy(self.busy.clone());
        // Another request may have failed after the first readiness check but
        // before this CAS. Own the guard before checking again so failure also
        // releases the newly acquired reservation.
        self.ready()?;
        Ok(reservation)
    }

    fn generate_reserved(
        &self,
        request: &GenerationRequest,
        sink: &mut dyn TokenSink,
        cancel: &CancellationToken,
        reservation: Busy,
    ) -> Result<GenerationSummary, ProviderError> {
        if cancel.is_cancelled() {
            return Err(ProviderError::cancelled());
        }
        let (events, incoming) = mpsc::sync_channel(1);
        let job = Job {
            request: request.clone(),
            events,
            cancel: cancel.clone(),
            busy: reservation,
        };
        match self
            .commands
            .as_ref()
            .ok_or_else(unavailable)?
            .try_send(job)
        {
            Ok(()) => {}
            Err(TrySendError::Full(_)) => return Err(busy()),
            Err(TrySendError::Disconnected(_)) => return Err(unavailable()),
        }
        let mut cancellation = CancelOnDrop(Some(cancel.clone()));
        let result = receive(&incoming, sink, cancel);
        // The guard also covers caller panics and abandoned prefill before any
        // output. A successful result does not mutate the caller's token.
        if result.is_ok() {
            cancellation.0 = None;
        }
        drop(cancellation);
        result
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        // Final ownership means no caller is currently borrowing this worker.
        // Closing the command channel wakes its idle owner and releases all GPU
        // resources there. No raw driver handle crosses threads.
        self.commands.take();
        if let Ok(thread) = self.thread.get_mut()
            && let Some(thread) = thread.take()
        {
            let _ = thread.join();
        }
    }
}

fn send_event(
    events: &SyncSender<Event>,
    mut event: Event,
    cancel: &CancellationToken,
) -> Result<(), ProviderError> {
    loop {
        if cancel.is_cancelled() {
            return Err(ProviderError::cancelled());
        }
        match events.try_send(event) {
            Ok(()) => return Ok(()),
            Err(TrySendError::Disconnected(_)) => return Err(ProviderError::cancelled()),
            Err(TrySendError::Full(value)) => {
                event = value;
                thread::park_timeout(POLL);
            }
        }
    }
}

struct ChannelSink<'a> {
    events: &'a SyncSender<Event>,
    cancel: &'a CancellationToken,
}
impl TokenSink for ChannelSink<'_> {
    fn send(&mut self, mut text: &str) -> Result<(), ProviderError> {
        while !text.is_empty() {
            let end = text.floor_char_boundary(CHUNK_BYTES.min(text.len()));
            let (chunk, remaining) = text.split_at(end);
            send_event(self.events, Event::Text(chunk.to_owned()), self.cancel)?;
            text = remaining;
        }
        Ok(())
    }
}

fn receive(
    events: &Receiver<Event>,
    sink: &mut dyn TokenSink,
    cancel: &CancellationToken,
) -> Result<GenerationSummary, ProviderError> {
    loop {
        if cancel.is_cancelled() {
            return Err(ProviderError::cancelled());
        }
        match events.recv_timeout(POLL) {
            Ok(Event::Text(text)) => {
                if cancel.is_cancelled() {
                    return Err(ProviderError::cancelled());
                }
                if let Err(error) = sink.send(&text) {
                    cancel.cancel();
                    return Err(error);
                }
            }
            Ok(Event::Finished(result, _reservation)) => return result,
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => return Err(unavailable()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::{FinishReason, Prompt};
    use llama_behavior::json::Value;
    use std::{cell::Cell, rc::Rc, sync::atomic::AtomicUsize, time::Instant};

    fn info() -> CudaProviderInfo {
        CudaProviderInfo {
            device_name: "test worker".into(),
            allocated_bytes: 0,
            uploaded_bytes: 0,
        }
    }
    fn request() -> GenerationRequest {
        GenerationRequest {
            model: None,
            prompt: Prompt::Text("test".into()),
            max_tokens: 8,
            temperature: 0.0,
            seed: Some(7),
            stop: Vec::new(),
            parameters: Value::object([] as [(&str, Value); 0]),
        }
    }
    fn summary() -> GenerationSummary {
        GenerationSummary {
            finish_reason: FinishReason::Length,
            prompt_tokens: 1,
            completion_tokens: 8,
        }
    }
    #[derive(Default)]
    struct Collect(String);
    impl TokenSink for Collect {
        fn send(&mut self, text: &str) -> Result<(), ProviderError> {
            assert!(text.len() <= CHUNK_BYTES);
            self.0.push_str(text);
            Ok(())
        }
    }
    fn idle(worker: &Worker) {
        let start = Instant::now();
        while worker.busy.load(Ordering::Acquire) {
            assert!(
                start.elapsed() < Duration::from_secs(5),
                "worker did not release admission"
            );
            thread::yield_now();
        }
    }

    #[test]
    fn worker_keeps_non_send_state_on_owner_thread_and_preserves_bounded_utf8() {
        struct Owner {
            thread: thread::ThreadId,
            dropped: Arc<AtomicBool>,
        }
        impl Drop for Owner {
            fn drop(&mut self) {
                assert_eq!(self.thread, thread::current().id());
                self.dropped.store(true, Ordering::Release);
            }
        }
        let main = thread::current().id();
        let dropped = Arc::new(AtomicBool::new(false));
        let dropped_worker = dropped.clone();
        let (worker, _) = Worker::start(move || {
            assert_ne!(main, thread::current().id());
            let owner = Owner {
                thread: thread::current().id(),
                dropped: dropped_worker,
            };
            let count = Rc::new(Cell::new(0));
            Ok((
                info(),
                Box::new(move |_, sink, _| {
                    assert_eq!(owner.thread, thread::current().id());
                    count.set(count.get() + 1);
                    sink.send(&"a界🙂".repeat(6000))?;
                    sink.send(&count.get().to_string())?;
                    Ok(summary())
                }),
            ))
        })
        .unwrap();
        for number in 1..=2 {
            let cancel = CancellationToken::new();
            let mut sink = Collect::default();
            assert_eq!(
                worker.generate(&request(), &mut sink, &cancel).unwrap(),
                summary()
            );
            assert_eq!(sink.0, format!("{}{number}", "a界🙂".repeat(6000)));
            assert!(
                !cancel.is_cancelled(),
                "successful completion changed caller cancellation"
            );
        }
        drop(worker);
        assert!(dropped.load(Ordering::Acquire));
    }

    #[test]
    fn startup_failure_and_panic_never_report_ready() {
        assert!(matches!(
            Worker::start(|| Err(ProviderError::unsupported("test unsupported"))),
            Err(ProviderError { status: 501, .. })
        ));
        assert!(matches!(
            Worker::start(|| panic!("test startup panic")),
            Err(ProviderError { status: 500, .. })
        ));
    }

    #[test]
    fn fatal_device_failure_stops_worker_without_fallback() {
        let (worker, _) = Worker::start(|| {
            Ok((
                info(),
                Box::new(|_, _, _| Err(ProviderError::internal("test device failure"))),
            ))
        })
        .unwrap();
        let error = worker
            .generate(
                &request(),
                &mut Collect::default(),
                &CancellationToken::new(),
            )
            .unwrap_err();
        assert_eq!(error.message, "test device failure");
        assert!(!worker.alive.load(Ordering::Acquire));
        assert_eq!(
            worker
                .generate(
                    &request(),
                    &mut Collect::default(),
                    &CancellationToken::new()
                )
                .unwrap_err()
                .status,
            503
        );
    }

    #[test]
    fn cancellation_does_not_release_admission_until_prefill_cleanup_finishes() {
        let (started, start_wait) = mpsc::sync_channel(1);
        let (cleaning, cleanup_wait) = mpsc::sync_channel(1);
        let (release, released) = mpsc::sync_channel(1);
        let (worker, _) = Worker::start(move || {
            let mut first = true;
            Ok((
                info(),
                Box::new(move |_, sink, cancel| {
                    if first {
                        first = false;
                        started.send(()).unwrap();
                        let start = Instant::now();
                        while !cancel.is_cancelled() {
                            assert!(start.elapsed() < Duration::from_secs(5));
                            thread::park_timeout(POLL);
                        }
                        cleaning.send(()).unwrap();
                        released.recv_timeout(Duration::from_secs(5)).unwrap();
                        Err(ProviderError::cancelled())
                    } else {
                        sink.send("fresh")?;
                        Ok(summary())
                    }
                }),
            ))
        })
        .unwrap();
        let worker = Arc::new(worker);
        let caller = worker.clone();
        let cancel = CancellationToken::new();
        let cancel_call = cancel.clone();
        let call = thread::spawn(move || {
            caller.generate(&request(), &mut Collect::default(), &cancel_call)
        });
        start_wait.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(
            worker
                .generate(
                    &request(),
                    &mut Collect::default(),
                    &CancellationToken::new()
                )
                .unwrap_err()
                .status,
            429
        );
        cancel.cancel();
        assert_eq!(call.join().unwrap().unwrap_err().status, 499);
        cleanup_wait.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(
            worker
                .generate(
                    &request(),
                    &mut Collect::default(),
                    &CancellationToken::new()
                )
                .unwrap_err()
                .status,
            429
        );
        release.send(()).unwrap();
        idle(&worker);
        let mut sink = Collect::default();
        worker
            .generate(&request(), &mut sink, &CancellationToken::new())
            .unwrap();
        assert_eq!(sink.0, "fresh");
    }

    #[test]
    fn sink_failure_and_panic_cancel_backpressure_and_allow_next_request() {
        struct Reject;
        impl TokenSink for Reject {
            fn send(&mut self, _: &str) -> Result<(), ProviderError> {
                Err(ProviderError::new(418, "test_transport", "sink rejected"))
            }
        }
        struct Panic;
        impl TokenSink for Panic {
            fn send(&mut self, _: &str) -> Result<(), ProviderError> {
                panic!("test sink panic")
            }
        }
        let calls = Arc::new(AtomicUsize::new(0));
        let worker_calls = calls.clone();
        let (worker, _) = Worker::start(move || {
            Ok((
                info(),
                Box::new(move |_, sink, _| {
                    worker_calls.fetch_add(1, Ordering::SeqCst);
                    for _ in 0..12 {
                        sink.send(&"🙂".repeat(6000))?;
                    }
                    Ok(summary())
                }),
            ))
        })
        .unwrap();
        let cancel = CancellationToken::new();
        assert_eq!(
            worker
                .generate(&request(), &mut Reject, &cancel)
                .unwrap_err()
                .status,
            418
        );
        assert!(cancel.is_cancelled());
        idle(&worker);
        let cancel = CancellationToken::new();
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = worker.generate(&request(), &mut Panic, &cancel);
            }))
            .is_err()
        );
        assert!(cancel.is_cancelled());
        idle(&worker);
        let mut sink = Collect::default();
        worker
            .generate(&request(), &mut sink, &CancellationToken::new())
            .unwrap();
        assert_eq!(sink.0, "🙂".repeat(6000 * 12));
        assert_eq!(calls.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn worker_panic_is_terminal_and_pre_cancel_never_executes() {
        let calls = Arc::new(AtomicUsize::new(0));
        let worker_calls = calls.clone();
        let (worker, _) = Worker::start(move || {
            Ok((
                info(),
                Box::new(move |_, _, _| {
                    worker_calls.fetch_add(1, Ordering::SeqCst);
                    panic!("test runtime panic")
                }),
            ))
        })
        .unwrap();
        let cancel = CancellationToken::new();
        cancel.cancel();
        assert_eq!(
            worker
                .generate(&request(), &mut Collect::default(), &cancel)
                .unwrap_err()
                .status,
            499
        );
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert_eq!(
            worker
                .generate(
                    &request(),
                    &mut Collect::default(),
                    &CancellationToken::new()
                )
                .unwrap_err()
                .status,
            500
        );
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(worker.ready().unwrap_err().status, 503);
    }

    #[test]
    fn http_rejects_busy_and_cancelled_cleanup_before_stream_headers() {
        use crate::{Server, ServerConfig};
        use std::io::{Read, Write};
        use std::net::{SocketAddr, TcpStream};

        fn post(address: SocketAddr) -> (String, String) {
            let body = r#"{"prompt":"hello","max_tokens":8,"stream":true}"#;
            let mut socket = TcpStream::connect(address).unwrap();
            socket
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            socket
                .set_write_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            write!(
                socket,
                "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            ).unwrap();
            let mut response = String::new();
            socket
                .take(64 * 1024)
                .read_to_string(&mut response)
                .unwrap();
            let (head, body) = response.split_once("\r\n\r\n").unwrap();
            (head.to_owned(), body.to_owned())
        }

        let (started, start_wait) = mpsc::sync_channel(1);
        let (cleaning, cleanup_wait) = mpsc::sync_channel(1);
        let (release, released) = mpsc::sync_channel(1);
        let (worker, info) = Worker::start(move || {
            let mut first = true;
            Ok((
                info(),
                Box::new(move |_, sink, cancel| {
                    if first {
                        first = false;
                        started.send(()).unwrap();
                        let start = Instant::now();
                        while !cancel.is_cancelled() {
                            assert!(start.elapsed() < Duration::from_secs(5));
                            thread::park_timeout(POLL);
                        }
                        cleaning.send(()).unwrap();
                        released.recv_timeout(Duration::from_secs(5)).unwrap();
                        Err(ProviderError::cancelled())
                    } else {
                        sink.send("fresh")?;
                        Ok(summary())
                    }
                }),
            ))
        })
        .unwrap();
        let model = Model::load_with_options(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../fixtures/inference/tiny-qwen2-fused-bias.gguf"),
            &LoadOptions {
                context_length: 32,
                max_decoded_weight_bytes: 16 * 1024 * 1024,
            },
        )
        .unwrap();
        let provider = Arc::new(CudaProvider {
            metadata: Arc::new(RuntimeProvider::from_model(model)),
            worker: Arc::new(worker),
            info,
        });
        let server = Server::new(
            ServerConfig {
                bind: "127.0.0.1:0".parse().unwrap(),
                ..ServerConfig::default()
            },
            provider.clone(),
        )
        .unwrap()
        .spawn()
        .unwrap();
        let cancel = CancellationToken::new();
        let cancel_call = cancel.clone();
        let caller = provider.clone();
        let call = thread::spawn(move || {
            let mut request = request();
            request.prompt = Prompt::Text("hello".into());
            caller.generate(&request, &mut Collect::default(), &cancel_call)
        });
        start_wait.recv_timeout(Duration::from_secs(5)).unwrap();
        // This direct caller holds no HTTP admission guard, so only the actual
        // CUDA provider's preflight can prevent an erroneous 200 SSE response.
        for cleanup in [false, true] {
            if cleanup {
                cancel.cancel();
                cleanup_wait.recv_timeout(Duration::from_secs(5)).unwrap();
            }
            let (head, body) = post(server.local_addr());
            assert!(head.starts_with("HTTP/1.1 429"), "{head}\n{body}");
            assert!(head.contains("Retry-After: 1"), "{head}");
            assert!(!head.contains("text/event-stream"), "{head}");
            assert!(body.contains("server_busy"), "{body}");
        }
        assert_eq!(call.join().unwrap().unwrap_err().status, 499);
        release.send(()).unwrap();
        idle(&provider.worker);
        let (head, body) = post(server.local_addr());
        assert!(head.starts_with("HTTP/1.1 200"), "{head}\n{body}");
        assert!(head.contains("text/event-stream"), "{head}");
        assert!(
            body.contains("fresh") && body.ends_with("data: [DONE]\n\n"),
            "{body}"
        );
        server.shutdown().unwrap();
    }

    fn test_provider(worker: Worker, info: CudaProviderInfo) -> Arc<CudaProvider> {
        let model = Model::load_with_options(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../fixtures/inference/tiny-qwen2-fused-bias.gguf"),
            &LoadOptions {
                context_length: 32,
                max_decoded_weight_bytes: 16 * 1024 * 1024,
            },
        )
        .unwrap();
        Arc::new(CudaProvider {
            metadata: Arc::new(RuntimeProvider::from_model(model)),
            worker: Arc::new(worker),
            info,
        })
    }

    #[test]
    fn prepared_generation_reserves_exact_request_and_releases_abandoned_capacity() {
        let calls = Arc::new(AtomicUsize::new(0));
        let worker_calls = calls.clone();
        let (worker, info) = Worker::start(move || {
            Ok((
                info(),
                Box::new(move |request, sink, _| {
                    assert_eq!(request.prompt, Prompt::Text("hello".into()));
                    worker_calls.fetch_add(1, Ordering::SeqCst);
                    sink.send("fresh")?;
                    Ok(summary())
                }),
            ))
        })
        .unwrap();
        let provider = test_provider(worker, info);
        let mut request = request();
        request.prompt = Prompt::Text("hello".into());
        let prepared = provider.prepare_generation(&request).unwrap().unwrap();
        assert_eq!(
            provider
                .generate(&request, &mut Collect::default(), &CancellationToken::new())
                .unwrap_err()
                .status,
            429
        );
        assert!(provider.worker.busy.load(Ordering::Acquire));
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        drop(prepared);
        assert!(!provider.worker.busy.load(Ordering::Acquire));

        let prepared = provider.prepare_generation(&request).unwrap().unwrap();
        let cancelled = CancellationToken::new();
        cancelled.cancel();
        assert_eq!(
            prepared
                .generate(&mut Collect::default(), &cancelled)
                .unwrap_err()
                .status,
            499
        );
        assert!(!provider.worker.busy.load(Ordering::Acquire));
        assert_eq!(calls.load(Ordering::SeqCst), 0);

        let prepared = provider.prepare_generation(&request).unwrap().unwrap();
        request.prompt = Prompt::Text("a different request".into());
        let mut sink = Collect::default();
        prepared
            .generate(&mut sink, &CancellationToken::new())
            .unwrap();
        assert_eq!(sink.0, "fresh");
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert!(!provider.worker.busy.load(Ordering::Acquire));
    }

    #[test]
    fn stale_http_preflight_cannot_open_stream_during_another_call_cleanup() {
        use crate::{Server, ServerConfig};
        use std::io::{Read, Write};
        use std::net::{SocketAddr, TcpStream};

        fn post(address: SocketAddr) -> (String, String) {
            let body = r#"{"prompt":"hello","max_tokens":8,"stream":true}"#;
            let mut socket = TcpStream::connect(address).unwrap();
            socket
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            socket
                .set_write_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            write!(
                socket,
                "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            ).unwrap();
            let mut response = String::new();
            socket
                .take(64 * 1024)
                .read_to_string(&mut response)
                .unwrap();
            let (head, body) = response.split_once("\r\n\r\n").unwrap();
            (head.to_owned(), body.to_owned())
        }

        struct PausedPreflight {
            inner: Arc<CudaProvider>,
            first: AtomicBool,
            validated: SyncSender<()>,
            resume: Mutex<Receiver<()>>,
        }
        impl InferenceProvider for PausedPreflight {
            fn status(&self) -> ProviderStatus {
                self.inner.status()
            }
            fn models(&self) -> Vec<ModelInfo> {
                self.inner.models()
            }
            fn generation_capacity(&self) -> Option<usize> {
                Some(1)
            }
            fn validate_generation(
                &self,
                request: &GenerationRequest,
            ) -> Result<(), ProviderError> {
                self.inner.validate_generation(request)?;
                if self.first.swap(false, Ordering::AcqRel) {
                    self.validated.send(()).unwrap();
                    self.resume
                        .lock()
                        .unwrap()
                        .recv_timeout(Duration::from_secs(5))
                        .unwrap();
                }
                Ok(())
            }
            fn prepare_generation(
                &self,
                request: &GenerationRequest,
            ) -> Result<Option<Box<dyn PreparedGeneration>>, ProviderError> {
                self.inner.prepare_generation(request)
            }
            fn generate(
                &self,
                request: &GenerationRequest,
                sink: &mut dyn TokenSink,
                cancel: &CancellationToken,
            ) -> Result<GenerationSummary, ProviderError> {
                self.inner.generate(request, sink, cancel)
            }
        }

        let (started, start_wait) = mpsc::sync_channel(1);
        let (cleaning, cleanup_wait) = mpsc::sync_channel(1);
        let (release, released) = mpsc::sync_channel(1);
        let (worker, info) = Worker::start(move || {
            let mut first = true;
            Ok((
                info(),
                Box::new(move |_, sink, cancel| {
                    if first {
                        first = false;
                        started.send(()).unwrap();
                        let start = Instant::now();
                        while !cancel.is_cancelled() {
                            assert!(start.elapsed() < Duration::from_secs(5));
                            thread::park_timeout(POLL);
                        }
                        cleaning.send(()).unwrap();
                        released.recv_timeout(Duration::from_secs(5)).unwrap();
                        Err(ProviderError::cancelled())
                    } else {
                        sink.send("fresh")?;
                        Ok(summary())
                    }
                }),
            ))
        })
        .unwrap();
        let provider = test_provider(worker, info);
        let (validated, validation_wait) = mpsc::sync_channel(1);
        let (resume, resumed) = mpsc::sync_channel(1);
        let wrapper = Arc::new(PausedPreflight {
            inner: provider.clone(),
            first: AtomicBool::new(true),
            validated,
            resume: Mutex::new(resumed),
        });
        let server = Server::new(
            ServerConfig {
                bind: "127.0.0.1:0".parse().unwrap(),
                ..ServerConfig::default()
            },
            wrapper,
        )
        .unwrap()
        .spawn()
        .unwrap();
        let address = server.local_addr();
        let http = thread::spawn(move || post(address));
        validation_wait
            .recv_timeout(Duration::from_secs(5))
            .unwrap();

        // The HTTP request already observed an idle provider. Another direct
        // caller starts and cancels before that HTTP request reserves execution.
        let cancel = CancellationToken::new();
        let cancel_call = cancel.clone();
        let caller = provider.clone();
        let direct = thread::spawn(move || {
            let mut request = request();
            request.prompt = Prompt::Text("hello".into());
            caller.generate(&request, &mut Collect::default(), &cancel_call)
        });
        start_wait.recv_timeout(Duration::from_secs(5)).unwrap();
        cancel.cancel();
        assert_eq!(direct.join().unwrap().unwrap_err().status, 499);
        cleanup_wait.recv_timeout(Duration::from_secs(5)).unwrap();
        resume.send(()).unwrap();
        let (head, body) = http.join().unwrap();
        assert!(head.starts_with("HTTP/1.1 429"), "{head}\n{body}");
        assert!(!head.contains("text/event-stream"), "{head}");
        assert!(body.contains("server_busy"), "{body}");
        release.send(()).unwrap();
        idle(&provider.worker);
        let (head, body) = post(address);
        assert!(head.starts_with("HTTP/1.1 200"), "{head}\n{body}");
        assert!(
            body.contains("fresh") && body.ends_with("data: [DONE]\n\n"),
            "{body}"
        );
        server.shutdown().unwrap();
    }
}
