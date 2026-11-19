# CUDA text generation in the Rust HTTP server

The server runs its admitted dense Llama, Qwen2 and Qwen3 models on the native
Rust CUDA decoder. Projections, attention, norms, feed-forward layers and KV
state execute through the existing Rust-authored device kernels. Tokenization,
sampling, chat formatting and streaming share the CPU generation implementation.

~~~sh
cargo build --release --offline --locked -p llama-server
llama-server --model /path/to/model.gguf --backend cuda --device 0 --ctx-size 128 --max-weight-mib 3072 --max-gpu-mib 8192 --bind 127.0.0.1:8080
~~~

`--backend` defaults to `cpu`. CUDA matrix formats are F32, F16, Q4_0 and Q8_0;
KV storage is F32. Architecture, shape, format, driver and allocation failures
stop startup before the listener is published. There is no implicit CPU
fallback. CUDA embedding mode is rejected at startup.

The complete model admission boundaries are in [CUDA_RUNTIME.md](CUDA_RUNTIME.md).
The [server README](../crates/llama-server/README.md) records supported routes.
CUDA does not add unimplemented request options, arbitrary Jinja templates,
continuous batching, model splitting, other models or full server parity.

## Ownership and request execution

One permanent worker creates, uses and destroys the CUDA decoder and all its
driver resources on that same thread. Its HTTP-facing owner contains immutable
model metadata and bounded channels. No unsafe Send/Sync declarations are added.

Weights, compiled kernels, scratch and cache buffers remain resident between
requests. Each request starts with an empty logical KV prefix and a fresh
sampler. The prefix resets again after completion or a recoverable failure.
Old physical rows are outside the active prefix and overwritten before reuse.
Device/runtime failures and worker panics stop the worker and make inference
unavailable; an unhealthy context is not silently reused.

The provider advertises capacity one. Server admission caps `--max-generations`
to that capacity. After reserving its transport slot, the server obtains a
single-use `PreparedGeneration` task before opening response headers. That task
atomically owns the CUDA worker reservation and a copy of its validated request.
This closes the interval between prompt validation and execution, including
independent servers or direct Rust callers sharing the same provider.

Excess HTTP requests receive 429 before streaming headers. Dropping an unused
task releases its reservation without executing the model. Once submitted,
the worker holds the guard until decoding stops and the prefix resets, even
when the caller has already returned from cancellation. A new caller can
briefly receive 429 after cancelling its preceding request. There is no request
waiting list. Providers without a preparation hook retain their ordinary path.

The text handoff holds at most one queued 16 KiB UTF-8 chunk and one pending
chunk at the producer. Chunk boundaries preserve codepoints. HTTP response
and replay byte budgets still apply. A failed sink or abandoned caller cancels
execution. Cancellation is checked while waiting for handoff capacity and
during evaluation. A running driver call retains the CUDA runtime's
cooperative cancellation boundary.

## Resource accounting

`--max-weight-mib` bounds the decoded F32 host-weight cache. Packed weights,
vocabulary data and other host/runtime allocations are additional.

`--max-gpu-mib` bounds requested CUDA buffer lengths. Driver allocation
granularity, context/module overhead and other applications' allocations are
additional. Startup reports the device and requested allocated/uploaded bytes;
these are not total VRAM or RSS measurements. One resident decoder serves all
requests instead of uploading weights again for each request.

`CudaProvider::load_with_options` and `CudaProvider::from_model` expose the
same path to Rust applications. Tokenization and chat formatting use immutable
metadata. This provider does not implement embedding execution.

## Verification

Ordinary tests cover thread-affine non-Send ownership, UTF-8 chunk bounds,
startup errors, cancellation during prefill, busy ownership during cleanup,
sink errors/panics, terminal worker failures and subsequent clean requests.
TCP tests verify capacity admission before SSE headers, including a deliberately
paused stale preflight. Task tests cover abandoned preparation, pre-cancelled
execution and preservation of the prepared request. Executable argument
tests reject invalid or contradictory options before loading a model.

Actual-device acceptance uses previously sealed original C-API references:

- `verify_model_server PATH/stories260K.gguf cuda` checks native/OpenAI generation, SSE, byte-offset replay, stop strings, token usage, tokenization, deterministic sampling, direct cancellation/recovery and overlapping calls. Its `cpu` variant retains the earlier two-context concurrency check.
- The three ignored `cuda_http` tests require pinned Qwen2 F16/Q8_0 and Qwen3 Q8_0 weights and actual CUDA. They compare exact generated bytes and token/finish metadata through native and OpenAI responses and SSE.
- External models are checked by full byte count and SHA-256 before loading. The original output fixtures predate this integration; expected text is not generated by the Rust implementation.

~~~sh
cargo test --release --offline --locked -p llama-server --test cuda_http -- --ignored --nocapture --test-threads=1
cargo run --release --offline --locked -p llama-server --example verify_model_server -- /path/to/stories260K.gguf cuda
~~~

Set `LLAMA_TEST_QWEN2_F16_MODEL`, `LLAMA_TEST_QWEN2_Q8_MODEL` and
`LLAMA_TEST_QWEN3_MODEL` to the pinned files in the existing inference
provenance. MSVC and GNU select their respective original profiles.
Component receipts record the executed combinations; an ignored ordinary
test is not a device pass.
