# CUDA HTTP server acceptance — 14 November 2026

The native Rust HTTP server now selects a persistent CUDA decoder for admitted
dense Llama, Qwen2 and Qwen3 models. This package covers the server integration;
the decoder's separate kernel and numerical contracts remain in
[the runtime receipts](../cuda-runtime/README.md). The full port remains incomplete.

## Executed scope

| Check | Windows MSVC | GNU/Linux WSL |
| --- | --- | --- |
| Final ordinary server tests, debug and release | 60 passed per profile | 60 passed per profile |
| Ordinary ignored prerequisites | Four per profile | Four per profile |
| Formatting and strict Clippy | Passed | Passed |
| Actual Llama CUDA HTTP acceptance | 35 requests per profile | 35 requests per profile |
| Retained Llama CPU HTTP acceptance | 37 requests per profile | 37 requests per profile |
| Actual Qwen2 F16, Qwen2 Q8_0, Qwen3 Q8_0 HTTP | Three tests / 21 requests per profile | Three tests / 21 requests per profile |
| Actual server executable | Debug and release | Debug and release |

The Llama corpus covers exact generation, SSE, stops, byte-offset replay,
deterministic sampling, token usage, cancellation, cleanup and recovery.
CPU acceptance retains the two-context concurrency check. CUDA admission
permits one active generation and returns 429 for overlap.

Each Qwen profile compares 393 generated UTF-8 bytes across 21 native/OpenAI
and SSE requests, including token counts and finish reasons. These are
preexisting independent original C-API expectations, not output generated
by Rust. Full external model byte counts and SHA-256 are checked before load.

The actual executable checks four HTTP requests per host/profile, including
health, capacity reporting, native generation and OpenAI SSE. They verify the
reported CUDA allocation/upload counts, graceful quit, and rejection of an
invalid device and insufficient buffer budget before a listener is announced.

Windows and WSL execute on the same physical RTX 4090. These are functional
checks, not independent hardware or performance measurements. Other models,
formats, continuous batching and embedding execution remain outside CUDA
server admission. See [the server contract](../../../docs/CUDA_SERVER.md).

## Correction boundary

Windows v2 completed all component checks, including all three Qwen models,
in both profiles. Review then found that an HTTP producer could return from
cancellation while the GPU was still resetting its decoder. The provider
already held its own execution reservation; its preflight now also checks
that reservation before HTTP streaming headers are opened.

Only crates/llama-server/src/cuda.rs changed between v2 and v3, adding this
check and a real TCP regression for active execution and cancelled cleanup.
Both v3 runs assert that exact one-file delta, with unchanged decoder,
inference runtime, external model expectations and all other selected inputs.
Windows v3 repeats ordinary debug/release, strict Clippy and both Llama
CPU/CUDA HTTP paths. Its Qwen results retain their actual v2 provenance.
GNU v3 runs the complete component matrix on the corrected source.

The ordinary regression uses a deliberately gated test worker so it can hold
cleanup open deterministically. Actual CUDA acceptance is recorded separately;
the test worker is not counted as device execution.

## Receipt identity

Each report hashes its driver, selected Rust/Cargo/inference-fixture inputs
and command logs, and verifies unchanged inputs after execution.
The CLI records additionally pin their actual executable bytes. The package
copy ledger verifies every copied raw file against its external source.
The manifest covers all packaged files except itself.

The copied .py.txt files document external validation tooling. They are not
product implementation or runtime dependencies. Frozen reference builds,
models, compiler caches and generated executables remain outside the product.
Merged workspace verification is a separate subsequent record.
