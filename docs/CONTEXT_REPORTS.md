# Native CPU context reports

The six messages printed by `llama_perf_context_print` include two ratios
per row. In a null context the C runtime formats the indeterminate values as
`-nan` on x86-64 Linux GNU and `-nan(ind)` on x86-64 Windows MSVC. Rust's
generic `NaN` text would otherwise be observable through the logger. Live
contexts without timing keep the usual zero-time `inf` rates. No platform
C formatter or process-locale change is required. Other targets retain
Rust's original spelling until a reference profile is available.

## Scope and provenance

The [fixture manifest](context-perf-fixture-manifest.tsv) pins three original
captures from draft #1 at `24b3456aaf84a2bbcc23bda02a7b4d0d98402706`.
These are not reconstructed from the candidate implementation. Seven records
per profile cover 84 formatted lines. All bytes are compared; only the
separately measured total-time number is supplied as a captured input.
Another test checks the public reporting layout, the null getter and the
native profile selection. The state-machine test drives 124 named queue,
reset, synchronization and read boundaries over six encoder/decoder traces,
with and without timing. It checks both evaluation counters on every step.

The public replay shares a test-only lock with the sampler and context
logger checks, captures the exact warmup messages and restores the prior
callback before unlocking. This is not a change to the production logger.

The same events also drive a separate public-API replay of both tiny
models. When an accepted encoder batch replaces previous pooled vectors,
the C runtime synchronizes the pending work before releasing that storage.
Two single-token mean-pooled batches are therefore two evals. With
unpooled rows the two pending inputs instead extend the prompt count.
The synchronization must happen after validation and before clearing the
vectors, not unconditionally at the start of every batch.

The decoder also exposes sequence vectors. In 16 derived CPU cases,
select none, mean, first or last pooling and turn embeddings on and off
independently for two one-token batches. Reject an empty batch in between
without losing the first output or draining its counter. Six combinations
have prior pooled data: their final eval count is two. The other ten remain
grouped. The synchronous implementation uses the start of the replacing
batch as the accounting boundary, so it never charges both calls for the
same execution interval. A deterministic clock-input test checks this
without a benchmark. These are additional regression cases, not part of
the archived trace or a numerical claim for another model.

Pinned C++ source: [queue accounting](https://github.com/ggml-org/llama.cpp/blob/e1d0e16f7e9c7cc7917258709e21989f0ecfd093/src/llama-context.cpp#L987-L1014),
[encoder release](https://github.com/ggml-org/llama.cpp/blob/e1d0e16f7e9c7cc7917258709e21989f0ecfd093/src/llama-context.cpp#L1991-L2003)
and [decoder release](https://github.com/ggml-org/llama.cpp/blob/e1d0e16f7e9c7cc7917258709e21989f0ecfd093/src/llama-context.cpp#L2318-L2327).
Scope: supported CPU vectors only, not span pooling or asynchronous copies.

The [archived API driver](https://github.com/adybag14-cyber/rust-llama/blob/24b3456aaf84a2bbcc23bda02a7b4d0d98402706/crates/ffi/src/context_perf/tests.rs)
also checks decoder logits after a rejected empty batch. Windows GNU
checks the 48 decoder events and rejects four BERT contexts specifically
for unmeasured sequence ordering. Native MSVC and Linux GNU require all
124 events. The archive records statuses and eval counters, not a demand
for zero graph activity: the current backend has actual graph statistics.
Neither test measures timing accuracy, real-time
scheduling, callback concurrency, or a different model's graph-reuse
behavior. Existing graph stats, saturated counter handling, execution code,
clock, public ABI and callback dispatch remain in place.

    cargo test --locked -p llama-ffi --lib context::perf::original
    cargo test --release --locked -p llama-ffi --lib context::perf::original
