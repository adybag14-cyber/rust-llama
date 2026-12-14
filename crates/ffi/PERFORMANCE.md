# Sampler and context performance and logging

The native Rust C facade implements llama_perf_sampler,
llama_perf_sampler_reset, llama_perf_sampler_print, llama_log_get and
llama_log_set. These exports are backed by actual sampler-chain work and global
callback state. Context counters are described separately below.

## Counts and elapsed time

A chain with no_perf=false measures its CPU apply and accept scopes using the
same monotonic microsecond clock as llama_time_us. The getter converts the
accumulated integer microseconds to milliseconds. Callback execution is part of
that elapsed time. Nested chains accumulate inclusive time independently; these
per-chain totals must not be added as if they were disjoint wall-clock intervals.
This feature does not claim native throughput or hardware equivalence.

Every completed accept call increments that chain's n_sample, including with
no_perf=true and for empty chains. Applying candidates alone does not increment
it. llama_sampler_sample applies and accepts, so each successful sample adds one.
Disabling measurement leaves elapsed time at zero until state is copied from a
measured chain; it does not suppress the count.

The frozen state transitions are preserved:

| Operation | Timing/count effect | Child state |
|---|---|---|
| llama_sampler_reset | Retains every chain's performance fields | Resets sampler state recursively |
| llama_perf_sampler_reset | Clears only the selected chain's time and count | Unchanged, including nested-chain counters |
| llama_sampler_clone | Copies no_perf; starts fresh counters for each cloned chain | Deep-clones sampler state |
| llama_sampler_copy | Copies no_perf, accumulated time and count after child copy succeeds | Copies into existing compatible child handles |
| chain add/remove | Retains existing counters | Transfers ownership according to SAMPLERS.md |

Counters describe operations, not distinct token IDs or model-generated tokens.
An application that directly accepts a token twice records two accepts. A failed
checked accept does not increment the failing chain's count. Earlier child
effects remain incremental, as in the existing sampler API.

Only registered native chain handles are valid for these performance functions.
A null, foreign or non-chain handle returns the usual checked C-facade diagnostic;
the value-returning getter supplies its zero fallback. These errors replace
source assertions, not successful timing measurements. Count and timer arithmetic
rejects overflow outside the source's defined signed-integer domain. Existing
chain, candidate, history and allocation limits still apply; allocator aborts
are not generally recoverable.

## Logger contract

The process-wide logger stores the callback and opaque user pointer together.
llama_log_get returns both. Setting a null callback restores the default callback
while retaining the supplied user pointer, matching the frozen implementation.
The callback and its data remain caller-owned and must stay valid while installed.
A callback receives the exact log level and a transient NUL-terminated byte
string; it must copy any bytes it keeps after returning and must not unwind.

A mutex protects the pair, and logging snapshots it before calling foreign code.
No logger lock is held across a callback, so a callback can get or replace the
logger. The existing active-sampler/context ownership contract still applies.
The application must coordinate callback replacement with any concurrently
executing callback before freeing old user data.

Sampler printing sends one INFO message with the frozen field widths, newline
and label. Formatting is qualified in the default C locale. This does not claim
that the Rust runtime reproduces every original diagnostic message or global
locale change. Existing thread-local error strings remain a separate interface.

On verified GNU Linux and MSVC Windows targets, the default callback writes and
flushes the system C runtime's stderr stream. Small Rust extern declarations
preserve CRT redirection and text-mode behavior, including Windows CRLF
translation. They link only the platform C runtime already used by Rust, never
an original llama/ggml library. Other targets use Rust standard-error output and
have no native stream-interop parity claim.

## Independent verification

Before implementation, the unchanged original public header/library was used on
both MSVC and GNU to capture eight scenarios with 324 operations and 114 timing
observations per host. Inputs cover empty and nested chains, both no_perf flags,
CPU callbacks, skipped backend-only apply callbacks, actual-context sampling,
direct accept, reset distinctions, clone, cross-flag copy and child removal.
The two semantic reference projections are identical. Absolute duration values
remain in the external original captures; fixtures retain exact counts,
candidate float words, ABI, callback bytes, clock units and temporal relations.
No Rust result supplies an expected value.

Twelve chain log messages, callback replacement and reentrant logger getters are
checked. The external original-header client also verifies exact default stderr
bytes on both platforms. Ordinary Rust tests replay the committed reference and
check invalid chain/boolean/output arguments without linking a native oracle.
Raw log bytes include the terminator; stored default-stream bytes retain the
platform's actual newline encoding.

Fixtures and source/build identities are in fixtures/ffi/sampler-perf. Final
debug/release test, Clippy, native-client and export receipts are under
evidence/2026-11-11/c-sampler-perf. These checks qualify the described CPU subset;
they do not close backend or full release gates.

## Context performance and synchronization

The previous [prerequisite audit](../../evidence/2026-11-11/context-perf-prerequisite/)
is the independent, pre-implementation reference. It diagnosed why merely
noticing runs of equal token counts was insufficient. Dense native decoding
now dispatches a retained row-bound execution graph. It binds hidden/query
spans, projection, attention and output operations, and reuses its two live
matrices. It rebinds token values, positions, row maps and KV slots per call.
A different row width, KV extent, stream geometry, input kind, output selection,
kernel or embedding mode requires a new plan. Adapter replacement invalidates
the plan. A restored state keeps the scheduler, not its old KV contents.
Cancelled execution cannot publish partial KV writes; the scheduler can still
record work performed before cancellation.

The accumulated reuse count reflects actual plan reuse. First allocation is
not reallocation. Subsequent arena/descriptor growth records whether the
number of scheduled input, layer and output nodes changed. Those two counts
are lifetime totals. Allocator policy and graph topology in Rust are not
identical to arbitrary GGML backends: do not extrapolate matching tiny-case
counts to other allocators, stream layouts or devices. BERT executes directly
without this graph cache and has no dense scheduler events.

- The model load start and elapsed time are inherited by each new context.
  The first synchronization with pending work records the true load-plus-first
  evaluation time, measured from the then-current start.
- CPU execution completes synchronously but successful work is queued for
  accounting. Explicit synchronization, output reads, sampler reads and state
  transfers drain that queue. Exactly one token counts as generation; multiple
  pending tokens, even from separate calls, count as prompt work. Size-only
  state queries and performance getters/printing do not drain the queue.
- `llama_perf_context` returns milliseconds from a monotonic microsecond
  clock. Non-null prompt and generation counts are floored at one. Passing
  null returns a zeroed result. `no_perf` disables only prompt/generation
  duration accumulation, not the queue, first load or scheduler accounting.
- `llama_perf_context_reset` changes the start and clears evaluation times
  and counts and the observable reuse count. It preserves pending work,
  evaluated-once state, load duration, the graph and lifetime growth counters.
- `llama_perf_context_print` emits the six measured logger messages.
  The deprecated `llama_set_warmup` validates and stores a boolean and emits
  the frozen debug message. The native dense graph has no routed experts;
  this is not a routed warmup, parallel backend or training implementation.

Run `cargo test -p llama-model-runtime --lib native` and
`cargo test -p llama-ffi --lib context_perf_reference_tests`. The latter
replays the appropriate original capture on Windows/MSVC or Linux/GNU. It
checks 11 ABI measurements, null results, four no-perf × flash cases,
80 snapshots, queue/reset behavior and 32 logger records. Timings themselves
are measured, not golden; compare their units and ordering, fixed counts,
non-timing text and lifecycle. Additional tests force both kinds of arena
growth, cancellation, changed input, state restoration and pending reset.

The original frozen-header caller (SHA-256
`20b6718c553f70ad6d4c2b7878a991b3885eb8af8be3e6f9b8f28e172fcc85e3`,
identified in both audit reports) was rebuilt externally against verified
frozen headers. It loaded all four new Rust libraries (MSVC/GNU, debug and
release), using the tracked native-context-model GGUF. All four sets of ABI
values, statuses, counts, normalized timing messages and exact fixed logger
messages matched. This measures the historical audit scenarios, not all
possible cancellation timings, callback schedules or model configurations.
