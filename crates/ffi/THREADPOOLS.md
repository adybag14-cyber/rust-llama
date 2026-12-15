# CPU threadpool and NUMA contract

This is an explicit scheduling option for the Rust decoder and BERT
**flash-attention** CPU paths. It does not change model math or imply
that every ggml operation now runs in parallel.

## Lifecycle

Use the original `ggml.h`, `ggml-cpu.h` and `llama.h` declarations with
the same Rust shared library for all calls. In particular, never pass a
C++ pool from another library to a Rust context.

1. Get `ggml_threadpool_params_default(n)` or initialize caller storage
   with `ggml_threadpool_params_init`. The x86-64 layout is 528 bytes;
   defaults are a clear 512-entry CPU mask, normal priority, poll 50,
   strict placement off, running. `ggml_threadpool_params_match` compares
   all fields except paused, as the frozen source does.
2. `ggml_threadpool_new` accepts 1–256 workers and poll 0–100. It starts
   n−1 persistent OS workers; the caller executes partition zero. Bounded
   polling precedes blocking waits. Unsupported priority/affinity/strict
   settings return null and a diagnostic, not a silent approximation.
3. `llama_attach_threadpool(ctx, generation, batch)` validates both
   optional handles before replacing either. A null batch pool falls back
   to generation. A missing effective pool uses the existing scoped path.
   The **actual microbatch** selects generation (one token) or batch;
   a BERT encoder uses the complete input batch. Context thread getters
   report configured counts. An attached pool caps active workers; the
   planner recomputes source partitions using that count.
4. Pause disables idle polling, resume enables it, and dispatch wakes a
   paused pool. These are not cancellation or mid-graph suspension.
   Concurrent users of one pool serialize graph execution. The caller
   must prevent concurrent mutation of a context. Never free or re-enter
   active borrowed objects through a callback.
5. Detach with `llama_detach_threadpool` and free each owning pool handle
   once with `ggml_threadpool_free`. An attached context also retains
   ownership: dropping the external handle first does not strand its
   workers, but invalidates the handle immediately. Final release closes
   the queues and joins the workers. Release all owners before unloading
   the shared library. The header's `ggml_threadpool_get_n_threads`
   returns capacity here; neither tested original library exported it.

Only owned snapshots go to persistent workers. The checked execution
budget includes the required spans of Q/K/V, mask and sinks (including
stride gaps), the logical row map, requested active background stacks,
scratch, staged results and output. Caller-only execution does not copy
the inputs. Pre-existing idle pool resources belong to the pool, outside
an individual graph's working set. No borrowed KV pointer outlives a
call. Split-KV reduction uses partition order even when replies arrive
out of order. This design buys lifetime safety at the cost of extra copies;
it is not a speedup claim.

`llama_numa_init` leaves the disabled strategy alone. Otherwise the CPU
probe, also exposed as `ggml_numa_init` and `ggml_is_numa`, checks up to
eight Linux GNU sysfs node directories; there is no such discovery on
the Windows source path. Single-node policies need no placement changes.
Nondefault placement on multiple nodes reports an unsupported diagnostic.
This is **not** multi-socket affinity support. These void C APIs retain
the last diagnostic: clear it before a call if testing for a new error.

## Native API replay

The [threadpool replay](../../docs/THREADPOOL_REPLAY.md) is a separate
corpus: 25 synthetic decoder and encoder configurations, five successive
calls per configuration. It complements the earlier evidence below and
does not change the pool implementation.

## Evidence, 14 December 2026

A consumer compiled against the unmodified frozen headers loaded one
library per process. The reference was the independently compiled CPU
source from archive `2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122`.
Rust debug and release shared libraries both matched their native profile
byte for byte. System math is not compared across operating systems.

* Seven default/init pairs (1, 2, 3, 4, 7, 42, 512) and 56 match decisions.
  The 512 case tests the parameter struct, **not** pool construction.
  A separate probe used each of the five NUMA policies, once through each
  initializer in fresh processes: all reported non-NUMA on both hosts.
* `stories260K.gguf`, SHA-256 `270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d`;
  context/batch 512, microbatch 64, flash on, F16 K/V. Four profiles:
  no attachment, both pools, generation only, batch only. Generation
  capacity two (poll zero), batch three (initially paused). Feed lengths
  3/1/7/2/1/65/1/4/1 with token `1 + (11*i+7)%510` from zero, output
  every row. Pause/resume after four tokens, change batch threads to two
  after thirteen, and detach after 79. All **174,080 logits** match in
  each Rust profile.
* Capture layout: little-endian I32 NUMA flag; for each size 526 bytes
  from each populated parameter object (no tail padding), then eight
  I32 equality results (same, paused, n−1, high priority, poll 0, strict,
  first and last mask bit); I32 vocabulary size; row-major F32 logits
  for all four passes. 703,916 bytes. SHA-256:
  MSVC `760f49d6f1bd38bd7326e9ca40b9386475c95f8d336cb5341c1b646892e91216`,
  GNU `605d3fe9da4f63a713386cea7c5789aaa94522cc0b7d33be04507098beea62c3`.
* Repository tests run pooled and scoped versions against the same
  independent raw-word fixtures: default/reference flash (2,510,640),
  NaN lane and operand probes (36,384 + 224,128), and physical row maps
  (2,119,032). Additional tests verify real dispatch counts, transactional
  state, rejection before mutation, concurrency, panic recovery and BERT
  classifier output across attachment changes.

```text
cargo test --locked --offline -p llama-quant --lib --test flash_attention --test flash_rows
cargo test --locked --offline -p llama-model-runtime --lib attachment_follows
cargo test --locked --offline -p llama-ffi --lib threadpool
```
