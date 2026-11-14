# Native CPU threadpool and context attachment

`llama_attach_threadpool` and `llama_detach_threadpool` now control real owned
Rust CPU workers for the admitted Llama decoder and BERT encoder paths. The
workers persist across flash-attention calls and retain their OS thread identity.
Worker zero runs on the calling thread, as in the frozen native CPU scheduler.
This checkpoint implements the native CPU threadpool contract with OpenMP
disabled and the default OS scheduling policy.

## Frozen interfaces

The seven implemented GGML helpers are `ggml_threadpool_params_default`,
`ggml_threadpool_params_init`, `ggml_threadpool_params_match`,
`ggml_threadpool_new`, `ggml_threadpool_free`, `ggml_threadpool_pause`, and
`ggml_threadpool_resume`. They are separate from the 255-symbol llama C API
inventory. The two attachment functions bring that inventory to 251 implemented
exports and four absent exports. The four Rust diagnostic extensions remain
separate too.

The frozen `ggml_threadpool_get_n_threads` declaration has no definition in the
frozen source and no export in either captured original library. This port does
not add an invented implementation to that original symbol inventory.

On qualified x86_64 MSVC and GNU targets, `ggml_threadpool_params` is 528 bytes,
aligned to four bytes:

| Field | Byte offset | Representation |
|---|---:|---|
| cpumask | 0 | 512 C bool bytes |
| n_threads | 512 | signed 32-bit count |
| prio | 516 | signed 32-bit enum |
| poll | 520 | unsigned 32-bit polling level |
| strict_cpu | 524 | C bool byte |
| paused | 525 | C bool byte |

Default and init store the requested thread count literally, including counts
that cannot construct a runnable pool. Their other values are an empty CPU mask,
normal priority, poll 50, and false strict/paused flags. The compatibility
predicate compares the count, priority, polling level, strict flag and entire
mask. It deliberately ignores `paused`, matching the source.

Pool creation accepts 1 through 512 total threads, poll 0 through 100, and either
initial pause state. Each background worker requests a 512-KiB stack. Counts,
worker-vector reservation and worker creation are checked before publishing a handle; a failed
partial construction stops and joins earlier workers. Creation returns null and
sets `llama_rust_last_error` for a selected CPU mask, strict CPU placement, or
non-normal priority. These requests require platform scheduling implementations
and are not silently ignored. Invalid C bool encodings are rejected before they
are interpreted as Rust booleans.

## Execution and attachment

A null batch pool aliases the supplied generation pool. Supplying only a batch
pool leaves single-token execution on the ordinary executor. The actual native
microbatch token count selects generation for one token and batch for multiple
tokens. The requested context worker count is capped to the selected pool's
capacity before flash partition construction. `llama_n_threads` and
`llama_n_threads_batch` continue returning the requested context settings, as the
original getters do.

Switching the CPU backend to a different pool pauses the previously selected
pool. Attaching or detaching changes the requested pool pointers immediately;
the previous backend pool is paused when the next execution selects its
replacement. Initially paused pools resume when work is submitted. Explicit
resume also wakes idle workers back into hybrid polling without requiring a new
work generation. Polling uses the source scale, `1024 * 128 * poll`, before a
condition-variable wait; pause and stop bypass that polling promptly. Timing,
power consumption and scheduling fairness are not numerical parity claims.

The existing flash kernel performs its source-selected one-chunk, tiled,
split-KV and mapped-row partitions on the selected workers. Its matrix arithmetic
and per-partition reduction order are preserved. Other model operations retain
their existing scalar execution. This is not a general GGML graph executor.
Admitted nonflash execution still requires one requested worker; its calling
thread resumes the selected pool without parallelizing that scalar graph.
`THREADPOOL.md` does not expand any other model, cache, backend, or numerical
configuration documented in EXECUTION.md and ENCODER.md.

Without an attached pool, flash execution keeps the scoped-worker path. The
safe Rust `Plan::execute_with_threadpool` method requires an already capped
worker plan. Statistics identify persistent execution and count the partitions
and threads that actually executed. Its per-call memory requirement includes
owned worker input/result descriptors but excludes the pool's retained stacks.
`ThreadPool::requested_stack_bytes` reports those separately. OS bookkeeping and
allocator overhead are outside either exact byte total.

## Ownership and concurrency

Pool handles must originate from this Rust library. Original C++ opaque handles
cannot be passed into it. A context retains an `Arc` to each attached pool and
to its currently selected backend pool. Releasing the public pool handle after
attachment therefore does not invalidate active context ownership; the retained
workers are joined after their last owner releases them. This explicitly
stronger ownership boundary prevents the original raw-pointer lifetime hazard.
The frozen caller replay uses the original valid lifetime order: detach, free
the context, then free the public pool handles.

The foreign pointer contract in the crate documentation applies. Callers must
serialize operations on a context and must not race public handle destruction
against operations on that handle. Multiple independent contexts may share a
pool: submissions serialize through a dispatch mutex. Nested submission from
any pool callback is rejected to avoid dependency deadlocks between pools.
Pause marks idle behavior; it does not interrupt a callback already running.
Model cancellation returns only after all currently borrowed worker work has
completed, preserving the existing transactional model-output boundary.

The new `llama-cpu-threadpool` crate isolates the lifetime-sensitive code. A
monomorphized callback and its borrowed closure address are published under a
mutex. Only `Sync` closures may be submitted, and each worker acknowledges its
generation before the submitter releases that borrow. The dispatcher waits for
every active worker, including after a callback panic, and clears the published
job before returning. There are no manual `Send` or `Sync` implementations.
Panic payload destruction is itself guarded so a panicking payload destructor
cannot strand the borrowed-work completion barrier. Drop wakes and joins all
owned background threads. Process aborts, allocation aborts, and a callback that
never returns are outside recoverable Rust unwinding.

## Independent evidence

The external C++ caller compiles against the frozen `llama.h`, `ggml.h`, and
`ggml-cpu.h`. It dynamically loads the unmodified original libraries to capture
expected results, then runs unchanged against each Rust DLL/shared object. It
checks the real structure ABI, six literal defaults and initialization results,
nine compatibility-predicate cases, and 25 model/context cases per compiler
profile. The 125 stages per profile compare all 73,744 raw float32 words exactly.

The retained corpus covers Llama logits and BERT token embeddings, null/aliased/
distinct pools, pools smaller or larger than requested worker counts, generation
and batch switches, worker setters, poll 0/1/50/100, initially paused pools,
explicit pause/resume, detach/reattach, admitted single-thread nonflash execution,
and Llama microbatch splitting. `fixtures/ffi/threadpool` stores the original
expectations as little-endian words and independent provenance. Its Rust test
also asserts observed partition/thread counts across microbatch boundaries.

The source MSVC reference was rebuilt outside the product from the unmodified
frozen source with `GGML_OPENMP=OFF`, AVX/AVX2/FMA/F16C disabled, and SSE4.2/BMI2
enabled. GNU uses the existing frozen native scalar build with OpenMP, AVX,
AVX2, FMA, F16C, SSE4.2 and BMI2 disabled. The earlier MSVC OpenMP build faults
when requested graph threads exceed an attached pool's capacity. The successful
native-threadpool corpus is not presented as OpenMP equivalence. The preserved
failed reference runs document that distinction.

The persistent executor also replays a bounded selection from the existing
independent flash corpora: 56 dense and 36 mapped graphs, with 163,044 exact
default/forced-reference words per profile. Selection spans every source branch,
worker-count/storage pairing present in those groups, and finite/nonfinite
outputs. It exercises source expectations directly through persistent workers;
no scoped-executor output is used as the expected result.

Pool unit tests additionally verify persistent OS thread identity, calling-thread
worker zero, borrowed inputs, ordered results, simultaneous submissions, nested
dispatch rejection, pause/switch state, callback panic recovery, panicking
payload destruction, and completion before borrowed data is released. Flash
tests exercise the persistent executor through the actual numerical kernel and
its allocation/work accounting. Synthetic fixture-model parity does not replace
pretrained-model, throughput, affinity, NUMA, general graph, training or other
backend release requirements.
