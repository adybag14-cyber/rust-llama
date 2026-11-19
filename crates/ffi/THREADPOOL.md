# Native CPU threadpool and context attachment

`llama_attach_threadpool` and `llama_detach_threadpool` now control real owned
Rust CPU workers for the admitted Llama decoder and BERT encoder paths. The
workers persist across flash-attention calls and retain their OS thread identity.
Worker zero runs on the calling thread, as in the frozen native CPU scheduler.
This checkpoint implements persistent native CPU workers with OpenMP disabled,
including CPU affinity and priority on qualified x86_64 Windows MSVC and
GNU/Linux targets. It does not implement NUMA placement or general graph execution.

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
partial construction stops and joins earlier workers. Invalid C bool encodings
and priorities outside the frozen -1 through 3 enum are rejected before
construction. Windows and GNU/Linux accept selected CPU masks and strict CPU
placement. Other targets reject selected masks and non-normal priorities
explicitly. An OS failure applying a valid request is a warning, not a null pool:
this distinction follows the frozen scheduler.

## Native affinity and priority

A non-strict mask is copied to every worker. Strict placement cycles through
selected CPU IDs in ascending order, assigning background workers 1..N-1 first
and caller worker zero last. The cursor wraps across all 512 bool entries. An
empty mask, including an empty strict mask, preserves inherited affinity.

GNU/Linux uses `pthread_setaffinity_np` with glibc's complete 1024-bit CPU set,
populated from the source's 512 admitted CPU IDs. Windows follows the source's
first-64-bit `SetThreadAffinityMask` behavior; selected bits 64..511 emit the
source warning and are not mapped to another processor group. An invalid
Windows affinity request may fail silently, as in the source. GNU affinity
failures warn with the OS error and leave the thread's settings unchanged.

| Frozen priority | Windows thread priority | GNU/Linux request |
|---|---|---|
| LOW (-1) | BELOW_NORMAL (-1) | SCHED_BATCH, priority 0 |
| NORMAL (0) | Preserve inherited priority | Preserve inherited policy and priority |
| MEDIUM (1) | ABOVE_NORMAL (1) | SCHED_FIFO, priority 40 |
| HIGH (2) | HIGHEST (2) | SCHED_FIFO, priority 80 |
| REALTIME (3) | TIME_CRITICAL (15) | SCHED_FIFO, priority 90 |

Windows also requests disabled thread execution-speed throttling for every
priority except LOW. Failure is sent to the registered GGML debug logger and
skips that thread's priority call, while affinity is still attempted. Priority
failures warn to standard error; they do not prevent construction or later
computation. Qualified MSVC/GNU warnings use the native C stderr stream, retaining
a C caller's freopen redirection, buffering and text/binary mode. A complete
message is one native write; localized GNU error bytes are preserved. No process
priority class or privileges are changed.

The lifecycle timing is observable and retained:

| Operation | Background workers | Calling thread |
|---|---|---|
| Construct unpaused | Apply once on worker entry | Apply after all workers have been created |
| Construct paused | Apply once on worker entry | Keep inherited settings |
| Public resume | Wake paused workers | Keep existing settings |
| Dispatch a paused pool | Reuse existing settings | Apply pool settings, then resume computation |
| Dispatch an unpaused pool | Reuse existing settings | Keep existing settings |
| Free last pool owner | Join workers | Keep current settings; no restoration |

Thus explicitly resuming a newly paused pool before its first computation does
not apply the caller's requested affinity/priority. A later pause followed by
computation does. A NORMAL pool also preserves a caller's previously inherited
LOW scheduling. The setting applies to the current submitting thread, which need
not be the thread that constructed the pool.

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
Admitted nonflash execution still requires one requested worker. Native contexts
kick off a caller partition before graph arithmetic so paused scheduling is
applied for scalar and flash execution. This does not parallelize scalar model
operations.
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
The captured scheduling cases sequence lifecycle calls outside active model
execution. Graph-wide ordering for concurrent pause/resume across the current
scalar and flash submissions remains unqualified.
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

The scheduling follow-on captures 19 additional cases per native profile through
both frozen GGML graph callbacks and the public llama model interface. The graph
callbacks observe each worker index's real OS affinity and priority. The public
caller observes caller/worker settings at construction, explicit resume, two
computations and destruction, plus all output words. Every case runs in a fresh
process, so custom caller settings stay inside that probe. The captured original
GNU process has no CAP_SYS_NICE; all three raised FIFO requests return EPERM and
leave usable pools. Windows observations include actual power-throttling state
and all five thread-priority values without changing the process priority class.

`fixtures/ffi/threadpool-scheduling` retains 152 original-derived observations
per host for 14 portable NORMAL/LOW cases. The Rust regression selects actual
allowed endpoint CPUs and runs each case on an expendable thread. Its only
normalizations are CPU roles (the inherited set, first/last CPU, or both) and
inherited scheduling. Invalid-CPU and raised-priority observations remain in the
separate native C matrix because CPU availability and permission differ by host.
The archived raw captures, warning streams, reusable callers, library digests
and final validation receipts are in `evidence/2026-11-14/c-threadpool-scheduling`.
Pointer addresses and concurrent warning order are normalized only when comparing
failure messages; all OS snapshots and model output words compare directly.
Six additional native C stream cases per library cover redirected stderr,
full buffering and text/binary mode for invalid affinity, mixed affinity and
priority warnings. These compare original byte streams, including Windows
newline translation, without replacing the caller's C stream with Rust stderr.

Pool unit tests additionally verify persistent OS thread identity, calling-thread
worker zero, borrowed inputs, ordered results, simultaneous submissions, nested
dispatch rejection, pause/switch state, callback panic recovery, panicking
payload destruction, and completion before borrowed data is released. Flash
tests exercise the persistent executor through the actual numerical kernel and
its allocation/work accounting. Synthetic fixture-model parity does not replace
pretrained-model, throughput, NUMA, general graph, training or other backend
release requirements. Both captured hosts expose one NUMA node, so multi-node
placement and memory-policy behavior remain unverified and `llama_numa_init`
remains absent. Successful privileged Linux FIFO scheduling, macOS/musl/Android
scheduling, Windows processor-group extensions, power/latency equivalence and
other backend release requirements remain open.
