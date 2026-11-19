# llama-cpu-threadpool

Owned persistent Rust CPU workers for synchronous borrowed computations.
The total thread count includes the submitting thread as worker zero. Other
worker threads persist until their pool's last owner is dropped. Submissions
serialize; each submitted partition completes before borrowed inputs can leave
scope. `map` preserves partition order and can return owned output buffers.

The public API admits 1 through 512 threads, poll 0 through 100, and an initial
paused state. `new_with_scheduling` also admits frozen CPU masks, strict CPU
assignment and LOW/NORMAL/MEDIUM/HIGH/REALTIME priorities on Windows and GNU/Linux.
Strict assignment cycles selected CPUs through workers 1..N-1, then caller zero.
OS scheduling failures warn and leave the pool usable. Other targets explicitly
reject selected masks and non-normal priorities; an empty strict mask remains
valid. `AttachedPools` models generation/batch selection and delayed backend
switching for native contexts. The C boundary is in `../ffi/THREADPOOL.md`.

Background workers apply settings when they start, even when initially paused.
An unpaused constructor applies the caller's settings immediately. Dispatch
applies them again only when that pool is paused; a public `resume` changes no
caller setting. NORMAL preserves the inherited priority, including inherited
LOW. Dropping a pool does not restore caller settings. Windows additionally
disables thread power throttling for priorities other than LOW. Only the current
thread is changed: no process priority class, privileges or unrelated threads.

Each background thread requests a 512-KiB stack. `requested_stack_bytes` reports
the requested retained stack total. Idle workers use the frozen native polling
scale followed by a condition-variable wait. Pause and resume affect idle
workers and do not cancel a running callback. No throughput or power parity is
claimed from matching that policy.

The unsafe surface covers native current-thread OS calls and publishing and
invoking a monomorphized callback with its borrowed closure address. The closure is `Sync`, publication
is serialized, and a generation/completion barrier retains the borrow until all
workers acknowledge it. Panic handling includes panicking payload destructors.
Nested dispatch from any pool callback is rejected, and pool destruction stops
and joins background threads. No unsafe `Send`/`Sync` implementation is needed.

The permanent scheduling regression replays 152 observations per native profile
from unmodified frozen GGML graph callbacks. It checks per-index CPU placement,
NORMAL/LOW scheduling, inheritance, caller timing, pause/resume and retained
settings after drop, on expendable threads. Separate frozen-header C callers
check all five priority requests, OS failures, Windows power state, model logits
and the public attachment path. The GNU host has no CAP_SYS_NICE and correctly
rejects raised FIFO priorities; successful privileged FIFO scheduling is not
certified. Both hosts expose one NUMA node. NUMA, Windows processor groups beyond
the frozen first-64-CPU mask, other operating systems and performance gates
remain open.

Native scheduling semantics derive from the frozen llama.cpp/ggml source archive
with SHA-256 `2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122`.
The original MIT license is retained in `LICENSE-LLAMA-CPP.txt`. Implementation
is native Rust; the crate neither compiles nor links original source.
