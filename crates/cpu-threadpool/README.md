# llama-cpu-threadpool

Owned persistent Rust CPU workers for synchronous borrowed computations.
The total thread count includes the submitting thread as worker zero. Other
worker threads persist until their pool's last owner is dropped. Submissions
serialize; each submitted partition completes before borrowed inputs can leave
scope. `map` preserves partition order and can return owned output buffers.

The public API admits 1 through 512 threads, poll 0 through 100, and an initial
paused state. OS affinity and priority are outside this crate. `AttachedPools`
models generation/batch selection and delayed backend switching for the native
Llama/BERT contexts. The C facade rejects unsupported scheduling configuration
and documents its boundary in `../ffi/THREADPOOL.md`.

Each background thread requests a 512-KiB stack. `requested_stack_bytes` reports
the requested retained stack total. Idle workers use the frozen native polling
scale followed by a condition-variable wait. Pause and resume affect idle
workers and do not cancel a running callback. No throughput or power parity is
claimed from matching that policy.

The unsafe surface is limited to publishing and invoking a monomorphized
callback with its borrowed closure address. The closure is `Sync`, publication
is serialized, and a generation/completion barrier retains the borrow until all
workers acknowledge it. Panic handling includes panicking payload destructors.
Nested dispatch from any pool callback is rejected, and pool destruction stops
and joins background threads. No unsafe `Send`/`Sync` implementation is needed.

Native scheduling semantics derive from the frozen llama.cpp/ggml source archive
with SHA-256 `2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122`.
The original MIT license is retained in `LICENSE-LLAMA-CPP.txt`. Implementation
is native Rust; the crate neither compiles nor links original source.
