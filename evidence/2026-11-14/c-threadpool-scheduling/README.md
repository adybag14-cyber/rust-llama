# Native CPU affinity and priority evidence

This checkpoint adds real current-thread scheduling to the persistent Rust CPU
pool introduced in `9db215e4ac6657ad0cdbbf4b3749e30529bfd68a`. It qualifies the
frozen native scheduler's CPU mask, strict assignment, five priority requests,
caller timing and warning behavior on x86_64 Windows MSVC and GNU/Linux. It adds
no frozen llama export: the inventory remains 251 of 255, with four Rust
diagnostic extensions and seven separately inventoried GGML pool helpers.

The maintained implementation is Rust. The external C++ callers only observe
the unmodified frozen reference or load a candidate library. Their inert source
and Python driver copies here are evidence, not product runtime dependencies.

## Source identity and behavior

The frozen source ZIP SHA-256 is
`2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122`.
The relevant source is `ggml/src/ggml-cpu/ggml-cpu.c`; header and implementation
hashes, native library hashes, caller hashes and host facts are retained in
`fixtures/ffi/threadpool-scheduling/provenance.json` and the raw receipts.

Strict placement cycles through selected CPU IDs in ascending order, assigning
background workers 1..N-1 first and caller worker zero last. Background settings
apply on worker entry even when the pool starts paused. Caller settings apply
after an unpaused constructor creates the workers, and on dispatch of a paused
pool. Public resume does not apply caller settings. NORMAL preserves inherited
priority, including LOW inherited from another pool. Pool destruction does not
restore caller settings.

Windows follows the source's first-64-CPU mask, native thread priority values and
power-throttling request. GNU uses glibc pthread affinity and SCHED_BATCH for LOW,
or SCHED_FIFO priorities 40/80/90 for raised requests. OS rejection warns while
retaining a usable pool; malformed foreign parameters remain errors. The probes
change only their own current threads and never process priority classes or
privileges.

Warnings use the qualified native C stderr stream. This retains a C caller's
`freopen`, buffering, and text/binary mode. The separate stream caller verifies
this observable distinction, including Windows newline translation and buffered
marker ordering.

## Validation results

Both final validation receipts have `passed: true`. They record the exact
commands, toolchain, source hashes, exit codes, timings and log hashes. Each
profile used Rust 1.99.1, one Cargo worker and one test worker. The same 415 crate
Rust files were hashed before and after the final commands. The SHA-256 of their
sorted-key JSON source-manifest representation is
`0ddfc2e1e3008d596e4830b55aae0decb92c647a3abe4d05373c63ba9bbe1478`.

| Check | Windows MSVC | GNU/Linux |
|---|---:|---:|
| Component formatting and strict Clippy, all targets | Passed | Passed |
| Pool unit tests, debug and release | 5 passed per build | 5 passed per build |
| Original-derived scheduling regression, debug and release | 152 observations per build | 152 observations per build |
| Full debug FFI library suite | 84 passed, 1 ignored | 82 passed, 1 ignored |
| Focused release FFI threadpool suite | 3 passed | 3 passed |
| Actual debug and release shared-library builds | Passed | Passed |
| Existing frozen-header C pool caller, per library | 25 cases, 125 stages, 73,744 exact F32 words | 25 cases, 125 stages, 73,744 exact F32 words |
| Scheduling C model caller, per library | 19 cases, 38 stages, 48,640 exact F32 words | 19 cases, 38 stages, 48,640 exact F32 words |
| Native C stderr caller, per library | 6 cases passed | 6 cases passed |
| Actual exports, per library | 251 frozen + 4 diagnostics + 7 pool helpers | 251 frozen + 4 diagnostics + 7 pool helpers |

The existing ignored FFI test requires the external pretrained BERT model through
`LLAMA_TEST_BERT_MODEL`; this checkpoint does not treat it as a pass. The pool
tests retain the earlier borrowed-work, concurrent-submission, recursion and
panic-payload-drop regressions. Clippy covers `llama-cpu-threadpool`,
`llama-quant`, `llama-model-runtime` and `llama-ffi`.

Windows final validation finished at 2026-11-14T23:16:52Z; GNU finished at
23:25:13Z. One Windows release FFI compilation attempt exceeded its bounded
75-second command budget and was stopped. The preserved attempt exits 124; its
retry reused compiled dependencies and passed all three tests in 63.675 seconds.
No source repair was needed. The final receipt retains both attempts.
`queue-cancelled.json` also preserves two earlier background submissions canceled
before they started while another owner's full matrix held the scheduler lease.
Those are no-work scheduling receipts, not test results.

## Independent observations and comparison rules

The scheduling caller compiles against frozen `llama.h`, `ggml.h` and
`ggml-cpu.h`. Its original GGML mode executes graph callbacks to capture the
actual OS settings of each worker index. Its public llama mode captures caller
and background settings at construction, explicit resume, two computations and
destruction, together with model logits. Every case is a new process, so a
retained LOW policy or custom caller mask cannot contaminate another case.

The 19 native cases cover normal and low policy, inherited LOW, selected endpoint
masks, strict assignment including wraparound, one through four threads, initial
pause, explicit resume, empty strict masks, invalid CPU 511, mixed valid/invalid
masks, three raised priority requests, and flash/nonflash model execution.
Windows observations also include actual power-throttling state.

The portable permanent TSV fixtures retain 14 NORMAL/LOW cases and 152
observations per profile. Only actual CPU IDs are mapped to inherited/first/last/
endpoint roles, and baseline policy/priority pairs to inheritance. Invalid-CPU
and raised-policy requests remain in the native C replay because host resources
and privileges determine their result. Repeated core settings for the two
flash/nonflash cases are disclosed in the fixture README; their distinct model
execution is checked by the public C caller.

The six stream cases cover three warning requests under both `w` and `wb`,
using `freopen`, a fully buffered C stream and before/after markers. Complete
raw stdout, stderr and warning files are preserved. Comparison normalizes only
pointer addresses and the order of concurrently emitted warning lines. OS
snapshots, model output words, marker order and native line endings compare
directly.

## Retained files

`raw-artifacts-final.json` inventories 12 deterministic lossless archives with
the byte count and SHA-256 of every member. The packer reopened each archive and
verified every member against the original bytes. It also rederived both TSV
fixtures byte for byte from the independent original captures.

| Files | Contents |
|---|---|
| `original-msvc-v2.tar.gz`, `original-gnu.tar.gz` | Complete frozen-source graph and model captures |
| `msvc-scheduling-final.tar.gz`, `gnu-scheduling-final.tar.gz` | Final debug/release C scheduling replays |
| `msvc-baseline-final.tar.gz`, `gnu-baseline-final.tar.gz` | Existing C caller and export inventories against final libraries |
| `*-stdio-original.tar.gz`, `*-stdio-final.tar.gz` | Original and final native C stream captures |
| `rust-msvc-debug-v1.tar.gz`, `rust-gnu-debug-v1.tar.gz` | Earlier development checkpoints; final qualification uses the final archives |
| `msvc-validation.json`, `gnu-validation.json`, `*.log` | Final command/source receipts and exact captured logs, including the recovered timeout |
| `host-*.json`, `gnu-host-preflight.json` | OS topology, affinity, scheduling permissions and resource observations |
| `*-oracle.cpp.txt`, `*matrix.py.txt`, `*scheduling.py.txt`, `CMakeLists.txt`, `stdio-CMakeLists.txt` | Inert caller, replay, validation and packing sources |

Raw logs retain native line endings and are not rewritten for a whitespace
checker. Maintained source, component documentation and fixtures receive
`git diff --check`. The fixture manifest hashes the original-derived artifacts.

## Replaying a merged candidate

The reusable external directory is:

```text
C:\Users\adyba\rust-llama-reference\abi-evening-20261114\scheduling-v1
```

On Windows, run `scheduling_matrix.py` with:

```text
--oracle <directory>\build-msvc\Release\scheduling-oracle.exe
--fixtures <candidate-worktree>\fixtures\ffi
--output <fresh-output-directory>
--reference <directory>\original-msvc-v2
--revision <candidate-source-identity>
--library <candidate-debug-DLL>
--library <candidate-release-DLL>
```

Run `stdio_matrix.py` with `--oracle
<directory>\build-stdio-msvc\Release\scheduling-stdio-oracle.exe`,
`--reference <directory>\msvc-stdio-original`, a fresh `--output`, and the same
two `--library` arguments. The existing baseline/export driver is one directory
up at `replay-pool-libraries.py`; it takes `--fixtures`, `--output`,
`--revision` and the two candidate library paths as positional arguments.

Under Ubuntu use the same scripts at the corresponding `/mnt/c/Users/adyba`
paths, with `build-gnu/scheduling-oracle`, `original-gnu`,
`build-stdio-gnu/scheduling-stdio-oracle`, `gnu-stdio-original`, and the candidate
debug/release shared objects. These drivers accept arbitrary candidate library
paths and do not require rebuilding or changing the original expectations.

The component validation driver is resumable by `--only <label>`; it verifies
source and existing log hashes before skipping a successful command. The parent
integration must replay its actual merged libraries and retain a new source
identity rather than presenting this isolated component matrix as merged proof.

## Explicit limits

Both captured hosts expose one NUMA node. GNU has no effective CAP_SYS_NICE and
a zero realtime-priority limit; raised FIFO requests fail with EPERM while the
pool remains usable, exactly as observed in the original. This evidence does not
certify successful privileged GNU FIFO scheduling or multi-node placement.
`llama_numa_init` remains absent; adding a symbol without the graph-time affinity,
topology and memory-placement behavior would not implement its contract.

The other missing frozen exports remain `llama_model_init_from_user`,
`llama_opt_init` and `llama_opt_epoch`. The header's
`ggml_threadpool_get_n_threads` has no original implementation/export and is not
invented here. General graph execution, graph-wide concurrent lifecycle ordering
across scalar and flash submissions, training, other OS/musl/Android scheduling,
Windows processor-group extensions, pretrained release coverage and performance/
power/fairness gates remain open. This checkpoint does not close the full-port
release gate.
