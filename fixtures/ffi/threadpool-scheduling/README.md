# Original native CPU scheduling observations

These TSV files derive from unmodified frozen GGML graph callbacks on Windows
MSVC and GNU/Linux. They are not values computed by the Rust scheduler.
`crates/cpu-threadpool/tests/scheduling_reference.rs` consumes all 152 rows per
profile, covering 14 NORMAL/LOW cases on expendable Rust threads.

The full frozen-header C matrix has 19 cases per profile and separately runs
the same scheduling through `llama_decode`. It captures every caller and worker
OS snapshot, Windows power-throttling state, raw warning bytes, and logits. It
also covers invalid/mixed CPU masks and the three raised priority requests.
These host-dependent cases remain in the external native replay rather than
assuming a fixed CPU topology or privileges in the portable unit regression.

## TSV fields

Each row carries the case ID, pool size, frozen priority enum, strict/paused
flags, mask selector, explicit-resume flag, inherited-LOW setup flag, observation
phase, worker index, CPU role, and observed scheduling. Mask selector zero means
empty; one means the first and last initially allowed CPUs. CPU roles are `all`
(the initially inherited set), `first`, `last`, or `ends`. Scheduling is either
`inherit` (the initial observed policy/priority) or literal `policy,priority`.
Windows uses zero as the policy placeholder and its actual thread-priority
integer. GNU uses the actual scheduler policy and `sched_priority`.

The phases distinguish construction, explicit resume, first computation, a
pause followed by a second computation, and destruction. Each indexed work row
comes from `ggml_map_custom1` running in the original native worker. The raw
captures retain numerical CPU IDs; only the portable TSV derivation maps them
to roles. No Rust execution result supplies an expected value.

The 19-case settings include two model-only flash/nonflash variants, retained
under their original case IDs even though their core graph callback settings
are identical. The portable consumer does not claim model-graph coverage from
those repeated core settings; the separate C model replay supplies that check.

## Provenance and limits

`provenance.json` records source/header/library/caller digests and the exact
captured host scope. The original archive SHA-256 is
`2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122`.
The source MIT license is retained in
`crates/cpu-threadpool/LICENSE-LLAMA-CPP.txt`.
Lossless raw archives, inert caller/driver copies and build/replay receipts are
under `evidence/2026-11-14/c-threadpool-scheduling`.

Both native hosts expose one NUMA node. GNU has no effective CAP_SYS_NICE and
rejects SCHED_FIFO requests with EPERM while preserving usable pools. Successful
privileged FIFO scheduling, multi-node NUMA, other operating systems, Windows
processor groups beyond the frozen first-64-bit mask, timing and throughput
are not certified by this corpus.
