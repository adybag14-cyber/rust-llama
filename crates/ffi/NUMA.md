# Native NUMA initialization and CPU graph affinity

This component implements the frozen `llama_numa_init` entry point, with the
separately counted `ggml_numa_init` and `ggml_is_numa` helpers. Rust owns all
discovery, policy, state and scheduling integration. The only foreign calls
are the host C runtime and Linux thread-affinity/getcpu interfaces. No original
llama or ggml library supplies production behavior.

## Source contract

The source is the frozen ZIP with SHA-256
`2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122`.
The relevant definitions are `src/llama.cpp`,
`ggml/include/ggml-cpu.h`, and the NUMA discovery, affinity, and graph-compute
sections of `ggml/src/ggml-cpu/ggml-cpu.c`.

NUMA initialization is process-global and is intended to precede model
execution. Successful discovery, including discovery of a single node, makes
later initialization calls retain the first strategy, topology, current node
and numactl mask. The source diagnostic for a repeated call is preserved.
`llama_backend_free` does not reset this state.

| Strategy | Frozen GNU/Linux behavior |
| --- | --- |
| Disabled (0) | The llama entry point skips initialization. Calling the ggml helper directly still discovers topology, with no worker NUMA pinning. |
| Distribute (1) | Worker index modulo discovered node count selects the node's CPU mask. |
| Isolate (2) | Every worker uses the node on which initialization ran. |
| Numactl (3) | Every worker uses the affinity mask captured during initialization. |
| Mirror (4) | Discovery runs, but the frozen implementation has no mirror-specific pinning or memory replication. |

Discovery follows contiguous sysfs node and CPU names, with the source caps of
eight nodes and 512 CPU IDs. Node membership and the captured 1024-bit glibc
affinity mask are separate. Affinity calls use the original rounded
`CPU_ALLOC_SIZE`, preserving its handling of bits above the discovered CPU
count but within that rounded size. Discovery failure leaves NUMA inactive;
source CPU-count retention on a retry is preserved.

The frozen implementation has no NUMA support outside GNU/Linux. On Windows,
these APIs therefore do not discover nodes, pin threads, or change memory
policy, and `ggml_is_numa` remains false. This is the measured source contract.

## Graph lifecycle

The module is integrated with persistent CPU threadpools, scoped flash workers,
scalar tensor graphs and custom workers, native decoder and BERT graphs, and
the high-level Context. Background workers receive their NUMA policy when
executing a graph, after ordinary pool scheduling. The submitting thread acts
as worker zero. Ordinary nested kernel dispatch retains its containing graph's
policy without a duplicate affinity request. A paused pool's kickoff reapplies
NUMA after ordinary caller scheduling, which may replace the containing graph's
mask. Cleanup runs on ordinary completion, errors, cancellation and panic unwinding.

The source clears the caller's affinity to **all enumerated CPU IDs** after a
graph. It does not restore an arbitrary previous caller mask. The operating
system still applies its cpuset/cgroup restrictions. Persistent background
workers retain their last graph affinity until another scheduling or graph
operation changes it. The Rust implementation preserves these distinctions.

OS affinity failures print the source warning and allow computation to
continue. Initialization never changes kernel NUMA balancing, process memory
policy, or another thread's affinity. A balancing warning is delivered to the
registered logger after the NUMA state lock has been released.

## Bounded and platform-specific behavior

The frozen model loader additionally uses NUMA state to disable mmap prefetch
and request random page advice (`src/llama-model-loader.cpp` and
`src/llama-mmap.cpp`). The current Rust C model loader supports eager owned
reads and explicitly rejects mmap/mlock/direct-I/O modes. NUMA-aware mapped
loading remains part of that existing loading-mode gap; this component does
not claim to provide it.

Invalid strategy integers are rejected through the existing Rust C diagnostic
channel. A topology whose current node lies outside the bounded contiguous
node table is not used for affinity, preventing the frozen source's possible
out-of-bounds node access. These are explicit safety boundaries.

GNU x86-64 uses the Linux getcpu syscall, retaining compatibility with glibc
versions lacking its wrapper. Other GNU/Linux targets use the getcpu C entry
point and retain separate ABI/platform acceptance requirements. No hardware
performance or full CPU backend gate is closed by these APIs.

## Independent evidence

The portable fixture corpus contains 35 calls to **unmodified frozen NUMA
source slices** with deterministic system probes. It covers zero/single/multiple
nodes, all five strategy values, repeated initialization, failed discovery and
retry, sparse/capped topology, failed affinity capture, empty/overlapping node
masks, rounded-size numactl masks, and the balancing warning. The original
source produces every expected output. Fixture provenance records its source,
compiler, binary and input/output hashes.

Native host acceptance additionally runs original-header C clients against the
original library and the Rust libraries. Linux tests exercise actual
pthread-affinity changes with persistent workers, nested scopes, panic cleanup
and paused reuse, using an explicitly simulated two-node policy over permitted
CPU IDs. **A simulated topology does not establish physical multi-node NUMA
execution or locality/performance parity.** Actual host topology and every
native validation result are recorded in the component evidence.
