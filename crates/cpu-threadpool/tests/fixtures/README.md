# Independent NUMA policy fixtures

`numa-inputs.tsv` describes 35 deterministic operating-system probe cases.
`numa-original.tsv` is the exact output of the frozen C NUMA implementation,
compiled from unchanged source slices. System-call replacements provide the
listed topology, location and initial affinity; they capture affinity requests
instead of changing the host.

Each output records retained strategy, discovered node/CPU counts, current
node, balancing warning, multi-node predicate, affinity for worker indices
0/1/2/7/511 and the caller cleanup mask. The mask prefix is the byte length
passed to the native affinity call. A dash means no call; `empty` means a call
with an empty mask. Native-word rounding is checked on 64-bit targets.

The input includes retry and repeated-call pairs. A reset field of zero retains
the preceding original global state. Cases cover all five source strategies,
discovery failures, sparse and capped node/CPU inventories, mask capture failure,
overlapping and empty node masks, and balancing-file edge behavior.

`numa-provenance.json` pins the frozen source, compiler, independently compiled
oracle, fixture inputs and exact expected bytes. No expected output is produced
by the Rust implementation. The oracle generator and C source remain outside
the maintained Rust product in the named reference workspace.

Rust tests additionally reject inconsistent current-node discovery safely.
That safety case is not represented as successful source behavior, because
indexing outside the original node table is unsafe.

These fixtures prove policy and branch behavior with simulated topology.
Separate native tests exercise real pthread-affinity calls and original-header
C ABI clients. Neither simulated topology nor a single-node host establishes
physical multi-node NUMA performance or locality.
