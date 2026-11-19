# Public graph ordering, selection and copying

The Rust ABI implements five additional frozen public functions:

| Function | Behavior |
| --- | --- |
| `ggml_build_forward_order` | Traverse dependencies and populate graph order without enabling computation. |
| `ggml_build_forward_select` | Visit the supplied roots in order, enable the selected root and its dependencies, and return that exact root pointer. |
| `ggml_graph_cpy` | Shallow-copy the node, leaf and gradient relationships into an admitted destination graph. |
| `ggml_graph_add_node` | Append one node pointer without traversal, naming, visitation or flag changes. |
| `ggml_graph_get_tensor` | Search leaf names before node names using their NUL-terminated bytes. |

The existing forward expansion now propagates COMPUTE to still-unmarked
dependencies when a tensor was already visited. Execution respects that bit.
This is necessary for the source's conditional graph construction; it also
makes graphs constructed only with `ggml_build_forward_order` inactive until
the caller explicitly enables computation. No numerical kernel is added.

## Traversal, flags and live storage

The frozen visitor sets COMPUTE on a non-NONE operation before checking its
visited entry. A fresh visit processes source slots in order, places a NONE
tensor without PARAM in the leaf table, and places other tensors in the node
table. It fills an empty name with `leaf_N` or `node_N`. A later visit with
computation enabled promotes dependencies whose COMPUTE bit is still clear.
An ordering visit does not clear existing flags; selection is likewise
additive. Callers that want a different active subset must clear those bits
explicitly. Clearing a graph empties its tables and visitation, while tensor
flags and names remain properties of the retained descriptors.

Rust stages all roots, table additions, names and flag changes before
publishing any of them. A null descriptor, cycle, capacity failure or bounded
allocation failure leaves the previous graph and descriptor metadata intact.
The maintained CPY constructor's self-destination metadata remains excluded
from recursive source traversal. The same traversal serves ordinary forward
expansion, generated backward nodes and optimizer graph construction.

The CPU execution bridge skips NONE and metadata aliases, and skips all other
nodes whose COMPUTE bit is clear. It registers payloads only for active
computation nodes and their immediate non-null source descriptors. Unused
inactive branches therefore do not require allocated payloads. This is not a
claim that arbitrary malformed inactive descriptors reproduce every original
planner behavior. Foreign descriptors must remain readable; active operands
still pass the shared shape, storage, alias and allocation checks.

Raw node insertion permits duplicate pointers and does not populate
visitation. A later traversal can append the same pointer again. Payload
registration deduplicates descriptors, but execution retains every ordered
node occurrence. Each active occurrence observes preceding writes through
the shared live-alias memory plan. The graph still commits foreign output
storage only after successful execution, preserving the existing rollback
behavior when a later numerical operation fails.

Names are bytes, not necessarily UTF-8. The name query must be a valid
NUL-terminated foreign string. A malformed unterminated tensor name receives
a checked error rather than an unbounded name read. A missing name returns
null without setting an error.

## Context work-buffer accounting

The frozen `ggml_graph_compute_with_ctx` always creates a context work-buffer
object after planning, including a 32-byte object header when the requested
payload is zero. Such objects do not enter tensor enumeration and are created
even for a no-allocation context. Repeated calls create repeated objects.

The Rust wrapper reproduces this accounting for an explicit source-derived
zero-workspace set: NONE and metadata aliases; ADD with an F32, F16 or BF16
first operand; and F32 SCALE, SUB, MUL, SQR, SUM and SOLVE_TRI. Every listed
node participates in this classification, including inactive nodes. Quantized
and F8 ADD therefore cannot accidentally qualify through a cleared COMPUTE
flag. This set covers the control corpus's exact context accounting.

The context reserves that object before numerical computation. Insufficient
arena space returns an error before foreign output writes, preserving the
existing checked allocation boundary. Direct backend execution has its own
workspace ownership and does not add an object to the caller's context.

Operations outside this named set keep the prior Rust temporary-memory path;
their original context-work byte accounting remains unqualified. The complete
one-worker source planner, including conversion and quantized rows, matrix
and tiled workspace, flash attention, convolution, softmax/RoPE and the other
workspace formulas, is remaining implementation. No generic zero-workspace
or complete CPU-plan parity is implied by this bounded correction.

## Copy admission and ownership

Graph copy preserves borrowed tensor and gradient identities; it transfers
no descriptor or payload ownership. The source contexts must remain alive
for both graphs. Destination node and leaf capacities must fit the actual
source tables, and destination visited-hash capacity must be at least the
source hash capacity. The frozen hash sizing is retained: capacities 33 and
32 both have 67 hash slots, so this copy can succeed when its actual tables
fit. Existing disjoint destination visited keys persist although the node
and leaf tables are replaced.

Copying a graph with gradient storage requires gradient storage in the
destination. Destination gradient and accumulator maps are replaced by the
source's node relationships, or cleared when the source has none. A gradient
graph containing manually appended nodes without source visitation is
rejected before mutation. All capacity, visited-union and gradient-storage
checks precede publication. The fixed node and leaf allocations are retained,
so copying cannot invalidate an existing backend plan's borrowed table
addresses. Plans keep their original captured table lengths; this does not
promise that an existing plan adopts a different node count after copying.

### Original visited-key memory error

The frozen C implementation of `ggml_graph_cpy` writes `dst->use_counts` at
the result of `ggml_hash_insert`. An already-present key returns the sentinel
`GGML_HASHSET_ALREADY_EXISTS`, defined as `(size_t)-2`, causing an out-of-bounds
write. The original positive corpus never executes that path.

Rust rejects every self-copy, and rejects any source/destination visited-set
intersection before changing either graph. This includes the harmless empty
self-copy subcase as an explicit checked boundary. A reused destination is
admitted after clearing it, or when all its existing visited keys are disjoint
from the source and the union fits. Candidate-only tests cover the original
memory-error domain without invoking the unsafe original operation.

## Independent original evidence

The frozen public caller ran successfully against the retained one-worker
scalar MSVC and GNU original providers. Their complete observation arrays are
identical. `ggml-graph-control-original.bin` is a lossless packing of those
arrays; its provenance records both reports, providers, source files, caller
and packer. Expected values were not produced by Rust.

The corpus contains 56 observations: 27 forward cases each through the
context-compute and direct CPU-backend routes, plus two gradient-copy relation
cases. It retains 214 full snapshots, 1,762 tensor descriptors, 260 graph
snapshots and 26,912 physical payload bytes. Exact checks include creation
order, context accounting, source/view identities, shape and strides, raw
parameters, flags, names, null-pointer metadata, complete graph node tables,
lookup results and physical storage. The binary is 463,068 bytes with SHA-256
`78b140a198f010f37defce490e4858439739db1db7275006bc2d199698b2881a`.

Coverage includes all selected branches, shared and previously visited
dependencies, preordering, default names, PARAM leaves, duplicate roots,
sticky flags, clearing and reselection, repeated raw inplace nodes, fresh and
disjoint graph copies, copy after clear, equal hash buckets with different
capacities, byte names and shallow renames, inactive unallocated branches and
an inactive zero-diagonal solve. The gradient cases check copied identities,
shapes and clear behavior through public accessors; they do not prescribe the
private backward topology or claim a new numerical gradient qualification.

An ordinary test on the measured little-endian x86-64 MSVC/GNU profiles
SHA-checks the complete fixture, executes every case and requires exact
metadata and payload equality through EOF. Eight additional tests cover atomic
selection failure, unsafe-copy-domain and capacity rejection, gradient and
visited-union admission, raw append/name boundaries, stable borrowed backend
plans, output rollback with inactive payload avoidance, repeated context work
objects and arena-exhaustion-before-output behavior. Tests explicitly clear
the diagnostic string before independent success checks; successful ABI calls
continue to preserve an earlier error until the caller clears it. The allocator's
raw test-fixture nodes now explicitly carry the COMPUTE flag that public
forward expansion normally supplies.

The combined debug qualification passed on both measured MSVC and GNU hosts:
strict Clippy, the complete FFI and tensor library suites, all 56 exact graph
public observations, and an exact 808-name dynamic-export census. The final
GRAPH-TYPED-QUALIFICATION.json record has SHA-256
da241528dd39e24fcd10c5c2862c9210d307e37e72da3a6661c7b04cfb6cb3aa;
README.md records its source and library bindings and distinct test totals.
Release-profile and wider clean-HEAD verification remain pending. This source
addition does not close full public ABI, backend, multithreading, device or
complete-port gates.

## Source references

All source references derive from the retained original archive SHA-256
`2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122`.

| Frozen file | SHA-256 |
| --- | --- |
| `ggml/src/ggml.c` | `c1e5efc6e21fbfa967b19dff2d3a3dd765cb937696bd74bc9417eb8a1ac5989f` |
| `ggml/src/ggml-impl.h` | `75465b01eba2b1ecae8634898508e71294fbff0f7f96ee9ad2caf5bae5b6c5fd` |
| `ggml/src/ggml-cpu/ggml-cpu.c` | `aeae3376375667dd84fd35f5d4d413015b3f3c24985eef5399b94c337bdf84bd` |
| `ggml/include/ggml.h` | `c9400b4ea60067c690fa08fcdf365e0b2b747bd815db84d26c562eda8e99ba25` |

The exact source/report/provider pins and measured capture profiles are in
`tests/fixtures/ggml-graph-control-provenance.json`; the fixture catalogue is
`docs/ggml-graph-control-fixture-manifest.tsv`.
