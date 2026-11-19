# Relative-position, triangular-solve and Lightning Indexer C constructors

Four public C functions now construct graphs that use the existing Rust CPU
kernels: `ggml_add_rel_pos`, `ggml_add_rel_pos_inplace`, `ggml_solve_tri` and
`ggml_lightning_indexer`. They add four symbols over three operation IDs. The
numerical kernels, quantized key decoders and direct-backend capability-query
whitelist remain unchanged.

The metadata contract comes from frozen `ggml/src/ggml.c`, and execution from
`ggml/src/ggml-cpu/ops.cpp`. Their SHA-256 values are
`c1e5efc6e21fbfa967b19dff2d3a3dd765cb937696bd74bc9417eb8a1ac5989f` and
`5283309a129fb6f135e38dde140932bff0cd527c5e166f8a733a0946c94a22a6`.
The original source archive has SHA-256
`2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122`.

## Constructor metadata and reverse conversion

All dimensions below use GGML axis-zero-first order. Construction reads only
the source-defined metadata assertions, then allocates a result descriptor
and, where required, a context-owned payload. It never reads input values.
Invalid asserted metadata returns null with a thread-local error before
allocating the result. Existing context/descriptor bounds still apply.

| Function | Inputs and source assertions | Result and parameters |
| --- | --- | --- |
| `ggml_add_rel_pos` | Scores A; same-shape F32 width/height offsets `[K,QW,QH,P]`; all three inputs contiguous by the frozen predicate; A axes zero through two are `[K*K,QW*QH,P]` | Fresh dense duplicate of A's dtype and shape; operation81; parameter word0 is zero |
| `ggml_add_rel_pos_inplace` | Same metadata checks | View of A, preserving canonical owner/offset and source view naming; operation81; parameter word0 is one |
| `ggml_solve_tri` | Contiguous F32 A `[N,N,B2,B3]` and B `[C,N,B2,B3]`; `left=true`, `lower=true`, `unit=false` | Fresh dense F32 `[C,N,B2,B3]`; operation85; zero parameters |
| `ggml_lightning_indexer` | F32 Q `[E,H,T,B]`, K `[E,1,N,B]`, F32 weights `[H,T,1,B]`, F16 mask `[N,T,1,MB]`; `B % MB == 0` | Fresh dense F32 `[N,T,1,B]`; operation87; zero parameters |

The relative-position constructor does not require F32 scores, and preserves
A's fourth dimension. Nonempty execution has its own F32 restriction. The
Lightning constructor does not check K's dtype or any operand stride. Its
metadata therefore retains a caller's raw unknown key type without reading
storage; actual graph descriptor/execution admission is separate. Checked
products and remainders reject source-undefined signed-overflow or division
domains instead of executing undefined arithmetic.

Forward lowering and typed reverse metadata conversion cover all three core
operations. Reverse relative-position conversion writes the canonical inplace
word from the actual supplied alias. Direct public execution retains raw
parameter words, including arbitrary nonzero relative-position inplace flags.
SOLVE_TRI has no parameter words for unsupported solve modes; its public
constructor rejects those modes directly.

## Nonempty numerical behavior

Relative-position addition and triangular solve reuse
[`VISION_LOSS.md`](../tensor/VISION_LOSS.md)'s maintained scalar arithmetic.
Their nonempty operand dimensions must fit positive signed I32, all operands
must be F32 and contiguous, and every physical read must stay inside the
declared span. Relative-position addition copies every score word and updates
the source-defined first slab in height-then-width order; additional fourth-axis
slabs remain unchanged. Triangular solve reads only the lower triangle and
diagonal. Each F32 multiply, add, subtraction and division retains the source
rounding order. A zero diagonal produces a checked error before publication.
Unused upper-triangle NaNs remain unread.

IEEE values are not broadly rejected by those two operations. The existing
measured MSVC/GNU NaN-operand policies remain in effect. Competing NaN payloads
on other targets require explicit unsupported handling. The public original
captures confirm that regular and inplace relative-position addition agree
within each measured profile, including the GNU one-key/multiple-query
specialization. They retain the six cross-profile NaN differences separately.
Floating-point exception flags are outside this payload contract.

Lightning uses the complete maintained
[`LIGHTNING_INDEXER.md`](../tensor/LIGHTNING_INDEXER.md) domain: 29 original
key-storage decoders, complete quantized blocks, modulo mask-stream selection,
F32 products accumulated into an F64 dot, then F32 head-order weighted sums.
The source ReLU maps a nonpositive or NaN dot to positive zero. Actually read
weights and the final pre-mask score must be finite; all F16 additive mask
words, including signed NaNs and infinities, retain their measured behavior.
Queries and keys can contain nonfinite values when that source ReLU suppresses
them and the final score remains finite. Zero heads or embedding width with a
nonempty output retain the source's zero-score behavior.

Nonempty Lightning requires every input `nb[0]` to equal its native storage
type size even on a singleton axis. Q/weight strides must be F32-aligned, mask
strides F16-aligned, and all extents fit signed I32. Nonempty Q8_1, Q8_K, I8,
I16, I32, I64 and F64 keys remain unsupported because the original operator
has no matching decoder. No generic codec expands that original domain.

## Destination layouts, aliases and publication

Relative-position results require the frozen contiguous active-axis layout.
Inplace execution requires the complete original score-buffer alias at offset
zero relative to A. Its width/height offset inputs must remain disjoint from
the result. A nonzero raw inplace flag on an independent destination is a
checked error. Regular relative-position output must be disjoint from all
inputs. Read-only input/input reuse remains admitted.

Triangular-solve output must contain distinct, flat matrices: active column
stride four bytes and active row stride `C*4`. Active batch strides must be
F32-aligned. Batch padding, permutation, repetition and partial overlap are
admitted when the result is disjoint from A and B. Within each batch the native
column-first writes and logical scatter address distinct cells; batches execute
in the same order, so overlapping batches retain their final physical bytes.

Lightning output requires `nb[0] == 4` even for one key, with aligned active
token and stream strides. Its singleton axis two is unused. Descriptor-admitted
output row/stream overlap retains the source stream/token/key write order.
Every Lightning output/input overlap is rejected. The shared innermost-stride
minimum and descriptor checks are unchanged.

Output validation and alias checks occur before numerical evaluation or
foreign payload writes. Kernels compute into owned storage and publish only
after successful evaluation. A late zero diagonal or nonfinite Lightning
pre-mask score leaves destination payloads and guards unchanged. Input reuse
and output self-overlap do not imply support for live output/input dependencies.

The shared C graph shadow-storage limit remains 2 GiB; this is not an aggregate
peak-memory claim for all snapshots and kernel temporaries. Allocations remain
fallible. Lightning additionally enforces its existing 256 MiB output and
decoded-row limits and 268,435,456-unit scalar-work bound. This constructor
slice does not add a new work planner or numerical resource policy for
relative-position addition and triangular solve.

## Empty-result dispatch

After common graph descriptor/storage registration, a result with any zero
extent skips all three kernel lowerers, payload reads and raw parameter checks.
This preserves empty F16 score results and empty Lightning outputs whose known
key dtype lacks a nonempty decoder. A nonempty source may remain unallocated
when an empty result does not read it. Unknown raw dtypes still have to pass
the common graph descriptor admission; constructor-only deferral does not
promise execution of arbitrary malformed descriptors.

## Independent original evidence and tests

The source adds ten FFI tests. Seven cover constructor/reverse metadata,
metadata-only type deferrals, atomic invalid-constructor rejection, empty
dispatch, destination/input alias boundaries, output strides and late numeric
failure publication. Three replay the independent original corpora below.

| Original corpus | FFI replay scope per measured host |
| --- | --- |
| Existing vision/loss captures | All 639 relative-position/triangular-solve graphs from the main, IEEE, competing-NaN and query-width cohorts; unrelated operations are parsed and left to their existing tests |
| Existing Lightning captures | All 1,406 zero-mask/masked graph controls; 1,382 exact accepted outputs covering 2,805,648 bytes, plus 24 explicit nonfinite pre-score rejections retaining 1,152 original output bytes |
| New public auxiliary captures | 116 observations: 60 metadata, 56 numerical and 9 empty no-allocation computes within the metadata observations; 492 descriptor records, 23,686 initial physical bytes, 23,224 final logical bytes and 6,856 physical destination bytes |

Large existing corpora are read and SHA-checked at runtime without copying them
into new fixtures or test binaries. The new public fixtures are 182,558 bytes
each for MSVC and GNU. Their catalogue and sibling provenance bind the original
source, actual provider binaries, caller, reports and lossless packer. Expected
descriptor fields and output words are copied from original captures; no Rust
kernel produces the expectations. Initial storage is captured before inplace
writes, including borrowed views. The replay checks creation/allocation order,
all source slots, canonical view ownership, pre-build metadata, exact graph
flag/name transitions, post-compute metadata invariance, every logical word,
full destination spans and untouched input/guard/padding bytes.

The original caller completed on both retained scalar one-worker providers
before product replay. Current merged Rust native tests, public replay and
compiled export checks remain separate pending qualifications. These four
source additions do not establish model/backend completion, arbitrary worker
parity, optimized kernels, release-profile parity or any broad full-port gate.
