# DSV4 hyper-connection C constructors

The Rust C boundary adds the frozen `ggml_dsv4_hc_comb`, `ggml_dsv4_hc_pre`,
`ggml_dsv4_hc_pre_gated` and `ggml_dsv4_hc_post` constructors. Their graphs use
the existing Rust CPU hyper-connection kernels. This is a four-symbol C ABI
addition over three operation IDs; it does not add a model architecture,
GPU kernel, backward graph or optimized threaded implementation.

The contract comes from the frozen `ggml/src/ggml.c` constructors and
`ggml/src/ggml-cpu/ops.cpp` scalar execution, not from a newly invented layout.
The source archive is
`2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122`.
The corresponding files have SHA-256
`c1e5efc6e21fbfa967b19dff2d3a3dd765cb937696bd74bc9417eb8a1ac5989f` and
`5283309a129fb6f135e38dde140932bff0cd527c5e166f8a733a0946c94a22a6`.

## Public metadata

Dimensions below follow GGML's axis-zero-first convention. All operands and
results have F32 type. `D` is embedding width, `H` stream count and `T` token
count. Construction checks the source's type and shape assertions, then
allocates a fresh contiguous result in the caller's context. It does not
inspect input payloads or input strides, copy input names or flags, or alias
the result to an operand. Both allocated and `no_alloc` contexts are admitted.

| Constructor | Operand shapes in source-slot order | Result | Parameter words |
| --- | --- | --- | --- |
| COMB | mixes `[24,T,1,1]`; scales `[S,1,1,1]`, `S >= 3`; base `[24,1,1,1]` | `[4,4,T,1]` | epsilon bits, positive signed iteration count |
| PRE | input `[D,H,T,1]`; weights `[H,T,1,1]`, `H > 0` | `[D,T,1,1]` | exact F32 one, zero |
| PRE_GATED | input and per-element gates `[D,H,T,1]`, `H > 0` | `[D,T,1,1]` | caller's scale bits, one |
| POST | input `[D,T,1,1]`; residual `[D,H,T,1]`; weights `[H,T,1,1]`; optional combination `[H,H,T,1]`, `H > 0` | `[D,H,T,1]` | all zero |

COMB's four-stream requirement is checked directly as the source's final
`H == 4` result. Rust does not evaluate the original unchecked signed square
used while solving `H*(H+2) == 24`. Invalid metadata returns null with a
thread-local diagnostic before allocating the output.

COMB epsilon and gated PRE scale retain their complete F32 bit pattern at
construction, including signed zero and nonfinite values. Finite execution
admission is a separate operation. A null POST combination remains null in
slot three and selects the source's identity residual path.

Forward lowering and reverse public metadata conversion cover all four
typed variants, including parameterless POST with and without a combination.
Typed reverse conversion writes the public canonical PRE gate flag zero or
one. Direct C execution preserves caller-owned raw parameter words. In that
execution, every nonzero raw PRE gate flag selects the gated path. A raw
ungated scale other than exact positive one is explicitly rejected for a
nonempty result because the maintained ungated core operation has no scale
parameter; it is never silently ignored.

## Execution and storage boundaries

The maintained scalar kernels preserve source arithmetic order, including
COMB's stack-resident normalization, PRE's stream sum, and POST's optional
combination sum. They admit their existing checked positive signed-32-bit
geometry, aligned F32 input strides, bounded storage and finite arithmetic
domain. Input strides may be noncontiguous, padded or overlapping where the
shared descriptor and kernel admit them. The core output allocation remains
bounded at 256 MiB. COMB's unread scale entries and unused mix/base prefixes
remain unread; NaNs solely in those locations do not become spurious errors.

Output bytes are scattered in the same logical axis-zero-first order as the
one-worker frozen kernels. Output padding is preserved. Descriptor-admitted
destination self-overlap, including zero outer strides and overlapping rows
or planes, therefore retains final write order. This does not weaken the
shared descriptor checks: an active innermost stride smaller than four bytes
is rejected, and every destination stride used by an extent greater than one
must address aligned F32 values. Unused singleton strides are not read by the
kernel and need not be multiples of four.

Every destination/input storage overlap is rejected before publishing output,
including overlap with a declared input span whose individual values would
be unused. Shared input/input storage remains a read-only relation and is
admitted. Faithful output/input aliasing needs a separate live-write executor;
immutable snapshots do not establish that behavior.

A result containing a zero extent takes the source dispatcher early return.
After shared graph descriptor/storage registration, it skips kernel lowering,
input snapshots and raw numeric parameter checks. Thus an empty graph can use
unallocated nonempty scale or base operands, and raw zero iteration or NaN
parameter words on an already constructed empty node remain unread. The
public constructor still enforces its own original assertions first.

Nonfinite COMB epsilon, gated PRE scale, input values actually read by the
maintained kernels, final output values, unsupported geometry, and invalid payload/storage
descriptors remain checked errors. These are explicitly narrower than all
source-success scalar cases. Failures do not publish partial destination
payloads. The slice does not expand direct backend capability queries or
promise multi-worker parity beyond the admitted scalar execution path.

## Independent regression evidence

The ordinary FFI tests replay the existing, unchanged
`crates/tensor/tests/fixtures/gated-delta-hyperconnection/{msvc,gnu}` corpora
through these public constructors and the C graph entrypoint. Each selected
host profile contains 625 HC cases: 577 accepted graphs with 117,828 exact
output bytes and 48 retained source-success cases which require explicit
checked rejection. The latter retain 3,532 original output bytes as evidence
of the boundary. GATED_DELTA_NET records in these shared files are parsed and
left to their separate tests. The FFI replay checks exact output metadata,
payload bytes, immutable input descriptors and complete input guards; failure
cases must leave initialized destination bytes unchanged.

A separate original-first public caller passed all four symbols on both
retained MSVC/GNU providers with 59 metadata observations and 49 numerical
observations. Its complete observation arrays agree between hosts. The
135,646-byte compact fixture retains 415 descriptors, 13,852 logical bytes
and 2,784 destination-span bytes; its catalogue and sibling provenance bind
both original reports, providers and callers. The caller also computes four
empty no-allocation graphs, tests borrowed views, raw gate flags, signed zero,
unused NaNs, nonunit strides, output padding and admitted self-overlap. V2
retains constructor metadata separately from the exact source-defined graph
build transition: COMPUTE flags and generated `node_N`/`leaf_N` names. Compute
must then preserve the post-build metadata. Caller, providers and reference
report are hash-bound, and Rust replay requires exact observation equality.
The earlier V1 attempt's incorrect snapshot timing is preserved as failed
harness evidence; no expected numerical data was replaced.

The original-first caller, current Rust native replay and compiled export
qualification are distinct checks. Source additions and retained core
fixtures alone do not establish the current merged candidate's native
qualification or close any broad full-port gate.
