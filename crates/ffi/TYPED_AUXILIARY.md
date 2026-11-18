# Typed numerical constructors and matrix hints

This slice implements four source-defined public APIs from the frozen
llama.cpp archive: `ggml_add_cast`, `ggml_timestep_embedding`,
`ggml_mul_mat_set_prec` and `ggml_mul_mat_set_hint`. Construction and metadata
mutation remain separate from the checked nonempty CPU execution domain.

## Typed addition

ADD_CAST constructs the first input's shape in the requested active dtype. Its
source assertions require a packed, F16 or BF16 first input and an equal-width
second input which repeats across the remaining axes. The second dtype and
destination CPU conversion are deferred to execution, including constructor-only
Q8_1/Q8_K input descriptors and unsupported output conversions.

The nonempty scalar CPU combinations are F16/F16→F16, BF16/BF16→BF16,
F16/F32→F16 or F32, and BF16/F32→BF16 or F32. Existing F32 ADD remains on
its ordinary path. Typed execution decodes through the maintained codecs,
evaluates the existing F32 ADD with its broadcast order, then encodes the result
once. It never rounds through the input dtype before a requested F32 output.
The same typed execution also serves ordinary public ADD nodes with these types.

The packed CPU input dispatch admits Q1_0, Q2_0, Q4_0, Q4_1, Q5_0, Q5_1,
Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S,
IQ1_M, IQ4_NL, IQ4_XS, IQ3_S, IQ2_S, TQ1_0, TQ2_0, MXFP4 and NVFP4.
Its raw ADD dispatch also includes F8_E4M3; ADD_CAST's constructor itself does
not accept that scalar first dtype. Packed/F8 execution requires an identical-
shaped F32 addend, contiguous input blocks and monotonically increasing output
strides. Q8_1 and Q8_K are not accepted as nonempty first operands.

Real CPU destination encoders are F32, F16, BF16, I32, Q1_0, Q2_0, Q4_0,
Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K,
IQ4_NL, IQ4_XS, TQ1_0, TQ2_0, MXFP4, NVFP4 and F8_E4M3. I32 uses
checked finite, in-range truncation, matching the original CPU encoder. The
source's null-encoder raw-copy fallback does not establish safe packed-output
support and is rejected. Existing packed encoders also retain their checked
finite-input and representable-scale requirements. Float scalar encoders retain
IEEE infinities, NaNs and signed zeros.

## Timestep embeddings

The constructor creates F32 `[dimensions,timesteps.ne[0],1,1]` and preserves
both signed I32 parameter words. Nonempty evaluation requires a F32 source with
nb0=4 and reads the first `ne[0]` flat values; higher source axes are not part of
the embedding count. The row contains cosine values followed by sine values,
with a +0 odd tail. Zero and negative periods retain the source expression's
IEEE behavior. Dimension one writes zeros without reading source values or
evaluating a logarithm, so an empty physical source may be used there.

A no-allocation context also preserves negative dimension words and the source's
unsigned wrapped dense strides when the signed element-count expression remains
defined. This is a metadata constructor domain: the common negative-extent check
rejects execution before payload access. It does not authorize allocation or
evaluation of a negative-sized tensor.

The existing Rust `Op::TimestepEmbedding` retains its positive-I32 period,
positive dimension and vector-source contract. It calls the same arithmetic
helper. The public C path supplies the additional signed-period and flat-prefix
domain directly, without inventing a new ordinary graph operation.

## Matrix metadata and the Hadamard path

Each setter requires MUL_MAT metadata and changes exactly one parameter word,
without context allocation or payload access. All I32 precision values are
retained. Ordinary CPU matrix execution ignores precision words and all hint
values except 1, matching the frozen dispatch; it does not introduce a lower-
precision cast that the CPU kernel never performs.

Hint 1 executes a real normalized Walsh-Hadamard transform. Each F32/F16 RHS
row has a positive power-of-two width. Values are scaled by `1/sqrt(width)`
before the source's ordered butterfly passes. The RHS inner stride is ignored
as in the native flat-row reads; active outer strides must have scalar alignment,
and singleton outer strides remain ignored. The output must describe one full
F32 row per RHS row. The arithmetic never reads left-matrix values, but common
GraphMemory and direct-backend admission still register the left descriptor and
require its nonempty storage. This is not allocation-free unused-left support.
Backward construction rejects hint 1 instead of substituting an ordinary matrix
gradient. No new scheduler or backend capability-query claim is introduced.

The qualified x86-64 scalar F32 butterflies select the RHS NaN for addition and
the LHS NaN for subtraction. Read-only inspection of the same pinned provider
instructions shows that MSVC's F16 template uses those priorities too, while the
GNU F16 template selects the LHS NaN for both operations. The implementation
selects and quiets an existing operand NaN explicitly, preserving its sign and
payload. Ordinary finite and infinity arithmetic remains `u + v` / `u - v`.
The current numerical IEEE capture covers F32; the F16 donor distinction is
bound to the inspected provider instructions, not an additional numerical
capture or a claim for other target/compiler profiles.

## Layout, rollback and resources

The existing common descriptor checks run first. Empty ADD, timestep and matrix
results then skip kernel type/parameter restrictions, as in the original CPU
dispatcher. Typed ADD rejects all output/input span overlap. When the timestep
loop reads values, it rejects overlap with the registered source span; Hadamard
rejects RHS/output span overlap. Input/input reuse is
permitted. Independent output rows may overlap because each full row is computed
before publication and native completed-row order matches logical scatter.
Source and destination descriptor objects never overlap payload writes.

The helpers produce complete immutable results. GraphMemory stages their bytes
and publishes foreign storage only after the entire graph succeeds; conversion,
layout, alias and later-node failures leave foreign inputs and outputs unchanged.
Checked FFI temporary-work accounting charges three dense output copies, two
copies of every source snapshot span and 40 bytes per source logical element.
It uses the dense result size even when destination rows overlap. This temporary
limit is the existing 2 GiB graph byte limit and is separate from shadow-storage
accounting; it is not a new whole-process memory guarantee. All allocation and
size arithmetic remains fallible/checked.

## Independent evidence and qualification boundary

The original providers passed **289 public observations per host**: 170 metadata
and 119 numerical cases, including six empty no-allocation computes. Each compact
profile preserves 837 context descriptors, 168 setter before/after records,
255,204 initial physical bytes, 251,344 final logical bytes and 79,688 destination
span bytes. All original fields were independently decoded back from each
847,805-byte fixture to exact EOF. The required fixture catalogue is
`docs/ggml-typed-aux-constructors-fixture-manifest.tsv`; sibling provenance binds
the source, caller, original provider and report hashes.

Ten timestep observations contain different original math-library result words.
MSVC and GNU expectations therefore remain separate. Typed ADD and matrix/FWHT
observations agree across these two captures, including their IEEE controls.
Fifteen maintained tests for the measured host profiles include the complete exact replay,
constructor deferral, metadata setters, real Hadamard discrimination, single
rounding, empty no-read behavior, alignment, alias rollback and work bounds.
The correction regressions separate negative no-allocation metadata from checked
execution and replay the unchanged original F32 competing-NaN row directly.

The merged-source debug qualification passed on both measured MSVC and GNU hosts:
strict Clippy, all fifteen maintained typed tests within the complete FFI suite,
the complete tensor library suite, all 289 exact public typed observations, and
an exact 808-name dynamic-export census. The final
GRAPH-TYPED-QUALIFICATION.json record has SHA-256
da241528dd39e24fcd10c5c2862c9210d307e37e72da3a6661c7b04cfb6cb3aa;
README.md records its source/library bindings and excludes the separate targeted
rerun from distinct totals. Release-profile and wider clean-HEAD verification
remain pending. This slice does not close all-backend, all-dtype, backward,
pretrained-model or full-port gates.
