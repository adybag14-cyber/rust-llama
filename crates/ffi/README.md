# Partial native Rust llama C ABI

This crate builds a cdylib, staticlib and rlib. The Windows DLL is
`target/release/llama_ffi.dll`; the import library is `llama_ffi.dll.lib`.
It executes the Rust GGUF loader, all nine frozen vocabulary family identifiers,
CPU samplers, dense CPU Llama/Gemma-1/Qwen2/Qwen3/MPT decoding and complete-batch BERT encoding
from this workspace. No original llama/ggml library is linked or loaded by the product.

**This is an operational subset, not full llama.cpp ABI compatibility.**
`COVERAGE.md` enumerates the exact frozen exports implemented and still absent.
Unavailable functions have no placeholder exports. The native reference DLL is
used only by an external test process.

The current source inventory contains 812 C export definitions: all 255 frozen
llama functions, four diagnostic extensions, 492 GGML names and all 61 GGUF
helper names. `llama_opt_init` and `llama_opt_epoch` have source implementations.
[ABI_SOURCE.md](ABI_SOURCE.md) records the exact declaration census and comparison
with existing original-provider export tables. Current compiled export presence,
accepted execution domains and independent behavioral qualification remain
separate; the full public ABI release gate stays open.

[USER_MODEL.md](USER_MODEL.md) defines native dense Llama construction from
Rust-owned metadata and caller-filled tensor storage, including retained writes,
context ownership and exact save/reload behavior. Its historical four-library
qualification passed 252 original requests and 776 selected Rust tests.
[GGUF_TENSOR_STORAGE.md](GGUF_TENSOR_STORAGE.md) records the separately
qualified historical tensor mutation and borrowed-payload writer domain: 144 focused
test invocations and 29,556 native requests across four libraries, with
explicit parsed full-write and backend-buffer boundaries.

[GGUF_CONTEXT.md](GGUF_CONTEXT.md), [GGUF_BUFFER.md](GGUF_BUFFER.md) and
[GGUF_IO.md](GGUF_IO.md) preserve the independently qualified metadata, buffer
and file/callback components. Their historical export counts bind their own
source revisions. Reader allocation through a non-null `params.ctx`, general
GGML execution and the remaining full-port semantics are not inferred from
the complete GGUF symbol inventory.

## Current GGML and training source

The source now includes GGML context/graph construction, checked CPU storage and
transfer paths, optimizer datasets/results, and the five training-node plus four
backward-node constructors listed in the source inventory. Constructor admission
and executable tensor types, shapes, layouts and parameters remain separate
checks. A name in the inventory does not imply every original mode is executable.

The complete ten-constructor RoPE family now includes the basic, custom,
extended and multi-axis forward/in-place forms and both backward forms.
Construction preserves the frozen signed parameter words and raw F32 bits,
requires the source's I32 position vector/count and optional F32 factor
length, and uses metadata duplication or a canonical borrowed view. The
existing graph lowerer and CPU kernel retain their executable mode,
dtype, dimension, layout and finite-value checks. Callers must keep in-place
input payload owners live and exclusively available through execution. These source additions
do not establish a new native qualification result.

`llama_opt_init` and `llama_opt_epoch` operate on the context's retained dense
Llama model and tensor arena. The source checks model identity, compatible
context/batch/microbatch sizes, admitted active features, and I32 token/label
datasets. Parameter selection considers F32 tensors in the source filter order.
Training uses the real context's cache and retained weights. Transient graph
owners survive each epoch callback; addresses borrowed from that graph must not
be retained beyond the callback. Supported read-only callback queries do not
permit freeing handles, concurrent payload writes or reentering active mutations.

CPU scheduler reset clears graph-allocation bookkeeping while retaining the
owners of previously bound tensor payloads. Reset therefore preserves those
borrowed addresses; freeing the scheduler ends their lifetime. Further allocation
preflights the cumulative retained storage against the existing 2 GiB graph
limit. This lifetime fix does not establish complete original allocator reuse,
multi-backend scheduling or asynchronous execution parity.

### Direct CPU backend and graph plans

Nineteen added definitions provide CPU backend/device identity, capability
queries, `ggml_backend_graph_compute`, `ggml_backend_graph_compute_async`, and
graph-plan creation/computation/free. They operate on this library's CPU
backend and the existing checked graph executor. The async entry point completes
synchronously, matching the frozen CPU adapter. This source addition does not
implement another device backend or a new threadpool/callback interface.

Direct execution and plan creation currently require one CPU worker. The CPU
initializer also selects one worker; the frozen original initializer selects
four, so default-worker parity remains open. Active computation nodes and their
non-null immediate operands require allocated nonempty payloads. Direct execution
does not allocate them. Unused inactive entries, including an empty or leaf-only
graph, complete without reading their unallocated payloads. Raw appended active
nodes register their direct inputs even when those inputs are absent from the
leaf/node tables; repeated node occurrences still execute in order.

A plan captures node/leaf counts and the creation-time worker setting, while
borrowing the source graph's pointer-table allocations and tensor descriptors.
The source graph, tables and payload owners must remain live. Later changes to
the retained pointer entries or input bytes are observed; later backend worker
setters do not change the captured plan policy. Replacing a borrowed table
allocation produces a checked error. Graph computation retains the existing
transactional publication and storage limits.

`supports_op` reads descriptor metadata and admits a deliberately conservative
set of contiguous, nonempty F32 arithmetic/copy operations plus valid metadata
aliases. It also checks scalar-axis strides when an extent is one. The predicate
is narrower than direct graph execution; the new indexed, flash and spatial operations
currently return false from it. A false query for an unqualified configuration
does not mean the original CPU rejects that operation. CPU and mapped CPU buffer
types are supported, offload queries return false, and the frozen null
host-buffer-type and buffer-type/device relationships are retained. Backend
identity alone is not a complete capability or device-execution claim.

### Indexed expert constructors

`ggml_add_id` and `ggml_mul_mat_id` preserve the frozen metadata checks and public
source order, then use the existing indexed CPU kernels. Construction does not
read expert IDs or input payloads and does not preemptively apply every kernel
dtype/layout check. Undefined signed division and actual context allocation
overflow return checked errors.

ADD_ID's index -1 copies its source row; MUL_MAT_ID's index -1 leaves a zero
output row. Expert multiplication chooses the RHS row by selection slot modulo
the RHS slot count, and the frozen CPU ignores its raw precision hints. Numeric
execution keeps the shared kernels' dtype, row-stride, shape and index bounds.
Empty output nodes use the frozen dispatcher skip behavior after the graph's
shared descriptor admission.

Nonempty output overlap with any input, bias or ID payload is a checked error;
the immutable graph snapshots do not reproduce the original kernels' live-write
dependencies. Input/input reuse remains allowed. MUL_MAT_ID also rejects
self-overlapping output rows or planes, while retaining valid padding and
unused singleton-axis strides. These operator constructors do not add MoE model
loading, routing or native-context architecture support.

### Forward flash-attention constructors

The six added forward APIs are `ggml_flash_attn_ext`,
`ggml_flash_attn_ext_rows`, `ggml_flash_attn_ext_set_prec`,
`ggml_flash_attn_ext_get_prec`, `ggml_flash_attn_ext_set_n_kv_max` and
`ggml_flash_attn_ext_add_sinks`. Public slots remain Q/K/V/mask/sinks/row-map at
indices 0 through 5, and output order is F32 `[DV, Q heads, queries, batches]`.
The constructors preserve raw scale/bias/softcap bits, signed precision words
and the nonnegative sparse hint without reading input data. Null rows select
the dense constructor behavior. A null sink clears slot 4 before checking the
operation tag, matching the frozen API.

Nonempty C execution reuses the existing tensor/quant flash kernel with F32 Q
and independently F32/F16 K and V, within its checked shape, layout, row-map,
parameter and resource domain. Precision 0, 10 or 15 selects the same original
F32 accumulator behavior; precision 15 does not enable BF16 cache tensors.
The CPU retains but ignores the sparse hint. The graph bridge uses one worker
and the measured native arithmetic profile; complete dtype, worker and device
parity is not inferred from these exports.

Sinks are read as the original physical F32 prefix, including nonempty strided
sink descriptors. A zero-logical-span sink is a checked error for a nonempty
FFI result, including a view of a nonempty canonical owner: the generic
GraphMemory snapshot discards backing beyond that zero logical span. The typed
tensor adapter's retained-Arc support for such sinks does not carry through
this C bridge. Sink attachment itself still accepts their metadata.

Flash output/input overlap and self-overlapping output strides are rejected;
ordered, nonoverlapping padded output is admitted. Empty flash nodes skip the
kernel before raw precision, hint and output-stride checks. Through
`ggml_graph_compute_with_ctx`, this also allows valid no-allocation descriptors
with unused unallocated K/V. The direct backend's separate all-entry payload
preflight still applies to active computation nodes and their immediate operands. The existing shared graph
metadata/storage admission runs before either empty-node skip.

`ggml_flash_attn_back` remains absent because the frozen constructor aborts
unconditionally and there is no usable backward-flash graph operation. The
forward source additions do not claim backward attention support.

### Direct convolution, pooling and resize constructors

Nine added APIs use the existing shared tensor kernels:

| Family | Public functions |
|---|---|
| Transpose convolution | `ggml_conv_transpose_1d`, `ggml_conv_transpose_2d_p0` |
| Direct convolution | `ggml_conv_2d_direct`, `ggml_conv_2d_dw_direct`, `ggml_conv_3d_direct` |
| One-dimensional pooling | `ggml_pool_1d` |
| Resize | `ggml_upscale`, `ggml_upscale_ext`, `ggml_interpolate` |

Construction reads descriptor metadata only. It preserves result dtype,
source roles, signed parameter words, F32 pooling geometry and the depthwise
channel-contiguous stride remapping. Defined convolution division truncates
toward zero; undefined signed arithmetic returns a checked error. Resize keeps
raw high flag bits, while the low mode bits and align/antialias flags select
the existing behavior. Antialiasing requires bilinear mode. These functions do
not preemptively apply every numerical dtype or payload check during creation.

Nonempty graph execution uses one worker and the shared kernels' checked dtype,
positive dimension, numerical-profile and resource domain, with F32 outputs.
Transpose-1D/2D and pool-1D require canonical output strides because their frozen
physical writes differ from arbitrary logical scatter. Depthwise output must
retain its source-selected layout. Direct 2D/3D and resize permit aligned,
nonoverlapping padded or permuted destinations. Output/input overlap is a
checked error; input/input sharing remains allowed. The graph's logical-span
snapshots do not supply extra backing bytes required by some raw native pool
descriptors.

Transpose-1D retains but ignores the raw padding/dilation words during execution,
as the original kernel does. Raw 3D channel, batch and output counts must agree
with the packed source/output extents. All seven opcode families skip empty
outputs before raw parameter and payload reads, after the shared descriptor
admission. The direct backend's separate nonempty-entry allocation preflight
continues to apply.

Fifteen test definitions cover metadata, checked failures, alias/layout guard
preservation, empty dispatch, raw words, typed encoding and unchanged original
fixtures. The three fixture selections contain 535 graph cases and 218,824
output bytes. Their scalar original profiles omit GGML_SIMD/SSE3 and use F64
channel dots; other vector/FMA profiles need independent qualification. The
external public comparison is designed for 565 metadata, graph and wrapper
observations with pinned original/candidate providers. Its actual results and
the current four-profile matrix must be recorded against the integrated source
before claiming qualification. No new tensor kernel or fixture is introduced.

### Composite convolution and extraction constructors

Twelve APIs construct the frozen graph composition and extraction/folding nodes:

| Family | Public functions |
|---|---|
| Ordinary 1D | `ggml_conv_1d`, `ggml_conv_1d_ph` |
| Depthwise 1D | `ggml_conv_1d_dw`, `ggml_conv_1d_dw_ph` |
| Ordinary 2D | `ggml_conv_2d`, `ggml_conv_2d_sk_p0`, `ggml_conv_2d_s1_ph` |
| Depthwise and ordinary 3D | `ggml_conv_2d_dw`, `ggml_conv_3d` |
| Extraction and folding | `ggml_im2col_3d`, `ggml_im2col_back`, `ggml_col2im_1d` |

Ordinary convolution builds extraction as MUL_MAT source 0 and the reshaped
kernel as source 1. BF16 kernels choose F32 extraction; other kernel metadata
types choose F16. The intermediate image rounding and operand orientation are
observable. Both original native profiles create the kernel reshape before the
extraction reshape; Rust preserves that measured order. Names, raw name-byte
truncation, source edges and canonical view owners follow the existing metadata
primitives. Ordinary 1D/2D results own CONT storage; 3D ends in a reshape view
of CONT, and depthwise results are reshape views of MUL_MAT. Depthwise 1D retains
the original channel-multiplier domain, and 2D retains filter-channel broadcasting.

Construction checks the source's metadata geometry separately from numerical
admission. IM2COL_BACK allocates the explicit four-dimensional F32 result and
stores source pointers and raw words without dereferencing the sources.
IM2COL_3D floors the packed input batch count, preserves the original I64-to-I32
channel word, and permits source-defined packed remainders. Undefined signed
arithmetic returns a checked diagnostic. Half-padding/stride wrappers preserve
their native narrowing and convolution division truncates toward zero.

Numerical execution reuses existing scalar kernels and their checked dtype,
positive-dimension, I32, layout, declared-span and resource limits. The 3D
extraction admission permits packed remainders while still requiring a complete
input batch for nonempty typed execution. COL2IM permits zero columns when the
positive output geometry makes the empty gather produce positive zero in
F32/F16/BF16. These changes do not replace numerical loops. Nonempty outputs
require contiguous active axes; unused singleton strides remain allowed, except
BACK always requires a four-byte first-axis stride. COL2IM rechecks the frozen
source contiguity rule at execution even for a zero-column source.

Output/source overlap is rejected before numerical evaluation or foreign writes,
after the shared graph storage admission. Input/input reuse is permitted. All
four extraction/folding opcodes skip empty public outputs before raw numerical
parameter and source-role checks, after shared descriptor/storage admission.
The direct backend's separate allocation preflight remains applicable. These
boundaries do not claim arbitrary padded destinations, live-write output aliases
or execution of every metadata-only configuration.

Twelve tests include 92 fresh public observations: 48 no-allocation metadata
cases and 44 numerical cases captured independently from each original native
provider. MSVC and GNU agree exactly on all 650 descriptor records, allocation
deltas, graph order and 88,760 intermediate/final logical payload bytes including
aliases. A 267,826-byte fixture packs those original records directly; its
provenance pins both separate reports, providers and converter. Another 104
retained extraction cases compare 253,358 output bytes from the existing tensor
fixtures. Guard-preserving regressions cover signed overflow, null/boolean and
dtype admission, aliases, layouts, empty dispatch, changed zero-column strides
and typed encoding. These tests and original-only captures still require replay
against rebuilt current Rust libraries on the matching scalar one-worker
profiles; vector/FMA and other configurations need separate qualification.

### Recurrent and gated-delta constructors

Six public APIs reuse the maintained recurrent CPU kernels:

| Family | Public functions |
|---|---|
| State-space convolution and scan | `ggml_ssm_conv`, `ggml_ssm_scan` |
| RWKV state updates | `ggml_rwkv_wkv6`, `ggml_rwkv_wkv7` |
| Gated attention | `ggml_gated_linear_attn`, `ggml_gated_delta_net` |

Construction preserves source-role order, fresh dense F32 results and raw
parameter bits without reading payloads. SSM_SCAN checks its positive I32
snapshot count; gated delta preserves the source's positive-I64 argument and
low-word narrowing. Nonempty execution retains the existing kernels' complete
sequence, selected-state, fully written snapshot, dtype, span and numerical
limits. Empty public outputs skip lowering after common descriptor admission.
Output/input overlap is rejected before evaluation or foreign writes; read-only
source reuse remains allowed. Flat score/state results require contiguous active
axes. One-worker SSM convolution honors aligned token/sequence strides, including
same-order overlapping output rows when inputs are disjoint. The separate
backend capability-query whitelist is unchanged. [RECURRENT.md](RECURRENT.md)
records the complete metadata/execution distinction and retained fixture scope.

Eleven FFI tests replay the unchanged 1,394 recurrent and 331 gated-delta original
or boundary cases, plus a compact 83-observation public-constructor corpus.
The latter captures 612 descriptors and 36,712 logical bytes from each original
MSVC/GNU provider, including allocation, graph order and view ownership. Both
original profiles agree. The fixture catalogue pins the compact bytes and
provenance; no expected values are calculated by the Rust implementation.

### DSV4 hyper-connection constructors

Four public functions reuse the existing HC scalar kernels:
`ggml_dsv4_hc_comb`, `ggml_dsv4_hc_pre`, `ggml_dsv4_hc_pre_gated` and
`ggml_dsv4_hc_post`. They preserve the frozen F32 shape assertions, source-slot
order, optional POST combination and raw COMB epsilon/PRE scale bits without
reading payloads during construction. Typed reverse metadata covers all four
variants, including parameterless POST. Raw nonzero PRE gate flags remain true;
raw ungated scale other than exact one is a checked nonempty-execution boundary.

Nonempty graphs retain existing checked input/scalar/final-value and storage
limits. Output/input overlap rejects before publication, while read-only input
reuse and descriptor-admitted aligned destination self-overlap retain the
one-worker source scatter order. The shared active innermost stride minimum
remains four bytes. Empty outputs skip raw kernel parameters and payload reads
after common descriptor registration. Backend capability queries are unchanged.
[HYPERCONNECTION.md](HYPERCONNECTION.md) states the complete bounded contract.

Eight ordinary FFI tests reuse 625 retained independent HC cases, including
577 exact accepted graphs with 117,828 output bytes and 48 explicit nonfinite
source-success rejections. Fresh original MSVC/GNU public captures each passed
59 metadata and 49 numerical observations plus four empty no-allocation computes
within those observations. Their arrays agree exactly. The 135,646-byte compact
fixture retains 415 descriptors, 13,852 logical bytes and 2,784 destination-span
bytes, including graph-build flags/names, output padding and self-overlap. The
catalogue/provenance pins both original reports and the lossless packer. The
795-source checkpoint later passed both native debug cohorts and all 108 public
observations per host, with exact 795-name PE/ELF export sets. The next section
keeps those results bound to their actual source and artifacts.

### Relative-position, triangular-solve and Lightning constructors

Four public functions reuse maintained scalar kernels: `ggml_add_rel_pos`,
`ggml_add_rel_pos_inplace`, `ggml_solve_tri` and `ggml_lightning_indexer`.
Construction preserves source assertions, source slots, raw inplace words,
view ownership and deferred score/key dtype checks without reading payloads.
Typed reverse metadata covers all three operation IDs. Empty results skip the
kernel lowerers after common descriptor registration.

Nonempty relative-position output is contiguous; inplace output must alias the
complete score tensor and remain disjoint from both bias inputs. Triangular
solve admits only left/lower/non-unit solves, flat distinct matrices and aligned
batch strides. Lightning retains its 29 original key decoders and requires
native innermost input strides and `nb[0] == 4` on output even for one key.
All other output/input aliases reject before numerical evaluation or foreign
writes; admitted solve batch overlap and Lightning destination self-overlap
follow the one-worker source scatter order. Existing IEEE arithmetic, finite
Lightning pre-mask score checks and resource limits are unchanged.
[ATTENTION_AUX.md](ATTENTION_AUX.md) records the complete bounded contract.

Ten FFI tests reuse 639 vision/loss graphs and 1,406 Lightning graph controls.
The latter comprise 1,382 exact accepted outputs and 24 checked nonfinite
pre-score rejections. Fresh public original captures each passed 116
observations: 60 metadata, 56 numerical and nine empty no-allocation computes
within the metadata observations. The two 182,558-byte compact fixtures retain
492 descriptors, 23,686 initial physical bytes, 23,224 final logical bytes and
6,856 destination-span bytes each. Six competing-NaN observations retain
their measured per-host differences. The replay verifies initial inplace
storage, allocation/graph metadata, views, complete logical/physical outputs
and untouched input/guard bytes. The auxiliary checkpoint subsequently passed
411/412 GGML tests, all 116 exact public observations per host and a complete
799-name debug export census; those receipts are retained below.

### Graph ordering, selection and copying

Five public functions add forward ordering/selection, shallow graph copying,
raw node insertion and byte-name lookup. Previously visited dependencies gain
COMPUTE when subsequently selected; ordering and later selections preserve
existing flags. Traversal stages every root, name, flag and table change before
publication. Execution skips inactive nodes and plans only active computation
descriptors and their non-null immediate operands. Raw duplicate nodes remain
ordered execution occurrences, including live inplace writes.

Copies preserve borrowed tensor/gradient identities and fixed pointer-table
addresses. Counts and visited-hash capacity must fit; existing disjoint visited
keys persist. The frozen original misuses the already-visited hash sentinel as
a use-count index, so Rust rejects self-copy and visited-set intersections
before mutation. Safe repeated copies require a cleared or disjoint destination.
Missing name lookup returns null; successful calls preserve an earlier error
until the caller explicitly clears it.

The context compute wrapper reproduces the source's repeated 32-byte empty
work-buffer objects only for the explicit zero-workspace operation/type set in
[GRAPH_CONTROL.md](GRAPH_CONTROL.md). Its classification includes inactive
nodes. Full original workspace planning for quantized, matrix/tiled, flash,
convolution and other operations remains open; their existing numerical paths
are preserved. Direct backend ownership is separate.

Both scalar originals passed the same 56 observations: 27 forward cases through
each of context and direct-backend execution, plus two gradient-copy relation
cases. One lossless 463,068-byte fixture retains all 214 snapshots, 1,762 tensor
descriptors, 260 graph snapshots and 26,912 physical payload bytes. Nine tests
on the measured hosts include complete exact replay, atomic rejection, borrowed
plan stability, inactive storage, repeated context objects and arena exhaustion
before output writes. No original bytes or tolerances were changed.

### Typed addition, timestep embedding and matrix hints

Four definitions implement `ggml_add_cast`, `ggml_timestep_embedding`,
`ggml_mul_mat_set_prec` and `ggml_mul_mat_set_hint`. Metadata construction and
setter mutation remain separate from nonempty numerical admission.

Typed ADD supports the frozen six F16/BF16 scalar combinations, equal-shaped
F32 addends for the admitted packed sources, and the real CPU destination
encoders. It decodes through maintained codecs, performs the existing F32 ADD
and encodes once. I32 conversion requires finite in-range values; null-encoder
raw-copy paths do not establish safe packed-output support. Existing F32 ADD
remains on its ordinary path.

Timestep construction retains signed dimension/period words. Its helper reads
the first flat F32 source prefix, preserves signed-period IEEE behavior and the
odd +0 tail, and performs no source read for dimension one. The existing typed
Rust operation retains its positive-period/vector contract while sharing the
arithmetic. No-allocation construction can preserve a negative dimension and
wrapped strides where the source's signed count remains defined; checked
execution rejects negative extents before payload access. Empty outputs skip
numerical restrictions after common admission.

The matrix setters change exactly one raw word. Ordinary CPU multiplication
ignores precision words and hints other than 1; hint 1 runs an actual normalized
Walsh-Hadamard transform with source butterfly order. F32/F16 RHS rows use flat
prefixes and aligned active outer strides. The helper ignores left values, but
common storage admission still requires nonempty left storage. Backward
construction rejects the hint instead of supplying an ordinary matrix gradient.
The helper selects existing NaN payloads by the exact scalar provider's operand
order: the sum prefers the RHS except for GNU F16, and the difference prefers
the LHS. Finite arithmetic stays unchanged. The F32 IEEE control is captured;
the F16 distinction is separately bound to pinned provider instructions.

[TYPED_AUXILIARY.md](TYPED_AUXILIARY.md) records exact types, single-rounding,
row-scatter, live-alias, rollback and checked temporary-work limits. Fifteen
tests include independent original capture replay: 289 observations per scalar
host (170 metadata and 119 numerical, with six empty metadata computes).
Each 847,805-byte profile retains 837 descriptors, 168 setter records, 255,204
initial physical bytes, 251,344 logical outputs and 79,688 destination-span
bytes. Ten timestep cases keep distinct original math-library words; matching
MSVC/GNU fixtures remain separate.

### Current-source qualification

#### Quantization/rerank debug checkpoint — 18 November 2026

The current 812-definition source passed focused debug qualification on
x86_64 MSVC and GNU. Both hosts passed strict Clippy, the selected tests below,
and fresh FFI/server builds. Every focused-build, public-replay and export-census
owner binds the same 2,444-entry selected source map (301,800 bytes), SHA-256
`fe943331f20f3e13bb82ec883a3ff91d75549d3bc0a0205eac0c953f0d7760b8`, on parent commit
`27072430035a57d207bb0d1813b414a38adf1c73` with the 50 reviewed product paths.
The six subsequent documentation/ledger edits do not change that selected map.

| Current debug test scope | MSVC | GNU |
| --- | ---: | ---: |
| Quant library and integration tests | 71 passed | 71 passed |
| Complete FFI library suite | 577 passed, 2 ignored | 576 passed, 2 ignored |
| Inference template tests | 5 passed | 5 passed |
| Server library tests | 33 passed | 33 passed |
| Rerank HTTP/runtime/original-fixture tests | 12 passed (9 + 2 + 1) | 12 passed (9 + 2 + 1) |
| Distinct test totals | 698 passed, 2 ignored | 697 passed, 2 ignored |
| Exact quantization public observations | 119 (95 + 24) | 119 (95 + 24) |
| Exact importance-matrix queries | 48 | 48 |
| Complete named debug export set | 812 | 812 |

The two ignored FFI tests retain their external pretrained BGE and Gemma 2B
Q4_K_M prerequisites. They are not new passes. The separate MSVC GGUF scalar
filter selected zero tests and contributes no count; the shared native scalar
formatter corpus ran within the FFI suite. This batch contains no new standalone
tensor-library run. The earlier eight-test tensor results belong to the dated
808-definition checkpoint below.

The rerank original-fixture test within the 12-test group matched all 142
retained observations per profile (135 HTTP and seven tokenizer observations).
This is the qualified bounded BERT route/template/coercion domain described in
[RERANKING.md](../../docs/RERANKING.md). The separate 14-model metadata/glue
supplement remains pending. Empty token sequences receive a controlled Rust
error; parity with the original aborting boundary is not claimed. Full server
protocols and broader ranking/scheduling/model domains remain open.

The unchanged quantization callers executed 95 lifecycle/chunk observations
plus 24 IQ1 tie observations and 48 importance queries against each rebuilt
library. Complete observations matched the corresponding pinned original
profile. Actual function-address providers and loaded-module witnesses identify
the same Rust libraries; the public Rust replays loaded no original llama/GGML
implementation. The 32 CRT sort controls per original profile are ordinary
fixture coverage, not additional public Rust observations.

The new census used the unchanged AST-extracted retained PE reader and pinned
GNU `nm -D --defined-only`, retained its complete streams, and rejected any
missing or unexpected name. Both full named-export sets equal the 812 source
definitions: 255 frozen llama, 492 GGML, 61 GGUF and four diagnostics. The frozen
header intersection is 807/1,027 (220 absent); the original CPU-provider
intersection is 808/953 (145 absent). The PE scope is named exports only;
ordinal-only exports, duplicate name-table entries and forwarders were not
certified by that retained reader. This is a newly pinned measurement; it does
not supply missing procedure provenance for older census records.

| Current debug artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| MSVC `llama_ffi.dll` | 11,295,232 | `39be270beb1e874eebcab3f2a02a011baf96a077b5aead9cddf1bfecfdfcfb45` |
| GNU `libllama_ffi.so` | 19,112,848 | `8a11b38a0df2164a7797195fc86cd599c4039da51aceab3f72dcaf2f7b1747b6` |

The MSVC owner/result files are retained beneath
`rust-llama-reference/resume-20261118/msvc`; GNU owner/result files are beneath
`/home/tdamre/rust-llama-resume-20261118`. Source and root-review receipts are
under `rust-llama-reference/resume-20261118-1345`. All owned process sets closed
naturally. Root reviews rehashed the complete input/log records and confirmed
unchanged selected source.

| Qualification record | Bytes | SHA-256 |
| --- | ---: | --- |
| `QUANT-RERANK-FORMATTED-SOURCE-V1.json` | 301,800 | `fe943331f20f3e13bb82ec883a3ff91d75549d3bc0a0205eac0c953f0d7760b8` |
| `resume1345-quant-rerank-focused-msvc-v1-report.json` | 56,242 | `7344958c3f248ea683929e555dfb89f1085e7f05242d1d4b1ebb57c1131643d9` |
| `resume1345-quant-rerank-focused-gnu-v2-report.json` | 23,150 | `c02f0328354252cf1f28a0c9be14fbf7ce00fdd398f6db1281f6996427384768` |
| `QUANT-RERANK-MSVC-FOCUSED-REVIEW-V1.json` | 7,006 | `12597a2037ba0c6ca94675806c16e997dd6ff5e399e072ee8011ad429a4021fb` |
| `QUANT-RERANK-GNU-FOCUSED-REVIEW-V2.json` | 4,688 | `bb5eb340ba50000f5bd12c6a8888e9b129dfc103036abca91ec7b78a0b66abde` |
| `resume1345-quantize-iq1-public-msvc-debug-v1-report.json` | 18,886 | `0d89de10cc3a7f7a21ee092f1500522a30fef90acfc7d16e3102c16785eb69af` |
| `resume1345-quantize-iq1-public-gnu-debug-v1-report.json` | 18,530 | `7bf9e2d1a0b100691d00e55c49ef2050111e23267f27fa3ab33333b362355cda` |
| `QUANT-IQ1-PUBLIC-MSVC-REVIEW-V1.json` | 6,294 | `a563de33a907a49456ca1fddd78dcaa717f10afef26d1bcbcf46f99af396938e` |
| `QUANT-IQ1-PUBLIC-GNU-REVIEW-V1.json` | 5,168 | `94b0616fa35f339a5c5d5a7bf984335ff9cb90de8c3e7b73b73229ef790af1cc` |
| `resume1345-quant-rerank-debug-export-census-v1.json` | 205,232 | `c9c752dc562795efe4e3eb444dde499a77ab8b029edca0825640888756d9bd75` |
| `resume1345-quant-rerank-debug-export-census-v1-owner-report.json` | 19,041 | `9f3d9490e123d9cce6e3511f7752b16d02ad05aadf931ad7acc164c55fc1a435` |
| `QUANT-RERANK-EXPORT-CENSUS-REVIEW-V1.json` | 3,243 | `73879766d89d72798b3365814a955a87eab10d4260d766460e3e8cd532641d1b` |

The public comparison result identities are:

| Qualification record | Bytes | SHA-256 |
| --- | ---: | --- |
| `resume1345-quantize-public-msvc-debug-v1.json` | 1,060,043 | `927ff6e20272ecb7066263a9ac6b65f441df1f70a407688db12cd26ced52d656` |
| `resume1345-quantize-public-gnu-debug-v1.json` | 1,059,902 | `d2772674498c250f175d1b138413d1b3bcc844939dd2d119e3b1813ae3c24a17` |
| `resume1345-iq1-ties-public-msvc-debug-v1.json` | 511,872 | `553aa11b87434cfe4476267da8e1683f979e263bd02586417ebc6faca1e6c9a9` |
| `resume1345-iq1-ties-public-gnu-debug-v1.json` | 511,730 | `6501c8fa76915fd21f45771110b0b0a08431f3f5e7f23689d0d35a2ba8e2face` |

Release-profile export/behavior checks, complete clean-HEAD core/workspace
qualification and the retained four-profile consumers remain pending. All 19
admitted model-family scopes remain unchanged. The 76-row release ledger keeps
56 historically validated component rows and 20 open broad full-port gates;
this batch changes evidence cells only, with no status promotion.

#### Earlier 808-definition graph/typed checkpoint — 18 November 2026

The earlier 808-definition source passed the combined debug qualification on
x86-64 MSVC and GNU. Both hosts passed strict Clippy, all FFI library tests,
all tensor library tests, a rebuilt dynamic FFI library, and exact public
comparison with the unchanged matching scalar originals. These results bind
the 2,418-file selected source map (298,780 bytes), SHA-256
`158df4c865a5922f88d37ed4a3183c5940cb2f09585fccce9b745afb8b3ae342`, on parent commit
`35ee76a509aeed4c22d7325408e380f96da1acf7` with the reviewed graph/typed changes.

| 808-checkpoint debug scope | MSVC | GNU |
| --- | ---: | ---: |
| Complete FFI library tests | 563 passed, 2 ignored | 562 passed, 2 ignored |
| Complete tensor library tests | 8 passed | 8 passed |
| Distinct full-library totals | 571 passed, 2 ignored | 570 passed, 2 ignored |
| Additional targeted typed rerun | 15 passed | 15 passed |
| Exact graph-control public observations | 56 | 56 |
| Exact typed public observations | 289 | 289 |
| Defined dynamic API exports | 808 | 808 |

The targeted 15-test rerun is already represented in the complete FFI suite and
is excluded from the distinct totals. All recorded commands and public calls
closed their owned process trees, rechecked their inputs and preserved the same
selected source map. The 808 PE/ELF export sets both equal that checkpoint's source
inventory, with no other defined exports. The intersections are 803 of 1,027
frozen public-header names and 804 of 953 original CPU-provider names.

| 808-checkpoint debug artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| MSVC `llama_ffi.dll` | 11,267,584 | `6f2da76ebef5d9ee7a2186e2f39537d7f8eda69e250371c82d0329e5f4aa2aa5` |
| GNU `libllama_ffi.so` | 19,053,544 | `16d99ce1a40e2295ce53d4157dad026747e1e002e5b5506d123e7dc26e763086` |

The public comparisons and export measurement use those same libraries; no
historical binary is substituted. Exact root-owned evidence is retained under
`rust-llama-reference/resume-20261118-1345`, with the dynamic-export receipt in
`resume-20261118/msvc`:

| Qualification record | Bytes | SHA-256 |
| --- | ---: | --- |
| `GRAPH-TYPED-QUALIFICATION.json` | 24,412 | `da241528dd39e24fcd10c5c2862c9210d307e37e72da3a6661c7b04cfb6cb3aa` |
| `GRAPH-TYPED-FOCUSED-V3-SUMMARY.json` | 6,300 | `dd34427fdcf26152d9359d4abedfbe6ecaf095c6dd914de04fc03954ca06bf52` |
| `GRAPH-TYPED-PUBLIC-DEBUG-V1-SUMMARY.json` | 6,066 | `c77804532d83a2bf78df5e0c2332b0f148f9c9bbf9a70baddb8c756549a4e089` |
| `resume1345-graph-typed-dynamic-exports-v1.json` | 52,152 | `80aecaa2dcba01982f0d3748ca8678146a3c7715fbc858019d05d0f9b94ff85c` |

The final qualification record binds the individual suite/public owner reports,
exact original report identities, source/adoption records and all six failed
owner attempts. Those failed attempts remain failed evidence. There is no
intermediate 804-artifact qualification, no regenerated numerical expectation
and no relaxed acceptance rule. The later documentation-only adoption and
commit receipt bind this qualification without changing the selected source.

This is the measured one-worker debug domain. Full original CPU workspace
planning remains open beyond the explicit zero-workspace set. Release-profile,
complete clean-HEAD core/workspace and retained four-profile consumer checks
remain separate pending work. At that checkpoint, all 19 model-family scopes and all 76 release-gate
statuses remained unchanged; the 20 broad full-port gates stayed open.

#### Earlier 799-definition auxiliary checkpoint

The auxiliary checkpoint at commit
`2776cd509fa760246fd1e335fb2a9f7609c69df9` passed focused debug Clippy,
411 MSVC / 412 GNU GGML tests, rebuilt libraries and all 116 exact public
observations per scalar profile. Its four owner receipts preserve source map
`4f53f8df917534f25d1cf6fa41f8f9947d0c57dede4f3a7f23d267a756ea300f`
(2,276 entries), unchanged source and complete owned process closure.

| Retained 799-checkpoint owner receipt | SHA-256 |
| --- | --- |
| `resume1345-attention-aux-focused-msvc-v2-report.json` | `71bff776a8a46fadad8f356aa201ed7b183b2c9a7b8decd0b9981ceeabce761d` |
| `resume1345-attention-aux-focused-gnu-v2-report.json` | `2c5b181ccbf87494406307b09dbf00ec286c34e8417557c6a32f6abd6bf50f7f` |
| `resume1345-attention-aux-public-msvc-debug-v1-report.json` | `1b021f0b8401a1e34263c19b4f9ddd92b59aeb17f85f7fc2d8f8d90ae883ab24` |
| `resume1345-attention-aux-public-gnu-debug-v1-report.json` | `9f79773fbea4a11b47f3334fd100ec32dd56e945ac21c270b778961bfb85a6aa` |

The measured MSVC library was SHA-256
`955864117cb9137e7933979fb5a96ade31e1138ab2b15f364e88f65b3e94a4d2`;
the GNU library was
`0297129d4a7769252bff76ac87c6e00534bfe7f2fe36e3fa7122b6990b8af07a`.
`resume1345-attention-aux-dynamic-exports-v1.json` is 51,184 bytes at
`72d73fbdd0c3e420272971553154f39b72adda48d64ad66f27461378cd902608`;
both complete 799-name export sets equal that checkpoint's source inventory.
The combined `ATTENTION-AUX-QUALIFICATION.json` record is 10,474 bytes at
`d69740854f60b845dbe9b02c0eb547a4e075757021e0f362407becb51bdadf89`.
These results remain bound to that source and those debug artifacts.

#### Earlier 795-definition OLMo/HC checkpoint

On 18 November 2026, the 795-definition OLMo/HC checkpoint passed seven focused
debug stages on each x86_64 host: offline locked Clippy with warnings denied,
runtime/loader/original-corpus tests, GGML FFI tests and example/library builds.
MSVC passed 506 tests with one ignored, including 401 GGML tests; GNU passed
507 with one ignored, including 402 GGML tests. The same-profile tiny corpora
matched all 188,416 logits from 23 OLMo models and 172,032 logits from 21
Qwen3-MoE models, plus 14,148 expert trace words and 276 expert IDs per host.
These synthetic-model checks do not qualify pretrained models.

Each rebuilt public library also matched all 108 HC constructor observations
from its pinned one-worker scalar original provider: 59 metadata and 49
numerical, including four empty computes in the metadata cases. The four owner
receipts bind the same selected-source map
`29e8d58977a5acf71026bb58ade1dfa3911f785921ad03b4eb49ffee7773414d`
(2,271 entries). Source bytes remained unchanged; all owned Windows jobs had
zero active processes and every GNU process group closed with its leader reaped.

| Retained 795-checkpoint owner receipt | SHA-256 |
|---|---|
| `resume1345-olmo-focused-msvc-v1-report.json` | `1b67d917403b2b022ea1226a2f71deac724a5bd2b0f4df4c128310c745ea8d78` |
| `resume1345-olmo-focused-gnu-v1-report.json` | `d0a0cf6eb134a876d77adf474784721e3ed8399a84c2475a6a12fd48cb604b00` |
| `resume1345-hyperconnection-public-msvc-debug-v1-report.json` | `18b7d1dd9ef134ab1a0b3d18b8d2acf450efa866c4c3107f71328c616f55317d` |
| `resume1345-hyperconnection-public-gnu-debug-v1-report.json` | `b4a0ffdbf4d52c1cb126034beddc5e8bb25c492cffd50e8fa203d7ab48aa5440` |

The inner HC reports are 898,399 bytes on MSVC, SHA-256
`5e831eed4bc4573beb575221c1c0b0c1043fd0221cf70fc730616e621f917c49`,
and 898,349 bytes on GNU, SHA-256
`3d0c5add0720dc426cb7a5524a846eb91c970a69e499b80bc711aae07d7ad9e8`.
The compared MSVC DLL is 11,077,632 bytes, SHA-256
`c19bcb60b4b5caff03204c8debd2e624bdb1efc0e20ff008f8989560f0c7a5d6`;
the GNU shared library is 18,738,976 bytes, SHA-256
`66d5d2dd2e1237b6b33fcbc37f4fa8af9f18dadae478279eb14afa7af1e2b4eb`.
The read-only PE/ELF census found exactly the complete 795-source name set in
both artifacts, with 790 public-header and 791 original-provider overlaps.
`resume1345-olmo-hc-dynamic-exports-v1.json` is 50,931 bytes, SHA-256
`c3ab650c4daccc272247bc3f4acdc18a0412526914d1e5c5691d093aab8cb60b`.
These debug results do not qualify the four later auxiliary definitions,
release artifacts or full behavior across all four required profiles.

#### Earlier recurrent checkpoint

On 18 November 2026, the recurrent slice passed focused native debug qualification
on x86_64 MSVC and GNU. Each run passed offline locked Clippy with warnings denied,
the GGML FFI tests (393 MSVC, 394 GNU), and a rebuilt FFI library. Each public
library then matched all 83 constructor observations from its pinned original
scalar one-worker provider. The selected-source map for all four owner receipts
is `3a7d3603e78b382624ae48633cfee1e3a6e5a8975204465c7ba4755c341fc067`;
source bytes were unchanged and each owned process set closed.

| Retained owner receipt | SHA-256 |
|---|---|
| `resume1345-recurrent-focused-msvc-v2-report.json` | `f4786b11d1bd3364de5052b92031889a8618dadb4b8104a9f43ee127730b7c6b` |
| `resume1345-recurrent-focused-gnu-v2-report.json` | `7dab198959575281bd249f09abcb6122230f0bcc6df988408c587b61fe4379ac` |
| `resume1345-recurrent-public-msvc-debug-v1-report.json` | `e9165229ea0cd0ff682253c48ba3a830df69ffb48fcf52b339325e1727ea9790` |
| `resume1345-recurrent-public-gnu-debug-v1-report.json` | `e3bcb0eadafb018bd3ef1e37a20d2a0c2d55bc353780536cede450ab880b7335` |

The compared debug libraries were MSVC SHA-256
`58ea6f694e2bced6f414acd09325a176be443a0351b8713102d5c549e5b242f3`
and GNU SHA-256
`fa3cb5aac968863aa9237e3034a2b0180ae78af24aba125e8f2aef7b4f1594f7`.
These receipts qualify the stated recurrent domain on those debug artifacts.
A separate read-only census of their PE export directory and ELF dynamic-symbol
table found exactly 791 named exports on each, equal to that recurrent
checkpoint's source name set, with 786 public-header and 787 original-provider
overlaps.
The retained `resume1345-recurrent-dynamic-exports-v1.json` receipt is 50,476 bytes,
SHA-256 `99d54013a90768a43eb8a52b724f4e4cf27fa6ee59f1b636813492214a60b837`.
This establishes the debug symbol census for that 791-name checkpoint.
The later 795-name and 799-name debug checkpoints are recorded above. The
earlier 808-name graph/typed source and current 812-name quantization/rerank
source have separate qualification records and bounded execution domains. Release-artifact export verification and full behavioral qualification
across all four profiles remain separate. Historical component counts retain their original source/binary scope;
test presence and original-only capture success do not transfer qualification
to a later candidate. Public ABI, training, tensor-engine, backend and full-port
release gates remain open.

## Static enum names and mode parsing

`ENUMS.md` covers the four model-file-type, flash-attention and load-mode
descriptive helpers. Returned names are immutable process-lifetime C strings.
Load-mode parsing compares bytes exactly through the first NUL. Invalid names
and null parser inputs produce checked diagnostics. Describing a load mode
does not claim that the execution loader implements it.

## Frozen interface and compatibility checks

The interface comes from `include/llama.h` in the original archive with SHA-256
`2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122`.
Model params, context params and batch use their exact C field order. On tested
Windows x64 their sizes are 80, 176 and 56 bytes, each with alignment 8.
All 69 sizes, alignments and field offsets are checked against the real header
by the external MSVC C++ harness, along with every model and context default
field returned by the original DLL. Enum slots are represented as i32 and bool
slots as u8 internally, allowing validation before interpreting foreign values.

`ABI_LAYOUT.md` documents the inspection extension's index order. No layout or
calling-convention compatibility is claimed for an untested target. Parent
workspace builds additionally check compilation on supported Rust targets.

## Model loading and execution

The accepted execution paths are dense Llama, Gemma-1, Qwen2 and Qwen3 decoding
and BERT encoding, using the validated GGUF loader and tokenizer from
`llama-inference`. Vocabulary-only loading covers the frozen
NONE, SPM, BPE, WordPiece, UGM, RWKV, PLaMo-2, test and PLaMo-3 identifiers.
Admitted architecture metadata is llama, bert, gpt2, gptneox, mpt, falcon,
command-r, refact, starcoder2, qwen2, qwen3, gemma, gemma4, nomic-bert-moe,
baichuan and phi3. The listed families without an admitted execution graph
retain vocabulary-only loading in this C layer; other architecture names fail.
Vocabulary-only loading retains the source's unloaded model-info defaults:
context/embedding/layer dimensions are zero, description is empty and file type
is F32. Attention-head queries return a diagnostic because the native source
aborts when no model layers were loaded. BERT's public architecture routing flags and RoPE enum retain the frozen
header/source values. ENCODER.md records its native context and output contract.

The [Qwen native context contract](../../docs/qwen-native-context.md) covers
independent head geometry, source projection/normalization order, physical KV
cells, batching, state/session bytes and native rejection boundaries. Each
component release profile checks 122 original requests, with 108 exact
executions and 14 explicit rejections. Qwen retains the 2 GiB decoded-weight
cap, one-worker nonflash limit and explicit unsupported model-save behavior.
Cached public Qwen model acceptance remains a separate high-level API result.

Weights use the same validated GGUF loader and its memory budget, numerical
formats and explicit architecture restrictions. File loading automatically
discovers the frozen numbered GGUF shards when primary split.count exceeds one.
Vocabulary-only loading validates every declared shard too. Architecture,
tokenizer and string metadata come only from the primary file; tensor byte and
parameter totals, and guessed file type, cover the complete validated set.
Full model loading consumes those same owned file handles. A primary split.count
of zero, one or absent retains the original single-file interpretation.
Missing siblings, malformed headers, duplicate tensor names, invalid indices or
payload extents fail with a diagnostic. The explicit `llama_model_load_from_splits`
entry point uses the same owned loader with the caller-provided ordered path list.
Both that entry and automatic loading retain paths before foreign progress
callbacks. `llama_split_path` and `llama_split_prefix` preserve the original
byte-string, signed-format and partial-buffer behavior. See SPLITS.md for path
encoding, truncation, ownership and independent regression scope.

Caller-owned binary FILE streams can also load a model or LoRA adapter from the
current position. FILE_POINTER.md records anonymous embedded offsets, retained
handle ownership, close-after-load behavior and the explicit final-cursor
compatibility boundary. CONTEXT_PERFORMANCE.md describes context timing,
reporting synchronization, warmup and runtime feature information.

## Llama decoder configuration

Start with the frozen parameter functions and select CPU model loading. On the
qualified Windows x64/MSVC and Linux x64/GNU CPU profiles, an admitted dense
Llama model now accepts the untouched context defaults:

```c
struct llama_model_params mp = llama_model_default_params();
mp.n_gpu_layers = 0;
mp.load_mode = LLAMA_LOAD_MODE_NONE;
mp.lazy_mode = LLAMA_LAZY_MODE_OFF;

struct llama_context_params cp = llama_context_default_params();
/* F16 K/V, AUTO flash, four generation/batch workers, separate cache. */
```

| Context selection | Accepted execution |
|---|---|
| Untouched context defaults | Source CPU AUTO resolution enables flash; the configured four workers execute. |
| AUTO or ENABLED flash, independent F32/F16 K/V | Source one-chunk, tiled or split-KV dispatch, with unified row maps where selected by the source. Worker counts are independently configurable in 1..=256. |
| DISABLED flash, independent F32/F16 K/V | Source nonflash attention with worker counts 1/1. |
| Other cache types, nonflash multiple workers, unqualified flash target | Checked error; no silent conversion or fallback. |

Model default n_gpu_layers=-1 resolves to CPU because this C ABI registers no
GPU backend. Positive GPU-layer requests fail. Automatic CPU attention dispatch
is backed by the frozen device-support probe and separate native AUTO, ENABLED
and DISABLED captures; a caller's ENABLED request never silently runs nonflash.

The shared safe flash kernel executes actual OS workers. Without an attached
pool, a one-worker configuration executes on the caller and larger configurations
use scoped workers joined before returning. `llama_attach_threadpool` selects
real persistent Rust pools; worker zero remains on the caller, and the remaining
workers are reused. The actual microbatch token count selects generation versus
batch workers. Requested context counts are capped to the selected pool capacity
for execution; getters retain the requested settings. THREADPOOL.md records the
native scheduling, attachment lifetime, exact MSVC/GNU fixtures, default affinity
and priority admission, and explicit OpenMP boundary. Throughput remains a
separate validation requirement.

`llama_numa_init` initializes the frozen process-global NUMA policy before
model execution. [NUMA.md](NUMA.md) describes GNU topology discovery and
graph-time affinity, caller cleanup, the Windows no-op contract, and the
remaining mapped-loading and physical multi-node acceptance boundaries.

Separate and unified caches retain independent F32/F16 key/value storage.
Half storage preserves raw u16 payloads through copies and state/session I/O,
including nonfinite payloads. Numerical writes perform the source F16 rounding.
Nonflash query/probability operands remain F32; the source flash graph casts
physical K/V to F16 even when their resident storage is F32. Complete current-layer
K/V writes precede attention for every native microbatch.

Cache capacity follows the source 256-cell padding. Physical holes, sequence
sharing, queued copies and signed position transforms remain observable.
Unified memory APIs retain their measured 256-ID domain; submitted decode IDs
must additionally be below configured n_seq_max. Invalid IDs preserve both
previous output buffers and serialized state. n_seq_max must fit the default
output-row ceiling, min(n_batch, resolved n_ctx); source-asserting configurations
return a checked initialization error. Batch size remains bounded to 65,536.
A zero n_ctx resolves to the model's training context.

Newly empty sequences may begin at a nonnegative position. Existing sequences
resume after their stored maximum. Within each submitted sequence, positions
may repeat or advance by one, including across internal microbatches. Null
positions compute the next position; null sequence arrays select sequence 0.
Token and embedding inputs remain mutually exclusive. Unified shared-token
input is supported; coupled multi-sequence input in separate mode remains a
checked error.

Logit and embedding rows follow the original output flags and embeddings mode:
when embeddings are enabled, every input row is emitted. Positive indexed
getters use original caller batch positions, even when native sequence splitting
changes execution order; negative indices count backward through emitted rows.
Invalid or unrequested rows return NULL. External embedding input and normalized
hidden output are implemented. Pooling and noncausal decoding are outside this
Llama decoder executor. EXECUTION.md details row maps, workers and resource accounting;
STATE.md documents the raw cache and session contracts.

## Decoder options and remaining gaps

Llama decoder context creation rejects KV types other than F32/F16, nondefault context types,
custom RoPE/YaRN, pooling, noncausal attention, nonflash multiple-worker execution, evaluator
callbacks, unsupported backend sampler stages, shared/MTP contexts, MoE caches, recurrent-state
slots and nondefault output capacity fields. SWA preferences have no effect for the supported non-SWA model.
All boolean and enum inputs are validated.

Model loading rejects device lists, tensor buffer overrides, tensor splitting,
metadata overrides, positive GPU layer counts, mmap/mlock/direct I/O, forced
lazy loading, no-host/no-allocation requests and MTP. CPU capability queries
honestly report the absence of mapped loading, locking, GPU offload and RPC.

The explicit-length tokenization entry point accepts arbitrary bytes, including
invalid UTF-8 and embedded NUL, with the source behavior of each tokenizer family.
Byte pieces and detokenized outputs can contain arbitrary bytes. Input and buffer
element counts remain bounded. Special-token metadata with an out-of-range ID
retains the source default, including UINT32_MAX padding IDs. The frozen
misspelling tokenizer.ggml.seperator_token_id is intentional. BOS/EOS/EOT/FIM,
padding, masks, EOG attributes, newline IDs and insertion flags use the shared
tokenizer's normalized loader results. Ambiguous inferred special spellings
follow the independently measured MSVC/libstdc++ source map order.

The suppression-token pointer/count getter preserves source order and duplicates,
and its count pointer is optional. NONE retains its nominal vocabulary count
and special IDs, returns empty detokenization, and rejects unavailable token
data/pieces/tokenization with a checked diagnostic instead of the native abort.

Dense F32/F16 memory manipulation and frozen state/session formats are implemented
as described in STATE.md. BACKEND_SAMPLING.md adds the bounded CPU context-sampling
prefix/suffix contract. Recurrent native caches, unsupported backend sampler
stages and other encoder architectures remain absent. Context performance
and dense warmup are covered in CONTEXT_PERFORMANCE.md.

`llama_model_save_to_file` supports the fully loaded dense Llama and BERT
models already admitted by this C API. [MODEL_SAVE.md](MODEL_SAVE.md) describes
canonical output, owned weights and atomic publication. The frozen BERT saver
omits the token embedding tensor, so its output cannot reload; Rust preserves
that behavior. Vocabulary-only models and nonempty UGM character maps are
checked save errors that preserve the destination. Saving does not broaden
model-loading admission.
ADAPTERS.md documents the owned LoRA loader and control-vector application.
CHAT.md documents byte-oriented custom/built-in template application and its limits.

## BERT encoder and classifier execution

ENCODER.md defines the separate no-cache native BERT context. Full BERT GGUF
loading now admits token/host-embedding batches, source sequence grouping and
NONE/MEAN/CLS/LAST/RANK pooling. Optional dense/tanh and classifier output
weights execute in Rust, with owned class labels and exact source extraction
semantics. `llama_encode` runs the complete bidirectional batch;
`llama_decode` takes the source no-memory encoding route.

The context reports no memory handle and does not acquire decoder state,
adapter or extended-batch execution through this addition. Source BERT model
routing flags remain unchanged. Native Windows/GNU unordered sequence
membership order is independently captured, including MSVC's copy behavior;
both profiles' tiny C observation corpora and numerical data are persistent
fixtures. The pinned pretrained BGE corpus provides separate trained-model
evidence.

Use the frozen model/context defaults and the CPU model settings above; enable
`embeddings`, select the required pooling mode and timing preference, and set
`n_ubatch` large enough for the complete input. A DISABLED flash context
currently requires worker counts 1/1. AUTO/ENABLED uses the qualified native
CPU flash path. Learned position-table bounds remain distinct from padded
context-query capacities. ENCODER.md documents raw versus pooled pointers,
cancellation, bounded errors, classifier metadata types and resource limits.

## Automatic shard regression

The ordinary model_shard_tests replay uses independent frozen-header C captures
from Windows MSVC and GNU x86_64. Each profile checks 96 auto-load cases:
53 accepted and 43 rejected, including metadata-only first files, subsidiary
metadata conflicts, inferred file types, missing split.count partial totals,
missing siblings and malformed shards. Successful cases check model dimensions,
description, type, byte/parameter totals, vocabulary, token IDs/pieces and
detokenization. Full Llama cases additionally compare 163,840 F32 logit words
exactly, including greedy continuations. Expected values are deduplicated to
16,384 stored words per profile, with the original captures retained separately.
fixtures/ffi/shards-provenance.json records input and capture hashes.

## Explicit split-list and filename regression

SPLITS.md records 104 Windows / 106 GNU fixed caller-list cases, 7,807
byte-oriented filename-helper calls per profile, and four isolated mutation
controls. Expected outputs were captured from the original before Rust
implementation. Ordinary tests and external frozen-header C callers compare
the same independent model, token and raw F32 outputs. Every path is copied
before a callback can mutate caller memory. The existing 16,777,216 foreign-
element ceiling bounds list length; it is not a total path-byte or RSS bound.

## CPU sampling

SAMPLERS.md documents all 20 ordinary CPU sampler constructors, generic/custom
interfaces, owning chains, raw-byte grammar/lazy triggers, vocabulary-derived DRY
breakers, adaptive-p, infill, and actual-context sampling. The sampler ABI has an
independent 36-entry layout check. PERFORMANCE.md covers real sampler-chain
timing/counts, their reset/clone/copy behavior and global logging callbacks.
BACKEND_SAMPLING.md documents the eight context-sampling exports and admitted
CPU prefixes. Unsupported backend sampler stages and llguidance remain unavailable. Source-undefined pending
adaptive clone/copy is rejected with a diagnostic.

## LoRA and control vectors

ADAPTERS.md covers native adapter files, scalar metadata and invocation-token
getters, multiple LoRA scales and post-layer control vectors. Adapters own their
validated GGUF weights. Native context updates retain existing KV state and
preserve the source's first-nonzero duplicate and pointer-map iteration rules.
The independent original MSVC/GNU corpus verifies 44 load cases and 107 execution
scenarios, including F32/F16/BF16 adapters, token and direct-embedding inputs,
scale changes, removal, retained partial control-vector updates and overlapping
adapters. The FILE* loader remains absent.

## Memory, lifetime and error contract

Every non-null foreign pointer must identify a live, aligned allocation of the
declared length. Output buffers must be writable, exclusive and disjoint from
inputs. The caller must provide a NUL terminator for C-string arguments; the
tokenizer's explicit-length input does not require one. Handles must originate
from this library. Use of stale, fabricated or incorrectly sized pointers is
outside the ABI contract; Rust cannot validate foreign allocation boundaries.

Model and context allocations have explicit owners. A context keeps an Arc to
its model weights and vocabulary, so it continues to work after the original
owning model handle is released. `llama_get_model` returns a distinct borrowed
handle; it must not be freed. `llama_model_get_vocab` returns a borrowed pointer.
It stays valid while a model or context owning the shared data remains alive.

Context calls require exclusive access, including getters during decoding.
Independent contexts may run concurrently. Callbacks must be valid, must not
unwind and must not free or reenter their active handle. The training callbacks
described above admit their documented read-only queries while their owners stay
live; they do not admit an overlapping mutation.

The default disjoint-output rule has explicit GGML exceptions in the crate and
function safety contracts: specified row/batch transfers, supported ordered-alias
graph operations, scalar conversion rows and `ggml_unravel_index` coordinates.
Payload writes must remain separate from descriptor and request-array storage.
For conversion rows, nonpositive lengths access neither pointer; positive lengths
require valid aligned caller storage for every source-ordered read and write.
A `GgmlTallocr` value borrows its buffer, and copying the value does not retain
that buffer's ownership.

`llama_batch_init` allocates all arrays, with a trailing NULL sequence pointer.
It returns n_tokens = 0; fields are zero-initialized as a safe extension of the
native uninitialized allocation. Populate the per-token fields before decoding.
Do not replace pointer fields in an owned batch. Free it using the same
library's `llama_batch_free`. A registry retains allocation dimensions and
ownership, so freeing never trusts mutable n_tokens or a sequence sentinel.
A detected duplicate/foreign free sets an error instead of dereferencing it.
`llama_batch_get_one` borrows the caller's token array and must not be freed.

Returned output buffers belong to the context and remain valid until the next
successful decode or context destruction. Failed or cancelled decode batches
publish no KV changes and retain previous output buffers. This implementation
commits the complete batch atomically, including across microbatches.
Decode returns 0 on success, 1 for exhausted logical capacity, 2 when an abort
callback cancels, and -1 for invalid/unsupported input or numerical failure.

The checked `ffi!` wrappers catch Rust panics before the C boundary. Scalar and
row conversion entrypoints implement their direct source contracts separately.
Allocator aborts and invalid foreign memory are not recoverable. Checked
pointer-returning failures return NULL;
count-based tokenizer failures return INT32_MIN, while insufficient capacity
returns the negative required size. String description functions follow snprintf
length/truncation/NUL-termination semantics. No token-piece or detokenization
terminator is appended. Detokenize count-only and insufficient-buffer returns
use the native pre-cleanup byte count; a successful WordPiece call can return
fewer bytes after space cleanup. Insufficient detokenize buffers retain the
complete token pieces that fitted before the first capacity failure.

The Rust extensions are:

- `const char * llama_rust_last_error(void)`: latest error on the current thread;
  valid until that thread's next error or explicit clear.
- `void llama_rust_clear_error(void)`: clears that thread's diagnostic.
- `size_t llama_rust_abi_layout(size_t index)`: sizes/offsets in ABI_LAYOUT.md;
  SIZE_MAX beyond the final index.
- size_t llama_rust_sampler_abi_layout(size_t index): sampler sizes/offsets;
  SIZE_MAX beyond its 36-entry table.

Successful calls do not erase an earlier diagnostic. Void APIs report rejected
changes through this extension.

## Validation and reproduction

Run `cargo test -p llama-ffi`, `cargo test -p llama-ffi --release` and
`cargo clippy -p llama-ffi --all-targets -- -D warnings`.
The unit tests cover panic containment, thread-local diagnostics, checked
buffer conventions, allocation limits, owned token/embedding batch frees,
sampler ownership and cycles, checked history, native tied-sort regressions,
XTC pointer semantics and RNG clone/reset/error behavior.

The native MSVC harness is intentionally outside the product at
`C:/Users/adyba/rust-llama-reference/ffi-oracle`. It includes the untouched frozen
header, dynamically loads both the Rust DLL and the independently built
reference DLL, and runs the committed stories260K oracle fixture.
The exact harness/build/reference/model hashes and command lines are recorded
under `evidence/2026-11-09/ffi`. No native harness or reference object is linked
into the product.

The harness checks exact ABI layout/defaults, every vocabulary text/score/
attribute/control/EOG entry, token pieces, model dimensions/size/parameter count/
description, six trained prompt/greedy cases, contiguous/sparse/negative output
indexing, independent interleaved sequences, mid-batch rollback, abort rollback,
embedding input/output, model ownership after handle release, vocabulary-only
loading and explicit rejection of unsupported settings.

The additional CPU sampler, WordPiece and BPE/FIM C harnesses, source-specific
fixes and exact measurements are documented in SAMPLERS.md and
evidence/2026-11-09/sampler-cpu. The new vocabulary harness checks 1,505,576 entries
across all 14 frozen BPE vocabularies plus the synthetic raw-byte fixture,
5,096 text cases and 2,502 raw-byte cases, including buffer sizes and partial
detokenization writes. Prior sampler evidence remains preserved separately.

The additional native context corpus uses both MSVC and GNU builds of the original
source. Ordinary tests replay all 40 memory cases, 40 sequence-state cases and 96
short-buffer cases against committed synthetic-model fixtures. Session files,
legacy aliases, trailing-file side effects and malformed-state atomicity are
covered. Original raw buffers restore and reserialize bitwise exactly. Generated
Windows state floats/logits were bitwise exact in that initial external cohort;
its GNU report retains the original predeclared bound and initial arithmetic
drift. Subsequent compiler-profile arithmetic, typed-cache and flash cohorts
compare independently captured native outputs bitwise on each qualified host.
Historical expectations and failure logs remain intact. See STATE.md and the
corresponding evidence directories for exact scope and source/build identities.

These checks establish the stated subset on Windows x64 and Linux x64. They do
not close the full ABI, architecture, backend, platform or performance gates.

## Ordinary typed-cache regression

The f16_context_reference_tests module replays independent original MSVC and
GNU tiny-model captures for F32/F32, F16/F16, F16/F32 and F32/F16 storage.
Each profile covers 160 memory scenarios, 160 sequence-state/flag scenarios,
eight session suites and 384 short-buffer cases. It checks 258,048 logit words
and 1,048 state/partial-output buffers (290,328 bytes) exactly, including
physical holes, deferred copies, shifts and restore/reserialize without
evaluation. The original 520 binary artifacts per profile are losslessly
deduplicated with the continuation rows; no Rust output generates expectations.
See fixtures/ffi/f16-context-provenance.json for hashes and reconstruction proof.

The independent F16 cache matmul graph corpus additionally checks 125 original
graphs and 245,154 F32 outputs per platform, including head-offset views, GQA,
strided K caches and 256/512/768-column V products. Trained-model typed-cache
execution remains covered by the external C harness, while this ordinary
state/decode cohort deliberately uses the small deterministic fixture.

## Native microbatch and flash regression

The ordinary native_microbatch_reference_tests replay covers 205 independent
tiny/generated-model configurations per measured profile. It checks 2,398,720
logit words, 588 embedding words, 319 exact serialized states (1,098,603 bytes),
default parameter fields, worker setters, native input/output ordering, all four
K/V storage pairs, duplicate positions, shared sequence membership, physical
holes and shifts. Two additional inputs that assert in the original context
constructor must produce checked initialization errors.

The full external C adapter retains 228 requested configurations per host:
226 compare original return values and bytes, and two compare the documented
checked replacement for the original initialization assertion. Its successful
comparisons cover 2,917,888 logit words and 14,171,045 binary bytes, including
pretrained stories260K. The compact ordinary replay excludes external weights
and deduplicates identical inputs only after comparing the original results.

Both nonflash and enabled-flash state/session suites are replayed for each of
the four K/V storage pairs. Each mode retains the 258,048-logit and 1,048-buffer
tiny-model checks described above. The flash suite independently verifies
untransposed V state, host/device sequence flags, all short-buffer write
boundaries and continuation behavior. Original expected bytes are in
fixtures/ffi/{native-microbatch,flash-context}-provenance.json and their adjacent
reference/data files. No Rust execution generates expected numerical output.

The model-runtime row-map regression separately compares source-5 I32 buffers
and Q/mask geometry. It includes 768 logical columns caused by shared sequence
memberships even though only 261 unique rows are selected. Retained negative
controls show that unique-row padding, omitted row-map memory accounting and
omitted decode-ID bounds are each detected. Qualified flash arithmetic lives in
llama_quant::flash_attention; its own independent graph corpus is documented in
crates/quant/FLASH_ATTENTION.md. NativeContext continues to reject nonfinite
computed results and makes no exceptional-logit parity claim.
