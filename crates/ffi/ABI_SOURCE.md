# Current C ABI source inventory

This document records the reviewed source declaration census of the GGML/optimizer
successor, scheduler lifetime fix, training/backward constructors and complete
RoPE constructor family. It also includes 19 direct CPU backend/device APIs,
two indexed MoE constructors, six forward flash-attention APIs and nine direct
convolution, pooling and resize APIs, plus twelve composite-convolution and
extraction/folding constructors, six recurrent/gated-delta constructors and
four DSV4 hyper-connection constructors, plus four relative-position,
triangular-solve and Lightning Indexer constructors, five graph-control APIs
and four typed numerical/metadata APIs, plus the four quantization cache/chunk
entry points. The earlier 795-definition
checkpoint passed focused MSVC/GNU debug checks and all 108 public HC
observations per host on 18 November 2026. Its measured PE/ELF export sets each
contain exactly 795 names. [The receipts](README.md#current-source-qualification)
pin that source and those binaries. The later auxiliary checkpoint also passed
411/412 GGML tests, 116 public observations per host and exact 799-name debug
export sets. The earlier 808-definition graph/typed checkpoint on 18 November 2026 passed 563/562 MSVC/GNU FFI library tests (two ignored each), eight tensor library tests each, and all 56 graph plus 289 typed public observations per host. Its debug PE/ELF name sets matched that checkpoint's 808 source definitions. The 15 targeted repeats were excluded from its full-library totals. Those source, artifact and receipt identities remain in the [dated qualification](README.md#earlier-808-definition-graphtyped-checkpoint--18-november-2026); they do not add tensor tests or public graph/typed replays to the later quantization/rerank batch.
Symbol presence does not establish full behavioral compatibility.
Existing component evidence remains bound to its own source and binary revisions.

The source defines **812 unique C ABI symbols**: 255 frozen llama functions,
492 GGML names, 61 GGUF names and four Rust diagnostics. The census explicitly
expands the reviewed export macros, including both exports emitted by each GGUF
`scalar_api!` invocation; it excludes test-only modules and finds no duplicate
export definitions. [ffi-abi-source-inventory.tsv](../../docs/ffi-abi-source-inventory.tsv) records
every frozen public-header declaration, every original CPU-provider C symbol and
the source location of every current definition. A `-` source cell means absent.
The source-location column identifies declarations, not a guarantee that all
original configurations are accepted by their implementations.

The 18 November 2026 quantization/rerank debug batch passed 698 MSVC and 697 GNU tests, with two existing external-model prerequisites ignored on each host. The same qualified libraries matched all 119 quantization observations and 48 importance queries per profile. Their complete measured named-export sets contain exactly the 812 current source names. [Current-source qualification](README.md#current-source-qualification) binds the selected source, complete test scopes, public providers and census receipts; release and wider clean-HEAD qualification remain pending.

## Current backend, constructor and quantization source additions

The following 75 definitions extend the previous 737-definition source census.
Their companion test modules do not contribute exported definitions. The existing
frozen-header and original-provider mappings are unchanged.

| Source module | Added definitions | Implemented source scope |
|---|---:|---|
| `src/ggml_backend_execution.rs` | 19 | CPU identity/device queries, conservative capability predicates, synchronous direct/async graph entry points and borrowed graph plans |
| `src/ggml_moe.rs` | 2 | `ggml_add_id` and `ggml_mul_mat_id`, using the existing checked indexed kernels |
| `src/ggml_flash_constructors.rs` | 6 | Forward dense/mapped flash constructors, precision accessors, sparse hint and sink attachment |
| `src/ggml_conv_constructors.rs` | 9 | Transpose/direct/depthwise convolution, one-dimensional pooling and three resize constructors, using unchanged shared tensor kernels |
| `src/ggml_conv_composites.rs` | 12 | Ordinary/depthwise composite convolution graphs, 3D extraction, extraction backward and 1D column folding, using existing numeric loops |
| `src/ggml_recurrent_constructors.rs` | 6 | SSM convolution/scan, RWKV6/7, gated linear attention and gated delta, using existing recurrent kernels |
| `src/ggml_hyperconnection.rs` | 4 | DSV4 combination, weighted/gated preparation and residual postmix, using existing HC kernels |
| `src/ggml_attention_aux.rs` | 4 | Regular/inplace relative-position addition, triangular solve and Lightning Indexer, using existing numerical kernels and key decoders |
| `src/ggml_graph_control.rs` | 5 | Forward order/selection, checked shallow copy, raw nodes and byte-name lookup; source COMPUTE propagation and execution |
| `src/ggml_typed_aux.rs` | 4 | Typed ADD, signed timestep construction and matrix metadata setters, with real CPU conversion and Hadamard execution |
| `src/ggml_quantize.rs` | 4 | Cache initialization/free, importance queries and checked whole-chunk quantization across 29 defined formats |

The direct backend executes one worker and its capability predicates cover a
conservative descriptor-only subset. The indexed and flash constructors retain
the separation between metadata creation and checked execution, including
explicit output-alias restrictions. Nonempty FFI flash cannot use a sink whose
logical span is zero, even when its canonical owner contains backing bytes.
[README.md](README.md#direct-cpu-backend-and-graph-plans) documents these limits.

`ggml_flash_attn_back` remains absent. Its frozen constructor aborts
unconditionally; the forward additions do not establish backward-flash
execution. Existing tensor flash fixture files are reused by the new C-boundary
regressions. Neither fixture reuse nor this declaration update reports a new
compiled/native qualification result or changes a broad release-gate status.

The spatial addition defines nine names already declared by `ggml.h` and
exported by the original `ggml-base.dll`. Construction preserves source
metadata and raw words; nonempty execution retains checked dtype, geometry,
layout, alias and resource limits. Fifteen C-boundary tests include 535 existing
original graph cases with 218,824 exact output bytes. Test presence and fixture
reuse do not establish a passing current native matrix or public replay.
[README.md](README.md#direct-convolution-pooling-and-resize-constructors)
records the admitted execution domain and the independent replay requirement.

The composite addition maps twelve further `ggml.h` / `ggml-base.dll` names.
It preserves actual extraction/MUL_MAT/reshape/permutation/CONT graphs,
intermediate dtypes, view ownership and measured context allocation order.
Twelve test definitions include fresh unchanged-original MSVC/GNU captures:
48 metadata and 44 numerical observations per original profile, 650 descriptor
records and 88,760 logical intermediate/final bytes. Both original profiles
agree exactly. The compact fixture packs those recorded values without
calculating expected outputs; 104 earlier extraction cases add 253,358 bytes.
The source-proven floor-packed 3D and zero-column folding admission changes
leave numeric loops intact. Original-only capture success does not establish
Rust candidate qualification. [README.md](README.md#composite-convolution-and-extraction-constructors)
records the metadata, dtype, layout, empty-output and alias boundaries.

The recurrent addition maps six further `ggml.h` / `ggml-base.dll` names.
Its eleven tests reuse 1,394 recurrent and 331 GDN original/boundary cases and
add 83 public constructor observations per original profile: 47 metadata and
36 numerical cases, 612 descriptors and 36,712 captured logical bytes. On
18 November 2026, focused native debug checks passed on x86_64 MSVC and GNU,
including all eleven tests, and each rebuilt public library matched all 83
original observations exactly. [README.md](README.md#current-source-qualification)
binds those results to the selected source and provider/report identities.
The one-worker scalar domain, checked aliases, layout/snapshot restrictions
and separate backend capability whitelist remain explicit in
[RECURRENT.md](RECURRENT.md). This bounded result does not close full ABI or
recurrent-model/backend qualification.

The HC addition maps four further `ggml.h` / `ggml-base.dll` names. Eight FFI
tests replay 625 retained HC cases: 577 exact accepted graphs and 48 explicit
nonfinite source-success rejections. A separate public original capture passed
108 observations on each scalar host profile, with identical arrays: 59 metadata
(including four empty no-allocation computes) and 49 numerical. The compact fixture retains
415 descriptors, 13,852 logical bytes and 2,784 physical destination bytes.
[HYPERCONNECTION.md](HYPERCONNECTION.md) records raw parameter, graph-build
metadata, aligned self-overlap, input/output alias and finite-value boundaries.
The direct backend capability whitelist is unchanged. Focused MSVC/GNU debug
qualification later passed 401/402 GGML tests, including these eight, and the
public libraries matched all 108 observations per profile. The 795-checkpoint
receipts below retain that bounded source and binary identity.

The auxiliary addition maps four further `ggml.h` / `ggml-base.dll` names.
Ten FFI tests reuse 639 relative-position/solve graphs and 1,406 Lightning
controls, including 24 explicit nonfinite pre-score rejections. Fresh original
MSVC/GNU public captures each passed 116 observations: 60 metadata, 56 numerical
and nine empty no-allocation computes within the metadata cases. Each compact
profile retains 492 descriptors, 23,686 initial physical bytes, 23,224 final
logical bytes and 6,856 destination-span bytes. Six competing-NaN cases preserve
the distinct MSVC/GNU results. [ATTENTION_AUX.md](ATTENTION_AUX.md) states the
canonical inplace alias, destination layout/scatter, empty dispatch, IEEE and
checked kernel boundaries. Its later source-bound native debug tests and all
116 public observations passed per host, with exact 799-name PE/ELF sets; the
receipts remain bound to that auxiliary checkpoint.

### Earlier graph/typed qualification — 18 November 2026

The graph-control addition maps five more `ggml.h` / `ggml-base.dll` names.
Its nine tests include the unchanged 56-observation original corpus, retaining
214 snapshots, 1,762 descriptors, 260 graph snapshots and 26,912 physical bytes.
[GRAPH_CONTROL.md](GRAPH_CONTROL.md) specifies staged visitation/COMPUTE,
active-only payload planning, repeated raw writes, borrowed copy ownership,
the checked original visited-key memory-error exclusion and the bounded
zero-workspace context-object accounting. Full original workspace planning
remains implementation work.

The typed addition maps four more names and adds fifteen measured-host tests.
Both original profiles passed 289 observations: 170 metadata and 119 numerical,
including six empty metadata computes. The separate 847,805-byte fixtures
retain ten timestep math-library differences. [TYPED_AUXILIARY.md](TYPED_AUXILIARY.md)
records actual scalar/packed ADD conversion, signed timestep arithmetic,
Hadamard execution, metadata, alias, layout and scratch bounds.
The earlier 808-definition graph/typed checkpoint on 18 November 2026 passed 563/562 MSVC/GNU FFI library tests (two ignored each), eight tensor library tests each, and all 56 graph plus 289 typed public observations per host. Its debug PE/ELF name sets matched that checkpoint's 808 source definitions. The 15 targeted repeats were excluded from its full-library totals. Those source, artifact and receipt identities remain in the [dated qualification](README.md#earlier-808-definition-graphtyped-checkpoint--18-november-2026); they do not add tensor tests or public graph/typed replays to the later quantization/rerank batch.

### Current quantization lifecycle/chunk qualification

The four quantization entry points map existing `ggml.h` / `ggml-base.dll`
names. Real synchronized cache ownership, immutable in-flight leases, checked
whole-chunk writes and the admitted importance-row behavior are specified in
[GGML_QUANTIZATION.md](GGML_QUANTIZATION.md). The current debug batch passed 71
quant tests per host and all 119 public chunk/lifecycle/IQ1 observations plus
48 importance queries per host. IQ1 chunk sorting retains the qualified host
profiles; standalone quantization behavior is unchanged. These comparisons
preserve the original observations rather than computing expected outputs.
Full optimized CPU/ISA, architecture and release-profile scope remains open.

## Frozen public headers

| Header | Declared functions | Source definitions | Missing definitions | Present in original CPU DLLs |
|---|---:|---:|---:|---:|
| `llama.h` | 255 | 255 | 0 | 255 |
| `ggml.h` | 379 | 352 | 27 | 379 |
| `ggml-backend.h` | 122 | 66 | 56 | 122 |
| `ggml-alloc.h` | 13 | 13 | 0 | 13 |
| `ggml-opt.h` | 37 | 37 | 0 | 37 |
| `ggml-cpu.h` | 65 | 23 | 42 | 64 |
| `gguf.h` | 61 | 61 | 0 | 61 |
| Optional backend headers | 95 | 0 | 95 | 0 |

Across the frozen public headers, **807 of 1,027** distinct names have
source definitions and **220** do not. Optional backend declarations
remain part of the frozen full-port scope even though this CPU reference build
does not export them. `ggml_threadpool_get_n_threads` is declared by `ggml-cpu.h`
but is undefined in the frozen implementation and absent from the original
native CPU libraries; the inventory preserves that distinction.

`ggml_rope_get_truncate` is exported by the original `ggml-base.dll` and defined
in this Rust source, but absent from the frozen public-header declarations. It
is not a Rust-only extension. The four Rust-only diagnostic names remain listed
in COVERAGE.md.

## Actual existing original PE exports

The existing original MSVC providers were inspected read-only, without loading
them or building new libraries. The reader used the pinned `pe_exports` function
from `continue-night-20261114/integration/replay-metadata-libraries-v1.py`
(SHA-256 `eecdf78281b2a9a55c662118552b474a4b000997534cb45f27a0b99e915fe6dc`).
The function was extracted by AST without importing or running its driver.

| Original DLL | All export names | llama_/ggml_/gguf_ names | Present in reviewed Rust source |
|---|---:|---:|---:|
| `llama.dll` | 294 | 255 | 255 |
| `ggml.dll` | 16 | 16 | 0 |
| `ggml-base.dll` | 701 | 618 | 530 |
| `ggml-cpu.dll` | 64 | 64 | 23 |

The union contains **953** C symbol names with these prefixes; **808**
have Rust source definitions and **145** are absent. This union also
includes original internal C exports outside the public headers. Mangled C++
exports are recorded by the raw provider census but are outside the public C
inventory. These original PE observations do not replace current Rust PE/ELF
export checks or independent native behavioral replay.

Original provider pins:

- `llama.dll`: 3,211,264 bytes; SHA-256 `42689f712beaaa3fbcada31b10a05e62730e6ca3e5f7e46a9d741cc5c41f63f3`.
- `ggml.dll`: 62,464 bytes; SHA-256 `d82325253eaa91ee5d252b022c7f39ad9b34249a837656b9288d51d1d81f57b7`.
- `ggml-base.dll`: 718,336 bytes; SHA-256 `601b1ce74fd6ee86b597b2bce5665940f826f7c77a9d7c1e6b71e384aa750756`.
- `ggml-cpu.dll`: 878,592 bytes; SHA-256 `21ff5c920ae9ab639830b3400eb1ce0f3b9ba8e6b607daf14099644f9547199f`.

## Release-gate interpretation

`complete-public-abi` remains `implementing`. All 255 llama names being present
in source does not establish complete llama semantics, full GGML/backend
coverage, hardware execution, training correctness or compatibility across all
architectures and storage domains. No other broad gate changes status from this
inventory update.

`cargo xtask audit` checks source language and dependency ownership.
`cargo xtask fixtures` separately checks fixture integrity. Neither command
expands these FFI macros or inspects native export tables.
`cargo xtask release-check` must continue to fail while mandatory rows remain
open. The native export replay must inspect the actual current debug/release
MSVC and GNU artifacts and preserve the previously qualified symbols.
