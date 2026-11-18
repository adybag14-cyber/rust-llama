# Public recurrent graph constructors

The FFI crate provides six frozen GGML constructors backed by the maintained
`llama-tensor` recurrent and gated-delta CPU evaluators.

| Public function | Operation | Source roles | Output |
| --- | ---: | --- | --- |
| `ggml_ssm_conv` | 76 | sliding input, convolution weights | F32 channels × tokens × sequences |
| `ggml_ssm_scan` | 77 | state, input, delta, A, B, C, I32 state IDs | Flat F32 scores followed by reverse-ordered state snapshots |
| `ggml_rwkv_wkv6` | 82 | key, value, receptance, time-first, time-decay, state | Flat F32 token scores and final state matrices |
| `ggml_gated_linear_attn` | 83 | key, value, query, gate, state | Flat F32 token scores and final state matrices; raw IEEE query scale preserved |
| `ggml_rwkv_wkv7` | 84 | receptance, decay, key, value, A, B, state | Flat F32 token scores and final state matrices |
| `ggml_gated_delta_net` | 86 | query, key, value, gate, beta, state | F32 attention scores followed by reverse-ordered state snapshots |

## Construction and execution

Construction copies the frozen metadata contract without evaluating a payload.
It preserves source slot order, fresh dense F32 allocation, source views and
parameter bits. Some inputs accepted by original construction are deliberately
rejected by execution when they lack a qualified numerical or address domain.
Examples include non-F32 recurrent inputs, an insufficient WKV6 time-first
prefix, WKV7's constructor-unchecked receptance shape, invalid scan state IDs,
and snapshots beyond the number of tokens. SSM_SCAN checks a positive I32
snapshot count during construction; GDN preserves the original positive-I64
argument's low-word I32 narrowing. Undefined signed arithmetic returns a checked
error.

Empty outputs skip numerical lowering after checked descriptor admission. For
nonempty graphs, all input owners remain live and exclusively accessible until
execution finishes. Output/input payload overlap is rejected before evaluation
or foreign writes; read-only source reuse is allowed. Flat score/state outputs
require contiguous active axes. One-worker SSM convolution honors token and
sequence output strides, and publishes channels in the same order as the source.

The shared numerical limits are documented in
[`llama-tensor/RECURRENT.md`](../tensor/RECURRENT.md) and
[`llama-tensor/CPU_SUPPORT.md`](../tensor/CPU_SUPPORT.md). They include complete
sequence runs, valid selected states, fully written snapshot slots, scalar
address bounds, rejection of competing recurrent NaN payloads, and the finite
GDN arithmetic/allocation domain. The generic graph storage limit still applies.
The separately bounded backend capability-query whitelist is not widened by
these constructors; broader capability, registry and scheduler closure remains
open even though the synchronous public graph route executes this slice.

## Retained comparisons

The original-first constructor corpus contains 83 observations from each pinned
little-endian x86-64 MSVC/GNU scalar CPU provider: 47 metadata and 36 numerical
cases, 612 descriptors and 36,712 captured logical bytes. The two original
profiles have identical observations. The compact fixture and its source,
caller, provider and report pins live in
`tests/fixtures/ggml-recurrent-constructors-{original.bin,provenance.json}` and
are declared in `docs/ggml-recurrent-constructors-fixture-manifest.tsv`.

Ordinary FFI tests replay this corpus and reuse the unchanged 1,394 recurrent
and 331 GDN original/boundary cases from `llama-tensor`. Tests also cover failure
atomicity, alias rejection, empty dispatch and source-defined metadata deferral.
Native candidate execution and compiler/profile receipts must be recorded for
the adopted source. Original capture success and source presence alone do not
claim complete ABI, recurrent model, backend or port coverage.
