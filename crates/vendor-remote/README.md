# llama-vendor-remote

This crate contains partial vendor/remote backend implementations and utilities.
Its RPC 8.0.1 TCP server executes the bounded F32 cohort below through
`llama_tensor::Graph`. The product does not load the original llama/ggml
implementation. The separate reference examples are comparison tools.

## RPC graph domain

Every graph descriptor must have four positive dimensions, canonical contiguous
F32 strides, an owned in-bounds session buffer, and no view source or offset.
Active outputs cannot overlap any different descriptor. Read-only input aliases
remain allowed within the resource limits. Graph nodes execute in their supplied
order; every source ID must exist, and an active source must precede its consumer.
This also validates metadata source edges, so CPY self edges remain excluded.

A listed node executes when its opcode is nonzero and
`GGML_TENSOR_FLAG_COMPUTE` (16) is set. Every active listed node publishes its
result, including disconnected nodes. Inactive nodes leave session bytes
unchanged. All wire opcodes must still be valid enum values before this filter.

The admitted active opcodes are exactly:

| ID | Operation | Additional domain |
| ---: | --- | --- |
| 1 | DUP | Equal source/destination element count; reshape allowed |
| 2 | ADD | Source 0 shape equals output; source 1 repeats by dimension |
| 4 | ADD1 | Source 0 shape equals output; source 1 contains one F32 value |
| 6 | SUB | Same checked repetition rule as ADD |
| 7 | MUL | Same checked repetition rule as ADD |
| 8 | DIV | Same checked repetition rule as ADD; IEEE zero division |
| 9 | SQR | Source/output shapes equal |
| 10 | SQRT | Source/output shapes equal |
| 11 | LOG | Source/output shapes equal |
| 12 | SIN | Source/output shapes equal |
| 13 | COS | Source/output shapes equal |
| 29 | MUL_MAT | GGML shape/batch grouping; default zero precision/hint words |
| 32 | SCALE | Two raw F32 parameter words; all remaining words zero |
| 34 | CPY | Equal source/destination element count; reshape allowed |
| 35 | CONT | Equal source/destination element count; reshape allowed |

Copies preserve raw storage words, including NaNs and signed zeros. SCALE uses
the shared tensor evaluator's IEEE behavior: nonfinite scale/bias words are
accepted, and bias addition is skipped for either sign of zero. The correction
is shared with ordinary tensor execution; see
[`scale_ieee.rs`](../tensor/tests/scale_ieee.rs).

MUL_MAT maps `[K,M,A2,A3]` and `[K,N,B2,B3]` to `[M,N,B2,B3]`, with `B2`
and `B3` divisible by their corresponding A dimensions. Its numerical profile
uses F32 products and F64 scalar accumulation. Host-libm unary results and
non-fused SCALE are part of the profile to qualify; this does not establish all
original SIMD/FMA reduction profiles.

## Payload bounds and publication

`Limits::max_graph_workspace_bytes` defaults to 64 MiB. Admission checks the
conservative payload bound `D + P + max(I, S)` before importing tensor data:

- `D`: sum of every descriptor's byte span, including separate read-only aliases.
- `P`: sum of active listed output spans staged for publication.
- `I`: largest descriptor span, covering import Vec-to-Arc overlap.
- `S`: largest per-operation extra payload from the table below, where A/B/O are
  input/output spans in bytes.

| Kernel | Extra payload S |
| --- | --- |
| DUP / CPY / CONT | `O` |
| SQR / SQRT / LOG / SIN / COS | `2O` |
| SCALE | `A + 2O` |
| ADD / ADD1 / SUB / MUL / DIV | `A + B + 2O` |
| MUL_MAT | `2A + B + 2O` |

This includes decoded inputs, contiguous matmul packing, output encoding and
Vec-to-Arc overlap. Graph clones share Arc payloads. The existing descriptor-sum
limit also remains tied to `max_total_buffer_bytes` (64 MiB by default).
Session buffers, graph/frame metadata, work units and cache metadata have their
own limits. The payload bound is not a process-RSS or allocator-overhead cap.

All descriptor/order/range/workspace checks precede imports. Every computation
and output-byte materialization completes before the first session-buffer write.
Failed graph evaluation therefore publishes no partial outputs.

## Cache and session ownership

The cache stores wire graph descriptors, not imported tensor values. RECOMPUTE
imports current session bytes and reruns the same admission/evaluator path.
Nonzero UIDs enter or replace the cache only after successful computation;
a rejected replacement or failed submission at the count limit leaves the
previous cache intact.
A successful nonzero-UID submission at the 1,024-entry limit clears the old
cache before inserting the new graph. UID zero never inserts or evicts.
The metadata budget defaults to 16 MiB and is checked before computation.

Freeing any buffer invalidates all cached graphs. `serve` clears buffers/cache
on disconnect or protocol failure, so the graph-level rollback guarantee does
not keep a failed network session alive. Unknown handles and unsupported
operations return explicit errors; the wire has no general error reply.

## Verification and remaining scope

Focused native MSVC and GNU checks passed for this integration, including
operation coverage, raw copies, IEEE SCALE, grouped matmul, current-byte replay,
late failures, cache replacement/eviction and workspace rejection. On
2026-11-18, the separate GNU scalar-profile qualification also passed all 29
original/candidate cases with exact allocation-byte comparisons and strict K=3,
K=33 cancellation and 33-element SCALE/FMA canaries. The run checked the actual
original compiler/source profile, live listener/runtime identities, unchanged
source/artifacts and complete owned-process cleanup. This qualifies that recorded
GNU scalar profile; it does not establish four-profile or all-SIMD parity.

The complete RPC/backend gates remain open. Broader operators/dtypes, views and
alias scheduling, backend/scheduler registration, asynchronous resources,
collectives, persistent tensor caching and RDMA remain outside this cohort.
See [`T08-PROGRESS.md`](../../docs/T08-PROGRESS.md) for the wider track and retained
historical reference evidence.
