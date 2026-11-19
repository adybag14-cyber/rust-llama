# MPT native C contexts

The native MSVC and GNU debug/release qualification passed 588 selected test executions (296 MSVC and 292 GNU), strict Clippy, and all 760 frozen-header native requests. Every source, fixture, library, caller and owned-process cleanup guard passed. The complete qualified source and fixture bytes were adopted unchanged into the dedicated recovery worktree before evidence publication. The exact qualification, adoption and publication identities are recorded in `mpt-native-context-validation.json`.

This component admits dense MPT model loading and the existing native C decode,
memory, state and session APIs. It adds no symbols. The original C/C++ code,
libraries, caller executables and downloaded models remain outside the product.
The [high-level MPT contract](mpt-inference-port.md) and its pretrained results
remain separate from this native C structural qualification.

## Model and arithmetic contract

The native executor reuses the MPT graph's embedding, QKV projection, normalization,
residual, output projection and feed-forward stages. It preserves fused QKV,
optional learned positions, optional affine biases, grouped KV, positive QKV
clipping, whole-row Q/K normalization, activation scaling and tied/separate output.
Missing optional additions remain absent. Nonpositive ALiBi bias disables ALiBi.

Native attention reads the actual stored physical cache rows. ALiBi distance uses
their stored positions and the query position, including the original positive
zero at zero distance. The source head-slope schedule includes non-power-of-two
head counts. The CPU flash path retains its F16 attention-mask conversion; ON and
AUTO resolution, independent F32/F16 key/value storage and unified/non-unified
cache behavior are exercised by the original request matrix.

MPT has no rotary key transform. Cache copy, position shift and position division
preserve the already stored key bytes, including learned-position contributions.
Pending copies are applied before shifts are cleared. The preexisting rotary
paths for Llama, Gemma-1 and Qwen remain distinct.

The C model loader retains its 2 GiB decoded-weight cap. Native temporary vectors
retain their 32 MiB bound, and all other shared context and cache resource limits
remain in force. These limits are checked before the corresponding allocation or
mutation. This component does not raise the budget for the larger pretrained MPT
models used by the high-level API.

## Reservation and checked boundaries

An active MPT query norm requires both `n_ubatch = 1` and `n_seq_max = 1` in this
native slice. The frozen original reserves a generation graph using one token per
reserved sequence; its fused QKV views reach a noncontiguous reshape assertion
when that reservation exceeds the supported single-token mode. Rust checks this
boundary before cache allocation. Eighteen independent original requests retain
the source reservation outcomes rather than inferring support from a successful
single-sequence decode.

Nonflash execution remains single-worker. Native evaluation callbacks remain a
checked unsupported context option. Original-accepted worker or callback requests
are explicitly classified as Rust boundaries, without relabelling the original
outcome. First-call cancellation and invalid token handling have separate complete
request comparisons.

Malformed or unsupported model variants retain the high-level loader's checked
policy, including active non-F32 affine tensors, unsupported metadata, and zero
activation scales that would produce nonfinite output. The retained original
process failures are not treated as proof of malformed input when their cause is
uncertain. Native MPT model saving remains unsupported; a focused test checks that
this failure preserves an existing destination. MPT LoRA, pooled/reranker output,
GPU execution, arbitrary model variants and pretrained native C inference are not
qualified by this corpus.

## Independent original captures

The frozen source ZIP is SHA-256
`2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122`.
Both unchanged original native profiles captured all 190 requests over 63 small
MPT GGUF models before any Rust implementation change. The models come from the
independently generated high-level MPT source pool; the new requests exercise the
native physical cache and state interfaces through the unchanged frozen-header
caller.

| Original outcome, per profile | Requests |
| --- | ---: |
| Executed | 135 |
| Executed with a decode error | 25 |
| Model rejected | 5 |
| Source assertion | 22 |
| Other source process failure | 3 |
| Total | 190 |

The first original attempt is retained as failed. Its normalized baseline reserved
four sequences and hit the original reshape assertion. The second corpus uses
source-valid single-sequence normalized baselines and retains separate reservation
probes. Its six normalized baseline lifecycles have 41 ordered operations; the
other 42 executable baselines retain their 42-operation lifecycles. Reference
bytes were never produced by the Rust implementation.

The fixed replay scope is narrower than the complete original outcome inventory:

| Rust scope, per library | Requests |
| --- | ---: |
| Exact baseline lifecycle replay | 48 |
| Exact physical-cache/storage replay | 97 |
| Exact cancellation/invalid-token replay | 9 |
| Checked model boundaries | 15 |
| Checked Q/K reservation boundaries | 18 |
| Checked nonflash worker boundary | 1 |
| Checked evaluation-callback boundaries | 2 |
| Total | 190 |

Each library therefore performs 154 complete exact replays and 36 explicit checked
boundaries. The exact comparisons include 1,447 decode steps, 1,217,024 logit
words, 36,020 embedding words and 7,569 binary outputs totaling 56,020,195 bytes.
Those outputs include 4,805 state files with 44,036,599 bytes, 674 snapshots and
333 sessions. Cases cover batch output selection, explicit embeddings, cache
holes and padded physical rows, duplicate positions, shared prefixes, ragged
sequences, copy/remove/keep/shift/divide operations, and full/sequence state and
session roundtrips. Every requested operation and declared output is bound to its
original request, size and hash.

The expected outputs are deduplicated only after complete-byte equality checks.
`fixtures/ffi/mpt-context/reference.json` has SHA-256
`f64e709a723172fab41fc5f9ae5d0fc593653617dde796ff72dbfb84159035e5`.
The separate `data-msvc.bin` and `data-gnu.bin` pools retain the corresponding
native profile, and `fixture-manifest.tsv` pins all three complete files. The
models' exact byte ranges and hashes bind the unchanged
`fixtures/inference/mpt/tiny-inputs.bin` source pool.

## Qualification and evidence

The four native component libraries use fresh MSVC/GNU debug/release targets and
the unchanged original caller. The required native census is 760 requests: 616
exact replays and 144 checked boundaries. Their full export sets remain the
isolated component base's 310 names: 252 frozen llama exports, four diagnostic
extensions, nine GGML CPU helpers and 45 GGUF metadata helpers. Later integration
components have their own larger inventories; this component adds no exports.

All active FFI, high-level MPT integration and model-runtime unit suites run in
both build modes, with exact compiled/ignored/selected test censuses and strict
Clippy. The existing high-level MPT corpus continues to compare 915,148 exact F32
words and 573 greedy IDs per build. The retained first Rust qualification failed
on an old integration assertion that still expected valid native MPT contexts to
be rejected. Its reviewed correction requires successful construction for those
same three fixtures and preserves all subsequent checkpoint, cancellation and
embedding checks. Runtime bytes and independent expectation data were unchanged.

The [qualification evidence](../evidence/2026-11-15/mpt-native/README.md) retains
the original and candidate reports, logs, source/fixture/helper identities, exact
artifact inventories, export records, actual DLL/SO hashes and owned process
cleanup. Native caller and Python capture/qualification sources are inert text
copies. The [validation record](mpt-native-context-validation.json) binds the
accepted qualification and evidence manifest to the committed component inputs.
No proof from an earlier tree is silently transferred to a later changed binary.

The focused Rust replay can be selected with:

```text
cargo +1.99.1 test --offline --locked -p llama-ffi mpt_context_reference_tests -- --nocapture --test-threads=1
cargo +1.99.1 test --offline --locked --release -p llama-ffi mpt_context_reference_tests -- --nocapture --test-threads=1
```

The evidence records the broader qualification actually executed; these focused
commands are a convenient replay of the six component tests. This component does
not close the full-port gates, all native API semantics or pretrained MPT C
acceptance.
