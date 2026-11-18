# OLMo CPU loader and strict Context

This source slice implements the frozen `src/models/olmo.cpp` family through
the Rust GGUF loader and owned CPU `Context`. Registry entry 70 selects
`OlmoDenseF32` and established the eighteenth source-admitted family.
[OLMo2](OLMO2_IMPLEMENTATION.md), entry 71, now has a separate implementation.
Original capture success and source admission are separate from the merged
Rust source's native qualification.

## Source graph and ownership

Each layer applies unweighted standard LayerNorm before attention. It computes
separate or fused Q/K/V projections, applies active biases, clips Q/K/V when
`olmo.attention.clamp_kqv` is positive, and applies normal paired full-head RoPE
to Q and K. Causal attention supports equal query/KV head counts and grouped
query attention. The output projection is added to the layer residual.

The feed-forward block applies another unweighted standard LayerNorm, computes
`SiLU(gate) * up`, projects down, and adds its residual. Control vectors retain
the existing post-block position. The final unweighted norm feeds the output
matrix; absent output weights reuse the token-embedding matrix. There are no
learned norm tensors or feed-forward biases in this frozen OLMo graph.

The shared normalization helper retains the existing affine branch's arithmetic
order. Its new unweighted branch omits the scale-weight multiplication and bias
addition instead of synthesizing affine values. The OLMo unit regression calls
this exact private helper with original input/output words.

The implementation reuses existing matrix, activation, attention, RoPE,
adapter and owned-state primitives. It adds no numerical kernel or product
dependency on the original library. Strict Context owns F32 KV caches,
sequence forks, truncation, checkpoints, cancellation and transactional batch
publication. State allocation and retained-checkpoint budgets are checked by
the same shared admission path as the other strict CPU families. Model identity
includes configuration, stored matrix representations, optional biases and
tied-output selection; ignored partial bias groups still belong to the model.

## Loader boundaries

The loader consumes exact UINT32 dimensions, the required FLOAT32 standard-norm
epsilon, optional FLOAT32 clipping and RoPE base, supported matrix storage, and
the ordinary tokenizer metadata. Query heads, KV heads and feed-forward widths
may be scalars or uniform UINT32 arrays with one element per layer. Omitted KV
heads default to query heads; omitted key/value/rotation widths default to the
full head width. Context length is capped by the caller's requested limit.

Fused QKV weights take precedence. A fused-own bias is used when present;
otherwise separate Q/K/V biases are applied as a group only when all three
exist. The separate-projection route applies each optional bias independently.
Every active bias must have F32 storage. The original's ignored partial fused
bias group can retain supported lower-precision storage and remains owned and
fingerprinted. Unconsumed extra tensors are rejected explicitly.

The checked execution domain requires finite owned weights and configuration,
a strictly positive epsilon, full even head width, equal K/V head widths,
unscaled paired RoPE and causal language-model attention. The source kernel can
accept epsilon zero, but the shared checked runtime deliberately requires
positive epsilon. Nonuniform layer arrays, active low-precision biases,
noncausal or pooled modes, expert routing, extra scale or learned-norm tensors,
unsupported matrix encodings and existing shared resource limits remain
explicit failures. Tiny original captures exercise F32, F16, BF16, Q4_0 and
Q8_0 matrices; other shared-decoder encodings need their own numerical evidence.

Tied-output OLMo models reject both token-embedding and output LoRA targets.
The original tied head retains the embedding tensor's name, whose special
embedding-adapter layout is not established for the ordinary output multiply.
Untied models retain both targets. This restriction is checked before adapter
replacement clears any state; tests retain the original state and reservation
after rejection. Ordinary tied inference remains admitted.

[OLMo2](OLMO2_IMPLEMENTATION.md) has learned Q/K and post-branch RMS
normalization and other distinct source behavior. Its separate implementation
does not route through OLMo. Native
physical `NativeContext`, CUDA, conversion and pretrained OLMo acceptance are
outside this slice. Existing adapter/control interfaces are connected and have
synthetic state and rollback regressions; the tiny original corpus contains no
adapter qualification claim.

## Independent evidence and ordinary regressions

The original-only caller was frozen before execution. The native owner captured
23 common models with one-worker scalar CPU providers on MSVC and GNU, then
rechecked source, inputs, providers and owned-process closure. Models were
generated once with the original writer/quantizers and consumed byte-for-byte
on the second host. The resulting 69 binary assets total 4,188,536 bytes.

Each host contributes 115 original standard-norm rows (3,550 output words),
188,416 full-vocabulary logits and 368 greedy IDs. The ordinary tests select
the matching host capture. Norm output bits must be exact; all logits use the
predeclared `2e-4 + 2e-5 * abs(original)` absolute/relative budget and greedy IDs
must be exact. No adaptive tolerance, regenerated expectation or original
provider rebuild is used. Separate host references are necessary because the
original full-model results and some greedy IDs differ across these profiles.

Twenty ordinary tests are added on the measured hosts: nine runtime integration
tests, two private boundary tests, one exact original-norm test, seven loader
tests and one complete original-model corpus test. They cover geometry/type
admission, bias/clamp ordering, signed zero, default and uniform metadata,
ignored bias ownership, tied output, cache schedules, exact state round trips,
fork/truncate behavior, cancellation, allocation limits, late-failure rollback,
external embeddings, output selection, adapters and control vectors. All 71
files under the corpus directory, including its README and provenance, are
listed in `docs/olmo-fixture-manifest.tsv`.

The corpus and test definitions are retained in source; candidate compilation,
strict Clippy, fixture audit and the actual Rust numerical runs require the
native owner's source-bound receipts. This document closes no broad port,
architecture, backend, platform or release gate.
