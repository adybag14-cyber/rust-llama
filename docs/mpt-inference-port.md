# Native MPT inference

This slice executes the frozen `src/models/mpt.cpp` causal CPU graph through the owned Rust `Model`, `Context`, and high-level inference APIs. It uses the existing native Rust matrix kernels, tokenizer, state store and generation machinery. No original C/C++ implementation or runtime dependency is shipped.

The frozen input is the task archive with SHA-256 `2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122`. Source hashes, independent original executable/library identities, requests, input hashes and output packing are in `fixtures/inference/mpt/provenance.json` and `evidence/2026-11-14/mpt-inference/`.

## Executed graph

The runtime gathers token embeddings and adds the optional learned position table. Every block applies affine LayerNorm with optional bias, fused QKV projection and optional bias, the positive-only QKV clamp, optional whole-row query/key normalization, grouped causal attention with optional ALiBi, output projection, residual addition, affine FFN LayerNorm, GELU, optional activation-scale division, down projection and the second residual. A final affine LayerNorm feeds the tied or separate output matrix.

Optional biases are retained as options. An absent addition is not replaced by adding a fabricated zero vector. Q/K normalization is activated by the presence of the query norm weight; without it the source loads but ignores the optional key norm and Q/K biases. K affine vectors have the source's full embedding width. Applying those full-width vectors to a grouped K row is rejected before execution.

The activation tensor's exact GGUF name is `blk.N.ffn.act.scales`. It divides the post-GELU activation. Negative nonzero scales are allowed; zero scales are rejected before they can produce nonfinite logits. The frozen MPT converter has a separate activation-scale name-remapping failure, documented by the converter port; loading an independently generated GGUF exercises the original executable graph without changing that converter behavior.

Both nonpositive clamp values and nonpositive ALiBi bias values disable their respective operations. Finite positive ALiBi bias selects the original power-of-two/non-power-of-two head slope schedule. Heads and KV heads use checked divisibility and overflow validation. Context is capped at the training context, and learned position rows are checked by the same bound.

## Original Q/K normalization limitation

The frozen original aborts in `ggml_reshape_2d` when an active Q norm reaches multi-token graph reservation: its fused QKV slices are noncontiguous. The retained original MSVC and GNU failure captures show `GGML_ASSERT(ggml_is_contiguous(a))` with `n_ubatch=64`.

The same models execute through the unchanged original with `n_ubatch=1`. Their successful one-token captures independently validate whole-row affine Q/K normalization, bias combinations, query-only normalization, query normalization with grouped KV, and the combined optional graph. Rust strict `Context` executes each token row serially, including within a caller batch, and uses that source-supported mode. This high-level evidence does not establish original multi-token graph support. The later [native C context component](mpt-native-context.md) independently qualifies physical caches and state/session behavior, with single-token/single-sequence reservation for active Q/K normalization.

The original failures and the pre-comparison harness/tensor-name correction are retained. Negative ALiBi was initially classified as invalid from inspection; both original runs proved it executable and disabled, so its admission was corrected before any Rust numerical comparison. No reference values or tolerance limits were changed to obtain agreement.

## Admission and state contract

The loader validates scalar metadata types, required dimensions and norm epsilon, causal attention, head dimensions, the decoded-weight budget and every consumed tensor shape. Nonzero expert-group counts are rejected with the other unsupported expert configurations. The shared original hparams consume this field and forbid groups when no experts exist. Output-embedding width declarations must be absent, zero, or equal to the model width. A different positive override changes the original API's reported width and row stride; strict MPT rejects that contract instead of silently returning a different row size. This does not claim the frozen MPT graph executes every such override correctly. Active norm, bias and scale tensors require F32 storage. Matrix storage variants independently exercised include F32, F16, BF16, Q4_0, Q8_0 and Q4_K. This list describes measured end-to-end storage coverage; it is not a claim that every packed format or backend has a model-level proof.

The runtime owns contiguous F32 K/V state and supports token or explicit embedding input, output selection, caller microbatches, multiple independent strict sequences, fork, truncation, reset, checkpoints and serialized state. Model fingerprints cover dimensions, numerical options, all optional-presence markers and tensor values. Cancellation and malformed batches leave the entire pre-call state intact. The shared state ledger bounds sequence storage, staged transactions and checkpoints; decoded model weights and execution scratch have their separately documented limits.

Noncausal attention, per-layer dimension arrays, nonstandard head dimensions, sliding-window/expert/pooling variants, active non-F32 affine tensors and unconsumed tensors fail explicitly. Native physical caches, multiple sequences and CPU flash/AUTO selection have the later [independent C context contract](mpt-native-context.md); they are not inferred from this strict-context corpus. GPU execution remains unsupported. High-level text generation is supported; the encoder-style pooled embedding API remains unsupported. Strict Context still exposes the final token embeddings captured by the original.

## Independent validation

The committed synthetic input corpus contains 63 original-GGUF-writer models: 48 executable variants and 15 checked admission boundaries. Both original compiler profiles ran all models. Every executable case compares complete prompt and continuation vocabulary rows, final embeddings, tokenizer IDs and piece bytes, detokenized bytes, greedy IDs and generated bytes. Three explicit input embedding rows, including an all-zero row, are also compared.

The original reference builds disable AVX, AVX2, AVX512, native tuning and BLAS. Windows enables SSE4.2 and GNU disables it; exact build-cache and library identities are retained. These are portable CPU profile comparisons, not acceptance of every optimized backend.

The predeclared portable numerical budget is `2e-4 + 2e-5 * abs(reference)`. Measured x86-64 MSVC and GNU tests additionally require exact F32 bits. Expected floats are captured independently from the original and packed losslessly as little-endian F32; byte-identical rows are deduplicated only after hashing and byte equality. Rust never generates expected values.

A pinned Apache-2.0 pretrained checkpoint, `hishab/titulm-mpt-1b-v1.0` at revision `f12166bd26a3097ef84c606b2e79827674d53869`, is separately validated in original F16 and Q8_0 storage. Its source Safetensors identity is `fe658a88df6fccc8157cef995689ab92577f2960ad544c00eefe4ed198529b21`. The payload stays outside the repository; committed requests, reference rows, hashes and licenses identify the exact model. Pretrained replay requires the explicit model environment variables and an 8 GiB decoded-weight budget.

This checkpoint exercises 24 layers, embedding width 2,048, 16 attention heads, a 50,000-token vocabulary, learned positions and affine biases. Its ALiBi, Q/K normalization and QKV clipping are disabled; those optional graph paths have the separate independent synthetic coverage above.

## Final focused and pretrained results

The final candidate passed formatting, Clippy with warnings denied, five focused debug tests, five focused release tests and the two explicitly invoked pretrained release tests on Windows MSVC and Linux GNU. The pretrained payload-dependent tests remain ignored by ordinary test runs; both were explicitly executed here.

| Host | Mode | Corpus | Compared rows | Compared F32 values | Exact F32 bits | Greedy IDs | Max absolute error |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| MSVC | test | 48 executable MPT variants / 15 checked boundaries | 2,829 | 915,148 | 915,148 | 573 | 0.0 |
| MSVC | release | 48 executable MPT variants / 15 checked boundaries | 2,829 | 915,148 | 915,148 | 573 | 0.0 |
| MSVC | pretrained | titulm-mpt-1b-f16 | 60 | 1,849,152 | 1,849,152 | 12 | 0.0 |
| MSVC | pretrained | titulm-mpt-1b-q8_0 | 60 | 1,849,152 | 1,849,152 | 12 | 0.0 |
| GNU | test | 48 executable MPT variants / 15 checked boundaries | 2,829 | 915,148 | 915,148 | 573 | 0.0 |
| GNU | release | 48 executable MPT variants / 15 checked boundaries | 2,829 | 915,148 | 915,148 | 573 | 0.0 |
| GNU | pretrained | titulm-mpt-1b-f16 | 60 | 1,849,152 | 1,849,152 | 12 | 0.0 |
| GNU | pretrained | titulm-mpt-1b-q8_0 | 60 | 1,849,152 | 1,849,152 | 12 | 0.0 |

The synthetic count is the accepted subset of the 63 original input cases: 48 executable variants, six explicitly unsupported variants and nine malformed/source-rejected cases. The packed native captures also retain outputs for source-supported modes outside this strict slice. Compared pretrained rows include all prompt/decode logits, prompt embeddings and original rows reused for direct-embedding/state/fork continuations. Additional checkpoint/truncate equivalence assertions are not inflated into the numerical totals.

The original and Rust replays use one CPU thread, F32 KV, nonflash attention, the fixed three prompts and four-token generation cap. Original build profiles disable AVX/AVX2/AVX512/native tuning/BLAS; these results establish the measured portable profiles. Ordinary matrix kernels are reused without loosening the fixed numerical budgets.

The identical Q8_0 GGUF has different original `Hello` continuations in the two native builds: MSVC produces `[49864, 112, 32550, 49937]`, while GNU produces `[49864, 97, 49940, 15169]`. Rust matches its corresponding independently captured native profile exactly. F16 greedy IDs agree across these two captures. These results do not assert identical quantized output across compiler/CPU profiles.

Replay the ordinary corpus with:

```text
cargo +1.99.1 test --offline --locked -p llama-inference --test mpt -- --nocapture --test-threads=1
cargo +1.99.1 test --offline --locked --release -p llama-inference --test mpt -- --nocapture --test-threads=1
```

Set `LLAMA_TEST_MPT_F16_MODEL` and `LLAMA_TEST_MPT_Q8_0_MODEL` to the exact externally retained GGUFs below, then invoke:

```text
cargo +1.99.1 test --offline --locked --release -p llama-inference --test mpt -- --ignored --nocapture --test-threads=1
```

| Model storage | GGUF bytes | Required SHA-256 |
| --- | ---: | --- |
| F16 | 2,641,861,344 | `236c819d8b3d7eab4a188ba0c5c7ce4ad5a527a541a4042d1bac9c8dfeabe205` |
| Q8_0 | 1,413,399,264 | `91f448e00baace84efafd4cd9fe1b5264c08b4493346510d8ac04e9577325ac9` |

Native Windows payloads are retained in `C:\Users\adyba\rust-llama-reference\mpt-convert-night-20261114\original-pretrained-v1\windows\`; GNU uses the corresponding `/mnt/c/Users/adyba/...` paths. `summary.json` in the evidence directory records the exact final source hashes. Per-host reports retain executable argv, timestamps, exits, raw logs and the measured rows. The earlier optional broad two-package run was interrupted after clean partial progress; it is not claimed as a passed regression. Final merged workspace validation remains parent integration work.

This slice does not close the repository's full-port or complete-family acceptance gates.
