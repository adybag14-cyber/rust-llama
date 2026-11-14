# Gemma and Gemma2 CPU inference

The native Rust decoder implements the dense Gemma and Gemma2 graphs from the frozen source ZIP `2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122`. The reference contracts are `src/models/gemma.cpp`, `src/models/gemma2.cpp`, `src/llama-model.cpp`, `src/llama-graph.cpp`, and the original CPU operators. Product execution lives in `crates/model-runtime/src/gemma.rs` and `crates/inference/src/gemma_loader.rs`; it does not invoke the external reference tools.

## Graph and tensor contract

| Operation | Gemma | Gemma2 |
| --- | --- | --- |
| Input | Token embedding or explicit embedding, multiplied by `sqrt(embedding_width)` | Same |
| Attention input | RMS normalization | Same |
| Q/K/V | Separate or fused projection; optional source bias groups | Same |
| Position encoding | Full-head NeoX RoPE | Same, with optional separate base for sliding layers |
| Attention scaling | Scale each rotated Q element before the dot product by `1 / sqrt(head_dimension)` | Same, except the source's 46-layer model type uses `1 / sqrt(embedding_width / head_count)` |
| Attention mask | Causal | Causal plus standard sliding mask on selected layers |
| Attention scores | Scaled dot products | `soft_cap * tanh(score / soft_cap)` before masking and softmax |
| Attention output | Projection and residual addition | Projection, RMS post normalization, and residual addition |
| FFN | RMS normalization, source GELU gate times up projection, down projection, residual | Same with RMS post normalization before residual |
| Output | RMS normalization and tied token embedding matrix | Same, followed by final-logit soft capping |

The head dimension is independent of embedding width divided by head count. Query width is `head_count * head_dimension`; key/value width is `kv_head_count * head_dimension`. Separate Q/K/V projections apply each available bias independently. Fused QKV prefers its fused bias; otherwise it applies separate biases only when all three exist. A partial separate bias group on a fused projection is consumed but inactive.

Gemma2 postnorm tensors use the literal frozen registry names `blk.N.post_attention_norm.weight` and `blk.N.post_ffw_norm.weight`. Norm weights already include the converter's offset and are used as stored. Active normalization and bias vectors require F32 storage. Matrix loading retains supported packed storage and calls existing Rust matrix kernels. Both model families use tied output weights; an extra output tensor is rejected.

## Sliding windows and loader boundaries

Gemma2 defaults to a 4096-token window, alternating sliding and full attention layers, attention soft cap 50, and final-logit soft cap 30. A scalar sliding pattern of zero selects every layer; positive patterns use the original modulo rule. Array patterns accept BOOL, UINT32, and INT32 elements with a maximum of 512 entries. Missing array entries remain false, and entries beyond the actual layer count are ignored, matching the frozen loader. At least one sliding layer is required by the original Gemma2 graph.

The F32 KV cache retains all positions. Sliding attention masks old entries without compacting their physical indices, preserving native 256-entry softmax padding and accumulation order. This implementation establishes mathematical execution; it does not claim the source's optimized sliding-cache memory use.

The loader checks layer limits, dimensions, head grouping, metadata types, positive RMS epsilon, positive finite soft caps and rotary bases, tensor consumption, and decoded-weight budgets. Supported rotary metadata selects ordinary unscaled full-head NeoX rotation. Explicit errors cover partial or scaled rotation, unequal key/value head widths, per-layer head/FFN arrays, noncausal execution, pooled embedding output, experts, active non-F32 normalization/bias vectors, and extra unimplemented tensors. High-level capacity is capped at the training context.

## Optional compact loading

The ordinary factories keep their eager storage behavior. `Model::load_compact_gemma(path, &options, max_initial_weight_bytes)` explicitly selects compact Gemma/Gemma2 storage. `load_compact_gemma_from_gguf` accepts an already checked GGUF set, including explicit splits. Other architectures return an explicit unsupported error through these factories.

Both budgets are enforced before weights are read. `LoadOptions::max_decoded_weight_bytes` still limits the full logical F32 weight size. The separate initial budget limits retained tensor payload: original packed matrix bytes and decoded vector/F32 weights. One-row matrices are conservatively charged at their F32 size. These are tensor budgets, not whole-process RSS limits; tokenizer data, context/cache state, scratch, object headers, and allocator overhead are additional.

```rust
let model = llama_inference::Model::load_compact_gemma(
    "gemma.gguf",
    &llama_inference::LoadOptions {
        max_decoded_weight_bytes: 16 * 1024 * 1024 * 1024,
        context_length: 512,
    },
    2 * 1024 * 1024 * 1024,
)?;
```

Compact matrices validate every decoded element with at most 256 KiB of scratch. Matrix multiplication calls the existing native packed kernels with unchanged numerical order. Gemma embedding gathers decode only the requested row; its fingerprint streams the same F32 element bytes and packed identity as eager storage. Generation and state operations leave these full decoded caches unmaterialized. Existing eager constructors and other architecture loaders retain their previous behavior.

Explicit `Matrix::values()` and borrowed `row()` access can materialize and retain the full decoded matrix. Use `row_owned()` for a bounded embedding gather or `try_values_with_budget()` for fallible full-cache access with a supplied byte limit. Concurrent full-cache requests share one initialization. A failed full allocation is cached, and packed execution remains available. `owned_bytes()` includes any successfully materialized F32 cache as well as packed payload. Callers must allow the logical decoded budget in addition to retained packed bytes if they choose full-cache access.

The compact acceptance test repeats all 57 executable original variants: 3,591 rows, 1,158,408 bitwise-equal floats, and 684 exact greedy IDs per measured profile. It verifies eager/compact fingerprints, state restore across storage modes, initial and logical decoded budget boundaries, and unchanged compact storage after generation. Together with the original corpus and padding checks, seven Gemma tests compare 8,874 rows, 2,763,504 floats, and 1,377 greedy IDs on each profile. Four additional matrix unit tests cover all admitted native storage formats, nonzero representative weights, nonfinite and malformed inputs, explicit cache budgets, fallible clones, and concurrent cache access. All 38 model-runtime unit tests pass on MSVC and GNU. Evidence for this focused storage change is in `evidence/2026-11-14/gemma-compact`; pretrained memory measurements remain a separate acceptance step.

## Independent fixtures

The original GGUF writer and scalar quantizers create the synthetic inputs. Separate MSVC and GNU captures execute the original C API with one CPU worker, F32 KV, and flash attention disabled. Their expected values are captured independently of Rust and stored losslessly as little-endian F32, with whole-row deduplication. Source, executable, library, input, driver, and output identities are recorded in `fixtures/inference/gemma/provenance.json` and `padding-provenance.json`.

The primary corpus contains 79 requests: 57 executable variants, 13 explicit unsupported domains, and 9 invalid inputs. Variants cover MHA/MQA/GQA, independent head widths, fused/separate projection and bias choices, F32/F16/BF16/Q4_0/Q8_0/Q4_K matrix storage, norm epsilon, alternate rotary bases, scalar and array sliding patterns, soft caps, and the 46-layer attention-scale special case. Each executable case checks tokenization, token piece bytes, detokenization, full prompt and greedy logit rows, intermediate final embeddings, greedy IDs, high-level generated text, and explicit embedding inputs.

Three additional native captures exercise positions through 259 with full attention and sliding windows 3 and 257. These test both sides of the physical 256-column padding boundary and the exact visible-start rule.

Two reference-input corrections remain documented. The initial Gemma2 generator used incorrect postnorm tensor names; its failures were retained and the generator was corrected to the frozen registry names before successful captures. The all-dense Gemma2 variant was reclassified as invalid after both original profiles asserted that a sliding layer is required. No expected numeric values or comparison budgets were changed to admit a Rust result.

## Checks and measured results

Run the ordinary acceptance tests with:

```text
cargo test --offline --locked -p llama-inference --test gemma --release -- --nocapture --test-threads=1
```

The comparison budget is fixed at `2e-4 + 2e-5 * abs(expected)`. On the measured x86-64 MSVC and GNU profiles, tests additionally require bitwise F32 equality. Token IDs and token piece bytes require exact equality on every profile.

Each measured host compares 5,283 rows, 1,605,096 floating-point values, and 693 greedy IDs across the two corpora. Every compared float is bitwise equal, with maximum absolute error zero. Five original ordinary tests also cover capacity/token/resource boundaries, explicit-embedding equivalence, checkpoint restore, sequence fork/truncate, cancellation rollback, model fingerprint identity, and nonfinite-output rollback. The original five tests pass in debug and optimized builds on each measured host.

These fixtures establish the listed dense CPU graph and loader behavior. The synthetic inputs do not establish pretrained model quality. Native C context admission, GPU execution, flash attention, long-context pretrained quality, and independent Gemma adapter conformance remain separate requirements. The model registry describes the executable slices without claiming full-family completion.

Evidence and raw validation receipts are under `evidence/2026-11-14/gemma-inference`. `docs/gemma-inference-fixture-manifest.tsv` binds the committed fixture files by byte length and SHA-256.
