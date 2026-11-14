# Phi-2 and Phi-3 CPU inference

The native Rust decoder has separate Phi-2 and Phi-3 graphs. Their contracts come from frozen `src/models/phi2.cpp`, `src/models/phi3.cpp`, `src/llama-graph.cpp`, `src/llama-model.cpp`, `src/llama-context.cpp`, and the original CPU operators. The source ZIP SHA-256 is `2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122`. Product code lives in `crates/model-runtime/src/phi.rs`, `phi2.rs`, `phi3.rs`, and `crates/inference/src/phi_loader.rs`; it does not invoke Python or C++.

## Graph and tensor contract

| Operation | Phi-2 | Phi-3 |
| --- | --- | --- |
| Attention normalization | Affine LayerNorm, including bias | RMSNorm |
| Q/K/V | Fused or separate projections with optional source bias groups | Same |
| Position encoding | NeoX pairs in the rotary prefix; remaining elements pass through | Same, with optional global long/short factors |
| Attention scaling | Multiply every rotated Q element by `1 / sqrt(head_width)` before the dot product | Same |
| FFN input | The same normalized input used by attention | RMSNorm of the attention residual |
| FFN operation | Biased up projection, source GELU, biased down projection | Fused up projection: SiLU of its first half times its second half, then down projection |
| Residual addition | `(attention + feed_forward) + original_input` | Attention residual followed by FFN residual |
| Output | Affine LayerNorm and required output weight/bias | RMSNorm and optional output weight; absent weight ties to token embeddings |
| Sliding window | No sliding mask | Frozen source explicitly disables supplied window metadata |

Separate Q/K/V projections apply each optional bias independently. A fused projection prefers its fused bias; otherwise separate biases apply only when all three exist. A partial separate bias group on a fused projection is consumed but inactive.

GGUF matrices use `[input_width, output_width]` dimensions. Fused QKV output has `width + 2 * kv_width` entries. Phi-2 up/down matrices use `feed_forward`; Phi-3's fused up matrix has `2 * feed_forward` output entries. Active normalization and bias vectors require F32. Matrix loading retains packed storage and uses the existing native Rust matrix kernels.

## Rotary metadata and context selection

Both architectures default to base 10000 and full head rotary dimensions. A positive even prefix smaller than the head is supported. Scaling metadata accepts `none`, `linear`, `yarn`, and `longrope`. Modern `rope.scaling.factor` takes precedence over legacy `rope.scale_linear`; zero selects unit frequency scale. `none` forces unit frequency scale. The attention factor and frozen YaRN correction and amplitude operation order are preserved.

Phi-2 does not consume rotary factor tensors; its direct model constructor rejects a supplied factor vector. Phi-3 consumes optional global `rope_factors_short.weight` and `rope_factors_long.weight`. The source chooses the long tensor when its context capacity, rounded up to a multiple of 256, exceeds the original context length. The Rust loader makes the same selection from its requested context. An absent selected tensor means ordinary rotary frequencies. Inactive factors do not affect execution. The high-level API caps capacity at the training context.

The loader validates dimensions, head grouping, required metadata types, positive normalization epsilon, decoded-weight limits, and tensor consumption. Explicit errors cover per-layer head/FFN arrays, noncausal inference, nonstandard key/value widths, experts, pooling, unknown scaling names, extra unimplemented tensors, and active non-F32 norm/bias/factor storage. Two unsafe source domains are rejected: zero rotary dimensions leave an unbound source graph position input; partial rotary factor tensors make the original cache read through the full head width. Odd head widths are outside the admitted rotary domain.

## Independent reference fixtures

`fixtures/inference/phi/provenance.json` binds source, original binaries, synthetic inputs, compiler profiles, and capture drivers. The initial 104 cases were captured and packed before installing the Rust implementation: 72 executable variants, 17 malformed inputs, and 15 explicit unsupported boundaries. Coverage includes MHA/MQA/GQA, fused/separate QKV, optional biases, tied/untied output where allowed, six matrix storage formats, partial rotary prefixes, scaling precedence, YaRN, long/short factors, and disabled sliding window.

`padding-provenance.json` records five additional independent original captures at capacities 255, 256, 257, and 512, with explicit embedding sequences through position 259. These resolve rotary factor selection and attention row padding boundaries. They were captured after the initial implementation using the original executable, without Rust-generated expectations.

`source-fixture-corrections.json` retains two pre-implementation corrections. Zero rotary dimensions were classified as unsupported after the source asserted. The synthetic Phi-3 vocabulary gained the end-of-text control token required by the frozen model-name tokenizer heuristic. Failed inputs and raw runs remain external. Numeric references and budgets were not changed to admit Rust failures.

The pretrained records bind unchanged official inputs:

| Input | Immutable source revision | GGUF SHA-256 |
| --- | --- | --- |
| Microsoft Phi-2, original F16 conversion | `microsoft/phi-2` at `810d367871c1d460086d9f82db8696f2e0a0fcd0` | `403c7b1ce334a5e8f177b75259d6d20269c052fd5d0cf78a9dc9bf0b50c3e2b9` |
| Microsoft Phi-2, original Q8_0 conversion | Same unchanged checkpoint | `d9b00a1f927aa955c991349502a4f118a9b9ef482c4ed7460cc36c8ecc815e2a` |
| Microsoft Phi-3 mini 4K, official Q4_K_M | `microsoft/Phi-3-mini-4k-instruct-gguf` at `a64113399c2f6b8ad3e11c394733a2ddadaa7f33` | `8a83c7fb9049a9b2e92266fa7ad04933bb53aa1e85136b7b30f1b8000ff2edef` |

`pretrained-provenance.json` contains input manifests, original converter records, native captures, license sidecars, and the fixed contract. MSVC and GNU floating-point profiles are independent references; their greedy continuations need not match each other.

## Running the checks

Run structural and transactional checks with:

`cargo test -p llama-inference --test phi --release -- --nocapture --test-threads=1`

Set `LLAMA_TEST_PHI2_F16_MODEL`, `LLAMA_TEST_PHI2_Q8_MODEL`, and `LLAMA_TEST_PHI3_MODEL` to the exact GGUF files, then run the ignored pretrained checks:

`cargo test -p llama-inference --test phi --release pretrained_ -- --ignored --nocapture --test-threads=1`

Each test hashes its input, supplies a 16 GiB decoded-weight budget, and also verifies rejection under the default smaller budget. Packed tensors and decoder state require memory beyond that allowance. Run the pretrained cases sequentially.

x86-64 Windows/MSVC and GNU/Linux require bitwise F32 equality, exact token IDs, and exact piece bytes against the corresponding source profile. Other platforms retain the fixed budget `2e-4 + 2e-5 * abs(expected)` with exact IDs/bytes. Context checks cover checkpoints, fork/truncate, cancellation, explicit embeddings, rotary fingerprints, nonfinite output rollback, memory limits, and token/context boundaries.

These checks establish the listed CPU graph and loader behavior for pinned inputs. Full native C context admission, GPU execution, flash attention, long-context pretrained quality, server concurrency, and independent Phi adapter conformance remain separate requirements.

## Measured pretrained validation

After the separate cached-F16 matrix optimization, the six optimized ignored checks passed on both x86-64 native profiles. MSVC compared 104 rows / 2,995,392 floats / 35 greedy IDs; GNU compared 105 rows / 3,027,456 floats / 36 greedy IDs. Every compared float was bitwise equal and every token ID and piece byte matched. Each profile also repeated all six ordinary Phi tests: 5,341 rows / 1,695,472 bitwise-equal floats / 882 exact greedy IDs. Model files were independently rehashed after validation and all pinned identities were unchanged.

The original Phi-3 native profiles produce different continuations for one prompt, which accounts for the pretrained row and ID count difference. Structural replay identities are linked through the sequential launcher and its immediately reused executable; the structural reports themselves do not independently record source or executable hashes.

| Profile | Input | Total test seconds | Peak resident GiB | Peak private commit GiB |
| --- | --- | ---: | ---: | ---: |
| msvc | phi2-official-f16 | 143.08 | 15.55 | 15.61 |
| msvc | phi2-official-q8_0 | 61.92 | 13.16 | 13.18 |
| msvc | phi3-mini-4k-q4_k_m | 343.64 | 16.48 | 16.54 |
| gnu | phi2-official-f16 | 184.24 | 15.58 | not measured |
| gnu | phi2-official-q8_0 | 79.61 | 13.16 | not measured |
| gnu | phi3-mini-4k-q4_k_m | 276.35 | 16.51 | not measured |

The completed F16 baselines and cached replays compare as follows. Each run matched the same full original rows and IDs for its native profile.

| Profile | Baseline seconds | Cached seconds | Observed elapsed ratio |
| --- | ---: | ---: | ---: |
| msvc | 938.69 | 143.08 | 6.56 |
| gnu | 524.19 | 184.24 | 2.85 |

All six baseline checks also completed before the source transition. No stage was interrupted. The external transition receipt records their successful completion and verifies that all owned model and measurement processes had exited before the cached replay started.

These are complete test runtimes, including full-file hashing, loading, full-row comparisons and a second high-level generation pass. Windows memory uses sampled process peak counters; GNU uses /usr/bin/time -v. Cases ran sequentially on a shared development machine, so the values are planning measurements rather than isolated throughput benchmarks. For these pinned short-context tests, use an optimized build, one large pretrained model active across both hosts, and at least 24 GiB available to its worker; the 16 GiB decoded-weight allowance does not include all process memory. Other models and context sizes require their own budget.

evidence/2026-11-14/phi-inference/pretrained-validation.json binds exact invocations, source and executable identities, raw receipts, completed baseline stages, resource measurements, and unchanged inputs.
