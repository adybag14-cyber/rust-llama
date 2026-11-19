# GGUF inference facade

This crate connects checked GGUF loading, native tokenizers and the Rust model runtime. It has no dependency on an original llama/ggml binary and does not invoke a reference executable.

## Selected executable model contracts

The registry admits **29 bounded CPU routes**. This table selects 15 contracts;
it is not the complete registry. The 14 routes not listed in the table are
Gemma, Gemma2, OLMo, OLMo2, Qwen2-MoE, CodeShell, Orion, InternLM2, MiniCPM,
Xverse, Exaone, Granite, Arcee and SmolLM3. MiniCPM and Granite here are their
admitted dense slices. The ten latest routes have the paired synthetic
qualification recorded below and in the
[19 November runtime/CPU evidence](../../evidence/2026-11-19/runtime-cpu/README.md).
Their pretrained models, NativeContext/C ABI execution and device backends
remain outside that qualification.

| GGUF architecture | Tokenizer | Current high-level execution |
| --- | --- | --- |
| `llama` | Llama SentencePiece or native BPE | Dense autoregressive generation and complete per-token logits, standard adjacent-pair RoPE without scaling, F32 KV state. |
| `qwen2` | Native BPE | Dense generation and complete logits, half-pair NeoX RoPE without scaling, separate or fused Q/K/V with source bias rules, F32 KV state. |
| `qwen3` | Native BPE | Dense generation with independent full head width, learned per-head Q/K RMS, full-head NeoX RoPE without scaling, separate or fused Q/K/V and F32 KV state. |
| `qwen3moe` | Native GGUF tokenizer metadata | Uniform-layer top-k mixture-of-experts generation through strict Context, with source router order, normalized selected probabilities, indexed SwiGLU experts and F32 KV state. See the [bounded Qwen3-MoE contract](../../docs/QWEN3_MOE_IMPLEMENTATION.md). |
| `gpt2` | Native GGUF tokenizer metadata | Dense learned-position generation, biased affine LayerNorm and source GELU blocks; see [GPT-2](../../docs/GPT2_IMPLEMENTATION.md). |
| `gptneox` | Native GGUF tokenizer metadata | Dense partial-NeoX-RoPE generation with the original parallel or sequential residual order; see [GPT-NeoX](../../docs/GPTNEOX_IMPLEMENTATION.md). |
| `bloom` | Native BPE | Dense fused-QKV generation with affine input/final LayerNorm and ALiBi attention; see [BLOOM](../../docs/bloom-inference.md). |
| `mpt` | Native GGUF tokenizer metadata | Dense strict causal generation with optional learned positions, ALiBi, fused QKV clamp, Q/K affine normalization, optional biases and grouped KV; F32 state. See [MPT](../../docs/mpt-inference-port.md). |
| `falcon` | Native GGUF tokenizer metadata | Dense generation, shared/separate affine attention/FFN norms, fused QKV, full-head NeoX RoPE without scaling, parallel GELU FFN, tied/untied output and F32 KV state. |
| `starcoder` | Native GGUF tokenizer metadata | Dense learned-position generation with fused biased QKV, affine LayerNorm, sequential biased GELU and tied/untied output. |
| `starcoder2` | Native GGUF tokenizer metadata | Dense full-head NeoX RoPE generation with separate/fused QKV, source bias precedence, affine LayerNorm and sequential biased GELU. |
| `phi2` | Native GGUF tokenizer metadata | Dense affine-LayerNorm generation with partial NeoX RoPE, pre-dot Q scaling, parallel biased GELU and required output bias. |
| `phi3` | Native GGUF tokenizer metadata | Dense RMSNorm generation with pre-dot Q scaling, fused SwiGLU, optional long/short rotary factors and tied/untied output. |
| `bert` | BERT WordPiece | Dense bidirectional encoding, complete token embeddings and none/mean/first/last pooling. |
| `mamba` | Native tokenizer metadata; SPM and BPE independently exercised | Mamba-1 causal convolution and selective recurrence, tied or separate output weights, optional unweighted dt/B/C RMS normalization. |

Mamba-1 loading validates source tensor names and dimensions before constructing its owned recurrent state. Convolution and SSM A tensors require the source CPU kernel's F32 storage. The frozen loader does not load optional dt/B/C normalization weight tensors; its metadata flag selects unweighted normalization. Architectures outside the admitted routes, unsupported tensor arrangements and unimplemented options return explicit errors. The full upstream architecture and runtime contract remains open.

All 29 weight types supported by the frozen scalar CPU dot contract are accepted by the matrix loader. This establishes the available matrix arithmetic, not quality validation for every combination of architecture and quantization. The pretrained corpus exercises F32 and Q4_0 Llama, BPE/Q4_K_M SmolLM2, Q4_K_M Qwen2, Q8_0 Qwen3, F16 GPT-2/GPT-NeoX, F16/Q8_0 BLOOM, F16/Q8_0 Tiny StarCoder, Q4_K_M StarCoder2-3B, F16/Q8_0 Phi-2, Q4_K_M Phi-3 mini, F16 Mamba-1 and F16 BERT. These are CPU arithmetic capabilities; the separate CUDA runtime admits only its documented four matrix formats.

Qwen3 validates independent query/KV widths, per-head Q/K RMS vectors and fused-bias precedence before execution. Active norms and biases require F32 storage in the original CPU graph; ignored partial fused-bias groups retain their original behavior. Its ordinary tests cover automatic and explicit shard sets, state identity and transaction rollback. [Detailed dense Qwen3 contracts](../../docs/QWEN3_IMPLEMENTATION.md) keep VL/Next, scaled/partial RoPE, dimension arrays and rerankers outside that dense slice. The separate [Qwen3-MoE contract](../../docs/QWEN3_MOE_IMPLEMENTATION.md) defines its uniform-layer CPU route and remaining grouped-routing, native-context, CUDA and pretrained qualification work. The separate [Qwen2/Qwen3 native C contract](../../docs/qwen-native-context.md) now admits its measured physical-cache, batching and state/session domain. Its unchanged 2 GiB C weight cap remains distinct from the high-level pretrained tests' explicit 3 GiB budget.

Qwen3-MoE uses the shared checked tensor engine for top-k selection and indexed expert arithmetic, preserving each expert bank's storage type and the original slot accumulation order. Scalar or uniform UINT32 layer metadata is accepted; grouped routing and unsupported extra tensors are checked errors. The decoded-weight limit counts every expert's logical F32 bytes before loading, although compact banks retain their original storage. Its source addition and ordinary regression definitions do not by themselves establish native or pretrained qualification; the [independent comparison procedure](../../docs/QWEN3_MOE_IMPLEMENTATION.md#independent-comparison) records that boundary.

Falcon follows the frozen Falcon graph, including optional second-norm bias and source residual order. Independent synthetic native captures compare 412,024 exact F32 values and 243 greedy IDs per measured profile across 22 executable configurations; fourteen additional cases check explicit rejection boundaries. Pretrained Falcon validation remains open. See the [Falcon contract](../../docs/falcon-inference.md).

StarCoder and StarCoder2 follow their distinct frozen graphs and retain separate state identities. Independent structural captures cover 43 admitted configurations and 29 checked rejection boundaries on both measured CPU profiles. Their learned-position/RoPE rules, required biases, memory boundaries and pretrained inputs are documented in [the StarCoder contract](../../docs/starcoder-inference.md). C-compatible NativeContext and CUDA execution remain separate admission work.

Phi-2 and Phi-3 use distinct frozen CPU graphs and state identities. Their original captures cover 77 executable configurations and 32 checked malformed/unsupported boundaries, including rotary scaling, partial rotary prefixes, source bias precedence and long-factor selection at padded context boundaries. Phi-3 preserves the frozen graph's disabled sliding-window mask. The pinned pretrained tests use an explicit 16 GiB decoded-weight budget, with packed weights and other allocations additional. See [the Phi runtime contract](../../docs/phi-inference.md) for exact tensor admission, source quirks, context transactions and independent references. Native C context and CUDA admission remain separate.

## Loading and memory

`Model::load` uses a 2 GiB decoded F32 weight budget and a requested context of 1,024 tokens, capped to the training context. `Model::load_with_options` lets the caller set those limits. The pinned Qwen2.5-0.5B Q4_K_M model has a separate output matrix and a decoded cache larger than 2 GiB; its comparisons use a 3 GiB weight budget and context 128. The pinned Qwen3-0.6B Q8_0 model needs 2,384,199,680 decoded-weight bytes and also uses an explicit 3 GiB budget; its default-budget rejection is tested.

The single-path APIs automatically discover declared GGUF siblings. The Rust
`Model::load_from_splits` and `load_from_splits_with_options` APIs take explicit
ordered paths; `Model::load_from_gguf` consumes a validated `GgufSet`. Primary
metadata is authoritative, tensor names are globally unique, and each tensor
retains its own file offset and byte order. Limits apply cumulatively across
the set. The decoded-weight allowance covers every tensor before decoding.
Missing or malformed siblings fail transactionally. The [GGUF documentation](../gguf/README.md)
describes filename rules, safe input bounds and the remaining converter/writer work.

Matrices retain decoded F32 values for row access. Supported non-F32 matrices also retain their packed representation so multiplication preserves the original activation conversion and scaling order. The decoded-weight budget does not include packed bytes, activations, KV state, tokenizer data or other allocations. Loading is into host memory and does not use mmap. The separate `llama-cuda-runtime` crate can consume an admitted dense Llama, Qwen2 or Qwen3 model and upload its complete graph's weights, scratch and F32 KV to CUDA; other architectures and placement modes remain open.

The GGUF reader handles little- and big-endian scalar values. F16 and BF16 packed matrix words are converted to the Rust kernel's byte order; F8 requires no word swap. Other big-endian packed arithmetic remains unsupported.

The strict `llama_model_runtime::Context` separately defaults to a 1 GiB `max_state_bytes` budget. Checked reservations cover owned sequence/layer records, KV or recurrent float capacities, planning records, transactional state and retained checkpoints. `checkpoint()` and `ContextCheckpoint::try_clone()` are fallible. Reservations can outlive the context; restoring into another context charges the destination. The budget excludes model weights, execution scratch, returned logits/embeddings, caller buffers and allocator overhead. Serialized output is charged while being constructed, then becomes caller-owned. Native C-compatible `NativeContext` has a distinct resource contract.

## Generation

`generate` creates an independent context and sampler for each call. Its explicit options are a token budget, temperature, u32 seed and stop strings. Temperature zero selects greedy decoding. Output callbacks receive UTF-8 text, with incomplete byte sequences and potential stop-string suffixes withheld across token boundaries.

`generate_with_session` shares that exact sampling and streaming pipeline with a supplied `DecoderSession`, including the native dense Llama/Qwen2/Qwen3 CUDA implementation. The session must use the same model weights, compatible dimensions and an empty initial prefix. CPU sessions initialize their context after validation and zero-limit checks; CUDA sessions report the prefix actually committed if a multi-token evaluation is cancelled. See [the CUDA execution contract](../../docs/CUDA_RUNTIME.md).

`logits_for_tokens` returns every vocabulary logit after each supplied token. It is intended for consumers that require raw logits and for independent conformance comparisons.

`runtime_model()` returns `Result<Arc<llama_model_runtime::Model>>`. It rejects an embedding-only executor. Call `supports_generation()` when selecting a task; successful GGUF loading alone does not imply generation capability.

## Dense BERT embeddings

`embed_tokens(tokens, pooling, cancel)` returns:

- `tokens`: one raw embedding vector per input token.
- `pooled`: no vector for `Pooling::None`, the first or last token for those modes, or the source mean-pooling operation.

`embed(text, pooling_override, cancel)` applies the model's WordPiece tokenizer and insertion rules before encoding. An omitted override uses the GGUF pooling metadata; absent metadata preserves the source default of no pooling. The BGE model in the corpus selects its first/CLS token.

Vectors are **not L2-normalized**. The CLI reports `normalized: false`. Consumers that require cosine-normalized vectors must perform that separate operation.

All tokens in a sequence can attend to all other tokens. Position indices default to their sequence indices, and token types follow the frozen BERT graph's row-zero rule. Requested context limits are checked without truncating the trained position-embedding table. Empty sequences, out-of-range token IDs, excessive context and cancellation return errors.

Classifier/reranker tensors, Nomic/Jina/other BERT-derived architectures, causal BERT variants, MoE and unimplemented graph features are rejected. BERT does not provide autoregressive logits or generation through this facade.

## CLI examples

```sh
cargo run --release --offline --locked -p rust-llama-cli -- generate --model /path/to/llama.gguf --prompt "Once upon a time" --n-predict 32
cargo run --release --offline --locked -p rust-llama-cli -- generate --model /path/to/qwen2.gguf --max-weight-mib 3072 --ctx-size 128 --prompt "Once upon a time" --n-predict 8
cargo run --release --offline --locked -p rust-llama-cli -- embed --model /path/to/bert.gguf --prompt "A sentence to encode." --pooling model
cargo run --release --offline --locked -p rust-llama-cli -- embed --model /path/to/bert.gguf --tokens 101,1037,6251,102 --pooling mean
```

The embedding JSON contains model identity, input token IDs, dimensions, pooling mode, every token vector and the optional pooled vector.

## Independent verification

The frozen source archive is `2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122`. Reference C/C++ builds and pretrained weights remain outside the product repository. Expected values in `fixtures/inference` were captured from that original executable before comparison with Rust.

The 19 November bounded additions use common synthetic models with separate
original captures for each retained host. The
[serial corpus](../../fixtures/inference/serial/README.md) replays 119 models
across CodeShell, Orion, InternLM2, MiniCPM, Xverse, Exaone, Granite, Arcee and
SmolLM3. Per profile it contains 974,848 complete-logit words, 6,900 public
RopeExt helper words and 1,904 greedy IDs. The
[Qwen2-MoE corpus](../../fixtures/inference/qwen2moe/README.md) replays 21 models,
168 expert traces, 172,032 complete-logit words and 336 greedy IDs, consuming
both eight-token schedules and exact EOF.

Both full-model corpora retain the declared
`2e-4 + 2e-5 * abs(reference)` comparison budget and exact greedy IDs.
Serial helper words and finite Qwen2-MoE expert-stage words/selected IDs
match the corresponding host exactly. Gate-dependent Qwen2-MoE NaNs,
including the retained zero-input cases, preserve classification without
comparing payload or sign. These candidate replays passed on the measured
MSVC and GNU profiles; they do not establish pretrained acceptance,
NativeContext/C ABI expansion or device execution. The linked fixture
provenance remains the original capture record, while the
[current qualification receipts](../../evidence/2026-11-19/runtime-cpu/README.md)
bind the later Rust replay and registry activation.

The earlier checks against each matching original profile record:

- Six F32 Llama prompts: 62,976 compared logits and 96 greedy token IDs, bit-identical after preserving source accumulation and attention-row layout.
- Q4_0 Llama: 640,000 unique logits and 16 greedy token IDs, bit-identical with original packed activation arithmetic.
- BPE/Q4_K_M SmolLM2-135M: three prompts, 1,671,168 unique logits and 24 greedy token IDs, bit-identical on the corresponding Windows and GNU profiles.
- F16 Mamba-130M: three prompts, 1,709,520 unique logits and 24 greedy token IDs, bit-identical against both original profiles after matching whole-row SiLU.
- Qwen2.5-0.5B Q4_K_M: three prompts, 5,165,824 unique logits and 24 greedy IDs, bit-identical against each original profile. Twenty-one synthetic variants add 165,888 unique logits and 198 greedy IDs, with metadata, partial-bias and output-bias overflow regressions.
- Qwen3-0.6B Q8_0: three prompts, 5,469,696 unique logits and 24 greedy IDs, bit-identical against each original profile. Dense/split/vector regressions add 294,912 logits and 400 IDs per profile.
- Tiny StarCoder F16 and Q8_0: three prompts per file, 1,041,408 full-logit/prompt-embedding values and 12 greedy IDs each, bit-identical against both original profiles. StarCoder2-3B Q4_K_M adds 1,069,056 values and 12 IDs per profile; its explicit decoded-weight budget is 16 GiB.
- F16 BERT: three prompts, 25 token vectors and nine pooled vectors, totaling 13,056 values, bit-identical after preserving attention, pooling and GNU variance order.
- BERT diagnosis: all 122 captured stages of the first sequence match exactly; a committed independent attention fixture checks 46,080 output values across all 12 layers.

The ordinary shard regression executes 64 model configurations drawn from 90
native admission cases, comparing 464,272 model/embedding values and 590 greedy
IDs per profile. It includes metadata-only first shards and both automatic and
explicit path loading. The two verified x86_64 MSVC/GNU targets require exact
F32 bits; other targets retain the predeclared portability criterion.

The original builds have distinct math profiles: scalar rows on verified MSVC and source SSE2 rows on verified GNU. Captures preserve both profiles; tests choose expected data from target configuration independently of the Rust runtime's arithmetic dispatch. Attention retains masked physical columns and the source's padded row width. A wrong dispatch therefore cannot silently choose a matching wrong expectation.

Portable model tests retain the declared tolerance `2e-4 + 2e-5 * abs(reference)`; exact equality is an observed result for the tested build. This is not a promise about every host math library, instruction set or untested model.

The big-endian BERT regression compares an equivalent independently downloaded encoding with the same little-endian native outputs. The frozen C reader itself rejects that opposite-endian GGUF file, so this check is explicitly a Rust reader capability rather than a claim that the original reader loads it.

Set `LLAMA_TEST_MODEL`, `LLAMA_TEST_Q4_MODEL`, `LLAMA_TEST_BPE_MODEL`, `LLAMA_TEST_MAMBA_MODEL`, `LLAMA_TEST_QWEN2_MODEL`, `LLAMA_TEST_QWEN3_MODEL`, `LLAMA_TEST_BERT_MODEL` and `LLAMA_TEST_BERT_BE_MODEL` to the pinned files, then run:

```sh
cargo test --release --offline --locked -p llama-inference --tests -- --ignored --nocapture
```

The separate StarCoder suite uses `LLAMA_TEST_STARCODER_F16_MODEL`, `LLAMA_TEST_STARCODER_Q8_MODEL` and `LLAMA_TEST_STARCODER2_MODEL`; see its [reproduction command and pinned sources](../../docs/starcoder-inference.md#pretrained-acceptance).

The separate Phi suite uses `LLAMA_TEST_PHI2_F16_MODEL`, `LLAMA_TEST_PHI2_Q8_MODEL` and `LLAMA_TEST_PHI3_MODEL`; run its pretrained cases sequentially as described in [the Phi contract](../../docs/phi-inference.md#running-the-checks).

Each test checks the model's full size and SHA-256 before loading. CI downloads these explicit test inputs and runs the comparisons separately from ordinary offline workspace tests.
