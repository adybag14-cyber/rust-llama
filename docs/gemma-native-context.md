# Gemma1 native C contexts

Gemma1 now executes through the Rust `NativeContext` and the frozen C entry points. Its model-specific arithmetic is shared with the high-level Gemma decoder; native execution uses the existing physical F32/F16 cache, microbatch planner, state serializer and CPU attention kernels. The original reference is the frozen ZIP `2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122`.

Gemma2 high-level inference remains available through the separate high-level API. Native Gemma2 contexts require the source's separate base and sliding ISWA stores, capacity rules, update scheduling and state format. This change deliberately returns an unsupported error for that native domain.

## Implemented contract

| Area | Measured Gemma1 behavior |
| --- | --- |
| Inputs and outputs | Token and explicit embedding batches; source input scaling; selected logits; token embeddings; native output order and negative output aliases |
| Projection geometry | MHA, MQA and GQA; query width independent of embedding width; fused/separate QKV and source bias rules |
| Cache layout | All four F32/F16 key/value combinations; unified and separate sequence stores; physical holes, duplicate positions and 256-cell padding |
| Attention | DISABLED, AUTO and ENABLED CPU flash choices on the measured x64 MSVC/GNU profiles; configured flash generation/batch workers |
| Sequence operations | Remove, copy, keep, add and divide positions; deferred key updates with split-half NeoX rotation |
| State | Full and sequence state; extended partial/device snapshots; deprecated size/copy/set entry points; full and sequence session files |
| Errors | First-callback cancellation and invalid token admission with exact observed native return codes and state, plus the Rust transaction guarantee |
| Loading and getters | Gemma1 C admission, compact weight loading, NeoX rope type, geometry, model size/parameter counts and model description |

Nonflash execution retains its existing one-worker requirement. Requests for multiple nonflash workers return the explicit existing error. The corpus preserves the source's wider accepted requests as rejection cases and independently captures matching one-worker requests. Later graph cancellation can retain completed source microbatches; Rust continues to roll back a failed transaction atomically. The exact cancellation claim here is limited to the measured first-callback cases.

The source scales Gemma inputs by `sqrt(embedding_width)` and rotates Q/K with full-head NeoX RoPE. Q is then scaled before its dot products; native attention therefore receives scale 1.0. The shared model view preserves that order. It also keeps query width distinct from hidden width in scratch accounting, projections, attention outputs and flash strides. Pending cache shifts pair the two halves of each Gemma head. Llama's adjacent-pair rotation remains its own branch.

The native executor may retain positions beyond a model's training length under ordinary unscaled RoPE, matching the source's physical context behavior. The high-level `Context` continues to enforce its own configured/training-context boundary. This is an execution compatibility result, not a long-context quality result.

## Resource and unsupported boundaries

Gemma1 C loading uses `Model::load_compact_gemma_from_gguf` with a 2 GiB initial tensor payload cap and a 16 GiB logical F32 weight cap on the measured 64-bit profiles. Both are checked before loading. The initial cap includes packed matrix payload and eagerly decoded vectors/F32 tensors; it is not a whole-process RSS limit. The native context separately enforces its existing cache and owned-work budgets.

Embedding gathers decode a bounded row. Context execution, state saving and state restoration do not request complete decoded matrix caches. Tests verify that retained matrix bytes stay unchanged and that matrices with packed storage remain unmaterialized.

Gemma model-save remains explicitly unsupported. Gemma2 C/ISWA, nonflash multiple workers, GPU execution, custom/scaled RoPE, other unimplemented C options, and independent Gemma adapter conformance remain outside this slice. Existing checks continue to reject those domains instead of claiming compatibility.

## Independent ordinary corpus

`fixtures/ffi/gemma-context/reference.json` contains independent original C results for 75 requests on each native profile. There are 52 successful supported lifecycle/geometry requests, three checked cancellation/input requests, and 20 requests that exercise the retained nonflash multiworker boundary. The source accepts those last 20; Rust explicitly rejects them.

The 18 input models are exact slices of the existing original-writer Gemma corpus in `fixtures/inference/gemma/tiny-inputs.bin`. They cover F32, F16, BF16, Q4_0, Q8_0 and Q4_K matrices, independent head geometry, alternate rotary bases, and fused/separate bias cases. The new fixture references the existing pool instead of duplicating model weights.

Each measured Rust C caller reproduces:

| Compared output | Per native profile |
| --- | ---: |
| Executed requests, including checked errors | 55 |
| State checkpoints | 1,779 |
| Logit F32 words | 462,336 |
| Embedding F32 words | 14,060 |
| Exact binary captures | 2,801 |
| Exact binary bytes | 21,903,595 |
| Explicit nonflash multiworker rejections | 20 |

The supported 52-request subset accounts for 1,768 state checkpoints, 250 snapshots and 123 session files. Four permanent ordinary tests replay the outputs, check compact storage invariants, retain the explicit resource/architecture boundaries, and compare destination-buffer sentinels.

The comparison contract was recorded before capture. The numerical allowance remains `2e-4 + 2e-5 * abs(expected)`; both measured profiles additionally require identical F32 bits, so the observed error is zero. State, session, metadata and operation results compare exactly. Expected outputs come solely from the frozen original C API. The packed fixture deduplicates identical whole binary payloads without changing any bytes.

The first request revision selected two batch workers for nonflash cases, which the pre-existing Rust executor rejects. Those requests and receipts remain preserved. Twenty one-worker requests were added and captured independently; no numerical expectation or tolerance was edited. The original and revised packed binary pools have the same digest because the new original one-worker results match the preserved original values. A high-level test that previously required both Gemma families to reject native contexts was updated to admit Gemma1 and retain the Gemma2 ISWA assertion.

## Public pretrained C acceptance

The optional test uses the same public, ungated Gemma 2B Q4_K_M input as the earlier high-level acceptance:

- Repository: `mradermacher/gemma-2b-GGUF`.
- Immutable revision: `f19bd461ed945ea910fa222b988bbd703750b0bc`.
- File: `gemma-2b.Q4_K_M.gguf`, 1,630,263,104 bytes.
- SHA-256: `d0303d2fb2399cba8a60ed5adf60e65c8380b4131eee3916e2f99e8db762baf8`.

No pretrained weights are committed. Original acquisition receipts, the unchanged model card and license provenance remain in `fixtures/inference/gemma/pretrained-provenance.json`. The Gemma terms, use policy and notice accompany this fixture package.

The fixed request uses the previously captured original tokenization for “Once upon a time” and fixed continuation token IDs. It executes 26 operations and 13 full-vocabulary outputs through native microbatches, a shared-prefix branch, shifted keys, full/sequence/legacy state, full/sequence sessions and token embeddings. The real-model domain is unified F32 KV, nonflash, one worker, requested context 64. Other real-model cache/flash layouts are not claimed by this acceptance.

Both actual frozen-header C callers and the permanent Rust test reproduce, per profile, 3,328,000 logit words, 8,192 embedding words, 26 full state checkpoints, four snapshots and two session files. All 44 binary captures, totaling 22,429,917 bytes, are exact.

| Profile | Caller | Peak resident/working-set bytes | Complete caller or test seconds |
| --- | --- | ---: | ---: |
| MSVC | Original C library | 1,701,740,544 | 19.204 |
| MSVC | Rust C library | 1,775,632,384 | 70.264 |
| GNU | Original C library | 1,700,372,480 | 27.294 |
| GNU | Rust C library | 1,790,574,592 | 75.581 |
| MSVC | Permanent Rust replay test | 1,810,763,776 | 77.554 |
| GNU | Permanent Rust replay test | 1,825,599,488 | 89.483 |

The permanent test also hashes the complete input and fixture files, checks 1,623,920,640 retained matrix bytes against 10,024,689,664 logical decoded bytes, and verifies that the caches remain unmaterialized. Timings include loading and state/output work; the permanent tests also include hashing and fixture comparison. They are not isolated throughput benchmarks.

Every large process ran sequentially after a fresh 4 GiB available host-physical and available-commit check; GNU also required 4 GiB guest physical headroom and a recent host receipt. Actual host availability exceeded 10 GB at these launches. Windows uses `GetProcessMemoryInfo`; GNU uses `/usr/bin/time -v`. No unrelated process was stopped.

## Reproduction and evidence

Run the ordinary native replay and shared graph regression on each measured profile:

~~~text
cargo test --offline --locked -p llama-ffi --lib --release gemma_native_context -- --test-threads=1
cargo test --offline --locked -p llama-inference --test gemma --release -- --test-threads=1
~~~

Set `LLAMA_TEST_GEMMA_MODEL` to the exact pinned file and run the optional test separately:

~~~text
cargo test --offline --locked -p llama-ffi --lib --release pretrained_gemma_2b_native_c_state_and_batch_replay -- --ignored --nocapture --test-threads=1
~~~

The ignored function retains the `pretrained_gemma` prefix for hosted CI exclusion. The test does not download weights.

Both profiles pass all seven ordinary Gemma/Gemma2 tests, all 38 model-runtime unit tests, ten C context tests, the existing 205-case Llama native microbatch replay, and strict Clippy for inference/model-runtime/FFI across all targets. The component evidence is in `evidence/2026-11-14/gemma-native-context`. `docs/gemma-native-context-fixture-manifest.tsv` binds the fixture package and referenced input pool. All reference C/C++ and Python producers remain external; inert source copies in evidence are excluded from product builds.
