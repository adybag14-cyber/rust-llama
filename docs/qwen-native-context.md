# Qwen2 and Qwen3 native C contexts

Dense causal Qwen2 and Qwen3 models now use the Rust physical-cache executor through `NativeContext` and the frozen C API. The high-level decoders and native contexts share their model-specific graph stages. The original reference remains the frozen llama.cpp ZIP `2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122`.

## Arithmetic and model geometry

| Stage | Qwen2 | Qwen3 |
| --- | --- | --- |
| Input | Token embedding or caller-provided embedding | Token embedding or caller-provided embedding |
| Before attention | Learned RMS normalization, source QKV projection and bias rules | Learned RMS normalization, source QKV projection and bias rules, then learned RMS normalization separately for every Q and K head |
| RoPE | Full-head, split-half NeoX | Full-head, split-half NeoX |
| Attention gain | Apply `1 / sqrt(head_dim)` to attention scores | Apply `1 / sqrt(head_dim)` to attention scores |
| Attention output width | Hidden width | `heads * head_dim`, independently of hidden width |
| Feed-forward | RMS, gate/up projections, source SiLU, element product, down projection and residual | Same ordered stages |
| Output | RMS, tied or separate projection, optional output bias | RMS, tied or separate projection; additional output bias remains unsupported |

The shared stages preserve the existing sequential decoders' operation order, cancellation boundaries and model fingerprints. Gemma's input/Q prescaling remains confined to Gemma. Qwen native attention receives its own score scale rather than inheriting Gemma's scale of one.

Native Q and attention rows, flash strides and scratch accounting use the independent query width. The KV width remains `kv_heads * head_dim`. Pending cache shifts use the corresponding half-head NeoX pairs and the admitted model's rotary base. Qwen2/Qwen3 with partial or scaled RoPE, unequal key/value head widths, noncausal attention, nonuniform dimension arrays, MoE, sliding caches and additional unimplemented tensors remain explicit unsupported domains.

## Context, state and C loading

The measured native contract includes token and explicit embedding batches, selected output order and negative output aliases, all four F32/F16 key/value cache combinations, unified and separate sequence stores, ragged microbatches, shared prefixes, duplicate positions, physical holes and 256-cell padding. AUTO, DISABLED and ENABLED flash choices use the existing CPU attention kernels and configured worker behavior.

Remove, copy, keep, add and divide operations share the physical cache planner. The corpus exercises full and per-sequence state; partial/device state flags; deprecated size/copy/set entry points; full and sequence session files; embeddings; thread changes; invalid token input; and first-callback cancellation. Later source graph cancellation can retain completed microbatches, while Rust retains its transaction rollback guarantee. The exact cancellation comparison here is limited to the measured first-callback cases.

Native physical positions can exceed training length under admitted unscaled RoPE, matching the original C context behavior. The high-level `Context` retains its own configured/training-context limit. This is a cache/API compatibility result, not a long-context quality result.

Nonflash execution keeps its existing one-worker requirement. The two independently captured multiworker requests are retained as explicit Rust rejection cases. Qwen model-save is also explicitly unsupported; the tests verify the error and absence of a destination file.

C loading retains the existing **2 GiB logical decoded-weight limit**. Packed bytes are additional to that existing eager representation; this limit is not a process RSS guarantee. The existing native cache and transaction-work budgets are unchanged. There is no new C export or implicit weight-budget override in this slice.

The loader now rejects active Qwen2 norm/bias tensors with non-F32 storage before allocating decoded weights. Both original native profiles abort on the ten independently captured active-vector probes. Rust reports an unsupported error. Partial fused Q/K/V bias groups that the original graph ignores remain admissible, including their low-precision stored data. This mirrors the already established Qwen3 boundary.

Qwen2 nonzero pooling metadata is also rejected explicitly. Original MEAN and LAST model-metadata controls are retained; the current Rust decoder has no corresponding pooled/reranker execution contract. The guard is checked with a valid one-byte decoded-weight budget to establish that it precedes weight allocation.

## Independent native fixtures

`fixtures/ffi/qwen-context/reference.json` contains 122 original requests on each native profile across 76 model descriptors. Fifty-eight input descriptors reuse the existing Qwen2/Qwen3 independent GGUF fixtures or their packed slices. Fourteen vector-storage probes and four pooling/RoPE metadata controls were generated with the frozen original GGUF writer. Tensor bytes stay unchanged for the metadata controls.

| Request class | Requests per profile | Rust boundary |
| --- | ---: | --- |
| Ordinary lifecycle, precision, geometry, bias, quantization and automatic shards | 96 | Execute |
| First-callback cancellation and invalid token input | 6 | Execute and compare checked native outcomes |
| Nonflash multiple workers | 2 | Explicit rejection |
| Vector-storage controls and ignored partial fused biases | 4 | Execute |
| Active low-precision Qwen2 vectors | 10 | Explicit rejection; original abort retained |
| Nondefault Qwen2/Qwen3 rotary bases | 2 | Execute |
| Qwen2 pooled model metadata | 2 | Explicit rejection |

The 108 executed requests per profile cover 1,074 decode steps, 901,120 logit words, 20,760 embedding words, 3,614 state checkpoints, 508 snapshot files and 252 session files. Their 5,686 binary captures contain 29,679,994 bytes. Separate permanent admission checks retain eleven existing Qwen3 malformed or unsupported geometry fixtures.

The numerical budgets were fixed before evaluating Rust: Qwen2 uses `2e-6 + 2e-6 * abs(expected)`; Qwen3 uses `2e-4 + 2e-5 * abs(expected)`. The measured native-profile requirement is additionally exact F32 words, state/session bytes, metadata and operation results. Profiles retain their own native expectations.

The original 118-case package remains preserved externally. Adding four metadata controls seeds the existing binary pools and proves that all prior model/case/capture/count records and binary/input prefixes remain identical. Expected values and tolerances were not changed. Every original ordinary/vector capture completed before the graph/admission edits; the pooling/RoPE captures completed before the pooling guard was added.

| Permanent fixture | Bytes | SHA-256 |
| --- | ---: | --- |
| `reference.json` | 8,899,064 | `b4be49342f63cf844dd89cc5f3f5a4d3aae7e23cf8f0d7706bfb34a23829ed75` |
| `data.bin` | 24,305,532 | `3bd42b5aca8008a7633642887a64d0285b7d20c6c4d4ee17821c43417afe84ca` |
| `inputs.bin` | 1,107,168 | `f5dc50ad6d445d5370b5d2c7a961e0efecfe39d577791db3db0e499cf18b274a` |

Expected output generation, original raw streams/status, complete archive-member hashes, source/header/library identities and the prefix-preservation proof are recorded in `fixtures/ffi/qwen-context/provenance.json` and `evidence/2026-11-15/qwen-native-context`. The foreign capture/generation tools are reference evidence only; production execution remains Rust.

## Validation

Both measured native profiles pass the full ordinary component checks. Each build and test receipt records the exact Rust/TOML/lockfile input identities before and after execution; they stayed identical across all checks. No expected data or numerical tolerance changed during candidate validation.

| Check | Windows MSVC | Ubuntu GNU |
| --- | --- | --- |
| Actual frozen-header C caller | 122 requests: 108 exact executions and 14 explicit rejections | 122 requests: 108 exact executions and 14 explicit rejections |
| Permanent native-context tests, including existing Llama/F16/Gemma corpora | 17 passed; 1 external pretrained test ignored | 17 passed; 1 external pretrained test ignored |
| High-level `native_reference`, `qwen2_loader` and `qwen3` targets | 11 passed; 6 external pretrained tests ignored | 11 passed; 6 external pretrained tests ignored |
| Model-runtime, inference and FFI Clippy, all targets, warnings denied | Passed | Passed |

The final `cargo fmt --all -- --check` passed with unchanged source. Cargo used the pinned 1.99.1 toolchain, offline/locked dependency resolution, one compiler worker and one test thread. Every compiler/test check required fresh 4 GiB physical headroom; Windows additionally required 4 GiB available commit. GNU runs also retained the Windows host guard and used the existing non-root WSL user.

| Candidate release library | Bytes | SHA-256 |
| --- | ---: | --- |
| Windows `llama_ffi.dll` | 3,831,296 | `96b2f9fac65e7e0f2d30a46a40db474296cb4b0bfedeb30b4802823963db968d` |
| GNU `libllama_ffi.so` | 4,093,520 | `e217ef529d3dbd98dff446622e5a8497e53684669ec8cf1495b0055c5cd32fe4` |

The exact comparisons on each profile include all 921,880 F32 output words and all 29,679,994 bytes in the 5,686 binary captures. The native metadata and operation reports also match. Candidate artifacts and every stdout/stderr/exit receipt are sealed under `evidence/2026-11-15/qwen-native-context`; `validation.json` binds the source inventory, candidate libraries, check reports and archive manifests.

The focused Rust commands are:

```text
cargo test --offline --locked --release -p llama-ffi --lib context_reference_tests -- --test-threads=1
cargo test --offline --locked --release -p llama-inference --test native_reference --test qwen2_loader --test qwen3 -- --test-threads=1
cargo clippy --offline --locked --all-targets -p llama-model-runtime -p llama-inference -p llama-ffi -- -D warnings
```


The reusable external `replay-qwen-libraries.py` accepts a native profile, clean merged checkout, exact revision, debug/release library paths and a fresh external output directory. It verifies the merged fixture/source identities, reconstructs the exact models and requests, invokes the actual frozen-header C caller for both libraries, and retains raw streams, statuses, exact output comparisons and final library hashes. It uses Windows Git for the Windows-owned checkout from either host. It performs no builds or pretrained runs. Its final version is retained as `replay-qwen-libraries-final.py.txt` in the component evidence and rechecks the frozen caller/source inputs, driver and candidate libraries before reporting success. This component commit records preparation and independent review of that integration driver; the integration owner runs it against the clean merged revision.

## Pretrained boundary

No unchanged pretrained C acceptance is claimed by this tiny native corpus. A metadata-only inspection of the already pinned public files confirms that both exceed the unchanged 2 GiB C decoded-weight cap:

| Cached official input | Stored tensor elements | Required decoded bytes | Input SHA-256 |
| --- | ---: | ---: | --- |
| Qwen2.5-0.5B-Instruct Q4_K_M | 630,167,424 | 2,520,669,696 | `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db` |
| Qwen3-0.6B Q8_0 | 596,049,920 | 2,384,199,680 | `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031` |

These counts include all stored tensor entries, including any separately stored output matrix. The preflight hashed the complete files and inspected metadata/descriptors without decoding tensor weights or executing a model. Existing high-level pretrained acceptance remains separately documented in the Qwen inference fixtures. A future native pretrained extension requires an explicit, separately validated storage/budget contract; this change does not silently raise the C cap.
