# Compact packed weights: host-memory check

A 4-bit weight does not need a permanent second 32-bit copy for a
native packed matrix product. The [CPU Matrix](../crates/model-runtime/src/math.rs)
now retains the input representation, validates the entire decoded
stream in **4,096-float chunks** (16 KiB scratch), and materializes
one token row when needed. F32 matrices remain dense. This is neither
memory mapping nor an accelerator implementation.

## Actual command-line measurements

Each cell below is the **larger** of two observed peak resident sizes
in bytes, not a model-size estimate. Fresh x86-64 release processes,
same GGUF bytes, same Rust 1.99.1, parent revision
`aea6715d96345473f1a2e298d569dd5e89ad44dc` and this change. Windows:
`GetProcessMemoryInfo.PeakWorkingSetSize` on the child's process
handle. GNU Linux in WSL2: `wait4.ru_maxrss * 1024` for each child.
These are per-process high water marks, not host RAM or pagefile use.

| Pretrained input | Windows before | Windows after | Linux before | Linux after |
|---|---:|---:|---:|---:|
| SmolLM2 135M Q4_K_M | 671,059,968 | 133,001,216 | 674,385,920 | 135,680,000 |
| Qwen2.5 0.5B Q4_K_M | 3,098,083,328 | 577,200,128 | 3,109,302,272 | 588,537,856 |
| Qwen3 0.6B Q8_0 | 3,110,948,864 | 726,204,416 | 3,121,639,424 | 737,050,624 |
| GPT-2 124M F16 | 778,518,528 | 284,225,536 | 781,991,936 | 287,584,256 |

For Qwen2.5 that is approximately **81% lower peak memory** on both
hosts. This is a short deterministic generation check. It does not
establish throughput, long-context memory, or an upper bound for other
sizes, backends or simultaneous requests. In particular, validating
and fingerprinting packed matrices now traverse the encoded weights
separately. The trade-off can increase load time.

```text
cargo build --offline --locked --release -p rust-llama-cli --bin rust-llama
rust-llama generate -m MODEL.gguf -p "The capital of France is" -c 64 -n 4 --max-weight-mib 4096 --temperature 0 --seed 42
```

Each output was compared **byte for byte** against its earlier run on
that OS. The two OS builds also produced the same SHA-256 for stdout.
The input downloads are the models used by [CI](../.github/workflows/ci.yml).

| File | SHA-256 input | SHA-256 stdout |
|---|---|---|
| SmolLM2-135M-Q4_K_M.gguf | e3131339bf4e8065265593d4fd8f7bb7ff2d3abff1edb5618aa1197b89cad9f5 | 3f86d41b4c47d87c76f46c7b54d60ff4a0c8828b9a1bd179a54222a6901bd606 |
| qwen2.5-0.5b-instruct-q4_k_m.gguf | 74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db | f1be67fbc0b1cd1c9fb4602b55f40c67ce76490fbf419d12d00b75c01b03d71b |
| qwen3-0.6b-q8_0.gguf | 9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031 | 1c9f324e7781700149128441e8f920ae777872a02f089e5e51b1f92137ba3651 |
| gpt2-124m-f16.gguf | c7cb2936027231a4f2159264f9a635742d0d3bbbf1ddfd82074337b0d1c6e3a7 | 1b46bc86847a74868649092f6e9bfab0363bfe229548867fd991f0200553f4f8 |

## Invariants and API

- The GGUF loader's `max_decoded_weight_bytes` remains a conservative
  **logical F32 size** limit checked before reading weights. The limit
  still rejects oversized requests. The command above explicitly raises
  it to 4 GiB; observed resident size is a different measurement.
- `Matrix::read_row` returns an owned row without filling a matrix-sized
  cache. Projection, embedding lookup, validation and state fingerprinting
  do not call `values()` for packed data. The recurrent Mamba scan and
  convolution require F32 in the loader.
- Existing callers of `row()` and `values()` can still borrow stable
  contiguous F32 views. On first use this deliberately materializes an
  F32 copy **for that matrix**. Prefer `try_values()` for fallible bulk
  access; prefer `read_row()` for individual rows. Concurrent first
  readers can create transient copies, but publish a single complete
  immutable cache. `owned_bytes()` accounts for whichever payloads exist.
- For a per-matrix limit, `try_values_with_budget(bytes)` checks the
  entire logical F32 payload, including when a dense or cached view
  already exists. A short budget does not populate the cache.
  `has_decoded_values()` observes the cache without materializing it.
  The bound excludes packed bytes, scratch space and all other matrices.
- Cache population is not part of model identity. The original fingerprint
  order is preserved: dimensions, one element count, every F32 word in
  row order, then (where applicable) the dtype tag and exact packed bytes.
  Tests cover all 29 supported CPU weight types, late non-finite blocks,
  invalid indices, clones and simultaneous readers.

```text
cargo test --offline --locked -p llama-model-runtime --lib packed_matrix_tests
```
