# GGUF byte order on the Rust CPU path

`gguf-convert-endian` converts one local **copy**, including a separately
specified split shard. Unlike the [upstream in-place tool](https://github.com/ggml-org/llama.cpp/blob/2b4e7f64687f56f8e25d5f89fd2be50ba7f32c5a/gguf-py/gguf/scripts/gguf_convert_endian.py),
it never modifies the source. The destination directory must exist and
support hard links. Use immutable input files. Budget another model's
worth of disk space for the new data.

```sh
cargo build --release --locked --offline -p llama-gguf --bin gguf-convert-endian
target/release/gguf-convert-endian --dry-run input.gguf big
target/release/gguf-convert-endian input.gguf big model-be.gguf
target/release/gguf-convert-endian model-be.gguf little model-le.gguf
```

`native` selects the compiler target's byte order. A same-order request
copies exactly. `--dry-run` checks descriptors, declared spans and byte
order support, not individual weight values. The new file is first
staged in the destination directory; publication is create-if-absent.
An existing path or alias is never overwritten.

## File semantics

- The [stream](../crates/gguf/src/endian/wire.rs) follows the parsed v2/v3
  directory, swaps the original field bytes rather than reserializing
  values, and preserves magic, string payloads, metadata order, tensor
  names, padding and trailing data. Tensor transfers use at most 256 KiB
  per chunk, always a whole number of blocks. The GGUF parser still holds
  bounded metadata in memory.
- [Block swaps](../crates/gguf/src/endian.rs) apply to F32, F16, BF16,
  F64, I8/I16/I32/I64, Q1_0, Q2_0, Q4_0/1, Q5_0/1, Q8_0, Q2_K through
  Q6_K, IQ4_NL/XS, TQ1_0, TQ2_0, PTQ1_0, MXFP4, NVFP4 and F8_E4M3.
  The last three and I8 need no payload swap. Q5_0/1 high bits are
  read as a single 32-bit word; individual packed index bytes generally
  remain in place. Q8_1, Q8_K, IQ1_S/M, IQ2_XXS/XS/S and IQ3_XXS/S
  conversions are explicitly unsupported, as in the pinned Python tool.
- Raw read APIs keep the original bytes. `GgufSet::read_tensor_le` and
  `read_f32` normalize by the owning shard's byte order. Dense, fused
  BERT QKV and expert-slice loaders use that layout for the Rust kernels.
  Support for a storage layout is **not** a guarantee that every backend,
  architecture or quantizer can execute it. No big-endian host is claimed.

## Independent evidence

[Whole-file digests](../fixtures/gguf/endian/models.tsv) compare the Rust
release executable on Windows MSVC and Linux GNU x86-64 against
`gguf-convert-endian` at `2b4e7f6`, run only on fresh disposable copies.
All 11 big-endian outputs matched, and every reverse conversion restored
the original input SHA-256: 1,437,639,691 bytes across 1,811 tensors
per direction, including all header and padding bytes. These are **11
files**, not 11 unrelated trained models.

- The bundled [LE input](../fixtures/gguf/endian/all28.le.gguf) and
  [BE oracle](../fixtures/gguf/endian/all28.be.gguf) have 21 blocks per
  supported type, in numeric ID order. Shapes are `[3 × block_size, 7]`;
  payload byte `i` is `(11 × type_id + 43 × i + floor(i/3)) mod 256`.
  The file exercises all scalar metadata types, arrays, a NUL in a string,
  noncanonical boolean bits, 64-byte alignment and a trailer. The
  [tests](../crates/gguf/tests/endian.rs) also cover multi-chunk Q5_0,
  v2, bad layouts, short I/O, no-clobber behavior and reverse conversion.
- `tiny` is the [native context fixture](../fixtures/ffi/native-context-model.gguf).
  `py`, `pure`, `bert` and `smolpt` are [PTQ1_0](PTQ1_0.md) quantizer
  outputs. Other inputs are identified in [inference](../fixtures/inference/README.md)
  and [packed memory](PACKED_MEMORY.md); pretrained weights are external.
- The [MoE test](../crates/inference/tests/moe.rs) compares decoded rows
  and serialized KV context bytes in both byte orders for 15
  synthetic Llama, Qwen2 and Qwen3 routed cases. This is a round-trip
  check alongside the separate native CPU reference tests.
- `rust-llama generate` on the converted Stories15M Q4_0, SmolLM2 Q4_K_M,
  Qwen2.5 Q4_K_M and Qwen3 Q8_0 files produced the same stdout as the
  little-endian CLI checks on both hosts, using the [same short greedy
  command](PACKED_MEMORY.md). Short completion equality alone is not a
  numerical qualification: the separate [PTQ1_0 tests](PTQ1_0.md)
  compare full decoder and encoder rows to native originals.

```sh
cargo test --release --locked --offline -p llama-gguf --test endian
cargo test --release --locked --offline -p llama-inference --test moe
```
