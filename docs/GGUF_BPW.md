# Local GGUF density

The Rust `gguf-bpw` executable and [`llama_gguf::bpw::measure`](../crates/gguf/src/shards/bpw.rs)
are a local-file implementation of the upstream [gguf-bpw utility](https://github.com/ggml-org/llama.cpp/blob/2b4e7f64687f56f8e25d5f89fd2be50ba7f32c5a/gguf-py/gguf/scripts/gguf_bpw.py).
They inspect the GGUF header and tensor directory, not the actual model
output. This is neither a runtime RAM estimate nor a quality metric.

```sh
cargo run --release --offline --locked -p llama-gguf --bin gguf-bpw -- \
  --verbose fixtures/ffi/native-context-model.gguf fixtures/behavior/stories260k-vocab.gguf
cargo test --release --offline --locked -p llama-gguf --test bpw
```

- BPW = 8 × encoded tensor bytes / logical elements, over all tensors.
  Metadata, inter-tensor gaps and padding are not weights. Scale and
  index data **inside** packed blocks are included. Zero weights yield
  `-` and a warning, not an invented ratio.
- `-v`/`--verbose` groups by storage type, descending by payload size.
  Shares are by logical element count. The Rust `read` column counts
  bytes returned to the reader including bounded read-ahead (64 KiB
  windows after the first eight bytes); it is not physical disk traffic.
- Any standard numbered shard can be given. `-s`/`--single` disables
  discovery. Siblings are read one at a time alongside the named header,
  subject to aggregate parser limits. File lengths, split numbers,
  duplicate tensor names and declared model tensor totals are checked.
- Unknown layouts, inconsistent descriptors and missing split parts fail
  instead of estimating weights from gaps. Other arguments are still
  processed, and any failure returns a non-zero exit code. The Rust
  implementation does **not** issue HTTP requests or resolve Hub IDs.

## Comparison

[Reference](../fixtures/gguf/bpw/reference.tsv) records the original
Python `--verbose` output from `2b4e7f6`, with input basenames, SHA-256
hashes, space-normalized columns and no implementation-specific `read`
field. Each type summary contains type, tensor count, weights, share,
BPW and stored bytes. Only three inputs are bundled: the two above and
the [aligned quantization input](../crates/model-quant/tests/fixtures/inputs/694867b88f5718d56508c8a255a2a342d72688913010f4ab943e8ea511135390.gguf).
`synth_0` and `synth_1` are its [PTQ1_0](PTQ1_0.md) default and pure
outputs. The remaining twelve are separate model inputs, including the
same BERT weights in both byte orders; they are not twelve independent
architectures.

The Windows MSVC and Linux GNU x86-64 executables matched all model
statistics and all 41 per-type rows across these 17 files (2,504
tensor descriptors). For example, the tested Qwen2.5-0.5B Q4_K_M file
measured **6.1628** BPW. Tests also cover all four starting shards of
a real split, an absent sibling, a truncated sparse file, mixed PTQ1_0,
Q4_K and F32, bounded read-ahead and the CLI's partial failure behavior.
