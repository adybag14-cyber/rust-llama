# BERT: WordPiece conversion and fused GGUF decoding

The native path converts absolute-position GELU BERT encoders using the
audited English BGE tokenizer files. It handles `bert.` prefixes, legacy
LayerNorm `gamma`/`beta` names, Q/K/V weights and biases, pooling
metadata, token-type weights, label arrays and ordered vocabulary emission.
It skips legacy position IDs, pooler weights and pretraining heads just
as the reference's embedding export does. It does not implement masked
token prediction, classifier fine-tuning, relative-position attention,
CamemBERT, arbitrary WordPiece processors or external dense modules.

The tokenizer profile identifies the **three tokenizer sidecars** by
digest, not the checkpoint or architecture name. Unknown profiles and
additional vocabulary overlays are errors. The converter reads and
orders WordPiece IDs, preserves control tokens, strips continuation `##`
and adds the phantom space to ordinary initial pieces. The reference
probe hash `0876d13b…` is assigned twice at the pin, so the recorded
pre-tokenizer is its final value `jina-v2-en`, not `bert-bge`.

At load, fused QKV projections split at exact **row byte** boundaries.
Packed F16 or quantized weights never become fallback F32 matrices.
Independent biases work with a fused projection if no fused bias exists.
A tiny ordinary test compares both bias layouts against separate weights
and checks rejection of a transposed descriptor.

## Independent checkpoint and output checks

Use [BAAI/bge-small-en-v1.5 at 5c38ec7c](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a).
Place the eight files listed in `crates/convert/tests/bert.rs` into
`BgeProbe`, preserving `1_Pooling/config.json`. Set `LLAMA_TEST_BGE_HF`
to that directory; its 133,466,304-byte Safetensors source and all
sidecars are hash-checked separately. The independent outputs were
generated with [ggml-org/llama.cpp 261cd49c](https://github.com/ggml-org/llama.cpp/tree/261cd49cda06bcecb74380acc9c6565a22fd0a79)
using `convert_hf_to_gguf.py BgeProbe --model-name BgeProbe` and the
following options. The Rust executable takes the same arguments.

| Options | Tensors | Bytes |
|---|---:|---:|
| `--outtype f16 --outfile f16.gguf` | 197 | 67,582,592 |
| `--outtype q8_0 --outfile q8_0.gguf` | 197 | 36,688,128 |
| `--outtype f16 --fuse-qkv --outfile fused.gguf` | 149 | 67,580,064 |

Set `LLAMA_TEST_BGE_GGUF` to the directory containing these three files.
No test downloads models or executes remote code.

```text
cargo test --offline --locked -p llama-inference --test bert_defaults
cargo test --release --offline --locked -p llama-convert --test bert -- --ignored
cargo test --release --offline --locked -p rust-llama-cli --test bge -- --ignored
```

The whole-file hashes cover 171,850,784 bytes. The CLI oracle checks
four 384-wide hidden states per file, from `llama_encode` in the native
CPU reference. Use one thread, flash attention off, 512 context, batch
and microbatch, pooling NONE, IDs `101,7592,2088,102`, positions 0–3,
one sequence and all outputs requested. Concatenate
`llama_get_embeddings_ith` rows in input order as little-endian F32.
Both F16 layouts yield the same states on a given host. Host-specific
digests and the separate Q8_0 results are in the CLI test.
