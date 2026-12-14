# Eight more local Safetensors to GGUF paths

The Rust `convert-hf-to-gguf` executable handles a bounded form of each
[14 December decoder](CPU_DECODERS_20261214.md). It needs resolved local
configuration and a supported local BPE tokenizer. It does not import model
code, run Python or fetch weights. Conversion support is not a statement
that every checkpoint in a family is executable.

```text
cargo run --release --locked -p llama-convert --bin convert-hf-to-gguf -- --outtype f16 --outfile converted.gguf /path/to/local/checkpoint
cargo test --release --locked --offline -p llama-convert --test transformer code_models::
```

| Architecture | Checked conversion scope |
|---|---|
| Falcon / RW | Split grouped fused QKV into source byte stripes and concatenate all Q, then K, then V. One- and two-norm paths, old and new head names. |
| StarCoder | GPTBigCode learned positions and single KV head. No GPT-2 Conv1D transposition. |
| CodeShell | Explicit query groups, linear scaling by one, fixed frequency base. |
| Refact | Separate packed K/V and packed gate/up, rounding the FFN dimension to 256. Both splits check shape and tensor-count limits. |
| MPT | Explicit attention object, optional clamp and grouped KV, ALiBi or learned positions. No SentencePiece fallback. Transformers 4.57.6 discards an explicit `kv_n_heads` in `MptConfig`. Reject this ambiguous case rather than silently changing the shape. The grouped fixture uses a resolved custom model type. |
| Jais | SwiGLU, ALiBi, transposed Conv1D weights, both scaling conventions, inverse slope calculation from the first positive F16/BF16/F32 value. |
| Jais2 | Separate squared-ReLU decoder; LayerNorm and RoPE head width. |
| Deci | Uniform blocks, BPE vocabulary size 128256, deinterleaved Q/K and generated Llama 3 RoPE divisors. No per-layer arrays, heterogeneous blocks or Llama-HF tokenizer branch. |

**Falcon variance matters.** The frozen writer drops `rope_theta` even
when present. That is the default behavior here. Use `--include-falcon-rope`
or `Conversion::prepare_with_falcon_rope` to keep the configured value
as the [newer writer](https://github.com/ggml-org/llama.cpp/blob/e1d0e16f7e9c7cc7917258709e21989f0ecfd093/conversion/falcon.py)
does. The 12000-base input differs in all six output files and even the
logits change. The older Falcon fixture without a base matches both.

## Reproduction and limits

1. Materialize the [synthetic inputs](../crates/convert/tests/support/code_models.rs)
   with `source(folder, case)`. The final directory name is `CodeProbe`;
   no pretrained tensors are used. The GPT-2 files come from the existing
   [tokenizer cohort](../crates/convert/tests/support/gpt2.rs).
2. Independently run each original `convert_hf_to_gguf.py` on Linux with
   its own `gguf-py` checkout, Python 3.10, torch 2.11.0+cpu, Transformers
   4.57.6 and NumPy 2.2.6, local/offline, `--model-name CodeProbe` and
   `--outfile` outside the source. Use `--outtype f32`, `f16`, `bf16`,
   `q8_0`, `f32 --fuse-qkv` and `f32 --vocab-only`. For `jais-slope`
   also pass `--no-lazy`: the original default calls `.item()` on a meta
   tensor. Compare complete bytes, including order and padding. The frozen
   ZIP and pinned e1d0e16f outputs differ only in the six Falcon cases above.
3. For every non-vocabulary file use each original library with its own
   header and independent native CPU profile. Use one thread, no flash,
   F32 K and V, no GPU layers or extra buffers, context/batch/microbatch
   512 and pooling disabled. Decode `1,4,5,11,3,7,4,15` as one batch, all
   outputs enabled. Repeat on a fresh context with embeddings enabled.
   Hash the eight complete logit rows then all eight raw embedding rows
   together, little-endian F32 in token order. The two originals agree
   for each supplied GGUF within each host profile.
4. The [fixture](../fixtures/inference/transformer-convert/code.tsv)
   contains 78 distinct checks (838,121,961 bytes across the writer modes)
   and 65 executable files (32,390,200 F32 values per CPU profile).
   `falcon` means frozen; `falcon-current` uses the pinned writer. The
   regression rebuilds those files in Rust and runs them through the Rust
   loader and decoder. File equivalence is exact, not a tensor-count check.

**Separate extension:** both original Python writers fail on the second
mapping of `blk.0.ffn.act.scales` for the `mpt-awq` input. The Rust
converter recognizes the activation divisors directly. The F32 GGUF
written by Rust was decoded by both original libraries and matched
402,312 additional F32 words per host. These are decoder comparisons,
**not** a claim of writer equivalence, AWQ weight dequantization or
general support for prequantized inputs.
