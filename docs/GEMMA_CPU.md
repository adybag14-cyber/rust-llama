# T05 · Gemma text decoders (13 December 2026)

The frozen ZIP remains authoritative for the project scope. Its model registry
assigns IDs 51–53 to Gemma, Gemma 2 and Gemma 3. The new Rust implementation
was checked independently against **ggml-org/llama.cpp
[4a32c88fe947583bd873da67a441138944e690a8](https://github.com/ggml-org/llama.cpp/tree/4a32c88fe947583bd873da67a441138944e690a8)**,
specifically the three graph builders in `src/models/gemma{,2,3}.cpp`, the
sliding-window pattern and masking rules in `src/llama-hparams.{cpp,h}`, the
soft-capping branch of `src/llama-graph.cpp`, and the CPU GEGLU operation in
`ggml/src/ggml-cpu/vec.h`. This is an independent comparison with that exact
upstream revision, **not** evidence that each source file equals the frozen ZIP.

## Capability ledger

| Path | Implemented | Boundary |
| --- | --- | --- |
| GGUF / inference | Strict causal decoder dispatch, required RMS epsilon, per-head dimensions independent of embedding width, separate and fused QKV, consumption checks, shape and active-vector storage checks. Uses existing split reader and decoded-weight budget. | Equal K/V widths, full-head NeoX, one head/FFN geometry per model. Unknown tensors and unsupported modes are errors. |
| Gemma | Scaled input, pre-norm, pre-scaled Q before dot, GQA, GEGLU and tied embedding/output. | Decoder only. |
| Gemma 2 | Alternating global/local attention, 4096 default window, separate local RoPE base, post-attention and post-FFN RMS before residuals, attention and final tanh caps (defaults 50 and 30). | Exact masking with full retained KV history, not a cache compression scheme. |
| Gemma 3 | Per-head query/key RMS vectors; local-vs-global bases and masks, no-window path, optional untied head and final cap; preserves already-scaled raw inputs. | Text graph only; no multimodal projection, Gemma 3n, Gemma 4, reranking or embedding-model head. |
| Strict Rust context | Token and raw embedding inputs, existing adapters, microbatches, isolation, suffix replay, state identity includes layer policy, checkpoints and atomic cancellation. | Does not enable these architectures in the separate native C context. No GPU or throughput claims. |

The two 27B configurations select width per query head, rather than GGUF key
width, for the pre-dot query scale. Their complete pretrained checkpoints
were not loaded. GGUF norm vectors contain the effective weights already; this
path deliberately does not repeat the checkpoint converter's +1 shift.

## Independent replay

`cargo test --offline --locked -p llama-inference --test gemma -- --nocapture`
constructs seven deterministic, input-only GGUFs with the Rust serializer.
The per-case byte digest is locked in the reference rows, so a writer or
fixture change cannot silently rebaseline a numerical comparison. No runtime
C or C++ dependency is used. Captures and hashes are in
[`fixtures/inference/gemma`](../fixtures/inference/gemma/fixture-manifest.tsv).

* Inputs are 12-wide embeddings, 16 vocabulary entries, 2 query heads, one KV
  head, 4-wide heads, 20-wide FFN and two or three layers. Cases include F32 and
  F16 weights, fused and split QKV, tied and separate outputs, boolean and
  periodic window patterns, explicit small caps, defaults and no window.
* A standalone, temporary consumer of the upstream public C header loaded the
  serializer output (`Tiny::gemma(case).bytes()` in the test) into the **original
  shared library**, never into the Rust port to compute expectations. A fresh
  context was created for each of the logits and embedding passes. CPU-only,
  one thread, no GPU layers or extra buffer types, F32 K/V, pooling NONE,
  flash attention disabled, context/batch/microbatch 512.
* For each ID in `1 4 5 11 3 7 4 15`, clear the extended batch, add the token on
  sequence 0, set its absolute position to the zero-based index and request
  output. After `llama_process` in DECODE mode, capture row 0 with
  `llama_get_logits_ith` or `llama_get_embeddings_ith`; record each float with
  nine significant digits. All eight positions are checked, including those
  beyond both test window sizes.
* Build the reference at the pin in a clean out-of-tree CMake Release build,
  shared libraries ON, GGML_NATIVE, AVX, AVX2, FMA, F16C, CUDA and OPENMP OFF;
  build the `llama` target. Windows x64 used MSVC 14.52 and Linux x64 used
  GCC 11.4. On GNU also set GGML_SSE42 and GGML_BMI2 OFF for the scalar /
  default SSE2 profile (not the SSE4.2 dot-product reduction). A separate
  SSE4.2 experiment differed by ~3.6e-5 at one Gemma 2 embedding position;
  the scalar reference explicitly does not assert that variant.
  Platform-specific independent rows avoid conflating compiler math
  differences with graph differences.
* Separate regressions cover invalid dimensions, active low-precision norms,
  parameter bounds, unsupported tensors, prompt generation, decoded-weight
  admission, raw input scaling, restoring into a changed window policy,
  cancellation after part of a batch, suffix rewind, fork and resume.

The focused debug and release runs passed all five integration tests on both x86-64 profiles: all
1,568 values (896 logits and 672 embedding elements) matched their own
profile bit-for-bit. The Windows CLI also generated five tokens from
`ab` in the Gemma 3 test graph. This output only verifies the generation
path, not language quality.

These are small CPU graph tests. They do not establish pretrained-model,
all-precision, conversion, all-accelerator or end-to-end application parity.

## Safetensors to GGUF

The native `convert-hf-to-gguf` CLI and `llama_convert::Conversion` also
handle the explicit text-only `GemmaForCausalLM`, `Gemma2ForCausalLM` and
`Gemma3ForCausalLM` profiles with a local SentencePiece `tokenizer.model`.
This is a separate current-source extension, not a change to the frozen
archive or its historical score. The writer keeps the original ordering,
architecture-specific attention fields, EOT handling and prefix policy.
It skips the redundant LM head on the first two families, adds one to RMS
weights in working precision **before** promoting the stored norm to F32,
and slices Gemma 3 padded embedding rows without loading the skipped suffix.
The original input range, including any discarded rows, remains checked
against the input budget. Short embeddings and unsupported Gemma 3 attention
softcaps fail instead of being repaired speculatively.

```console
cargo test --offline --locked -p llama-convert --test gemma
convert-hf-to-gguf GemmaProbe --model-name GemmaProbe --outtype f32 --outfile example.gguf
rust-llama generate -m example.gguf -p ab -n 5 -c 64
```

Reproduce the [whole-file fingerprints](../fixtures/inference/gemma-convert/reference.tsv)
by saving the `source` helper inputs under `GemmaProbe` in the Rust
integration test for each family, with variants `float`, `half`, or
`extra` (Gemma 3 F32, three trailing padding rows). Each uses a generated
128-token vocabulary and deterministic two-layer checkpoint built without
reading the expected results. Run the external `convert_hf_to_gguf.py`
from ggml-org/llama.cpp `4a32c88fe947583bd873da67a441138944e690a8`
in place of the native converter above. The six modes per source are F32,
F16, BF16, `q8_0`, F32 `--fuse-qkv`, and F32 `--vocab-only`. Record the
file size and SHA-256 including the full header, payloads and padding,
not just the tensor count. The offline reference used Python 3.14,
Transformers 5.5.0, Torch 2.10.0, SentencePiece 0.2.1, NumPy 2.4.1,
tokenizers 0.22.2, safetensors 0.8.0rc0 and huggingface-hub 1.33.0.
It is not a runtime, test or build dependency. No pretrained assets are
required. All 42 reference files matched on both Windows and Linux. A separate
normal CLI smoke test converted `gemma-float`, `gemma2-half` and
`gemma3-extra` to byte-identical F32 and generated five tokens from
each. Architectures with unstated HF defaults, Gemma 3 without SentencePiece,
Gemma 3n, multimodal processing and full pretrained checks are not certified.
