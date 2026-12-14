# Nine additional dense decoder paths: 13 December 2026

This follows the [earlier verification](CPU_VERIFICATION_20261213.md)
on the same branch. The current strict graph coverage is 34 of 172
named frozen entries plus Domyn Edge. Of these 35 entries, 33 have a
native text-decoder context. BERT encoding and Mamba-1 recurrence are
not counted as decoder contexts. These are **executable subsets**, not
full architecture, accelerator, application or pretrained parity.

## What was tested

| GGUF / supported HF class | Distinguishing work exercised |
| --- | --- |
| `granite` / `GraniteForCausalLM` | Embedding, residual and attention multipliers; logit division; optional rotary switch; optional projection and gated FFN biases. |
| `minicpm` / `MiniCPMForCausalLM` | Legacy scales and explicit overrides, binary64 derivation of scale-depth and base-dimension ratios before F32 serialization, paired LongRoPE tensors. |
| `mistral3` / `Ministral3ForCausalLM` | Text decoder, logarithmic stepped query temperature, YaRN all-dimensions multiplier, optional wider projections. Not the multimodal wrapper. |
| `orion` / `OrionForCausalLM` | LayerNorm with beta, including the misleading HF `rms_norm_eps` key, custom tensor layout and metadata order. |
| `nemotron` / `NemotronForCausalLM` | LayerNorm +1 conversion, partial NeoX rotation, squared ReLU, no gate projection; SentencePiece and BPE probes. |
| `arcee` / `ArceeForCausalLM` | Adjacent rotation, RMS gain, inferred head width and squared ReLU without a gate projection. |
| `maincoder` / `MaincoderForCausalLM` | Per-head RMS after rotary. Cache shifts remove and reapply each learned K gain around rotation. Singular K gains are rejected. |
| `seed_oss` / `SeedOssForCausalLM` | Distinct post-attention normalization tensor mapping, split or fused projections, half-pair rotation. |
| `xverse` / `XverseForCausalLM` | Grouped K permutation, SentencePiece-style HF token spellings and byte tags, adjacent rotation. |

The [graph](../crates/model-runtime/src/transformer.rs),
[loader](../crates/inference/src/transformer_loader.rs), cache and
[converter](../crates/convert/src/decoder.rs) run in Rust. No original
C++ library or Python component is called from the product or tests.
Non-finite gains, impossible width/rotary geometry, unsupported expert,
deepstack and realtime inputs, invalid divisors and incompatible states
have negative checks. New effective graph parameters are included in
the state fingerprint; the earlier decoder identities are preserved.

The HF cases use explicit dense configurations and synthetic, untrained
weights. Their vocabularies exercise file formats, not the quality of a
particular publisher's tokenizer. Do not infer compatibility with all
variants, omitted HF defaults, custom Python tokenizers, MiniCPM3, MTP,
speech, hybrid recurrence, quantized HF inputs, full model quantization,
or GPU execution. This pass did not fetch new pretrained weights.
The six earlier [missing C exports](../crates/ffi/COVERAGE.md#not-implemented--not-exported)
and 20 unclosed release gates remain open.

## Independent oracles

The reference for this pass is [ggml-org/llama.cpp
5e2a182d](https://github.com/ggml-org/llama.cpp/tree/5e2a182d83913362371493031fe8f3a0c3aa1d82),
not a regenerated Rust expectation. See the [versioned comparison](UPSTREAM_20261213.md#refresh-5e2a182d)
for the unchanged archive and prior CPU pins. The output files below
store SHA-256 of **complete** ordered rows or complete GGUF bytes. No
tolerances or selective removal of divergent output values are used.

1. Build the official source out of tree in Release mode with shared
   libraries, no native tuning, AVX, AVX2, FMA, F16C, OpenMP, BLAS, CUDA
   or OpenCL. This pass used x86-64 MSVC 14.52 on Windows and GCC 11.4
   / glibc 2.35 on Linux (also disable SSE42 and BMI2 on the GNU build).
   These two profiles are independently captured, not expected to be
   interchangeable. Compiler and math-library changes may change bits.
2. Materialize `make(case).bytes()` from the [inference generator](../crates/inference/tests/transformer.rs)
   for the 53 `ADDITIONAL` cases. The first columns of the
   [MSVC](../fixtures/inference/transformer/additional-msvc.tsv) and
   [GNU](../fixtures/inference/transformer/additional-gnu.tsv) manifests
   fix the GGUF hash and `llama_model_rope_type`. Do not derive reference
   results from the Rust graph. As a separate control, `olmo-tied`,
   `internlm2-full` and `stablelm-fused` reproduced the older F32 rows
   and both F16 cache hashes independently on each host.
3. Link a temporary consumer of the public header against the official
   shared library. Follow the [extended-batch procedure](NATIVE_DECODERS.md):
   zero GPU layers, no extra buffers, one thread per phase, KQV offload
   disabled, no pooling. Set context, batch and microbatch to 512. Submit
   IDs `1 4 5 11 3 7 4 15` on sequence zero at absolute positions 0–7,
   in chunks of 3/3/2, requesting output for every row. Use fresh contexts
   with embeddings off for logits, then on for raw embeddings. Concatenate
   all eight logit rows followed by all eight embedding rows as little-endian
   F32; no rounding, headers or padding. Each small row has width 16.
4. The five columns use (a) F32 K/V, (b) F16 K/V, (c) F16 K/V with flash,
   (d) F32 K/V replacing IDs by embedding component
   `((13 * position + 7 * column) % 31 - 15) / 64` and (e) F32 K/V
   removing positions [0,2) after the second chunk, shifting [2,6) by
   −2, then placing the last two tokens at 4 and 5. Flash is disabled
   otherwise. The additional cases compare 53 × 5 × 8 × 32 = **67,840**
   output words on each host. The controls add 3,840 words to the ABI run.

### From HF checkpoints through generation

The [test generator](../crates/convert/tests/transformer.rs) constructs
13 deterministic local `DecoderProbe` directories via `source(folder, case)`.
It uses small tensors and the versioned synthetic GPT-2 vocabulary bytes or
the in-tree SentencePiece builder. The Xverse variant supplies an explicit
space marker and all 256 byte tags; the bare GPT-2 alphabet alone is not
sufficient for that SentencePiece-style path.

For each directory run the pinned `convert_hf_to_gguf.py` offline, using
the [same Python and package versions](GEMMA_CPU.md#safetensors-to-gguf)
and `--model-name DecoderProbe`. The six modes are `--outtype f32`,
`f16`, `bf16`, `q8_0`, F32 with `--fuse-qkv` and F32 with `--vocab-only`.
The [writer manifest](../fixtures/inference/transformer-convert/scaled.tsv)
checks all 78 **whole files** including padding, not just tensor names.

For the 65 non-vocabulary files, use the official GGUF files as inputs to
the official CPU consumer in step 3 with F32 K/V, no flash and context,
batch and microbatch set to 128. Width is 32; vocabulary is 128, 50,257
or 50,514. The [CPU hashes](../fixtures/inference/transformer-convert/scaled-cpu.tsv)
cover **10,119,280** F32 values per host. In the Rust test the model is
loaded from the Rust converter's bytes only after verifying file equality.
Both the token-logit and unpooled embedding paths are exercised.

MiniCPM LongRoPE is a useful boundary test. The converted synthetic
checkpoint has training context 128 with no separate original length.
The native scheduler pads a request of 128 to 256, selecting long
divisors. A strict context of 128 selects short divisors and must
produce **different** rows. Capture a [second control](../fixtures/inference/transformer-convert/scaled-short.tsv)
with only the official model integer metadata override
`minicpm.rope.scaling.original_context_length = 256`. This forces the
short branch for the same model bytes at the padded size. Both digests
are checked independently for each of the five formats, another 6,400
strict-path F32 values per host. The native padding policy was not changed.

As an out-of-tree ABI check, re-link the same consumers against the
Rust shared library, selecting the [two versioned context symbols](NATIVE_DECODERS.md#which-api)
rather than mixing C struct dialects. Across 280 small captures (including
the three controls) and 65 converted models, all **10,190,960** words per
host and all reported RoPE types matched, bit for bit. These overlap the
tests above and must not be added as distinct new examples. The ordinary
CLI smoke uses `rust-llama generate -m MODEL -p ab -n 5 -c 128` on the
13 F32 files; generated text is not a quality metric.

## Recheck

```console
cargo test --offline --locked -p llama-inference --test transformer
cargo test --offline --locked -p llama-convert --test transformer
cargo test --release --offline --locked -p llama-inference -p llama-model-runtime -p llama-ffi -p llama-convert -p rust-llama-cli --tests --no-fail-fast
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --offline --locked -- -D warnings
cargo run --offline --locked -p xtask -- audit
cargo run --offline --locked -p xtask -- fixtures
cargo run --offline --locked -p xtask -- upstream-diff "$REFERENCE" ledger/upstream-5e2a182d.tsv
cargo run --offline --locked -p xtask -- release-check
```

The reference directory is an unmodified export, not a working tree.
`release-check` remains nonzero by design until all gates are closed.

## Local results for this increment

| Check | Windows x86-64 MSVC | Linux x86-64 GNU |
| --- | ---: | ---: |
| Two debug transformer targets | 12 passed | 12 passed |
| Five-package release command above | 314 passed | 314 passed |
| External/opt-in tests marked ignored by those release targets | 29 | 29 |
| Five-token CLI completions, debug / release | 13 / 13 | 13 / 13 |

No test failed or was filtered in those invocations. The release counts
cover 52 test executables per host, not the entire workspace. The
original and repeated CLI checks are not extra test-suite passes.
The 78 file comparisons cover 262,655,163 bytes; 65 of the files
(254,589,056 bytes) also fed the CPU comparison. No external model is
needed for the two debug targets.

Both hosts passed formatting, strict workspace Clippy, the default
source/dependency audit, 1,094 fixture declarations across 32 manifests,
and the upstream delta check. Hosted CI is a separate check; neither
these local results nor a green workflow closes the release gates.

## Directory-order control added after 5c363b4

The local table above describes [5c363b4](https://github.com/adybag14-cyber/rust-llama/commit/5c363b45623b74952727e843e61155d9884bc5ab).
Its two deterministic source ZIPs were identical (1,289,179,613 bytes,
SHA-256 `24245971962b6656192c5a07f4b0358316205c420886821a479fab945fab39e9`).
A clean unpack reproduced all 15,504 Git blobs and passed both transformer
targets offline. The [hosted Ubuntu job](https://github.com/adybag14-cyber/rust-llama/actions/runs/49173542572/job/151269687692)
then exposed a filesystem dependency in a pre-existing converter test.

The pinned [SpecialVocab](https://github.com/ggml-org/llama.cpp/blob/5e2a182d83913362371493031fe8f3a0c3aa1d82/gguf-py/gguf/vocab.py#L355-L369)
uses unsorted `Path.glob("*.jinja")`. Changing the Rust writer to sort
would break parity on reverse-order directories. Instead the test checks
the input directory order **before** conversion. Only the two known
orders are accepted. They select independent byte-exact oracles, never
a fallback after an output mismatch. A separate test always exercises
both orders under both hash profiles, including the names array.

To reproduce, use the unmodified files in the `chat-additional` case of
[the frozen fixture](../crates/convert/tests/fixtures/special/windows-reference.json)
with CPython 3.14.2 and `PYTHONHASHSEED=0`. Supply the two possible orders
of the same two matching paths to the pinned Python glob call, leaving
all other reads and all writer logic untouched. Construct `SpecialVocab`
with the recorded options, call `add_to_gguf` on `GGUFWriter(..., "llama")`,
then write only the header and KV data. Both outputs are 399 bytes:

* A then Z: `a1282d36674e3145838541404b21a202096fad080d0318d7f6731c50263362fc`,
  equal to the original reference in both frozen fixtures.
* Z then A: `a8f8188689a69625ff449358dea0518ad53fa36b73a2d755bed455ecb28cab27`,
  equal to the [new capture](../crates/convert/tests/fixtures/special/chat-additional-za.bin)
  and independently equal to all 399 bytes reported by the failed job.

This is a test-only correction. On both hosts `cargo test --offline --locked
-p llama-convert --lib` with and without `--release` passed 39 tests,
4 ignored and none filtered per invocation. Strict Clippy, formatting,
source and dependency checks and all 1,095 fixture declarations passed.
