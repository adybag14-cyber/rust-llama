# Twelve dense GGUF decoder graphs on CPU

The Rust loader and owned context now execute the following additional
[registry entries](../crates/model-runtime/src/registry.rs). They share
projection, attention and feed-forward primitives, not aliases for Llama.
The family, layout, parameters and RoPE plans participate in the identity
of saved state.

| Architecture | Differences exercised by the reference |
|---|---|
| `phi2` | Biased GELU projections, pre-scaled queries, partial NeoX rotation, parallel residual, output bias |
| `phi3` | Pre-scaled queries, packed gate/up, optional tied output, partial rotation, short vs long divisors |
| `starcoder2` | Learned LayerNorm scale/bias, biased GELU, optional tied output |
| `stablelm` | Independent per-head query/key LayerNorm gains; parallel or sequential FFN depending on FFN norm |
| `internlm2` | Adjacent-pair rotation, grouped or full KV heads |
| `qwen` | Original biased fused QKV, full KV heads, GGUF FFN length twice the active width |
| `exaone` | Optional RoPE divisors and tied output |
| `plamo` | Parallel attention and gated FFN branches summed before adding the residual |
| `smollm3` | Skip rotation on every fourth layer; optional tied output |
| `olmo` | Unweighted LayerNorm, optional Q/K/V clamping and tied output |
| `olmo2` | Whole-projection Q/K RMS, NeoX rotation, post-branch RMS, local/global schedule and legacy YaRN gain |
| `baichuan` | 32-layer rotary, 40-layer ALiBi, other depths unrotated without ALiBi as in the source |

Only dense, causal, uniform-width and uniform-head configurations with
equal K and V dimensions are supported here. Matrix layouts use the
existing checked Rust weight types. Norms, biases and rotary divisors
must be F32. The loader rejects unsupported experts, nonzero pooling,
NextN, unconsumed weights, bad shape/rank and invalid divisors. This does
not cover multimodal projectors, recurrent variants or expert siblings.
Phi-3 SWA metadata does not activate local attention, matching the pinned
source's deliberate disablement. The strict Phi-3 path selects divisors using the
requested logical context capped at the model's training context, not
an implementation-specific rounding of the C cache allocation.
The [native scheduler](NATIVE_DECODERS.md) retains both factor tensors
and uses the rounded per-sequence allocation as the C library does.
OLMo 2's local layers use the global base without YaRN; the mask limits
visibility but the owned context retains the entire KV history.

## Reproduce

```console
cargo test --offline --locked -p llama-inference --test transformer -- --nocapture
cargo test --release --offline --locked -p llama-inference --test transformer -- --nocapture
```

Use the [independent reference protocol](GEMMA_CPU.md) with
`make(case).bytes()` from [the deterministic builder](../crates/inference/tests/transformer.rs)
and ggml-org/llama.cpp `4a32c88fe947583bd873da67a441138944e690a8`.
F32 K and V, context 512, no flash, one CPU thread. Each channel uses
a fresh context and one token per native invocation. The [reference
manifest](../fixtures/inference/transformer/fixture-manifest.tsv) covers
45 generated files, 8 positions each, both 16 logits and 16 normalized
embedding elements per position. The Rust replay uses microbatches of
three. Debug and release on Windows x86-64 MSVC and Linux x86-64 GNU
each matched their respective scalar build **11,520/11,520 bit-exact**.
Additional tests cover cancellation and restored continuation for all
twelve families, malformed weights and metadata, OLMo 2 windowed rewind
and fork, and switching the Phi-3 context at the original trained length.

The Windows release CLI also completed `generate -m FILE -p ab -c 24 -n 5`
for each of those 45 inputs (33 length stops, 12 EOS, 183 generated
tokens). These are deterministic numerical and API checks, not claims
about pretrained quality, performance, C ABI execution or GPU support.

## Native Safetensors conversion

The Rust converter additionally accepts the **text** configurations for
Phi-2, Phi-3, StarCoder2, StableLM (including the Epoch class name),
OLMo, OLMo 2/3, SmolLM3 and EXAONE. The conversion path takes explicit
resolved parameters; this is not a reimplementation of every AutoConfig
default or arbitrary remote Python tokenizer. SmolLM3 uses the Llama-style
Q/K permutation, OLMo reorders only Q/K weights, and OLMo 2 keeps full
projection order with distinct post-branch names. StableLM gathers
individually named head gains in numeric order and checks the full set,
including its width. Phi-3 checks and writes paired long/short rotary
divisors and a source-ordered context gain without folding them into
the trained matrices. Both GPT2Tokenizer and the Phi-3 SentencePiece path
are tested. For the latter the converter keeps literal user-defined pieces,
then applies added-token overlays in file order (added_tokens.json,
tokenizer_config.json, tokenizer.json). The special flag selects control
tokens; bounded negative array indices count from the end. Missing or
out-of-range vocabulary data is an error.

```console
cargo test --release --offline --locked -p llama-convert --test transformer
```

The [12 synthetic checkpoint builders](../crates/convert/tests/transformer.rs)
reuse the existing GPT-2 test assets or generate a tiny SentencePiece
model. No third-party weights are distributed. For each local source
directory named `DecoderProbe`, run the same upstream converter and
environment as [Gemma](GEMMA_CPU.md), with `--model-name DecoderProbe`.
Compare F32, F16, BF16, Q8_0, F32 with `--fuse-qkv`, and F32
`--vocab-only`. The [manifest](../fixtures/inference/transformer-convert/reference.tsv)
covers **72 complete outputs** totalling 530,510,268 bytes. Their lengths
and SHA-256s match on Windows MSVC and Linux GNU x86-64 release builds.
For F32 and F32 fused, the release Windows CLI also decoded five tokens
from `ab` in all 24 cases. The synthetic SentencePiece vocabulary contains
the prefix marker; an earlier test-only vocabulary lacking it could not
encode this input. These conversion checks are distinct from the
per-layer execution comparisons above.
