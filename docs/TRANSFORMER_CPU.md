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
source's deliberate disablement. Phi-3 selects divisors using the
requested logical context capped at the model's training context, not
an implementation-specific rounding of the C cache allocation.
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
