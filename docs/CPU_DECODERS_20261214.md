# CPU decoder evidence: 14 December 2026

These are executable subsets, not full models, converters, backend
implementations, or qualification of every variant. The baseline is the
[previous inventory](SCALED_DECODERS.md). The small synthetic captures are separated
from the two pretrained model runs below. None is a quality benchmark.

[Local conversion evidence](CODE_CONVERSION.md) covers the eight families
separately from these GGUF decoder checks.

## Rotary families

| GGUF | Graph and storage | Deliberate boundary |
|---|---|---|
| `falcon` | One or two LayerNorms over the original residual, bias-free grouped fused QKV, NeoX rotation, parallel GELU FFN plus attention, then add residual. The second norm, if present, goes to attention. | No ALiBi variant, split QKV or Falcon-H1. |
| `codeshell` | LayerNorm, rotary GQA, GELU FFN and projection biases. The input embedding can be omitted; the output matrix is then reused for both roles without a second allocation. | Omission works only in this direction. |
| `jais2` | NeoX rotary GQA, LayerNorm, mandatory output-projection and FFN biases, **ungated squared ReLU**. | Not original Jais. |
| `deci` | Uniform dense RMSNorm + adjacent RoPE, optional projection biases and separate gate bias, optional widening, frequency/LongRoPE divisors and tied embeddings. | Not heterogeneous arrays, zero-width layers or linear-only attention. |

The two original Deci loaders never import `deci.attention.scale` into
`f_attention_scale`. An initial Rust implementation honored the key and
diverged on the first profile. Both source builds use the default inverse
square-root scale. `deci-scaled` deliberately retains this key as a
regression case. LongRoPE also has a decode check for two requested
sequence capacities on the same loaded model. The negative cases reject
partially paired Falcon norms, split or biased Falcon QKV, reversed
weight omissions, missing projections/biases and zero Deci KV heads.

## Independent measurements

1. Reference sources: the frozen, hash-verified ZIP and the separately
   pinned [official e1d0e16f](https://github.com/ggml-org/llama.cpp/tree/e1d0e16f7e9c7cc7917258709e21989f0ecfd093).
   Build release shared CPU libraries out of tree as in
   [the original comparison](SCALED_DECODERS.md#independent-oracles).
   MSVC 14.52 / x86-64 and GCC 11.4 / glibc 2.35 / x86-64 are separate
   profiles. No native tuning, AVX, FMA, BLAS, OpenMP or GPU kernels.
2. Write `make(case).bytes()` for each `ROTARY` entry in
   [the fixture generator](../crates/inference/tests/transformer.rs).
   Use the official header for each reference and a consumer linked
   **only** to its official library. Independently capture the same five
   profiles as the scaled models: all token IDs and all input embedding
   vectors at chunk sizes 3/3/2, F32 and F16 K/V, flash F16, and a cache
   removal + shift. Run each profile twice, once for all logits and once
   for all raw embeddings, one thread, pooling disabled, context, batch
   and microbatch all 512. The [MSVC](../fixtures/inference/transformer/rotary-msvc.tsv)
   and [GNU](../fixtures/inference/transformer/rotary-gnu.tsv) records
   store the input hash, RoPE type and SHA-256 of every complete set of
   128 F32 logits followed by 128 F32 embedding components. They come
   from the **official e1d0e16f library**, not Rust output.
3. Compare Rust strict decoding on the F32 ID and embedding cases,
   the native scheduler on all five, and a second, separately linked
   C ABI run against the corresponding originals. The frozen ABI and
   the newer versioned context ABI must **not** exchange flash
   references: the latter uses the bounded flash path from the newer
   source. The 53 earlier scaled cases were replayed as controls with
   both policies: 67,840 words per host and policy and exact e1d0e16f
   matches to the previous 5e2a182d records. The 29 new cases add
   **37,120 words per host and policy**, checked bit for bit.

```text
cargo test --offline --locked -p llama-inference --test transformer
cargo test --offline --locked -p llama-model-runtime --test runtime smoke_demo
```

## Non-rotary families

All four return `LLAMA_ROPE_TYPE_NONE` and do not rotate cached keys.
Their position inputs participate in validation, fingerprints and state
compatibility. They do not turn the existing rotary graphs into aliases.

| GGUF | Graph and storage | Deliberate boundary |
|---|---|---|
| `starcoder` | Learned position table added to the input; biased fused QKV, LayerNorm and GELU. | Requires the table. StarCoder2 remains a separate graph. |
| `refact` | RMSNorm, grouped attention, fixed ALiBi (8), SiLU gated FFN. | Dense only; no expert routing. |
| `jais` | ALiBi, inverse head-width attention scale, biased gated FFN. | Not the rotary Jais2 model. |
| `mpt` | Optional learned position table as well as ALiBi, QKV clipping, optional Q/K norms and biases, optional activation divisors after GELU. | Q/K normalization needs a matched full-width pair; nonpositive divisors are rejected. |

The positional [MSVC](../fixtures/inference/transformer/positional-msvc.tsv)
and [GNU](../fixtures/inference/transformer/positional-gnu.tsv) files cover
a further 29 cases, five cache/input profiles, 37,120 F32 words per host
and policy, using the two original libraries and the procedure above.
**Exception:** both original builds assert on a multi-token reshape of
strided fused QKV when MPT Q/K normalization is enabled. The native
reference for `mpt-norm`, `mpt-norm-bias` and `mpt-all` uses microbatch 1
and one token per call. Rust uses the same 3/3/2 grouping as elsewhere
and matches the sequential captures. This does not claim that the
original's multi-token path works.

## Two pretrained code models

Obtain these data files separately, following their respective licence
terms. No model, tokenizer download or network access is needed to run
the ordinary tests. The [opt-in verifier](../crates/inference/examples/verify_code_models.rs)
checks both file sizes and SHA-256 before loading; it increases the logical
weight limit to 8 GiB for these two models only.

- [starcoderbase-1b.Q4_K_M.gguf](https://huggingface.co/mradermacher/starcoderbase-1b-GGUF/tree/dee3eec3096368cd98da7179266fac421f9cc0dd)
  (793,436,000 bytes): `8ff03563f4cc4195841105291d7255e338985da1e32ec9de8d97f116ca8ecd39`.
- [Refact-1_6B-fim.Q4_K_M.gguf](https://huggingface.co/mradermacher/Refact-1_6B-fim-GGUF/tree/737f6e606d74f1d5ddadee9ce195b93327ff744f)
  (968,339,232 bytes): `36f88a5e75743eceb74d31a6ad2f2854389da74662f86204c7ebdbaea0787e1e`.

```text
cargo run --locked --release -p llama-inference --example verify_code_models -- /path/to/models
```

Originals: CPU only, single thread, reference arithmetic as above, no
flash, F32 K/V, context/batch/microbatch 512. Start a fresh context
for each prompt. Submit `1,4,5,11,3,7,4,15` or tokenize
`def fibonacci(n):` with special tokens enabled
(`589,28176,34682,26,96,711`). Decode the entire prompt, then feed the
first four greedy choices one by one. Record a fifth choice but do not
feed it. Concatenate **every** full logit row, including prefill, as
little-endian F32 in token order, and hash each prompt separately.

The frozen and e1d0e16f libraries agree within each profile. The Windows
MSVC and Linux GNU captures are intentionally distinct: even Refact's
third greedy choice differs on the fixed IDs (322 vs 225). Rust must
match its local reference exactly across 1,081,344 StarCoder and 1,082,752
Refact values and all next-token choices per host. These comparisons do
not cover other quantizations, prompts or arithmetic profiles.
