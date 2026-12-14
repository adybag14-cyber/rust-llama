# CPU decoder evidence: 14 December 2026

These are executable subsets, not full models, converters, backend
implementations, or qualification of every variant. The baseline is the
[previous inventory](SCALED_DECODERS.md). The new results below use small,
deterministic untrained weights, **not** score or quality comparisons.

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
