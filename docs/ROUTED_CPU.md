# Granite MoE and OLMoE: CPU decoder checks

These are two GGUF decoder slices. They load through `llama-inference` and
bind to the native CPU decoder in `llama-ffi`. There is no sparse training,
expert offload or non-host expert cache here. Neither row means all
checkpoints have been tested.

- `granitemoe`: adjacent-pair RoPE, grouped KV heads, optional wider
  projections, finite embedding/attention/residual multipliers and a
  nonzero output divisor. The residual multiplier applies separately to
  attention and feed-forward output. Selected probabilities are normalized.
  If present, the shared SwiGLU expert runs **without** a learned scalar
  gate and adds to the routed output. A file without routed experts is not
  silently treated as dense Granite.
- `olmoe`: full-width query and key RMS normalization **before** splitting
  into attention heads and applying split-half RoPE. Retain the selected
  experts' absolute softmax weights, rather than renormalizing their sum.
  The tested models use equal numbers of KV and query heads.

## Small, independent references

From the workspace root on the captured x86-64 MSVC or GNU hosts:

```text
cargo test --offline --locked --release -p llama-inference --test routed
```

`crates/inference/tests/routed.rs` constructs the 13 exact GGUFs. SHA-256
in [the fixture directory](../fixtures/inference/granite-olmoe) binds the
inputs as well as the native byte streams; no downloaded model is part of
this test. Both families cover F32/F16/Q8_0, separate and fused QKV,
top-1 to top-4 of four experts. Granite adds extra width, shared-expert
and bias cases. Rejection and state-identity tests cover invalid scaling
and a changed residual multiplier.

Use scalar CPU builds of the [frozen source](plan.md) and
`ggml-org/llama.cpp` at `2b4e7f64687f56f8e25d5f89fd2be50ba7f32c5a`,
one thread, no GPU layers or offload. Evaluate token IDs
`1 4 5 11 3 7 4 15`, pooling none, F32 KV, flash disabled. Collect all
eight logit rows, then the eight hidden rows from the embeddings pass.
The originals agree within each captured profile (MSVC, GNU glibc 2.35,
2.39 and 2.43), accounting for **1,664 logits + 2,816 hidden values** per
profile. `logits.tsv` records F32 words as hex. Exact profile selection
and portable checks are shared with the state-space models.

The separate C ABI sweep used the frozen header/library (`f`) and the
updated header/library at `e1d0e16f7e9c7cc7917258709e21989f0ecfd093`
(`n`, matching the ABI represented here by `Upstream4a32c88f`).
Use 512 context slots and one sequence; submit chunks 3+3+2, mark
every output, serialize logits then hidden values as little-endian F32.
Each mode starts fresh:

1. F32 KV, no flash.
2. F16 KV, no flash.
3. F16 KV, flash enabled.
4. As 1, replacing each token at position `p` by the vector with element
   `j` equal to `((13*p + 7*j) % 31 - 15) / 64`.
5. As 1, but after six tokens remove positions [0,2), shift the four
   survivors by −2, then submit the final two at positions 4 and 5.

Both original libraries and both Rust ABI profiles matched the corresponding
`native.tsv` captures on Windows and GNU/Linux (Debug and Release Rust,
**22,400 output words** per ABI, host and build). Only MSVC and the native
GNU glibc 2.35 machine were used for actual dynamic loading of the Rust
library. The test also replays the captures through the native Rust context.

## Real Granite model

Input: [bartowski/granite-3.0-1b-a400m-instruct-GGUF](https://huggingface.co/bartowski/granite-3.0-1b-a400m-instruct-GGUF/tree/0e1c3cecaa6e49ac0721be91ef441ec72eae62d4),
`granite-3.0-1b-a400m-instruct-Q4_K_M.gguf`, 821,845,024 bytes, SHA-256
`074f09e13484e54e73c93830d34e9fa9917a6319fb8bae762a22594b9b4da0dc`.
Keep the file outside the repository. The test increases the logical
expanded-weight allowance explicitly; it does not change library defaults.

```text
cargo run --release --offline --locked -p llama-inference --example verify_granite_moe -- /models
cargo run --release --offline --locked -p rust-llama-cli --bin rust-llama -- generate -m /models/granite-3.0-1b-a400m-instruct-Q4_K_M.gguf -c 512 --max-weight-mib 8192 -p "def fibonacci(n):" -n 5
```

For the 24-layer model (8 of 32 experts per token), the fixed-ID pass
appends four greedy continuations, and a second fresh pass tokenizes the
six-ID prompt and appends four greedy continuations. Check the fifth
prediction of each without feeding it back. The SHA-256 stream order is
eight initial logit rows, eight initial hidden rows, four continuation
logit rows, then ten prompt/continuation logit rows. The original MSVC
and GNU fixed-ID sequences **diverge** on step two; GNU repeats token
12745 while Windows picks 32531 then 25637. This is present in the two
upstream CPU builds, not a cross-platform equality claim. Both choose
`284 415 310 610 225` on the text prompt. The replay uses the corresponding
host oracle, not a looser similarity threshold.

Windows and GNU/Linux reproduced the respective full captures:
**1,081,410 logits + 8,192 hidden values** per profile. The native F32
context also reproduced the first eight rows with microbatch size 3. This
is a Rust context check, not evidence that the default-sized C loader
accepts this large model. The two ordinary Rust CLI outputs matched byte
for byte. No real OLMoE checkpoint or accelerator backend was exercised.
