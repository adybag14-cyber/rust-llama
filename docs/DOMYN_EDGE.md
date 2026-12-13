# Domyn Edge CPU text decoder

This graph is a **current-upstream extension**, not a member of the original
172 named architectures. Its reference is the `domynedge` implementation in
ggml-org/llama.cpp `4a32c88fe947583bd873da67a441138944e690a8`,
`src/models/domyn-edge.cpp`. The extension registry distinguishes its stable
internal ID from its [source ordinal](UPSTREAM_20261213.md).

The native GGUF route accepts decoder-only models with one full and one
local head width. Both widths must be even and K and V must agree within
each attention type. Head counts and FFN width here are uniform across
layers. Both layer masks are required boolean arrays: one selects local
attention, one enables rotation. Their values need not match. SWA uses the
global RoPE base and scale. Rotation may cover an even prefix of the active
head. Q is normalized without a learned multiplier; K has a per-head
learned multiplier. There are pre- and post-attention and pre- and post-FFN
RMS normalizations, residual adds, a parallel SwiGLU and optional tied
embeddings. There is no Gemma input scaling or attention cap.

The owned KV cache uses the wider **active** key/value row across layers.
Shorter rows have a zero suffix, which the attention dot products skip.
The charged allocation, serialized length, fork and rewind shapes include
that padding. All historical positions remain resident on local layers.
This is not a memory-minimal sliding cache. Policy flags, dimensions, norms,
weights and both RoPE plans participate in model-state compatibility.

## Verification

```console
cargo test --offline --locked -p llama-inference --test domynedge
cargo test --release --offline --locked -p llama-inference --test domynedge
```

Follow the independent [Gemma reference protocol](GEMMA_CPU.md), using
`edge(case).bytes()` in `crates/inference/tests/domynedge.rs` for the
input. The [frozen rows](../fixtures/inference/domynedge/fixture-manifest.tsv)
cover 12 deterministic four-layer GGUFs, eight decoded positions, and
both logits and embeddings at each position. Cases include both orders
of wider/narrower attention, GQA with two KV heads, non-power-of-two
lengths, fused QKV, untied output, half weights, one-token windows,
partial rotation, independent masks and linear scaling. Windows x86-64
MSVC and Linux x86-64 GNU debug and release each reproduced **3,072/3,072**
values bit-for-bit against their own compiled scalar library. A separate
release CLI generation from `ab` in the wide-local case stopped at EOS.

Invalid masks and dimensions, missing norms, cancellation after work
has begun, rollback of reserved bytes, rewind/redecode, fork and restoring
a saved sequence into a different mask have separate regression checks.
These generated inputs prove neither pretrained-model performance nor
support in the C ABI or on accelerators.
