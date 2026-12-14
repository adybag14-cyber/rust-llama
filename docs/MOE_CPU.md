# T05: routed text decoders

New strict Rust graphs cover the `llama` Mixtral-style sparse FFN and the
`qwen2moe` and `qwen3moe` GGUF architectures. The last two use the frozen
registry's IDs 25 and 29. A routed `llama` is still architecture 1, not an
extra registry entry. This raises the count of executable registry entries
from 11 to 13, **not** 13 completed architectures or 13 new models.

## Graph and scope

The [upstream CPU comparison](https://github.com/ggml-org/llama.cpp/tree/4a32c88fe947583bd873da67a441138944e690a8)
uses `src/models/{llama,qwen2moe,qwen3moe}.cpp`, the shared `build_moe_ffn`
in `src/llama-graph.cpp`, and GGML CPU selection, reduction and matrix kernels.
Rust execution does not load that library.

* The loader checks the expert count and top-k before allocation, admits
  1 <= k <= E <= 1024, resolves Qwen explicit vs fallback FFN widths and
  checks the exact packed byte span. Each expert is read by range along
  the outer GGUF axis. Packed matrices retain their activation conversion;
  this is **not** a dequantize-then-F32 matmul approximation.
* Full-head causal GQA, fused or split QKV, RMS, model-provided rotary
  scaling and per-token router softmax precede top-k selection. Llama and
  Qwen3 renormalize selected probabilities with an F64 sum rounded to F32,
  a minimum denominator of 2^-14 and individual divisions. Qwen2 does not.
  The separate Qwen2 shared expert uses its own SiLU(x)/x gate. A zero
  denominator fails atomically. Qwen3 has independent Q/K head RMS vectors.
* Only selected experts execute. Their weighted SwiGLU outputs are added in
  descending selection order. Equal scores use ascending expert IDs; the
  native comparator is not stable across all C++ sort implementations.
  The four-expert exact tie is tested, not a cross-platform guarantee for
  arbitrary equal-score arrays. All weights remain resident.
* The strict context supports checkpointing, cancellation, replay, generation,
  ordinary projection adapters and native packed matvecs. Stacked expert
  LoRA, rollover, offload, expert caching, custom router modes, per-layer
  dimensions, grouped routing, unequal query/embedding widths and new C ABI
  execution are not claimed. Dense Llama's C ABI explicitly rejects the
  sparse graph. This is not pretrained MoE or multi-GPU qualification.

## Evidence

Run `cargo test --offline --locked -p llama-inference --test moe -- --nocapture`
and `cargo test --offline --locked -p llama-model-runtime`. The
[reference manifest](../fixtures/inference/moe/fixture-manifest.tsv)
covers separately generated MSVC x64 and GNU Linux x64 tables. Recreate
the input bytes from `routed(case).bytes()` in `crates/inference/tests/moe.rs`
and apply the [pinned reference procedure](GEMMA_CPU.md): fresh scalar CPU
contexts per channel, one sequence, F32 KV, tokens `1 4 5 11 3 7 4 15`.
Every file SHA and every output position are checked before accepting metrics.

Fifteen two-layer cases cover four experts, one through four selected,
16-wide F32 and F16 cases, 32-wide Q8_0 expert matrices, a tied output,
an attention output bias, Qwen2 fallback widths, Qwen3 fused attention,
equal scores and YaRN. Both debug and release on both measured profiles
matched **4,224/4,224** native values (1,920 logits and 2,304 embeddings)
bit-for-bit. Additional checks include non-finite rollback after a layer,
shape/rank/count errors, weight admission, state identity across changed
top-k and mid-routing cancellation.

A separate Windows release CLI smoke used the synthetic models, prompt `ab`,
temperature zero and a five-token cap. `llama-mixtral` hit EOS on its first
completion; `qwen2moe-q8` produced `aakkb` and `qwen3moe-fused` produced
`ldldl`. Those strings check the CLI path, not language quality.

## Safetensors to GGUF

`llama-convert` and `convert-hf-to-gguf` now support the explicit
`MixtralForCausalLM`, `Qwen2MoeForCausalLM` and `Qwen3MoeForCausalLM`
text layouts below, in addition to the prior dense path. The GGUF
architecture for Mixtral stays `llama`. The upstream reference is
ggml-org/llama.cpp `4a32c88fe947583bd873da67a441138944e690a8`,
especially `conversion/{llama,qwen}.py` and the size-class computation in
`gguf-py/gguf/gguf_writer.py`. Original frozen-project inputs are untouched.

* Mixtral: separate `block_sparse_moe.experts.{id}.w{1,2,3}.weight`
  matrices become gate, down and up stacks. Preserve the Llama Q/K
  permutation. The probe uses the local SentencePiece path.
* Qwen: accept separate `mlp.experts.{id}.{down,gate,up}_proj.weight`
  matrices, or packed `mlp.experts.down_proj` and
  `mlp.experts.gate_up_proj` with optional `.weight` suffix. A packed
  `[E,2F,D]` input is split **within each expert**. Bounded seeks read only
  the required stripes from the original retained range. Qwen2-MoE also
  checks the shared FFN and gate. The probes use a local BPE vocabulary with
  explicit tokenizer class and a separate output projection for Qwen2-MoE.
* Expert ids are sorted numerically, not as strings. Incomplete projections,
  duplicate indices/aliases, mixed packing, inconsistent dimensions, zero
  top-k and out-of-range indices fail. Dimensions and layer counts are
  checked before sizing; no allocation uses an unverified product of
  declared experts and layers. Full input and per-output limits still
  apply. The displayed size label counts shared parameters plus one
  expert per block; the conversion report counts every parameter.
* The admitted route requires all layers to be routed, with a common
  expert count and explicit geometry. It does not implement mixed sparse
  and dense layers, arbitrary aliases, quantized source layouts, automatic
  inference of missing HF defaults, auxiliary heads, or generic MoE
  architectures. A successful conversion does not guarantee inference
  support for every output encoding or tokenizer.

```console
cargo test --release --offline --locked -p llama-convert --test moe
convert-hf-to-gguf MoeProbe --model-name MoeProbe --outtype f32 --outfile probe.gguf
rust-llama generate -m probe.gguf -p ab -n 5 -c 64
```

The [36 reference outputs](../fixtures/inference/moe-convert/reference.tsv)
are byte counts and SHA-256s including the full files, not regenerated from
Rust during testing. Use the `source(folder, case)` test helper with a folder
named `MoeProbe` to reproduce each of the six two-layer, 12-expert sources
(the IDs include 10 and 11 to discriminate lexical sorting). For Qwen,
reuse the already pinned GPT-2 conversion fixture vocabulary only; this
is not a pretrained Qwen tokenizer claim. Follow the external
[Gemma capture protocol](GEMMA_CPU.md#safetensors-to-gguf), substituting
`MoeProbe` for `GemmaProbe` and using all six output modes for each
source. The 36 complete files matched on x86-64 Windows and Linux.
The Windows native CLI additionally produced the exact F32 bytes for
`mixtral-half`, `qwen2moe-packed` and `qwen3moe-half`; all three ran a
five-token generation from `ab`. Random weights are not a language-quality
benchmark.
