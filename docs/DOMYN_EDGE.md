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

## Native conversion and published tokenizer

The Rust converter handles `DomynEdgeForCausalLM` with the explicit
`model.layers.{layer}.attention.*`, `feedforward.*` and pre/post norm
layout. It checks one head size and one position class per layer,
requires one common head size for each class, and emits two boolean
patterns. If `sliding_window` is absent, a causal local `window_sizes`
entry counts **preceding** positions and is incremented by one for GGUF.
The upstream converter does not list a fused QKV name for this model,
so requesting `--fuse-qkv` leaves the three projection records separate;
this differs from decoder support for existing fused GGUFs.

Two synthetic three-layer checkpoints with full heads of size 16 and
local heads of size four use the existing GPT-2 test vocabulary. The
[12 complete files](../fixtures/inference/domynedge-convert/reference.tsv)
match the independent converter on GNU/Linux and MSVC/Windows. Use
`source(folder, case)` in `crates/convert/tests/domynedge.rs` to
materialize `domynedge-float` (explicit window) and `domynedge-half`
(inferred window), with the six [Gemma capture modes](GEMMA_CPU.md#safetensors-to-gguf)
and the name `DomynProbe`. The normal Windows CLI additionally generated
five tokens after converting the half input to F32.

An opt-in test uses the actual
[Domyn Edge Teacher IF tokenizer](https://huggingface.co/domyn/Domyn-Edge-Teacher-IF/tree/3f968ac6da88eedcb39c76b2cc1bbd46db84de20),
without weights, downloaded Python modules or remote execution. Set
`LLAMA_TEST_DOMYN_EDGE_TOKENIZER` to the directory containing **only**
`config.json`, `tokenizer.json` and `tokenizer_config.json` from the
specified revision. The test verifies every file hash and copies only
these files into isolated test storage.

```console
cargo test --offline --locked --release -p llama-convert --test domynedge -- --include-ignored
```

For the original use `convert_hf_to_gguf.py DomynProbe --vocab-only
--model-name DomynProbe --outtype f32 --outfile vocab.gguf` against
that same three-file directory and pinned source. The current HF
tokenizer probe has another final assignment for the former `stablelm2`
digest. Only the Domyn Edge extension overrides this decision;
frozen families keep their original mapping. The runtime uses the
current upstream Qwen2 BPE rules for `domyn-edge`.

The 115,272-entry vocabulary output is 6,998,823 bytes, SHA-256
`36b2d3134d287694ad2bd9a77e119ed383c7d30c93ffa00e4eae7d8a973fc5ba`.
Both Rust profiles matched the full file. Both compiled original
libraries agreed on [64 tokenizer calls](../fixtures/inference/domynedge-convert/tokens.tsv);
the Rust opt-in test matched all of them. Each row is the hex byte
sequence passed with an explicit length to `llama_tokenize` on the
original vocabulary-only model, both flags and comma-separated token
IDs (`-` denotes an empty field). Cases cover special markers, spaces,
numbers, case, Unicode, empty input and an embedded NUL. This checks
the tokenizer, **not** full-model accuracy, throughput or chat formatting.
No third-party checkpoint or vocabulary is distributed here.
