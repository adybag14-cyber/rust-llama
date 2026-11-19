# Gemma and Gemma2 Hugging Face conversion

The native `llama-convert` crate accepts local dense `GemmaForCausalLM` and
`Gemma2ForCausalLM` Safetensors checkpoints. This document records their
frozen conversion contract and independent evidence. It does not close the
full T04 conversion track or the complete port's release gates.

The behavioral authority is the user-provided llama.cpp archive with SHA-256
`2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122`.
Original `conversion/gemma.py`, `conversion/base.py`, the GGUF writer and
tensor registry were executed outside the product on native Windows and
GNU/Linux. The Rust product neither invokes nor links those implementations.
[provenance.json](../crates/convert/tests/fixtures/gemma-conversion/provenance.json)
records their identities, native package environments and capture hashes.

## Implemented behavior

| Area | Frozen behavior reproduced |
| --- | --- |
| Architecture and defaults | Gemma and Gemma2 class dispatch; captured Transformers 4.57.6 defaults; root AutoConfig normalization and raw-config fallback; nested text config precedence |
| Metadata | Separate family metadata override, exact key insertion order and types; explicit `head_dim` key/value widths; source scalar and homogeneous sequence dimension fields |
| Gemma2 metadata | Attention and final-logit soft caps and sliding-window length |
| Tensor names | Complete frozen Gemma and Gemma2 alias registries, common name filtering and family-specific exact output-head filter |
| Norm weights | Add one to retained F16 or prepared F32 values before output encoding, including source half rounding and native NaN payload behavior |
| Output | Auto, F32, F16, BF16, Q8_0, TQ1_0 and TQ2_0, source shape-dependent fallback, sharded input and compatible QKV fusion |
| Vocabulary | Required SentencePiece model, source added-token overlays, special IDs, chat templates and forced disabled space prefix |
| Publication | Existing bounded planning, per-tensor streaming and completed-file publication contract |

The metadata override intentionally does not inherit the common converter's
RoPE-frequency/scaling fields. It also does not emit an embedding-scale field.
The frozen Gemma2 converter does not serialize `query_pre_attn_scalar`.
These observations concern HF-to-GGUF conversion; runtime graph behavior has
its own source authority and validation.

An absent raw `num_key_value_heads` may use the query-head value. An explicit
null remains null and is rejected by the frozen metadata writer. Successfully
normalized config defaults remain distinct from the raw fallback. Gemma2's
optional layer-type validation follows the captured constructor, including
the source distinction between supplied and generated layer lists.

The subclass skips only the exact raw name `lm_head.weight`. It does not
silently discard wrapped output-head names. The norm adjustment applies to
the filtered source name ending in `norm.weight`, before canonical mapping
and final norm F32 output selection. Retained half inputs must round after
adding one, before promotion to F32. Merely promoting and then adding one
would produce different complete output files.

The original Gemma first-generation vocabulary path constructs a second
special-vocabulary object with legacy fill-in-the-middle defaults. Four old
writer setter names no longer exist in the frozen writer; the actual output
contains its EOT default/override, with default ID 107. Gemma2 omits this
second special-vocabulary pass. Both force
`tokenizer.ggml.add_space_prefix = false`. Negative vocabulary sizes retain
the original empty-range and signed added-token-index behavior within the
Rust ingestion limits.

## Independent corpus

The ordinary offline integration test reconstructs source files from a
deduplicated pack of input bytes. It computes every Rust output independently
and compares its full length and SHA-256 with the original output. Rejected
source requests must also return a Rust error; exception text is not treated
as a portable contract.

The synthetic source tensors and original request definitions cover:

- All seven output selections; F16, BF16, F64, signed integer, U8 and Boolean
  input preparation; full quantization blocks and fallback widths.
- Exact head filtering, canonical aliases and wrapped names, indexed shards,
  common ignored tensors, unknown aliases and noncanonical tensor ranks.
- Defaults, explicit nulls, missing/unknown model types, nested config,
  scalar and nested-array metadata, Gemma2 layer lists and soft-cap fields.
- Synthetic SentencePiece data, added-token ordering, special ID overrides,
  multiple named chat templates and negative vocabulary/index boundaries.
- Every one of the 65,536 half bit patterns through each family's norm
  adjustment, plus F16/F32 vector/tail lengths around native dispatch widths,
  signed zeros, infinities, signaling/quiet NaNs, payloads and rounding cases.
- Unchanged public Gemma tokenizer data, including a vocabulary-only capture
  with the public Gemma2 configuration sidecar unchanged.

| Original cohort, per native host | Requests | Accepted files | Rejections | Accepted output bytes |
| --- | ---: | ---: | ---: | ---: |
| General family conversion | 208 | 170 | 38 | 11,962,498 |
| Array metadata, negative vocabulary and half tails | 184 | 150 | 34 | 3,133,243 |
| Nested dimension metadata | 24 | 14 | 10 | 115,670 |
| Unchanged public Gemma tokenizer sidecars | 5 | 5 | 0 | 30,263,293 |
| Total | 421 | 339 | 82 | 45,474,704 |

The source-input pack holds 302 unique blobs totaling 23,763,919 bytes. There
are another 1,334 independent tensor-name lookups. Windows and GNU original
results agree on every accepted complete-file identity in this corpus.

The NaN behavior is qualified on the captured x86_64 MSVC Windows and x86_64
GNU/Linux profiles. The portable profile rejects unverified NaN norm
arithmetic before mutating its buffer. It does not claim an unmeasured host's
native tensor arithmetic profile.

The source-conversion metadata writer preserves the original writer's
nested arrays for malformed-but-accepted source dimension fields. Such
original-compatible files are not thereby admitted by the strict native
GGUF reader. Existing fixed nesting and allocation bounds still apply.

## Public tokenizer provenance and terms

The public sidecar capture uses `unsloth/gemma-2-2b-it` at immutable revision
`457f2e15bf550c227ce6ad86e2ec108d3e42c106`. Its model card identifies the
Gemma license. Downloaded bytes are checked against the repository's Git
blob or LFS identities.

The unchanged SentencePiece file is 4,241,003 bytes with SHA-256
`61a7b147390c64585d6c3543dd6fc636906c9af3865a5548f27f31aee1d4c8e2`.
This matches the public official `google/gemma-2b` API's LFS identity at
revision `9cf48e52b224239de00d483ec8eb84fb8d0f3a3a`. Only public API metadata
was queried from that official gated repository.

[public-sidecar-acquisition.json](../crates/convert/tests/fixtures/gemma-conversion/public-sidecar-acquisition.json)
records the immutable URLs, identities and license-page retrievals. The
fixture directory retains the unchanged mirror model card, full Gemma Terms
of Use, incorporated Prohibited Use Policy and required Gemma notice. The
Gemma data remains subject to those terms; the Rust implementation retains
the repository license. Synthetic configs that reuse the real tokenizer are
disclosed as such in the capture and fixture manifest.

Numerical weights in every bundled Gemma conversion case are synthetic.
This corpus establishes converter and real-tokenizer compatibility; it does
not establish unchanged pretrained HF-weight conversion, inference quality,
all Gemma descendants, Gemma3, CodeGemma-specific behavior, multimodal
conversion, recurrent variants, or every upstream converter option.

## Large-vocabulary resource limits

The pinned public Gemma2 config declares 256,000 vocabulary entries, hidden
width 2,304 and BF16 weights. A BF16 embedding with those dimensions is
1,179,648,000 bytes (1,125 MiB), which exceeds the existing default 1,024 MiB
input-tensor bound. The converter's conservative accounting for prepared,
joined and encoded tensor buffers also requires a working budget above the
default 2,048 MiB for that shape.

Callers converting such a checkpoint must set suitable
`Limits::max_tensor_input_bytes` and `Limits::max_working_bytes`, or the CLI
options `--max-tensor-input-mib` and `--max-working-mib`. The allocation
budget is not an RSS guarantee. The public vocabulary-only capture does not
exercise these large numerical allocations; unchanged pretrained HF-weight
conversion remains separately unverified.

## Reproduction

After the repository's pinned dependency acquisition, ordinary Rust checks
need no Python, network access or external model weights:

~~~console
cargo test -p llama-convert --test gemma_conversion --offline --locked -- --nocapture
cargo test -p llama-convert --release --test gemma_conversion --offline --locked -- --nocapture
cargo test -p llama-convert --offline --locked
cargo clippy -p llama-convert --all-targets --offline --locked -- -D warnings
~~~

`crates/convert/GEMMA_NOTICES.md` identifies the frozen source and captured
configuration dependencies. The original capture programs, native reference
environments and generated GGUF files remain external. Immutable reports and
execution receipts are retained as evidence. No tolerance was relaxed and
no Rust-produced output serves as an original oracle.
