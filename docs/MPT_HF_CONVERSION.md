# MPT Hugging Face conversion

The native `llama-convert` crate accepts local dense `MPTForCausalLM`
Safetensors checkpoints. It reproduces the frozen MPT converter through
native Rust parsing, metadata construction, vocabulary conversion and tensor
streaming. This document records the conversion contract; runtime graph
support is validated independently.

The behavioral authority is the user-provided llama.cpp archive with SHA-256
`2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122`.
Original `conversion/mpt.py`, `conversion/base.py`, the tensor registry and
the GGUF writer were executed outside the product on native Windows and
GNU/Linux. [provenance.json](../crates/convert/tests/fixtures/mpt-conversion/provenance.json)
records source identities, native dependency environments and capture hashes.

## Frozen behavior

| Area | Implemented behavior |
| --- | --- |
| Dispatch and configuration | MPTForCausalLM; captured Transformers 4.57.6 MptConfig/MptAttentionConfig defaults; normalized aliases, raw-config fallback and nested text-config precedence |
| Metadata | Context, embedding and block counts; fixed four-times-hidden FFN width; query heads, source KV-head presence, fixed norm epsilon, QKV clamp and ALiBi maximum |
| Tensor names | Complete frozen MPT alias registry; common input filtering, canonical names, indexed shards and source insertion order |
| Tensor values | Original linear orientation and fused-QKV order; affine norm weights; position embeddings and optional Q/K norm tensors |
| Output | Auto, F32, F16, BF16, Q8_0, TQ1_0 and TQ2_0 with original shape-dependent fallback |
| Vocabulary | Full GPT2-style BPE attempt, followed by SentencePiece fallback on a checked conversion failure; original special-token metadata and overlays |
| Resource ownership | Existing retained source owners, cumulative input limits, per-tensor working charges and completed-file publication |

The MPT subclass does not emit `general.file_type`. It fixes FFN width at
`4 * d_model` and normalization epsilon at `1e-5`, regardless of the
configuration's expansion ratio or normalization epsilon. It writes ALiBi
maximum zero when ALiBi is false; an explicitly non-null QKV clamp is written
even when zero or negative. These preserve source conversion behavior and do
not imply that every resulting metadata combination is a runnable model.

Successful MptAttentionConfig normalization drops unknown constructor kwargs,
including `kv_n_heads`. Raw configurations and nested attention dictionaries
merged after normalization preserve this key. Configuration aliases map
`hidden_size`, `num_attention_heads` and `num_hidden_layers` to the MPT
fields before serialization. The distinction between normalization and the
raw fallback affects exact metadata and remains covered by independent cases.

PretrainedConfig initialization propagates the attention-implementation
attribute through its sub-configs. A non-null scalar or list attention value
cannot receive that attribute and selects raw configuration before nested
text configuration is merged. A later valid nested attention replacement
does not restore root defaults or alias normalization. Independent cases
distinguish accepted alias behavior and missing root dimensions on this path.

MPT first tries the entire GPT2 vocabulary routine, including special-token
metadata. If it fails, the source attempts SentencePiece and forces:

| GGUF field | Frozen value |
| --- | --- |
| tokenizer.ggml.add_bos_token | false |
| tokenizer.ggml.padding_token_id | 3 |
| tokenizer.ggml.eos_token_id | 1 |
| tokenizer.ggml.unknown_token_id | 0 |

Fields already emitted before a failed BPE attempt retain the original
writer's insertion order. The Rust fallback never bypasses a declared
resource limit; the regression test supplies a valid small SentencePiece
fallback alongside an over-budget BPE to verify this boundary.

The frozen converter rejects activation-scale source tensors after its
MPT-specific rename is mapped again by the common converter. This rejection
is retained and independently captured. Runtime support for scale tensors
already present in a GGUF is a separate concern. Optional position and Q/K
norm checkpoint tensors can be converted even when an inference graph has
additional execution restrictions.

## Independent ordinary corpus

The ordinary offline test reconstructs source files from deduplicated input
bytes, computes Rust outputs independently and compares their complete
lengths and SHA-256 identities against the original files. Original rejected
requests must return a Rust error; platform-dependent exception text is not
used as an equality requirement.

| Per native host | Requests | Accepted files | Rejections | Accepted output bytes |
| --- | ---: | ---: | ---: | ---: |
| Complete MPT conversion | 183 | 126 | 57 | 143,549,601 |

The source-input pack contains 175 unique blobs totaling 11,129,535 bytes.
Every bundled numerical tensor is synthetic. The BPE cases reuse
checksum-pinned GPT-2 tokenizer sidecars; the SentencePiece cases use
independently constructed synthetic vocabulary data. All 126 accepted
Windows and GNU outputs have identical complete-file hashes.
The additional 24 configuration-fallback cases independently capture scalar,
list and invalid attention roots rescued by a nested replacement, including
root alias precedence and required context dimensions.

There are 630 additional independent tensor-map lookups from the original
registry, including every captured alias with weight and bias suffixes and
invalid block-index/name forms. The table/default captures and lookup results
agree on both native hosts.

The corpus covers all output choices, F16/BF16/F64/integer/Boolean source
preparation, quantization fallback widths and full ternary blocks, fusion
requests, vocabulary-only files, bias presence, indexed shards, canonical and
wrapped tensor names, optional tensors, noncanonical ranks, root aliases and
defaults, nested config, raw KV-head rules, clamp/ALiBi values, scalar and
sequence metadata, tokenizer class selection, BPE fallback failures, special
IDs, added-token precedence and signed vocabulary boundaries.

The ordinary fixture allows 1,024 layers to replay an original metadata-only
513-layer request. The product default remains 512 layers. Original malformed
dimension sequences can be preserved by the named source-conversion writer
without being admitted by the strict GGUF reader.

## Unchanged pretrained checkpoint

The external replay uses `hishab/titulm-mpt-1b-v1.0` at revision
`f12166bd26a3097ef84c606b2e79827674d53869`. Its 2,630,426,560-byte
Safetensors file has SHA-256
`fe658a88df6fccc8157cef995689ab92577f2960ad544c00eefe4ed198529b21`.
All downloaded sidecars retain their original bytes and are checked against
upstream Git blob or LFS identities.
[pretrained-acquisition.json](../crates/convert/tests/fixtures/mpt-conversion/pretrained-acquisition.json)
records each immutable URL, size, digest and repository identity.

This model has 24 layers, hidden width 2,048, 16 heads, a 50,000-entry
vocabulary, affine biases and learned position embeddings. Its custom
BNTokenizer class selects the frozen converter's SentencePiece fallback.
No model-repository Python file is fetched or executed. The fallback's
forced token IDs remain part of the frozen conversion contract; byte parity
does not separately establish equivalence to the original HF tokenizer's
generation policy.

Each original capture contains 292 tensors. Complete output identities are:

| Output | Bytes | SHA-256 |
| --- | ---: | --- |
| F16 | 2,641,861,344 | 236c819d8b3d7eab4a188ba0c5c7ce4ad5a527a541a4042d1bac9c8dfeabe205 |
| Q8_0 | 1,413,399,264 | 91f448e00baace84efafd4cd9fe1b5264c08b4493346510d8ac04e9577325ac9 |
| Auto, selecting BF16 | 2,641,861,344 | 43aedcaadf8da66a3653e33283f54bb3f141734fd1a24e759a1518111350320c |

The three files total 6,697,121,952 bytes per native host. The separate
`mpt_pretrained` ignored test verifies pinned input identities before and
after conversion and compares all three complete outputs against the native
original profile. Large numerical input/output files remain external.

Focused MSVC Windows and GNU/Linux validation passed the ordinary corpus in
debug and release mode, all 630 alias lookups, Clippy with warnings denied,
format checks and the separate three-file pretrained replay.
[mpt-conversion-validation.json](mpt-conversion-validation.json) retains exact
commands, source identities and external receipt/log identities.

The model card declares Apache-2.0. The fixture directory retains its
unchanged text, the Apache-2.0 license, source MIT license and GPT-2 Modified
MIT license. [MPT_NOTICES.md](../crates/convert/MPT_NOTICES.md) records attribution.

## Reproduction

After the repository's pinned dependency acquisition, ordinary checks need
no Python, network access or external pretrained weights:

~~~console
cargo test -p llama-convert --test mpt_conversion --offline --locked -- --nocapture
cargo test -p llama-convert --release --test mpt_conversion --offline --locked -- --nocapture
cargo test -p llama-convert --offline --locked
cargo clippy -p llama-convert --all-targets --offline --locked -- -D warnings
~~~

For pretrained replay, set `LLAMA_TEST_MPT_HF` to the unchanged pinned
checkpoint directory and `LLAMA_TEST_MPT_OUTPUT_ROOT` to a fresh external
output root, then run:

~~~console
cargo test -p llama-convert --release --test mpt_pretrained --offline --locked -- --ignored --nocapture
~~~

The ordinary corpus and pretrained test have separate provenance records.
Capture scripts and all original dependencies remain outside the maintained
product. Conversion parity does not close unrelated model families, remote
model acquisition, PyTorch pickle ingestion, pretrained inference, GPU
backends or the repository's full conversion/release gates.
