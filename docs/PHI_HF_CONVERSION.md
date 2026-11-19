# Phi-2 and Phi-3 Hugging Face conversion

The native Rust converter accepts PhiForCausalLM (Phi-2),
Phi3ForCausalLM (Phi-3), and the frozen Phi4ForCausalLMV text alias.
The authority is the user-provided llama.cpp archive with SHA-256
2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122.

These paths use the existing bounded Safetensors reader, native tokenizer
ingestion, scalar codecs and complete-file GGUF publication. Original Python,
Torch, NumPy, Transformers, Tokenizers and SentencePiece execution is confined
to external comparison tools. Product conversion executes Rust only.

Conversion and model inference have separate contracts. These results do not
close the complete port, backend or release gates.

## Family-specific metadata and tensors

| Selection | Phi-2 | Phi-3 |
| --- | --- | --- |
| HF architecture | PhiForCausalLM | Phi3ForCausalLM; Phi4ForCausalLMV text alias |
| AutoConfig type | phi | phi3 |
| GGUF architecture | phi2 | phi3 |
| Configuration defaults | Transformers 4.57.6 PhiConfig | Transformers 4.57.6 Phi3Config |
| Tensor-map declarations | 329 | 331 |
| Weight orientation | Preserved | Preserved |
| Common QKV fusion | Supported for complete compatible groups, including biases | Supported for complete compatible groups; original fused projection remains fused |
| Vocabulary | Source GPT-2 BPE path | Source SentencePiece path, or exact GPT2Tokenizer class dispatch |

The source Phi-2 override writes context length, embedding length, FFN length
equal to four times hidden size, block count, query heads, KV heads equal to
query heads, affine layer-norm epsilon, partial rotary dimension count, output
file type and add_bos_token=false in that order. The subsequent vocabulary
phase can overwrite the BOS setting while retaining the key's insertion
position, as in the original writer.

Its context lookup prefers n_positions to max_position_embeddings, and its
normalization lookup prefers layer_norm_epsilon to layer_norm_eps. A supplied
intermediate_size or num_key_value_heads does not alter the override's fixed
FFN/KV rules. The original Phi-2 override does not emit rope_theta, general
RoPE-scaling metadata, qk_layernorm or activation metadata.

The source Phi-3 override writes context length, original RoPE context,
embedding length, configured intermediate_size, block count, query/KV heads,
RMS-norm epsilon, partial rotary dimension count, rope_theta, output file type
and sliding window. Missing or null sliding_window writes zero. Tensor
conversion preserves linear orientation, merged gate/up projections and
fused-QKV layout. It does not apply Llama row permutation or GPT-2 Conv1D
transposition.

The numeric-boundary cohort checks valid source products above i64::MAX,
negative products that truncate to zero, and final UINT32 overflow. The native
calculation uses an unsigned 64-bit intermediate after truncation, covering
the full valid quotient range of the UINT32 GGUF fields.

Both source overrides calculate rotary dimensions as
int(partial_rotary_factor * hidden_size) // num_attention_heads, with Python's
integer truncation followed by floor division. Phi-3 supplies a missing
partial factor of one. Raw fallback, root AutoConfig defaults, nested text
merging, explicit nulls and the source's root/full-attention RoPE lookup
distinctions retain their separate behavior.

The native mapping tables retain the frozen declaration order and canonical
aliases. The common source filter, shard/index ordering, prefix selection,
dtype preparation and duplicate-name checks still apply. Mapping a tensor
does not establish that its shape forms a valid inference graph.

## Phi-3 generated RoPE factors

When the source long_factor value is truthy, a non-vocabulary conversion emits
rope_factors_long.weight and rope_factors_short.weight as F32 tensors before
checkpoint tensors. Both factor vectors must have exactly half the computed
rotary dimension count. Their values are converted with the source Torch F32
semantics; original-accepted zeros, negative factors and floating overflow
are preserved as conversion behavior.

The source writes phi3.rope.scaling.attn_factor before the normal general.type
and model metadata. For a context ratio s greater than one, longrope and su use
sqrt(1 + log(s) / log(original_context)); yarn uses 0.1 * log(s) + 1.
For s less than or equal to one, all three use one. Invalid logarithm domains,
missing required fields and unsupported scaling names return checked errors.
These source formulas and final complete bytes are captured on each native
reference environment.

Transformers Phi3Config has its own validator: exactly three rope_scaling
entries, a supported type and numeric short/long arrays of its computed
length. It rewrites legacy su and yarn to longrope when AutoConfig succeeds.
When AutoConfig fails, the original converter falls back to raw configuration;
a raw yarn request therefore retains its different attention-factor formula.
The corpus independently exercises both paths. It also covers the newer
rope_type spelling, malformed factor counts, empty vectors and
vocabulary-only omission of generated factors.

Generated factor vectors are bounded before allocation by the configured
working and output limits. Their parameters, descriptors, alignment, file
size and collision checks participate in the complete conversion plan. No
foreign code is used to calculate these tensors.

## Vocabulary distinctions

Phi-2 always uses the original GPT-2 vocabulary routine and ignores an
adjacent tokenizer.model. The resolved phi AutoConfig supplies the
CodeGenTokenizerFast class when the tokenizer sidecar does not name a class.
The native converter supports the reviewed CodeGen fast tokenizer behavior,
including its default GPT-2 special tokens and source rejection of truthy
add_bos_token. The unchanged official Phi-2 sidecars are exercised separately
from the generic GPT-2 corpus.

Phi-3 checks tokenizer_config.json directly. If that file exists, the
tokenizer_class key must exist. Only its exact GPT2Tokenizer string chooses
the BPE routine; GPT2TokenizerFast and other class names still select
SentencePiece, matching the frozen converter. A missing tokenizer.model then
fails. The Phi4ForCausalLMV text alias uses this same dispatch; this is not
projector or multimodal conversion support.

The Phi-3 SentencePiece path preserves each piece's UTF-8 bytes, F32 score and
source type. It initializes any configured vocabulary padding, then overlays:

1. added_tokens.json;
2. tokenizer_config.json added_tokens_decoder;
3. tokenizer.json added_tokens.

The later source wins at an overlapping index. Unlike the Llama converter,
Phi-3 preserves the literal SentencePiece whitespace marker in overlay
content and uses the explicit special flag without a spelling heuristic.
The two decoder overlays reject high indices; the legacy added_tokens.json
path ignores high indices. Valid negative indices follow source list indexing.
The tokenizer.json overlay also reproduces the source's explicit int(id)
conversion for finite floating, Unicode decimal-string, Boolean and integer
indices. Configured vocabularies smaller than the SentencePiece model fail.

Special-token IDs, chat templates, generation configuration, model-card
metadata, names and common metadata ordering use the existing source-defined
precedence. These behaviors are compared as entire GGUF files, including
vocabulary-only output.

## Independent complete-file corpus

Original source execution produced the expected files before their Rust
comparisons on the captured Windows MSVC and GNU environments.

| Result per native host | Count |
| --- | ---: |
| Complete requests | 220 |
| Accepted complete files | 168 |
| Source rejections | 52 |
| Accepted output bytes | 143,520,895 |
| Original tensor-map queries | 1,332 |
| Deduplicated input blobs | 216 |
| Input-pack bytes | 16,617,202 |

There are 201 general source-driven requests, 13 requests using official
Microsoft sidecars, and six numeric-boundary requests. The tests reconstruct every source input, verify the
packed input identities, run Rust conversion, and compare each complete
output's length and SHA-256. Captured source failures must remain failures.
Every accepted file includes metadata, tensor names, dimensions, alignment,
quantization layout and complete tensor payloads in the comparison.

Coverage includes all seven output selections (auto, F32, F16, BF16, Q8_0,
TQ1_0 and TQ2_0), source scalar input types, incomplete and complete
quantization blocks, QKV fusion, biases, canonical/alias names, filtering,
indexed shards, root/nested/raw/default configuration, absent/null values,
ignored fields, partial rotary dimensions, source LongRoPE variants,
vocabulary dispatch and overlays, original model cards and malformed inputs.

Official Phi-3 sidecars come from microsoft/Phi-3-mini-4k-instruct revision
f39ac1d28e925b323eae81227eaba4464caced4e. The ordinary corpus uses those
unchanged files with synthetic numerical weights. It exercises its actual
32,064-entry vocabulary and source metadata without claiming full pretrained
Phi-3 HF weight conversion.

Run the focused native checks with:

~~~sh
cargo test -p llama-convert --offline --locked phi -- --nocapture
cargo test -p llama-convert --release --offline --locked phi -- --nocapture
~~~

The fixture directory is crates/convert/tests/fixtures/phi-conversion.
Its source environments and immutable capture identities are in provenance.json;
the per-file declaration is docs/phi-conversion-fixture-manifest.tsv.
Validation receipts are in evidence/2026-11-14/phi-conversion.

## Unchanged pretrained Phi-2 acceptance

The external integration test uses microsoft/phi-2 revision
810d367871c1d460086d9f82db8696f2e0a0fcd0. Both original Safetensors shards,
the index, tokenizer files, configuration, model card and license/notice files
are unchanged and checksum-pinned. The fourteen source files are checked
before and after conversion.

| Source shard | Bytes | SHA-256 |
| --- | ---: | --- |
| model-00001-of-00002.safetensors | 4,995,584,424 | 7fbcdefa72edf7527bf5da40535b57d9f5bd3d16829b94a9d25d2b457df62e84 |
| model-00002-of-00002.safetensors | 563,832,976 | 17b98759e4b7953cbcf63ec49be7edbc9b863b57c207d84a52f5d2f5bcfcf6b4 |

The original converters capture these complete files with model_name=phi-2:

| Output | Bytes | SHA-256 |
| --- | ---: | --- |
| F16 | 5,563,096,192 | 403c7b1ce334a5e8f177b75259d6d20269c052fd5d0cf78a9dc9bf0b50c3e2b9 |
| Q8_0 | 2,958,040,192 | d9b00a1f927aa955c991349502a4f118a9b9ef482c4ed7460cc36c8ecc815e2a |
| auto (F16) | 5,563,096,192 | 403c7b1ce334a5e8f177b75259d6d20269c052fd5d0cf78a9dc9bf0b50c3e2b9 |

Each native test compares 14,084,232,576 complete output bytes through exact
length/hash checks. Set LLAMA_TEST_PHI2_HF to the pinned checkpoint directory
and LLAMA_TEST_PHI2_OUTPUT_ROOT to a fresh external output root, then run:

~~~sh
cargo test -p llama-convert --release --test phi_pretrained --offline --locked -- --ignored --nocapture --test-threads=1
~~~

The test creates a phi-2 subdirectory, preserves the generated files and refuses
to overwrite a previous model output directory. The product converter does
not acquire weights or adapt checkpoint inputs. The F16 and Q8_0 files can be
reused by independent runtime validation; conversion checks alone do not
establish inference parity.

## Boundaries and notices

The default shared limits for source tensor bytes, output tensor working
storage, complete output, layers, JSON/sidecar data, vocabulary size and
protobuf fields remain in force. The complete-file writer validates the plan,
writes a temporary output, verifies length and syncs it before publication.
Failure preserves an existing destination under the documented stable-path
namespace contract.

PhiMoE, Phi-3.5 MoE, multimodal projectors, prequantized source layouts, pickle
input, remote-code tokenizers, remote model acquisition, big-endian files and
output splitting remain outside the admitted conversion path. The
Phi4ForCausalLMV text alias does not authorize its vision projector path.
A source-accepted malformed metadata value or factor is not thereby a valid
runtime model. The named source-compatible writer can emit metadata which the
strict GGUF reader intentionally refuses.

MIT notices cover the frozen source and Microsoft sidecars. Apache-2.0
notices cover pinned dependency semantics; GPT-2 tokenizer data retains its
Modified MIT notice. Complete license texts and original model notices are
bundled with the fixture identities. See crates/convert/PHI_NOTICES.md.
