# Dense BERT HF conversion

## Admitted behavior

The native Rust converter accepts local Safetensors checkpoints selecting
`BertModel`, `BertForMaskedLM` or `BertForSequenceClassification`.
Its authority is the original user-provided llama.cpp archive with SHA-256
`2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122`,
the frozen `conversion/bert.py` and common converter, and the captured
Transformers 4.57.6 / Tokenizers 0.22.2 dependency behavior. The Rust product
does not run or link these external implementations.

This path preserves the following source behavior:

- Dense BERT metadata, including noncausal attention, layer/head dimensions,
  token types, absolute position embeddings, layer normalization and the
  original metadata ordering and scalar/array types.
- All 298 captured BERT tensor-map rows, checked by 1,572 native alias queries;
  the selected subclasses' prefix handling, legacy gamma/beta aliases,
  pooler/position-ID/MLM-head filtering and source-defined classifier mapping.
- Transformers configuration defaults and integer-key normalization of
  `id2label`, including raw nested-configuration differences, numeric ordering,
  equivalent-key replacement, default-label suppression and retained label
  types. Classifier labels determine the source classifier tensor path.
- Sentence-transformer mean, CLS and last-token pooling sidecars with the
  original precedence. Empty iterable module descriptions follow the native
  no-entry path; invalid nonempty module descriptions remain errors.
- BERT WordPiece vocabulary ingestion, source phantom-space/prefix rewriting,
  special token metadata and the actual frozen tokenizer-identification probe.
  Saved tokenizer JSON and the ordinary local `vocab.txt` constructor are
  covered independently.
- The existing little-endian F32, F16, BF16, Q8_0, TQ1_0, TQ2_0 and automatic
  output modes, source shape-based fallback, vocabulary-only output and
  completed-file publication guarantees.

The WordPiece implementation charges work and allocation budgets. It reproduces
native clean-text handling, Chinese-character boundaries, canonical
decomposition/accent stripping, captured lowercase mappings, punctuation
splitting, greedy subword matching, maximum word length, missing-unknown errors,
added token matching and WordPiece decoding. Native class overrides occur after
the original saved added-token patterns are constructed. Decoding discards
unknown IDs and applies WordPiece cleanup at the source-defined stage; class
cleanup uses the captured Python truth semantics.

The shared canonical decomposition data retains its Unicode 9 identity.
BERT-specific flags, lowercase mappings and normalization output are independently
captured from Tokenizers rather than assumed to use the Rust compiler's Unicode
version. Unicode license texts and dependency licenses are preserved.

## Independent whole-file oracle

The complete original converter ran before the corresponding Rust comparisons
on x86_64 MSVC Windows and x86_64 GNU/Linux. The original source files, Python
environments, immutable script hashes, package versions, source input hashes and
actual output bytes were retained outside the product. Native builds and
reference programs were not copied into the implementation.

| Cohort, per native host | Requests | Accepted | Rejected | Exact output bytes |
| --- | ---: | ---: | ---: | ---: |
| Saved tokenizer JSON, tensor/configuration/metadata variations | 226 | 148 | 78 | 97,201,473 |
| Ordinary `vocab.txt` constructor and legacy sidecars | 41 | 25 | 16 | 15,762,583 |
| Combined synthetic conversion corpus | 267 | 173 | 94 | 112,964,056 |

Every accepted output is checked by complete file length and SHA-256, including
metadata, tensor ordering, alignment, dtype conversion and tensor payload.
Every captured original rejection must also fail in Rust. The tests verify all
packed input blob offsets, lengths and identities. Host output identities agree
for these cohorts; both source-host reports remain recorded.

The synthetic tensors exercise converter behavior and do not establish valid
inference graphs for every malformed metadata variant. Some configurations
intentionally use a small synthetic embedding tensor with a full official
vocabulary. Likewise, source-compatible nested-array metadata is a conversion
wire contract; strict GGUF readers may reject that original output.

The additional backend/class evidence is:

| Independent cohort | Coverage |
| --- | --- |
| Unicode flags | Every 1,112,064 Unicode scalar; the 1,114,112-byte indexed table also reserves surrogate positions |
| Normalization | Five independent exhaustive scalar modes and 410 contextual inputs across 24 flag combinations, totaling 9,840 contextual outputs |
| Raw WordPiece backend | 61 configurations: 49 accepted and 12 rejected; 2,924 successful encoding requests plus independently captured decoding requests |
| HF BERT tokenizer classes | 83 configurations: 64 accepted and 19 rejected; 3,840 successful encoding requests with original decoder output |
| Tensor aliases | 1,572 native queries |

The complete corpora retain failed encoding requests as well as failed
constructors. One original null-normalizer class rejection has a different
Python exception class on the two native environments. Both native failures are
preserved; portable Python exception wording is not a Rust API guarantee.

Ordinary tests run without Python, model downloads or external native binaries:

~~~console
cargo test -p llama-convert --offline --locked --lib hf_bert_reference:: -- --nocapture --test-threads=1
cargo test -p llama-convert --offline --locked --test bert_conversion -- --nocapture --test-threads=1
cargo test -p llama-convert --release --offline --locked -- --nocapture --test-threads=1
~~~

The fixture inventory is
[bert-conversion-fixture-manifest.tsv](bert-conversion-fixture-manifest.tsv).
The [fixture README](../crates/convert/tests/fixtures/bert-conversion/README.md)
explains its packs and provenance. Final validation logs and source identities
are under `evidence/2026-11-14/bert-conversion/`.

## Unchanged pretrained checkpoint acceptance

The public official checkpoint is
[BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a),
revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`.
Its 133,466,304-byte `model.safetensors` has SHA-256
`3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad`.
The ten unchanged sidecars total 1,039,636 bytes. Public API identity, immutable
acquisition URLs, model card, original file hashes and license provenance are
retained in the fixture directory. No model weights enter git.

Both original converter hosts consumed the unchanged checkpoint directory
`public-bge-checkpoint`. That basename is part of the exact contract because
the source derives `general.name` from it.

| Original output | Tensor count | Bytes | SHA-256 |
| --- | ---: | ---: | --- |
| F16 | 197 | 67,582,848 | `5970c12bdb3236c973fd7b22f4c55ea9d0d94d91c601ead731459ede758d67f6` |
| Q8_0 | 197 | 36,688,384 | `48c26e6cdb727b868e3ea7b4a53de5edd741083c37ae847c583a5e3e79e62c1f` |
| Automatic | 197 | 67,582,848 | `5970c12bdb3236c973fd7b22f4c55ea9d0d94d91c601ead731459ede758d67f6` |

The three complete files total 171,854,080 bytes per native host. The permanent
ignored conversion test verifies every input file before and after conversion,
then compares each complete output against this original-derived identity.
It also exercises replacement of an existing destination sentinel and checks
that publication leaves no temporary output.

### Exact runtime acceptance of the new F16 output

The existing frozen BERT C API embedding oracle independently loaded the newly
converted F16 file on both native hosts, with one CPU thread, no offload, no mmap
and no embedding normalization. It captured all token vectors and mean, first
and last pooling for the three existing BGE prompts and their token IDs.

Those newly captured outputs contain exactly the same 13,056 F32 bit patterns
as the earlier BERT runtime reference: 25 token vectors and nine pooled vectors,
each with 384 elements. The new GGUF's metadata/file identity differs from the
historical GGUF, so this was remeasured rather than inferred. The original
executable/library identities, request, new model hash, new output hash and
zero-difference comparison are in `pretrained-reference.json`.

The new permanent ignored test loads the Rust-converted F16 file through
`llama-inference`, checks its exact file identity, tokenization, 512-token
context and CLS default pooling, then checks all 13,056 values with
`f32::to_bits()`. Reusing the existing historical reference bytes avoids
duplicating identical numerical data; their complete hash and the independent
new native equivalence proof are checked. The historical inference test's
tolerance and expected data are unchanged.

Run the conversion before its dependent runtime check:

~~~console
# Input basename must be public-bge-checkpoint.
export LLAMA_TEST_BERT_HF=/external/public-bge-checkpoint
export LLAMA_TEST_BERT_HF_OUTPUT=/external/fresh-bert-output
cargo test -p llama-convert --release --offline --locked --test bert_pretrained   frozen_bert_pretrained_complete_conversions -- --ignored --nocapture --test-threads=1

export LLAMA_TEST_CONVERTED_BERT=/external/fresh-bert-output/f16.gguf
cargo test -p llama-convert --release --offline --locked --test bert_pretrained   frozen_converted_bert_exact_embeddings -- --ignored --nocapture --test-threads=1
~~~

Use the corresponding environment syntax on Windows. Output directories must
be fresh. These tests require the explicitly pinned external files and are not
ordinary offline CI prerequisites.

## Boundaries and provenance

CamemBERT, RoBERTa, DistilBERT and the other named BERT subclasses have distinct
conversion behavior and remain outside this slice. PyTorch pickle input,
arbitrary custom tokenizer programs or unimplemented tokenizer pipeline
variants, explicit alternate slow-tokenizer construction schemes, executable
remote code and unimplemented upstream converter flags remain unsupported.
Supported constructor normalization and special-token behavior is defined by
the captured corpus and the bounded Rust API, not by a claim to execute every
Transformers extension.

The pretrained acceptance certifies this unchanged BGE embedding checkpoint and
the admitted dense conversion path. It does not certify classifier-head
inference, every BERT-family model or embedding quality. Full project release,
architecture and conversion gates remain open.

Attribution is in [BERT_NOTICES.md](../crates/convert/BERT_NOTICES.md).
The frozen source uses MIT; Transformers and Tokenizers retain Apache-2.0 and
their notices; Unicode data retains its license. The public BGE card declares
MIT and links FlagEmbedding. Its complete MIT text was independently retained
from FlagOpen/FlagEmbedding revision
`897baa67c0ffddbfccf4e6776ff55310d67809d4`, with API/blob provenance.
The Rust implementation remains under the repository license.
