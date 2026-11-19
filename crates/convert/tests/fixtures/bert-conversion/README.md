# Independent dense BERT converter fixtures

Authority: frozen llama.cpp archive SHA-256
2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122.

These files contain original converter inputs, native output identities and
independent Tokenizers/Transformers observations. Expected bytes were captured
from the original before their Rust comparisons. No Rust output is used as an
oracle and no tolerance replaces a complete-file comparison.

| Files | Meaning |
| --- | --- |
| pipeline.json / pipeline.bin | Deduplicated original input blobs and complete output identities for 226 native requests: 148 accepted, 78 rejected; 97,201,473 output bytes per host |
| slow-pipeline.json / slow-pipeline.bin | Ordinary vocab.txt construction, legacy specials and line-ending/error cases: 41 requests, 25 accepted, 16 rejected; 15,762,583 bytes per host |
| aliases.json / generated-tables-provenance.json | 1,572 tensor-map queries, captured BERT alias data and Transformers configuration defaults |
| unicode.json / unicode-flags.bin | All valid Unicode scalars in five normalization modes; native character flags and 410 contexts across 24 normalization configurations |
| wordpiece.json | 61 raw backend and 83 HF class configurations, accepted and rejected requests, exact encoding and decoding outputs |
| pretrained-reference.json | Immutable unchanged BGE input identities; original full F16/Q8_0/auto output identities and independent exact runtime equivalence proof |
| acquisition-sidecars.json / acquisition-weights.json / bge-public-api.json | Official public checkpoint revision, immutable retrieval URLs and original file identities |
| provenance.json | Frozen source/package identities, per-host reports and external capture program identities |
| generated-tables-provenance.json | External table generator and captured-data identities; exact regenerated product table hashes |
| BGE_MODEL_CARD.txt / LICENSE.BGE-MIT.txt / bge-license-provenance.json | Unchanged original model card and linked FlagEmbedding MIT license provenance |
| Other LICENSE/notice files | Frozen source MIT, Transformers/Tokenizers Apache-2.0 and Unicode attribution |

The two synthetic conversion cohorts total 267 requests, 173 accepted files,
94 original rejections and 112,964,056 exact output bytes per host. Windows and
GNU original output identities agree. The backend class corpus separately
retains the one profile-dependent exception-class difference for a rejected
null-normalizer configuration.

Synthetic converter cases are not all runnable inference models. The unchanged
pretrained acceptance is separate: official BAAI/bge-small-en-v1.5 at revision
5c38ec7c405ec4b44b94cc5a9bb96e735b38267a, three complete files totaling
171,854,080 bytes, and exact native/Rust F16 embedding acceptance of 13,056 F32
values. Model weights and native reference executables remain outside git.

See docs/BERT_HF_CONVERSION.md, crates/convert/BERT_NOTICES.md and
docs/bert-conversion-fixture-manifest.tsv for boundaries, reproduction commands,
attribution and the complete checksum inventory. Final Rust logs are under
evidence/2026-11-14/bert-conversion/.
