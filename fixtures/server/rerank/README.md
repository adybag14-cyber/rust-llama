# Frozen original reranking HTTP observations

These files preserve the exact records produced by the independent original
server captures. They contain no Rust-generated expected responses and have
not been rewritten, normalized, filtered or regenerated for the candidate.

| Profile | Bytes | SHA-256 |
| --- | ---: | --- |
| windows-msvc.json | 348950 | `b09f55d4564f22a7cd379d1722a27b12c9793a7ac85aeefa9809d57bf1c277c3` |
| linux-gnu.json | 353741 | `0d176dddb18c846faa80c31c54b1ff9f25c5e23929a6a8fb6c3bb02dc49c6b46` |

The frozen source archive SHA-256 is
`2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122`.
The original-only capture helper is 16753 bytes with SHA-256
`f919852b1de39e1011ed5ff3e1351c7742a04c56ed78c21374379493ba6e9594`.
Its request plan is 19001 bytes with SHA-256
`83f1d7c092a98a78118903c9d1776216c0b5b9a1b27ed55c500b967e778480cc`.
Each record retains the original executable/library/model/source identities,
arguments, environment changes, bounded logs, raw responses and score words,
before/after rehashes, and owned-process cleanup result.

The existing native owner ran both captures with no product source changes.
All five original servers in each capture and their outer process owners were
closed. The MSVC owner report is 3029 bytes, SHA-256
`1daf4348eff65a6d0b7b0e2bd608479f80a5137138e493938e9ff9a736fea8c8`;
the GNU owner report is 2591 bytes, SHA-256
`61619e5a11801e4dd2ce37b760e49601cc31a8dd2c8c160e6e5b37a995e4b38b`.
Both source witnesses use SHA-256
`c229de7baa247fe0597aae31f39c5d5892c80587ec8d21c2128495715f3d6034`.

## Captured scope

Each profile has 142 cases over the existing tiny `rank-full`, `rank-one`,
`rank-no-bias`, `rank-dense-only` and `rank-mean-u32` encoder fixtures. The full
classifier has 98 cases; each other variant has 11. Of the 142 captured HTTP
responses, 122 are successful and 20 are expected bad requests. The request
plans and statuses agree between profiles. Exactly 105 response bodies and
score records agree; 37 differ. Profile-specific records must remain separate.

The cases cover four route aliases, Jina/TEI JSON, ambiguous documents/texts,
object/text-array inputs, top_n conversions/defaults/zero, raw classifier score
and ordering, exact token usage, return_text type handling, malformed inputs,
special-token spellings, and all-equal document counts 2, 16, 17, 24, 32 and 64.
Native tie order is observed twice for each size, with TEI variants and selected
top_n truncations. No native integer-overflow or named-template claim is made.

## Rust consumption and acceptance

The ordinary `crates/llama-server/tests/rerank_oracle.rs` test consumes all cases
for its corresponding target. It makes 135 reranking HTTP requests; the seven
original `/tokenize` cases validate the tokenizer component directly with their
recorded flags. They do not qualify the still-bounded tokenizer HTTP interface.
The standalone `verify_rerank_oracle` example uses the same Rust consumer.

Both consumers require the exact record and model hashes, successful original
capture, unchanged original inputs/controls, and a matching native target.
HTTP statuses, JSON field sets, texts, counts, indices and order compare exactly.
Only classifier scores use the unchanged synthetic encoder component budget:
absolute error no greater than `2e-6 + 2e-6 * abs(reference)`. The budget was
fixed before candidate evaluation. Exact float-word agreement is reported
separately. No case is removed or declared passing on an unsupported response.

Passing these tests would establish this bounded synthetic cohort, not a
pretrained, multimodal, all-architecture or all-backend acceptance result.
The matching OS/ABI check does not by itself attest the complete compiler,
libc/libm, CPU, or native execution environment; the coordinator must record
those identities with each run. Original build-time STL header byte identities
remain unclosed as described in `docs/RERANKING.md`.
