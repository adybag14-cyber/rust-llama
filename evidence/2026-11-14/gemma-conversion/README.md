# Gemma conversion evidence, 2026-11-14

The frozen original Gemma/Gemma2 converters produced 421 requests on each
native host: 339 accepted complete files totaling 45,474,704 bytes and 82
original rejections. Every accepted Windows/GNU output identity agrees.
The bundled input corpus has 302 unique blobs, 23,763,919 bytes, and another
1,334 independent original tensor-name queries.

## Final Rust validation

- Windows and GNU complete release converter suites each passed 66 tests,
  with 11 pre-existing external-model tests ignored. These suites exercise
  the full existing converter regression corpus and the new Gemma cases.
- Windows final Gemma debug reproduced all 421 requests. The cancelled
  broader Windows debug run also completed all 43 library tests and Gemma,
  plus the completed legacy suites listed below.
- GNU focused debug passed the 43 library tests and Gemma integration test,
  with four pre-existing external-model library tests ignored.
- Strict all-target converter Clippy passed on both native hosts. The pinned
  Rust formatter check passed.
- validation-summary.json and per-run report/stdout/stderr files retain the
  exact commands, Cargo versions, elapsed times and source-file identities.

The original broad Windows debug job was cancelled to release shared build
resources after its completed tests had been recorded. It is partial debug
evidence, not a complete-crate debug success. The completed suites were the
library, BLOOM, codec, Falcon, Gemma, GPT, Phi, publication pipeline and Qwen.
StarCoder was in progress and is excluded. partial-debug/windows preserves
the unmodified initial report and logs, with the explicit cancellation
receipt. The full StarCoder corpus passed in each complete release suite.
No original expected output, test assertion or tolerance was changed.

## Original source and provenance

oracle-summary.json records every original capture cohort, its complete
report identity and immutable-input checks. oracle-run-receipts.json retains
the external command outcomes and stdout/stderr identities. Two initial
public-sidecar harness invocations failed with a quoting SyntaxError before
producing a corpus; corrected public-v2 captures produced the five public
sidecar cases on each host. Those setup failures remain visible in receipts.

The corpus includes synthetic tensors and synthetic/public vocabulary data.
The unchanged public Gemma SentencePiece/tokenizer sidecars were acquired
from a pinned ungated mirror, checked against Git/LFS object identities,
and preserved with their complete Gemma terms, incorporated use policy,
required notice and model card. See the fixture acquisition manifest.

Numerical weights are synthetic. Unchanged pretrained HF-weight conversion,
large-vocabulary embedding allocation, inference quality and full T04 closure
are not established by this evidence.

## Development failures retained

development-failures/debug-v1 captured incorrect generic null KV-head
fallback for Gemma. The family now preserves the frozen source's explicit
null rejection. debug-v2 captured canonicalized half NaN payloads after norm
offset arithmetic. The implementation now preserves the native sign/payload
and explicitly quiets signaling inputs before promotion, verified across
all 65,536 half bit patterns and native vector/tail lengths. These were
implementation corrections; the independent original expectations stayed
unchanged.

All executable reference harnesses, original builds, Python packages and
generated GGUF outputs remain outside the maintained product under
C:\Users\adyba\rust-llama-reference\continue-20261114c\gemma-convert.
external-program-identities.json pins their bytes without importing a
foreign implementation into the product. The authoritative source identities,
package environments and full-file expectations are retained in
crates/convert/tests/fixtures/gemma-conversion/provenance.json and pipeline.json.
