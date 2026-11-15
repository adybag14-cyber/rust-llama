# Continuation integration evidence

The root integration preserves all qualified newer Devbox commits, including
Gemma-1 native contexts, BERT conversion, native CPU scheduling and NUMA.
The original frozen ZIP remains unchanged. This directory records integration
checks; component proofs retain their original source and binary identities.

## Evidence and manifest audit correction

The initial audit-review-v1 run passed formatting, conformance units and strict
Clippy, then rejected previously unclassified legacy evidence. Every one of
25 compressed archives and 104 raw captures was reviewed as data or logs.
The independent review receipts are scheduling-archive-review.json,
hash-archive-review.json and raw-capture-review.json. They record exact
path, size and SHA-256 identities. The archive reviews inspect all 823 regular
members against their preserved manifests; there are no executable members,
links or path traversal. Raw captures include parsed JSON/SSE, exact original
CRT hexadecimal streams, generated token bytes and native launch receipts.
The CPU threadpool MIT license is classified separately.

The Rust package audit permits only these reviewed paths and verifies the
complete bytes against hard-coded hashes, even if a supplied precomputed
digest is forged. Unknown compressed and binary evidence paths remain
unclassified. Earlier evidence bytes and filenames are unchanged.

The audit-review-v2 source/dependency audit passed. Its subsequent fixture
check exposed the newer Gemma manifest's explicit path/bytes/sha256 schema.
The central parser now accepts that exact integrity-only schema while
making no inferred provenance claim. Regression checks cover wrong sizes,
changed bytes, duplicate rows, malformed hashes and unsafe paths.

The final audit-review-v3 passes all six recorded stages: formatting,
19 conformance units, strict all-target Clippy, release xtask build, complete
source/dependency audit and complete fixture integrity. It verifies 1,359
fixture files through 1,374 declarations in 42 manifests. Its report names
the parent revision 9c30f466d09b82204e9d877d98b2734b4995761f and its
execution-inputs.json binds all 487 selected actual source/build files,
including the then-uncommitted repair. Those inputs are unchanged after
execution. Full merged model/workspace acceptance has separate receipts.

All three attempts, their actual logs, input manifests and external drivers
are retained. Python files have an inert .txt suffix and are provenance only;
they are neither maintained product implementation nor runtime dependencies.
No full-port or complete release gate is closed by these checks.
