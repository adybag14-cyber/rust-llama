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

## Additive MPT integration review

The qualified MPT runtime commit 2ffde69ea5633423f7698a033eb72d2706275ce8
is integrated as 4e794e8b29471d4e039a6e048433721d6806cf18. Its shared
model/context/loader changes are additive; the newer Gemma native contexts
and NUMA graph scopes remain intact.

The qualified converter commit eb1cd8aff3b3628ef2350ab9608c8215ef50a38f
was merged with the newer BERT converter in a separate worktree, producing
9d1ca755d2ecde7bc24a5398442445e2d53f5ec4. The reviewed shared diff and
32 static preservation checks are retained in mpt-merged-shared.diff.txt
and mpt-merge-review.json; mpt-merge-commit.json binds the resulting commit.
All twenty new MPT files retain their qualified bytes. BERT's profile-aware
label normalization, classifier tensor rewrites, WordPiece provenance and
pipeline behavior are preserved. These static checks are separate from the
combined workspace and pretrained conversion-to-runtime acceptance.

## Latest GGUF metadata preservation

The newer qualified Devbox commit
56eaf88825b3152dce588e2f756858aadac80a0c is integrated as
4631520c086ba6180c81ce3d978717ecdde7a6d2. Its safe metadata owner and
45 C helpers are additive; the existing NUMA declarations and current
252-llama/nine-GGML inventory are preserved. The combined expected export
set contains 310 names. The original component's 307-export receipts remain
unchanged and retain their historical source identity.

gguf-metadata-capture-review.json records the independent review of all
140 component-manifest members and all 94 additional raw process streams.
Those streams total 57,027 bytes: 47 are empty and 47 contain ASCII output.
The root independently rehashed the copied files against that receipt. The
package audit admits their exact path/hash pairs, bringing the reviewed raw
capture set to 198 files alongside the 25 reviewed archives. No arbitrary
binary filename or extension is accepted.

The first final-matrix job, job-1794706161643-b3d109b1-857, was cancelled
while queued, before any build or test started, to include this newer work.
Its startedAtUtc is null. A fresh combined matrix must bind the integrated
source and include the 310-name native export check and metadata replay;
the earlier component result is not a substitute for that acceptance.

The later gguf-pin-review-v1 receipt records the exact new pin inputs,
formatting and all 19 conformance units passing on MSVC. It preserves its
actual before/after file hashes, raw logs and inert external driver. This is
a focused audit regression; full merged runtime acceptance is separate.

## Latest Qwen native-context preservation

The clean qualified Devbox commit
2a66c2fbcfe8e58ba24fffaff5a9eaefe1bb753b is integrated without manual
source conflict resolution as e2ea612e557bca52b3f60aacbad4cedbf3221cff.
An independent read-only review matched all 468 guarded Rust/TOML/lockfile
identities to the component worktree. The actual shared graph diff was also
reviewed separately. Existing Gemma behavior, NUMA graph scopes, MPT admission
boundaries and the 2 GiB C decoded-weight cap are preserved. There are no new
exports in this component.

The component's native release proofs retain 122 original requests per host:
108 exact executions and 14 explicit rejections, 921,880 F32 output words and
29,679,994 captured bytes. Its raw archives and source-bound receipts retain
their original identities. The final merged debug/release C replay is separate.
Public Qwen pretrained tests use the high-level API's explicit 3 GiB budget;
those results do not imply native C pretrained admission.

qwen-native-context-archive-review.json checks all fourteen Qwen archives,
18,719,927 compressed bytes and 24,382 regular members totaling 131,506,180
bytes. Every member matches its original/candidate manifest; paths are safe
and unique, and no links, devices, sparse files or unclassified members are
accepted. The root rechecks all archive and manifest identities before the
focused pin regression. This brings the exact archive set to 39 alongside
198 reviewed raw captures; the package policy grants no extension-wide role.

The qwen-pin-review-v1 run verifies the root's exact archive and manifest
bytes, unchanged audit inputs, formatting and all 19 conformance units. Its
raw logs and inert driver are preserved here. The later combined matrix
binds the complete source rather than inheriting component acceptance.
