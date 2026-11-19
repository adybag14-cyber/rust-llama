# User-model initialization and retained payload qualification

The unchanged original public C callers captured 57 main requests and 6 retained
payload requests on both MSVC and GNU before this Rust implementation was
admitted. Four actual Rust libraries repeat all 63 requests: 252 native requests,
240 complete exact JSON/raw-artifact replays and 12 checked source assertions.
Each library exposes the expected 327 symbols. The four library artifacts,
sixteen selected test executables, actual compiled/executed test censuses,
strict Clippy results and native process receipts are bound in validation.json.

The factory supports the admitted dense Llama F32/F16/BF16 metadata and tensor
layouts. Stable Rust-owned descriptors and payload storage survive caller
metadata destruction and model-handle release while an owned context remains.
Live writes are detected before subsequent use; model snapshots are published
only after complete validation, preserving prior context outputs and KV state.
The retained corpus covers writes before and after context creation, reuse,
clear, new contexts and save/reload. Original callback order, duplicate RoPE
descriptor roles, scalar metadata and saved raw tensor bytes remain observable.

The three original assertion requests (missing feed-forward dimension, missing
attention-head count and null metadata) become checked nonfatal Rust failures.
Their original abort evidence is preserved unchanged. No numeric tolerance or
replacement expected output is used. These structural requests do not establish
all pretrained models, packed-weight user factories, optimizer APIs, other
architectures or complete port coverage. Full-port release gates remain open.

All original and candidate raw output files, logs and receipts are retained
byte-for-byte in two deterministic archives. Each archive contains manifest.json:
its logical_files table maps each original logical name to an exact length,
SHA-256, archive name and regular physical member. Identical payloads appear
once per content hash. Candidate outputs equal to original objects refer to
original-fixtures.tar.gz, whose complete hash is bound in the evidence manifest.
Keep both archives together. These references are manifest data, never tar links.

Original request files, seed models and the 28 admitted GGUF prerequisite fixture
files are included in original-fixtures.tar.gz. Qualification receipts, complete
candidate results, five failed earlier attempts, and source provenance are in
qualification-evidence.tar.gz. The exact 22 admitted Rust files, reviewed
controllers, unchanged native callers, recovered packager and licenses are inert
.txt members. Library, test-executable and toolchain bytes are freshly rehashed
but not copied into the archives; their identities remain in validation.json and
retained-inputs.json. The complete qualification source/fixture manifest binds
the unchanged checkout that produced these results.

Packaging executes no compiler, test, model or native library, and writes no
repository files. Its only process queries are the reviewed read-only Git checks.
Publication is an atomic create-only rename within the new external directory.
Failed publication attempts retain their own report and incomplete staging data.
