# Frozen GGUF callback and file observations

The 1,498 requests were prepared independently before the Rust implementation.
The unchanged frozen-header C++ caller executed every request against the pinned
original MSVC and GNU libraries. The matrices contain 896 callbacks, 380 FILE
readers, 74 filename readers, 108 FILE writers and 40 filename writers per host.
All 52,300 callback calls, including their offsets, requested lengths and return
counts, are identical across the two original profiles. Requests cover scalar
and chunk ordering, short reads, declared sizes, malformed headers, relative
alignment at nonzero FILE origins, cursor/EOF/error effects, caller ownership,
UTF-8 filenames, metadata-only tensor writes and tensor-free full writes.

The two pipe FILE cases (IDs 1270 and 1274) retain their measured CRT difference:
MSVC accepts the empty header and GNU rejects it without consuming its magic.
Candidate native replay must compare against its own host's complete JSON.
The in-process callback test compares every callback with both host captures.

The original capture controllers remain FAILED. Their first four native stages
(configure, compile, full matrix, invalid callback characterization) completed,
then their assumption of identical assertion exits for absent tensor storage
failed. The independent structural review preserves those failures and qualifies
only the completed main captures. `original-main-review.json` binds the complete
input, original source/library/caller, logs and observation identities.

Header-only original tensor descriptors do not initialize payload pointers.
The separate full-tensor writer probes therefore do not define portable output:
one MSVC FILE write returned true with stale bytes, GNU FILE writing aborted,
GNU filename writing segfaulted, and the second MSVC probe never executed.
Their original request bytes are retained as `unsupported-write_*.tsv` solely
for checked rejection tests. No observed undefined payload is expected output.
The Rust contract rejects full writes without payload-backed tensor storage
before opening or mutating a file. GGML context allocation remains unsupported.

`invalid-callback.json` preserves both over-return cases, identical on both
original profiles. They characterize an invalid caller contract; Rust returns
a checked error without trusting an excessive byte count.

The frozen source archive is SHA256
`2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122`.
No candidate result supplies an expected value. Executable reference helpers
and original libraries remain external; complete evidence is packaged separately.
These observations do not establish tensor-storage APIs or whole-port completion.
