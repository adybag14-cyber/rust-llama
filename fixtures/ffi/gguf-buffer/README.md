# Frozen GGUF buffer/header observations

The unchanged frozen-header caller captured both original native libraries.
Their complete supported header outputs are identical. The main input contains 384
operations and 368 buffer loads: 158 accepted and
210 rejected. It records 533 observations and
164 complete owned-header snapshots, with 27934
serialized metadata bytes and 146 tensor descriptor views.

The main corpus exercises the buffer constructor with a null GGML context-output
pointer, both no_alloc flags, all 36 current tensor storage types, rank-zero and
zero-element shapes, raw non-UTF-8 and embedded-NUL names/strings, native prefix
collisions, original alignment/data offsets, mutation/copy behavior, unaligned
input, 32 MiB input buffers, malformed descriptors and complete prefix truncation.
Guarded serialization includes mutation-induced duplicate metadata keys. Empty
wire keys are rejected by the reader. Nonempty wire keys with an initial NUL are
accepted by the reader and preserved on serialization; projecting them through
a C setter or copy instead reaches the original nonempty-key assertion.

The cases.json file labels the independent synthetic inputs. The requests.tsv
file is the exact caller input, and reference.json is its unchanged complete
original output. The distinct boundary.tsv input and boundary-original-msvc.json /
boundary-original-gnu.json captures characterize six real original GGML
context-allocation requests per profile. The Rust port
explicitly rejects that allocation boundary; the pair is not an allocation-parity
fixture.

Five separate child processes per native profile characterize the empty C-prefix
setter/copy assertion for all four entry-constructor categories and loaded string
copy. Their exact input files and original process exit/assertion/log identities
are retained in abort-cases.json and abort-reference.json. These are boundary
characterizations, not expected Rust crashes. Rust keeps checked error returns
and makes copy failure transactional. The first combined capture encountered this
assertion; its v1 sources, inputs, caller, logs, and failure report were preserved
before the successful v2 corpus separated the invalid operations.

The corpus and caller were prepared from the frozen source. Candidate source
preparation proceeded while the shared build lane was occupied; expected bytes
were still generated exclusively by the original libraries before any candidate
execution or comparison. No candidate output is used to create or repair these
fixtures. The provenance.json file retains both original reports, source/caller/
library identities and scoped counts. The fixture-manifest.tsv file pins every
fixture file.

The main complete output SHA-256 is
685c339a3184cf8b403371a0d4f64ead6b0acf7db66395d23fc5f4e8ccb06b13 (174922 bytes).
The source archive SHA-256 is
2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122.

These synthetic data contain no original implementation, model weights, or native
library binary. The Rust component contract is
[GGUF_BUFFER.md](../../../crates/ffi/GGUF_BUFFER.md).
The earlier 45-helper corpus remains unchanged under gguf-metadata.
