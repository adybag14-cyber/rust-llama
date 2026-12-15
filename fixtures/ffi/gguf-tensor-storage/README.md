# Independent original GGUF tensor and storage observations

The input corpus was prepared from the separately captured original public
tensor layout before any Rust tensor/storage implementation. Both pinned
original MSVC and GNU libraries completed all 588 cases and 6,410 ordered
operations. Their complete main JSON bytes are identical, so reference.json
is one exact copy with both original source identities retained in provenance.
Every native output file was compared with its corresponding captured bytes.
No candidate output provides an expected value.

Each host records 5,822 complete context snapshots, 7,406 tensor views,
2,210 successful writer calls, two read-only writer failures, and 1,407,622
actual output file bytes. Cases cover all 36 active tensor types; rank and zero
dimensions; descriptor copying versus borrowed live data; replacing data;
same-type stride reset; changes to every following tensor offset; noncontiguous
metadata; singleton stride exceptions; terminated raw-byte names; cached
physical alignment; and regular/read-only/append writer files.

The separate layout run measured sizeof(ggml_tensor)=336 and alignment=8 on
both x64 hosts, all 14 field offsets and widths, and the original traits for
all 44 enum slots, including eight removed entries. The traits are observations,
not inferred declarations. layout.json retains those exact original bytes.

All eleven isolated assertion requests per host reached their exact expected
source diagnostic and last executed request, with MSVC fast-fail 3221226505 or
GNU SIGABRT -6. These process failures remain assertion observations, not
successful API calls. The requests are retained for candidate checked rejection.
The original assertions do not specify a returned error value or message.

Full writes in the supported main corpus have positive byte lengths and live,
caller-owned payloads with buffer=NULL. Nonpositive dimensions use metadata-only
writes. Zero-length full writes, arbitrary partial-write failure granularity,
non-null backend buffers, tensor/context allocation, and the previous undefined
loaded-header payload pointers are outside this fixture's positive contract.
The zero-sized/null-data assertion probes abort before any internal memcpy.

Original source archive SHA256:
2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122.
The capture, source, library, executable, request and complete observation pins
are retained in the original reports. Executable helpers and native libraries
remain external. This fixture does not establish whole-port completion.
