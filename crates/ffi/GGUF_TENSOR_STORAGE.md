# GGUF tensor descriptors and borrowed payload storage

This component implements `gguf_add_tensor`, `gguf_set_tensor_type` and
`gguf_set_tensor_data`, with defined complete tensor-payload writes through
the file and FILE interfaces. It also provides the public `ggml_tensor`
descriptor shared with the user-model factory. All 61 frozen GGUF helper
names are exported. General GGML allocation and backend execution are
separate requirements.

## Ownership and supported writes

Adding a tensor copies its descriptor values. Its payload pointer stays
borrowed: the caller must keep the declared initialized storage valid while
the context uses it, and later payload writes by the caller are visible when
serializing. Descriptor storage can be released after the copy. Changing a
tensor's type reconstructs its strides and subsequent offsets. Changing data
replaces the borrowed pointer without transferring allocation ownership.

The measured x64 descriptor is 336 bytes with 8-byte alignment. All fourteen
field sizes and offsets match the frozen native header on MSVC and GNU.
The metadata domain includes all 36 active GGML types, native signed shapes
and arbitrary strides accepted by the independent caller. Complete-write inputs use initialized positive-span payloads with
`buffer == NULL`. The corpus includes replacement pointers, custom loaded
alignment, filename output and regular, read-only and append FILE handles;
successes and failures retain their measured native outcomes.

Parsed descriptors are fully initialized in Rust, and both parsed and added
entries support the data setter. Buffer/file/callback constructors retain
their existing metadata and ownership rules. Loading through a non-null
`params.ctx` does not create a general GGML allocation context.

## Independent qualification

Four libraries, comprising MSVC and GNU debug/release builds, pass these
unchanged independent inputs:

| Corpus | Requests per library | Four-library total |
| --- | ---: | ---: |
| Added descriptors and complete payload writes | 6,410 | 25,640 |
| Loaded descriptors and defined metadata-only writes | 936 | 3,744 |
| Boundary scenarios, including inspection and cleanup | 43 | 172 |
| Total | 7,389 | 29,556 |

The first corpus retains 5,822 snapshots, 7,406 tensor views, 2,212 complete
file observations and 1,407,622 actual output bytes per library. The loaded
corpus retains 900 snapshots, 2,736 tensor views and 252 complete metadata
files totaling 58,194 bytes per library. Complete native JSON and writer
files match the independently captured original for each native profile.

Eleven original assertion scenarios abort in each original profile. Each
candidate library instead checks the invalid operation and preserves metadata,
caller storage and destination state, then permits cleanup. The resulting
44 checked invalid operations are part of the 172 boundary requests; they
are safety behavior, not invented original return values.

Each library also passes 21 GGUF and 15 scoped FFI tests, totaling 144 unit
invocations. Strict Clippy passes on both hosts. The final result adopts 36
already completed tests and 7,369 requests after exact revalidation, and runs
the remaining 108 tests and 22,187 requests once. Preserved failed reports
remain failures and contribute no additional passing count.

## Parsed full-file safety and remaining domains

The frozen original's parsed-context full writer reads an uninitialized
backend pointer. Its access violation and eight partial output files remain
failure evidence. The defined loaded corpus changes only its 180 full-write
flags to metadata-only; it therefore does not establish payload consumption.

Separate Rust tests roundtrip four independently captured complete GGUF files,
replace and mutate live pointers, poison constructor inputs and exercise
no-touch preflight failures. Across four builds these are 32 complete writes
and 48 rejections. They establish a Rust safety contract without claiming
original parsed full-write parity.

Non-null backend buffers, general GGML context allocation, uninitialized
loaded-header payloads, zero-span full writes and arbitrary partial-write
failure granularity remain outside this component's qualification. Full
backend, optimizer, platform and release gates remain open.

## Source and evidence identities

The [publication](../../evidence/2026-11-15/c-gguf-tensor-storage/publication/README.md)
contains complete original and candidate logical artifact maps, deterministic
regular-file USTAR archives, explicit empty-directory inventories and retained
failed attempts. The [terminal packaging receipt](../../evidence/2026-11-15/c-gguf-tensor-storage/report.json)
binds all ten published files. Native binaries remain external; source/caller
text in archives is inert provenance. No original fixture was regenerated from
the Rust candidate.

Qualification SHA-256:
`e1ef83b02721a61d7df0897495ba2fe23fae8c3c7b4af1483017f8ffde79aaea`.
Standalone source base: `a6879280517ad3bfd13456649bce1f20d9b7e557`.
That qualification's 326 exports comprise 252 llama, four extensions, nine
GGML and 61 GGUF names. The combined user-model candidate retains its separate
327-export inventory: 253 llama, four extensions, nine GGML and 61 GGUF.
These source-bound results do not establish a new combined execution matrix.
