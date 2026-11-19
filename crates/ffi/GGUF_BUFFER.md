# Native GGUF buffer and tensor descriptor contexts

This component adds eight functions from the frozen gguf.h: one owned
buffer/header constructor and seven descriptor queries. Together with the
[metadata foundation](GGUF_CONTEXT.md), the C surface contains 53 GGUF helpers.
The implementation uses Rust-owned metadata and descriptors and does not link
the original GGUF/GGML code.

## Implemented boundary

| Function | Behavior |
| --- | --- |
| gguf_init_from_buffer | Parse and own a checked native little-endian v2/v3 header when params.ctx is null |
| gguf_get_n_tensors | Return the ordered descriptor count |
| gguf_find_tensor | Return the first descriptor with the requested C-string prefix, or -1 |
| gguf_get_tensor_offset | Return the descriptor's offset relative to the data section |
| gguf_get_tensor_name | Borrow the owned NUL-terminated name view |
| gguf_get_tensor_ne | Borrow four owned i64 dimensions, padded with ones |
| gguf_get_tensor_type | Return the frozen GGML storage-type number |
| gguf_get_tensor_size | Return the checked encoded tensor byte count |

The original constructor has two materially different paths. A null params.ctx
loads the header without constructing a GGML context, regardless of no_alloc.
A non-null params.ctx constructs real GGML context/tensor objects, and no_alloc
then controls data allocation. This port implements the first path. It rejects
the second with a checked unsupported error before reading the input or writing
the caller's context-output slot. It never returns an invented GGML handle.

The two valid bool representations are accepted. The frozen-header caller
observes the 64-bit params structure as 16 bytes, alignment eight, no_alloc at
offset zero and ctx at offset eight. The Rust repr(C) structure represents the
foreign bool as a byte so invalid representations can be diagnosed before use.

## Retained source semantics

Loading preserves the original version, physical alignment and data offset.
The data offset is the end of the input header rounded to its alignment only
when tensors exist. A metadata-only input can therefore report an unrounded
data offset even though later metadata serialization includes final padding.
Changing or copying general.alignment metadata does not change that physical
layout. Metadata values of 256 and 2^31 are captured examples on a context whose
physical alignment remains 64.

The entire input allocation may be larger than the configured header budget.
Only bounded metadata and descriptor data are copied. A payload is unnecessary
for the supported header-only path, but the header's required alignment padding
must exist. Input bytes may be unaligned and may be overwritten or released
after the constructor returns. The independent corpus includes a 32 MiB input
and an input beginning one byte into its allocation.

Metadata keys, tensor names and strings retain their complete wire bytes,
including non-UTF-8 bytes and embedded NULs. Borrowed C views expose the prefix
before the first NUL. Duplicate wire keys/names are rejected while loading;
distinct wire strings with the same C prefix are retained in order, and lookup
returns the first prefix match. Native output writes tensor names through that
C prefix, while loaded metadata keys and string values retain their full wire
bytes on output. Incoming metadata setters and copies apply C-string projection,
while existing destination wire values are cloned intact.

This distinction produces two source quirks that must remain separate:

- Removing/replacing a prefix-colliding key can leave duplicate complete keys
  in the current native context. Metadata output preserves that ordered state,
  even when a subsequent reader would reject the serialized duplicate.
- An empty wire key is rejected by the reader. A nonempty wire key beginning
  with NUL loads and serializes successfully, but passing its empty C prefix to
  a setter or copy reaches the original constructor's nonempty-key assertion.
  Rust reports that operation as a checked error and preserves the destination.

The duplicate-key exception applies only to serialization of an already checked
owned native context. General GGUF readers and constructed/raw writers retain
their existing validation.

Tensor names must fit the frozen 64-byte name storage; dimensions have a maximum
rank of four, nonnegative extents, checked element/byte arithmetic, valid storage
types and valid quantized row widths. Descriptor offsets must match the source's
contiguous padded layout. The implementation keeps both complete descriptor
data and the owned four-dimensional C view.

Native output uses the source's canonical dimension count: at least one axis,
extending through the last axis whose extent exceeds one. Rank-zero,
trailing-singleton and zero-element shapes consequently have observable
serialization quirks. The port preserves the original descriptor size,
offset, borrowed dimensions and complete serialized bytes without rewriting
those shapes into a different interpretation.

## Ownership, errors and bounds

The safe llama-gguf crate continues to forbid unsafe code. It owns every wire
key/string, C-string view, numeric metadata cache and tensor descriptor.
The FFI layer checks non-null/nonempty input and addressable slice length before
constructing the byte slice. The caller must still supply a readable allocation
of the stated size; a numeric address cannot prove allocation validity.

The input byte length is not restricted by the generic FFI array-element cap.
Parser limits instead bound the copied header, counts and strings. Existing
defaults admit at most 256 MiB of encoded header metadata, 100,000 metadata keys,
100,000 tensors, 16 MiB per key/string, 1,000,000 elements per metadata array,
4,000,000 total metadata values, and physical alignment up to 1 MiB. These are
bounded representation limits, not a claim about exact peak heap consumption.
Owned view caches and transactional copying require additional bounded storage.

Returned name/dimension pointers borrow owned storage. They may not be written
through or freed and are conservatively invalidated by any context mutation or
destruction. Context handles must originate from the same loaded Rust library;
foreign C++ contexts, stale handles, overlapping output storage and concurrent
mutation are outside the caller contract.

Metadata copying prevalidates empty C-prefix keys, creates a separate complete
destination and swaps only after every incoming value succeeds. Failed copies
preserve complete wire bytes, ordering, version, alignment, data offset and
tensor descriptors. This checked behavior replaces source aborts rather than
claiming those invalid operations have successful native semantics.

Negative/out-of-range descriptor indices set llama_rust_last_error and retain
the established null/zero/type-count sentinel for the function. Missing-name
lookup returns -1 without an error. Invalid foreign bools, unsupported allocation
requests, malformed input and exceeded budgets have checked diagnostic results.
Little-endian Windows x64 MSVC and GNU/Linux x64 are the targeted native
profiles; no big-endian or 32-bit certification is claimed.

## Independent original evidence

The reference input generator and caller were prepared from the frozen source
archive SHA-256
2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122.
The external caller includes the unchanged frozen public header and dynamically
resolves the 53 functions from each unchanged original native library. It
contains no candidate implementation and uses no Rust output to create expected
bytes.

Candidate source preparation proceeded while the shared execution lane was
occupied. Both original captures completed before any candidate build, test or
native-library execution. The first combined capture hit the real empty C-prefix
copy assertion; its v1 sources, input, caller, logs and failure receipt were
preserved. The successful v2 capture uses distinct inputs, builds and output
directories and isolates all aborting operations.

| Original evidence per profile | Count |
| --- | ---: |
| Main input operations | 384 |
| Buffer loads | 368 |
| Accepted / rejected loads | 158 / 210 |
| Complete ordered observations | 533 |
| Complete serialized header snapshots | 164 |
| Serialized header bytes across snapshots | 27,934 |
| Tensor descriptor views | 146 |
| Separate GGML allocation-boundary requests | 6 |
| Separate empty-prefix assertion processes | 5 |

The main complete output is identical across the two native profiles:
174,922 bytes, SHA-256
685c339a3184cf8b403371a0d4f64ead6b0acf7db66395d23fc5f4e8ccb06b13.
The six allocation requests produce five accepted and one rejected original
case per profile. Those original allocation observations are retained separately;
the Rust component explicitly rejects all six and makes no allocation-parity
claim.

All four original entry-constructor categories and a loaded string-copy boundary
assert in isolated processes: Windows status 3221226505 and GNU SIGABRT (-6),
with the captured nonempty-key assertion. These are source characterizations,
not expected Rust crashes.

The [fixtures](../../fixtures/ffi/gguf-buffer) contain the exact request bytes,
labeled independent input hashes, complete main reference, both allocation
references, five assertion inputs and original process identities, provenance
and a complete fixture manifest. Source, library, caller and build-cache hashes
were checked before and after original execution. The previous 45-helper
metadata corpus remains unchanged.

## Rust qualification

The isolated `validation-v1` qualification passed on Windows x64 MSVC and
GNU/Linux x64 with Rust 1.99.1. Both native profiles passed formatting and
strict scoped Clippy, built the real debug/release FFI libraries, and executed
the frozen-header C callers against each of those four libraries.

| Native profile | Debug GGUF / FFI tests | Release GGUF / FFI tests | C-library replays |
| --- | ---: | ---: | ---: |
| Windows x64 MSVC | 20 / 6 | 20 / 6 | 2 |
| GNU/Linux x64 | 20 / 6 | 20 / 6 | 2 |

These are 104 focused unit-test invocations across four native builds. This
component qualification does not replace a complete workspace or release
matrix. Each native process completed with its owned cleanup receipt, and both
profiles retained the same 1,946 source/fixture inputs before and after
execution. Their complete 340,484-byte input manifest has SHA-256
`1b23cb69a75b2c02df3d1e2a748986ab2009d47d6e720123b01f6b7866588443`.

Every library reproduces all 384 main requests, 533 ordered observations,
164 complete snapshots containing 27,934 metadata bytes, and 146 tensor views.
That includes 368 loads: 158 accepted and 210 rejected. Each also reproduces
the unchanged historical metadata corpus of 110 requests, 26 observations and
16 complete snapshots. Comparison covers complete native output, not only
selected fields or summary counts. Across the four builds this is 1,536 main
requests, 2,132 observations, 656 snapshots, 111,736 serialized metadata bytes,
584 tensor views and 440 historical requests.

All six separate allocation-boundary requests are rejected explicitly by each
Rust library, for 24 checked unsupported results. The five source-accepted
allocation cases remain unsupported; this is not a GGML allocation-parity
claim. Both original and candidate observations are retained with that
distinction.

The actual PE/ELF inventories each contain exactly 318 exported names:
252 llama functions, four diagnostic extensions, nine GGML helpers and
53 GGUF helpers.

| Qualified library | Bytes | SHA-256 |
| --- | ---: | --- |
| MSVC debug | 8,679,424 | `6250832283b14ce0b7efdd0d1373cf7f569d19a65b777ed2b335309339491676` |
| MSVC release | 4,049,920 | `2ad8128127578bd77609f84f79e0cceb8e33d408c413a10009664cd3d7d6ae06` |
| GNU debug | 55,596,624 | `2a30ebebdff3b3dd7901184f5cfdfcd8bc25efaf6368b6e91c939db6fabe79c0` |
| GNU release | 4,270,384 | `2011ba7023bedfeacb9d953cc91e9c95a15ad6ce824d576db95f931178528e92` |

The [candidate index](../../evidence/2026-11-15/c-gguf-buffer/candidate-index.json)
binds the accepted profile reports, source manifest, executed drivers and
[122-member capture inventory](../../evidence/2026-11-15/c-gguf-buffer/candidate-artifacts.json).
The 480,503-byte candidate archive has SHA-256
`463e764775dd2e42f7f3da1b4f14431fb49db686a666df5fc70b2eb39c04f7bd`;
its regular data members contain 2,974,357 bytes. The original 69,549-byte
archive has SHA-256
`6de9247be92793b1681ddb0528452eb4b110320d57a0cef0c5e17873115c1457`.
The independent original-archive review checks all 80 members, the complete
gzip/tar streams, declared inert source files and fixture identities.

Packaging rehashed all four libraries, reread every archive member, and checked
the source, fixture and driver identities again before recording success.
Compiled libraries remain external; the repository contains data captures and
clearly labeled inert source-text provenance. The first packaging attempt
stopped before publication because the Linux Python lacks `hashlib.file_digest`.
Its failed receipt and logs remain external. Version 2 uses bounded SHA-256
reads and completed under a fresh package tag without changing product or
qualification bytes.

## Remaining scope

Eight frozen GGUF functions remain absent: gguf_init_from_file_ptr,
gguf_init_from_file, gguf_init_from_callback, gguf_add_tensor,
gguf_set_tensor_type, gguf_set_tensor_data, gguf_write_to_file_ptr and
gguf_write_to_file.

This owned header and descriptor representation does not supply a live
ggml_tensor, GGML allocation/backend storage, model-initialization callbacks,
llama_model_init_from_user, training/autograd, accelerator kernels or complete
public-ABI coverage. These remain separate implementation and acceptance work.
