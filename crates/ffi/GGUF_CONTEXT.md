# Native GGUF metadata C contexts

This document records the original 45-function metadata checkpoint from the
frozen `gguf.h`. The later [buffer/descriptor extension](GGUF_BUFFER.md) adds
eight helpers and preserves the historical metadata qualification below.
The metadata foundation uses a
Rust-owned metadata context. It provides an empty GGUF v3 builder, typed metadata
and array access, mutation/copying, and complete padded metadata serialization.
The context owns all of its keys, strings and numeric storage. The implementation
does not link the original GGUF/GGML implementation or assume the layout of its
opaque C++ objects.

These helpers are separate from the 255-function `llama.h` inventory. They do not
add a `llama_model_init_from_user` export. That constructor still needs real GGML
tensor descriptors, allocation/backend storage, model tensor construction and
the initialization callback contract. The buffer constructor and seven tensor descriptor queries are now implemented
within the null-GGML-context boundary described in GGUF_BUFFER.md; the remaining
file/callback readers, tensor mutations and file writers remain absent.

## Implemented surface

| Group | Functions | Count |
| --- | --- | ---: |
| Owner lifetime | `gguf_init_empty`, `gguf_free` | 2 |
| Type name | `gguf_type_name` | 1 |
| Context layout | `gguf_get_version`, `gguf_get_alignment`, `gguf_get_data_offset` | 3 |
| Ordered keys and types | `gguf_get_n_kv`, `gguf_find_key`, `gguf_get_key`, `gguf_get_kv_type`, `gguf_get_arr_type` | 5 |
| Typed scalar getters | `gguf_get_val_u8/i8/u16/i16/u32/i32/f32/bool/u64/i64/f64/str` | 12 |
| Numeric and array views | `gguf_get_val_data`, `gguf_get_arr_n`, `gguf_get_arr_data`, `gguf_get_arr_str` | 4 |
| Removal | `gguf_remove_key` | 1 |
| Typed scalar setters | `gguf_set_val_u8/i8/u16/i16/u32/i32/f32/bool/u64/i64/f64/str` | 12 |
| Array setters | `gguf_set_arr_data`, `gguf_set_arr_str` | 2 |
| Metadata copying | `gguf_set_kv` | 1 |
| Complete metadata output | `gguf_get_meta_size`, `gguf_get_meta_data` | 2 |

The slash-separated rows describe the individually exported names; the complete
45-symbol list is in [COVERAGE.md](COVERAGE.md).

## Source behavior retained

An empty context reports version 3, alignment 32, zero data offset and zero keys.
It serializes a 32-byte, zero-padded header with zero tensors. Adding metadata
does not update the builder's data offset. Setting `general.alignment` accepts a
nonzero power-of-two `u32`, as the source's reserved-key check requires, but does
not change the empty builder's in-memory alignment or physical 32-byte padding.
Values 1, 64 and 256 are independently captured examples of that distinction.

Key order is insertion order. Replacing a key removes the old entry and appends
the replacement; removing a missing key returns -1. Copying another context
applies its keys in source order, retaining destination-only keys and moving
replacements to the end. All copied data remains valid after the source is
mutated or freed.

Setter keys and strings are byte-oriented, NUL-terminated C strings. Setter input
is copied through the first NUL without a UTF-8 conversion. Loaded wire strings
have a separate complete owned representation; GGUF_BUFFER.md records that
additional contract. Non-UTF-8 bytes and empty
string values are retained. Empty setter keys are invalid. Numeric scalar/array views
use native byte order; serialization preserves the original floating-point
bits, including negative zero and the captured quiet NaNs. Numeric arrays are
homogeneous and cannot have the STRING or ARRAY element type; string arrays
use their dedicated setter.

The accessor behavior includes source-defined cases that are broader than
their names suggest. A typed scalar getter and `gguf_get_val_data` accept a
matching one-element array. `gguf_get_arr_n` and `gguf_get_arr_data` accept a
numeric scalar, and `gguf_get_arr_str` accepts index zero of a scalar string.
The array-type getter still requires an array. Numeric data views for empty
arrays are null on both captured native profiles. Invalid type-name enum values
return null, and freeing a null context is accepted.

`gguf_get_meta_size` includes the complete header, ordered metadata and padding.
`gguf_get_meta_data` writes exactly that many bytes, including padding, and
accepts an unaligned byte destination. The caller must provide a disjoint,
writable buffer of at least that size. This size-free C function cannot check
the caller's allocation capacity.

## Ownership and unsafe boundary

The safe `llama-gguf` crate retains `#![forbid(unsafe_code)]`. Its metadata owner
tracks encoded sizes and counts, validates replacement values, allocates their
storage and reserves the destination slot before removing an existing entry.
`copy_from` constructs a separate complete destination and swaps it only after
every entry succeeds. Checked allocation/validation failures therefore preserve
the destination, including its ordering and serialized bytes.

Numeric C views live in a vector of `repr(C, align(8))` blocks containing eight
initialized bytes each. A block's size and alignment are both eight, so the
allocation has no inter-block padding and supports all exposed numeric types
on the tested x64 profiles. The owner fills these blocks through safe indexing;
it does not form typed Rust references to unaligned foreign data. Input numeric
arrays are copied from byte slices before context mutation. Keys, string values
and every string-array element are also copied before exclusive context access.

The thin `llama-ffi` boundary uses the existing checked pointer helpers and
panic/error boundary. An opaque handle must originate from the same loaded Rust
library and be freed once. A pointer to an original C++ context, a handle from
another library instance, a dangling allocation or an invalid foreign string
does not satisfy the contract. The boundary does not infer allocation validity
from an address.

Returned key, string and numeric pointers are borrowed. They must not be written
through or freed and are conservatively valid only until the context is mutated
or freed. Type-name pointers are immutable library-lifetime strings. Callers
must serialize operations on a context and provide exclusive mutation access;
there is no concurrent mutation guarantee. Copying requires distinct source
and destination handles. Output buffers must not overlap live context storage.

## Bounds and checked errors

The C API uses the established GGUF defaults:

| Resource | Limit |
| --- | ---: |
| Encoded metadata, including header and final padding | 256 MiB |
| Each key or string, excluding the terminator | 16 MiB |
| Elements in one array | 1,000,000 |
| Total metadata values, charging each array and its elements | 4,000,000 |
| Metadata keys | 100,000 |

These are encoded-byte and count bounds, not a claim that total peak heap usage
equals the metadata byte limit. Owned values, numeric view caches and
transactional copies require additional bounded storage. Fallible vector
reservations report allocation failure through the existing diagnostic API;
allocator aborts and invalid foreign memory remain outside the panic boundary's
recovery contract.

Null/misaligned required pointers, negative/out-of-range indices, type/count
mismatches, noncanonical bool bytes, invalid reserved alignment, nested/mixed
arrays, self-copy and exceeded budgets are checked errors. They retain the
established sentinel return for the function and set `llama_rust_last_error`.
These error results are explicit Rust extensions to source assertions, aborts
or invalid caller behavior; the independent native corpus invokes only valid
source operations. Tests check failed replacement and failed copy against a
complete before-image and reject oversized array requests before reading their
null data pointers.

The certified serialization profiles are little-endian Windows x64 MSVC and
GNU/Linux x64. Big-endian native metadata serialization returns an explicit
unsupported error: the reused frozen-tool writer currently emits little-endian
bytes. No big-endian native parity or 32-bit ABI certification is claimed.

## Independent evidence

Before writing the Rust implementation, the unchanged frozen-header C++ caller
captured both original native GGUF libraries. It dynamically resolves the 45
functions using the types from the frozen public header. The two captures are
byte-identical: 157,854 bytes, SHA-256
`fb64f382383b2494ffb18bc276d907fc3598037a04eede44fccb453701026dee`.
The request stream has 110 operations, 26 recorded observations and 16 complete
context snapshots. It covers every getter/setter type, zero/one/three-element
arrays, overwritten input buffers, copying and source destruction, key order,
C-string projection, alignment metadata, raw-pointer observations and complete
serialized bytes with guard regions around an unaligned output buffer.

Fixtures and original identities are in
[`fixtures/ffi/gguf-metadata`](../../fixtures/ffi/gguf-metadata). The
[component evidence](../../evidence/2026-11-15/c-gguf-metadata/validation-index.json)
retains the unchanged caller, executed drivers, raw log bytes, source guards
and actual debug/release library identities for both hosts.

All four actual libraries reproduce the complete captured bytes and expose
exactly 307 symbols: 251 llama functions, four diagnostic extensions, seven
GGML pool helpers and 45 GGUF metadata helpers. Each host passed all 20 GGUF
library tests and the three focused FFI tests in debug and release; strict
scoped Clippy and formatting also passed. The same 486 source/fixture inputs
were unchanged across all accepted runs. This is scoped component acceptance,
not a new full-workspace matrix.

The later buffer/descriptor checkpoint replays this unchanged 110-request
metadata corpus against all four new 318-export libraries. Its six focused FFI
tests include the historical metadata tests and the new buffer/descriptor
tests. The measured results and artifact identities are recorded in
[GGUF_BUFFER.md](GGUF_BUFFER.md); the 307-export counts above describe the
earlier metadata-only checkpoint.

The direct Rust corpus test checks the same independent observations; native
library acceptance additionally checks the frozen C ABI and the exact export
inventory. Earlier queue expirations performed no work. The first executed
debug run passed its tests but required a test-only Clippy repair;
its original receipt and logs remain separate from the accepted final runs.
No original source or binary is a runtime dependency of the product.

## Remaining prerequisites

The original metadata checkpoint left sixteen other GGUF functions absent.
The buffer/descriptor extension implements eight of those; eight remain absent:
three file/callback readers, three tensor mutation/data functions, and two file
writers. The resulting 53 GGUF helpers still do not provide a GGML context, a
live `ggml_tensor`, backend storage, user-model initialization callbacks, or
training/autograd. Those require their own implementations and acceptance.
