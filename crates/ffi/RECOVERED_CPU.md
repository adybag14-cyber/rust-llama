# CPU support functions: ownership and limits

This page supplements the [C export inventory](COVERAGE.md). None of these
helpers implies a new model architecture, backend, native C++ object layout
or permission to mix handles from another library.

## Half precision

The public BF16 value is a two-byte C struct. Use the frozen header, not an
integer typedef. FP16 scalar and row conversion and BF16 scalar, row and
reference-row conversion share the Rust numeric implementation. For positive
row lengths the caller supplies correctly aligned, live, sufficiently long C
arrays. Zero and negative lengths access neither pointer. These pure routines
do not set or clear the diagnostic channel. The x86-64 floating-point
environment matters; exhaustive word tests under the normal test environment
are not hardware qualification for every ISA or rounding mode.

## Quantization chunks

Use `ggml_quantize_requires_imatrix` when determining the importance-weight
contract. A required pointer must be supplied even on an empty call.
The start offset is measured in F32 elements from the base of the source;
both pointers must cover their respective offsets and spans. The start
must be a multiple of a full row and a full format block. The output
offset is the number of preceding whole rows times the encoded row size.
Pass the **base** pointer for both arrays. An active importance vector
contains one F32 weight per column. Neither input span may overlap the
destination. This interface targets little-endian storage only. Unsupported
types, invalid geometry and overflow are reported as errors. On any error
do not reuse a partially written output as a completed chunk.

Initialization and release operate on the quantizer lookup tables, not on
foreign model memory. A zero-byte return can mean zero rows or an error:
clear the thread-local diagnostic before calling, then inspect it after
the call. Use the same pattern for void functions.

## GGUF handles and borrowed storage

* Use `gguf_init_empty` or a buffer, filename, CRT stream or callback
  constructor. A non-null companion context request is unsupported.
  These constructors import a **header**, not model payloads. The reader
  callback must fill the requested slice and report the number of bytes
  it actually supplied. The model-specific constraints in
  [USER_MODEL.md](USER_MODEL.md) still apply.
* The frozen C readers on these targets require native little-endian
  headers. This is intentionally stricter than the earlier user-model
  helper, which delegated to the general Rust parser. The buffer reader
  also requires the descriptor alignment padding. The general Rust
  parser and [separate endian conversion](../../docs/GGUF_ENDIAN.md)
  support portable inputs; convert a supported big-endian file to a
  separate little-endian file before using these C functions.
* Metadata and tensor names, geometry and offsets are owned by this library.
  Foreign context addresses are looked up without reading foreign memory.
  Free each live handle exactly once. Do not race free or mutation with
  another access. A virtual model under construction holds a read lease;
  modification during that lease is rejected. The registry lock is not
  held during callbacks or file operations.
* Treat all returned key, name, dimension and value pointers as borrowed:
  copy what you need **before** any mutation or free. Supply valid,
  NUL-terminated C strings. For a header copy, allocate at least
  `gguf_get_meta_size` writable bytes, disjoint from the context.
* The ABI owner caps the header budget at 32 MiB, with at most 8,192
  tensors, 32,768 metadata entries and 1,000,000 values. Individual array
  and string limits also apply. Successful setter and key/value-copy
  operations charge a cumulative budget, so replacement is not a way
  around the limit. The parser has its own separate input bounds.
* A tensor descriptor import does **not** copy payload bytes.
  A full write requires non-null initialized host storage for each tensor,
  a contiguous supported layout and a null backend buffer. If you change
  a type or reallocate a payload, supply matching storage with
  `gguf_set_tensor_data` before writing. Keep each allocation live for
  the complete write. The library cannot verify the extent or lifetime
  of foreign allocations. Use metadata-only mode if data is unavailable.
* Stream operations require a live, compatible and exclusively borrowed
  CRT file handle. Passing an integer descriptor or a stream from an
  incompatible runtime is invalid. The library owns streams it opens by
  name, not streams supplied by the caller. Storage checks precede opening
  a destination by name; an actual I/O error can still leave a partial
  file, so publish only after checking the result.

## Independent reference tests

The [integration inventory](../../docs/DRAFT_RECOVERY.md) identifies the
source commit and archived evidence. The following selectors cover the
support functions and their bridge to existing virtual models; platform-
specific test counts differ. A matching exported name or a fixture hash
alone is not an execution result.

```text
cargo test --offline --locked -p llama-ffi --lib -- ggml_conversions ggml_quantize gguf user_model::
cargo test --offline --locked -p llama-quant --lib -- lifecycle iq_sort
cargo test --offline --locked -p llama-gguf --lib
cargo run --offline --locked -p xtask -- fixtures
```
