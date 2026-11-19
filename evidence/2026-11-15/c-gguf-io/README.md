# Frozen GGUF file and callback evidence

The candidate implements `gguf_init_from_file_ptr`, `gguf_init_from_file`,
`gguf_init_from_callback`, `gguf_write_to_file_ptr` and `gguf_write_to_file` for
the measured header-only domain with `params.ctx == NULL`. The frozen-header
caller exercises 58 GGUF helpers, including the previously qualified metadata
and tensor-descriptor helpers. Original libraries are never runtime dependencies.

Each MSVC/GNU debug/release build passed 20 GGUF and 10 scoped FFI tests, with
strict Clippy on both hosts. Across four libraries, unchanged native callers executed
5,992 main requests, eight invalid callback probes and eight separately checked
absent-storage writer boundaries. Each main capture contains 1,498 ordered
operations and 52,300 callback calls. Complete capture bytes match the original
profile, including the two measured Windows/Linux pipe differences.

The source parser preserves scalar callback order, chunk limits, one-short-read
EOF latching, source-relative alignment and absolute FILE data offsets. Borrowed
FILE handles remain caller owned. The ordinary Rust file parser retains buffered
read-ahead. Metadata is copied into owned storage before constructors return.

Tensor-free full writes and metadata-only tensor writes are covered. Full writes
from nonempty header-only contexts are checked unsupported before stream/file
mutation. The original reader leaves payload pointers indeterminate in that
storage case: one MSVC request emitted bytes, GNU requests aborted or faulted,
and the MSVC filename case was unexecuted. Those original outcomes remain failed
observations, not expected payload bytes. Both original controller reports remain
failed; a separate immutable review froze their completed main/invalid captures
before implementation. The earlier v2 compilation/preflight failure is retained.

Observed regular, read-only and append writer outcomes are qualified; arbitrary
partial-write failure granularity is not. GGML output allocation, caller-backed
tensor storage and other CRT/platform profiles remain outside this component.

The two manifests bind regular data members in deterministic USTAR archives.
Source `.txt` entries are inert provenance. Native binaries remain external with
their exact qualified hashes and a fresh metadata-only artifact check. Temporary
FILE scratch directories are omitted because their observations and terminal
bytes are in the complete JSON records. Packaging executes no candidate or
original library, test binary, model or compiler. Project-wide completion and
release gates remain separate.
