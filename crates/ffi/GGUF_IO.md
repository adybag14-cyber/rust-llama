# GGUF file and callback contract

The five file/callback functions below operate on the same Rust-owned metadata
contexts as [GGUF_CONTEXT.md](GGUF_CONTEXT.md) and
[GGUF_BUFFER.md](GGUF_BUFFER.md). The qualified domain uses
`gguf_init_params.ctx == NULL`; it does not create a GGML context or allocate
tensor payload storage. Both boolean values of `no_alloc` are accepted when the
output context pointer is null. Invalid boolean encodings and non-null output
context requests fail before invoking the callback or accessing a file.

| Frozen public function | Implemented behavior |
| --- | --- |
| `gguf_init_from_callback` | Parse a bounded source using the original scalar/chunk callback sequence; copy metadata and descriptors into owned storage. |
| `gguf_init_from_file_ptr` | Parse a live caller-owned `FILE *` through its matching CRT, preserving the measured cursor/flag behavior and source origin. |
| `gguf_init_from_file` | Open the filename, parse its header, and close the internally owned stream before returning. |
| `gguf_write_to_file_ptr` | Write padded metadata to a borrowed stream; full writes are also available for contexts with no tensors. |
| `gguf_write_to_file` | Open the filename for binary output, write the admitted metadata/full-empty-tensor form, and close the internally owned stream. |

These functions bring the implemented frozen GGUF helper inventory to 58.
`gguf_add_tensor`, `gguf_set_tensor_type`, and `gguf_set_tensor_data` remain
unexported at this checkpoint. Their caller-owned storage contract requires
separate qualification. No original llama/ggml library is linked or loaded by
the product.

## Callback reads and parser order

`gguf_reader_callback` receives `(userdata, output, offset, length)` and returns
the number of bytes written to `output`. Offsets are relative to the GGUF
source origin. `userdata` may be null. The output slice is writable only during
that call; callbacks must not retain it, unwind through the C ABI, or reenter
the active parser.

`max_chunk_read == 0` means no chunk cap. A nonzero cap splits each requested
scalar or string payload read into chunks no larger than that value.
`max_expected_size == 0` denotes an empty source. It is not an unbounded-size
sentinel. A read whose full span exceeds the remaining declared source budget
fails before invoking the callback. Every offset and length calculation is
checked.

A short callback return advances by the actual returned byte count and latches
end of input. The parser does not issue another callback to complete that read
or a later read. Returning more than the supplied length produces a checked
error. Empty string payloads do not invoke the callback. The independent
invalid-callback cases retain the original rejection observations.

The shared wire parser has an explicit native source mode. It reads the magic
as four scalar bytes, rejects duplicate keys immediately after their strings,
consumes an invalid array's element type and count in source order, checks
tensor shape overflow before reading the tensor dtype, and validates contiguous
tensor offsets after reading the complete descriptor list and calculating
alignment. These ordering details determine observable callbacks on malformed
inputs. The existing buffered Rust parser retains its bounded read-ahead and
its early aggregate reservation checks.

Native source contexts admit the measured little-endian v2/v3 format. The
ordinary Rust parser's separately documented opposite-endian extension does
not change that native C acceptance domain. Existing string, array, metadata,
descriptor and allocation limits remain enforced; oversized original domains
are checked resource errors.

Successful construction owns all keys, values, arrays, strings and tensor
descriptors. The callback, its user data and the source bytes may be released
after the constructor returns. The regression poisons and drops its source
storage before checking the complete metadata and descriptor snapshot.

## FILE ownership, origin and platform behavior

A borrowed `FILE *` must be live, exclusively accessible for the operation and
belong to the CRT used by the library. The adapter uses the actual CRT
`fread`/`fwrite`, position and seek operations; it does not reinterpret a FILE
layout or duplicate its file descriptor. Borrowed streams are not closed or
flushed by these APIs. Filename wrappers close only streams they opened.

The measured adapters are x86_64 Windows MSVC and x86_64 Linux GNU. Windows
filenames use the original UTF-8-to-wide CRT path; GNU filenames preserve their
C-string bytes. Other FILE/CRT profiles return an explicit unsupported error.
No behavior claim is made for passing a FILE from an incompatible CRT.

Header parsing can start at a nonzero file position. Alignment is calculated
relative to that GGUF start, while `gguf_get_data_offset` includes the original
absolute source position. The constructor reproduces the original conditional
seek probes and header-read behavior; it does not read tensor payloads. Cursor,
EOF/error flags, the next byte and caller close/restore behavior are included
in the independent capture comparison.

The original Windows and GNU CRTs differ on two pipe cases. The Windows capture
accepts both with position 0 before parsing and position/data offset 24 after
parsing. The GNU capture rejects both with position -1 and leaves the leading
`G` byte available. Each Rust library matches its own original profile. The
evidence keeps these as measured host behavior rather than imposing a universal
pipe-position rule.

## Writer domain and failure boundaries

Metadata-only writing works for contexts with or without tensor descriptors.
Full writing also works when no tensors are present. Metadata serialization
preserves the existing native value/order/padding contract, including the
descriptor-only context's reported layout. Regular, read-only and append FILE
cases, nonzero origins, filename failures and complete written bytes are part
of the corpus.

A full write from a context with tensor descriptors requires payload backing
that this checkpoint does not provide. It returns a checked error before
touching a borrowed stream or opening/truncating a filename. A separate test
starts with an existing destination sentinel and verifies byte preservation.

The frozen original header reader leaves the stored tensor payload pointers
indeterminate when no GGML output context is requested. Calling its full writer
on that storage does not establish a defined payload contract. The retained
MSVC `FILE *` attempt returned success and emitted bytes; GNU attempts aborted
or faulted; the MSVC filename attempt was unexecuted. Those observations remain
explicitly separate from supported writer expectations. No undefined payload
bytes are used as a Rust expected result.

The Rust metadata writer currently submits one complete metadata buffer to
`fwrite`, while the original emits scalar bytes and array blocks separately.
The observed regular/read-only/append results match. Arbitrary partial-write
failure boundaries, close-time write failures and every possible CRT stream
implementation have not been established by this corpus.

## Independent evidence and qualification

Original captures preceded all I/O implementation changes at isolated base
`b37abfae015d4d5b608e3e5b3ade38ff6061598b`. They use the frozen source ZIP
`2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122`,
including `gguf.cpp` SHA-256
`51bd966ab0494aa20d4087975f17d8b9b8ed9c4b63d7cbffe9315ed45de5dd78`.
The caller and both original libraries remain external and hash pinned.

The main input contains 896 callback, 380 FILE-reader, 74 filename-reader,
108 FILE-writer and 40 filename-writer operations: 1,498 requests per build.
Every main capture includes 52,300 callback calls. Two invalid over-return
callback requests and two checked absent-storage writes are separate.

| Original profile, one main capture | MSVC | GNU |
| --- | ---: | ---: |
| Main requests | 1,498 | 1,498 |
| Callback calls | 52,300 | 52,300 |
| Accepted readers | 422 | 420 |
| Rejected readers | 928 | 930 |
| Complete metadata snapshots | 570 | 568 |
| Serialized snapshot bytes | 174,624 | 174,560 |
| Successful / failed writers | 108 / 40 | 108 / 40 |
| Observed writer file bytes | 76,818 | 76,818 |

Debug and release on both hosts passed 20 GGUF and 10 scoped FFI tests per
build, totaling 120 test invocations. Strict Clippy passed on both native
profiles. The same independently compiled frozen-header callers exercised all
four actual Rust libraries: 5,992 complete main requests, eight invalid callback
requests and eight checked storage requests, totaling 6,008 native requests.
These are repeated executions of the fixed corpus, not additional unique
input cases. Complete main and invalid-callback JSON bytes match their original
profile; the checked storage requests verify rejection and unchanged metadata.

The terminal host qualification report is 32,085 bytes with SHA-256
`0026025d4134a5c1102357f9fea10285f270d493237e735f9aa15e72e7bed75b`.
The native reports are 81,005 bytes /
`ee4f4a59c30dac9ca83db2fb1bc40fa28008cf6434cfc560222e94c44ea2b6ee`
(MSVC) and 69,415 bytes /
`2144bf6723495f3832ac1e731bfda1e955e1a11c4de20fd31601e56aca4275b5`
(GNU). Both builds bind the same post-format source and original fixtures.

The [committed evidence](../../evidence/2026-11-15/c-gguf-io/README.md) includes
the original/candidate archive inventories, source/driver bindings, strict
compiled test census, process ownership/cleanup records and complete captures.
The original controllers remain failed because their final absent-storage
assertion expectation was invalid. The independently reviewed main captures
are frozen under their original identities; no controller was relabeled passed.
All prior compilation/preflight failures are retained. Inert source-text
provenance does not enter the product build.

This measured I/O slice does not close GGML allocation, caller-backed tensor
storage, `llama_model_init_from_user`, arbitrary-platform parity or the complete
port's release gates.
