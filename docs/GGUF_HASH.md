# Native GGUF payload hashing

The `llama-gguf-hash` executable ports the frozen
`examples/gguf-hash/gguf-hash.cpp` command. It hashes the ordered tensor
payload, ordinarily excluding GGUF metadata, descriptors and alignment
padding; the reserved buffer-name exception is documented below. It does not compute the checksum of the complete file.

```text
cargo run --release --offline --locked -p rust-llama-cli --bin llama-gguf-hash -- --all model.gguf
cargo run --release --offline --locked -p rust-llama-cli --bin llama-gguf-hash -- --sha256 --no-layer model.gguf
cargo run --release --offline --locked -p rust-llama-cli --bin llama-gguf-hash -- --check model-hashes.txt model.gguf
```

## Algorithms and layout

XXH64 with seed zero is the default. SHA-1, SHA-256 and the original
namespace-based UUIDv5 identifier are selectable. `--all` selects the three
hashes and excludes UUID unless `--uuid` is also supplied. Per-tensor output
is in descriptor order and algorithm order XXH64, SHA-1, SHA-256; complete-model
hashes follow, with UUID last. `--no-layer` omits per-tensor lines.

The UUID namespace is `ef001206-dadc-5f6d-a15f-3359e577d4e5`. Tensor names
preserve raw bytes and the source's C-string prefix lookup. Serialized names
with the same prefix therefore hash the first matching tensor again, exactly
as the original utility does. The reserved internal name `GGUF tensor data binary blob` resolves to the complete padded data blob before ordinary
tensors; its exceptional digest therefore includes alignment padding. Native-endian GGUF v2/v3 inputs are admitted;
the utility deliberately does not inherit the reader library's extra
opposite-endian support. All 36 frozen active numeric formats are hashed as
raw bytes, without decoding or model-architecture loading.

One retained file handle supplies header and payload reads. The metadata
parser retains its existing limits; payloads stream through a 64 KiB buffer
instead of loading complete model weights. Descriptor and manifest indexes
are additional bounded allocations. Hashing assumes the caller does not
concurrently change the opened model or manifest.

## Frozen command and manifest behavior

Options precede the first filename. Long options normalize underscores to
hyphens. Extra arguments after that filename are ignored. The original parser
advertises `-h` and `-c` but only enters its option loop for `--`, so those
short forms remain filenames. Use `--help` and `--check`.

Manifest fields use C-locale whitespace (including vertical tab and form feed),
are byte-sensitive and case-sensitive. On Windows, the first Ctrl-Z byte ends
the text-mode input, matching the original `ifstream`; Unix retains that byte.
The first matching duplicate entry wins; trailing fields are ignored.
Without an explicit algorithm, selection prefers SHA-256, SHA-1, XXH64 and
then UUID. A manifest listing at least one recognized algorithm is accepted
for checking even if its rows have too few fields to match an entry.

Source quirks are preserved rather than silently changing established IDs:

- A matching subset of per-tensor entries can establish success even when
  other layers and the overall model are absent. This is the original
  partial-manifest contract, not an assertion that every layer was checked.
- Any matched mismatch returns 1. The original enum's mismatch value 2 is
  never returned by its verification routine.
- UUID checking looks up the `sha256` field. A generated UUID-only manifest
  therefore reports a missing entry. The Rust output matches this source
  behavior.
- The original SHA-1 functions take a 32-bit length. For an individual tensor
  of at least 4 GiB, SHA-1 and UUID consume only its length modulo 2^32 bytes.
  Streaming preserves that per-tensor conversion. XXH64 and SHA-256 consume
  the full tensor. The ordinary native corpus exercises stream boundaries
  through 131,075 bytes; the greater-than-4-GiB conversion follows the
  source signature and is not claimed as a large-model native measurement.

| Exit code | Meaning |
| --- | --- |
| 0 | Hash generation or source-defined manifest verification succeeds |
| 1 | Mismatch, invalid arguments, malformed model, resource or IO error |
| 3 | No requested model or tensor entry matches |
| 4 | Manifest contains no recognized algorithm |
| 5 | Manifest cannot be opened |

Missing or malformed models return a diagnostic and code 1 instead of
reproducing the original unchecked null-context abort. Unix path and argument
bytes, including unknown long options, are preserved without lossy conversion.

On Windows, argument labels and option recognition use the active ANSI code
page, including its best-fit mappings. Successful model lookup follows the
source's UTF-8 interpretation of those narrow bytes; manifest lookup follows
the source's ANSI interpretation. This distinction matters for non-ASCII
filenames and even fullwidth option prefixes. A native OS path fallback is
attempted only after the source lookup fails. It safely opens some Unicode
paths for which the original aborts or reports an open error; this is an
explicit extension, not an original-success parity claim. The independent
non-ASCII corpus is tied to the measured ACP-1252 profile. The production
conversion uses the active system code page rather than a hard-coded table.

A directory manifest reports an open failure on Windows (5) and unknown
format after a successful open on Linux (4). Manifest input is bounded to
32 MiB and one million lines. Overflowing aggregate SHA bit counts are
rejected before streaming. These are explicit safety boundaries.

## Independent verification

The committed corpus was captured from unmodified frozen Windows MSVC and
Linux GNU executables and their separately built original GGML libraries.
Both original captures agree for the original 144 shared requests. Six
additional cases per host cover manifest directories, C whitespace and native
text-mode EOF; platform-specific outputs are retained. Seven additional
GNU-only cases exercise raw non-UTF-8 arguments, model/manifest paths and
executable names. Fourteen Windows ACP-1252 cases independently cover
accepted non-ASCII manifest names, unknown option bytes, Unicode executable
labels, best-fit options/filenames and the distinct UTF-8 model-path lookup.
The complete corpora contain 164 Windows and 157 GNU requests. The ACP-specific
test is an explicit ignored prerequisite outside that measured profile. The Rust executable
replays their complete stdout, stderr and exit codes. Only the original
Windows CRT newline conversion and executable argv[0] are normalized.

The corpus covers all active dtypes, zero-tensor GGUFs, zero-sized tensors, block and
64 KiB streaming boundaries, raw/NUL/colliding tensor names, changed metadata
and padding, the reserved internal blob name, reordered tensors, algorithm selections, manifest
selection, partial entries, duplicates, mismatches, unknown algorithms and
UUID quirks. Additional Rust tests cover clean malformed-file rejection.
SHA-1/SHA-256 also retain standard known-answer and million-byte vectors.

```text
cargo test --offline --locked -p llama-digest -p llama-conformance -p rust-llama-cli
```

The shared `llama-digest` crate is safe Rust with no dependencies. Existing
conformance SHA-256/CRC-32 APIs re-export the same implementation from that
crate, keeping validation infrastructure out of production dependencies.
No original hash library, GGML library, Python or foreign process is a
runtime dependency of the Rust tool. This closes the exercised hashing-tool
slice, not the broader CLI or complete-port release gates.
