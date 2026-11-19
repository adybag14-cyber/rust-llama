# Native Windows hash arguments

The frozen MSVC program uses narrow CRT argv. The Rust utility now preserves
active-code-page labels, best-fit option recognition, and the two different
file lookup rules: GGML reads narrow model filenames as UTF-8; manifest
ifstream reads them using the Windows ANSI code page. Native OsStr fallback
occurs only after the source-compatible lookup fails, as an explicit safe
extension for some original-aborting or original-open-error inputs.

Fourteen additional independent ACP-1252 requests cover accepted non-ASCII
manifest names, missing/unknown manifests, Unicode unknown options, underscore
normalization, Unicode executable basename, best-fit option prefixes/names,
best-fit model/manifest filenames and an ACP byte sequence forming a UTF-8
model filename. Original replay asserts the frozen executable SHA-256 and
GGUF input SHA-256. Only CRLF and the recorded executable/directory prefixes
are normalized; the Unicode executable basename itself remains compared.

The small unsafe boundary is in platform-loader/native_args.rs and calls only
Windows system text-conversion APIs. Length conversions, allocation and output
counts are checked. Neither locale nor code page nor search paths are changed
by the product. Hashing and argument handling in the CLI remain safe Rust.

The Windows final-v1 run passes the ordinary 150 requests plus the first 13
ACP requests, platform units and strict all-target Clippy. The extra-v2 run
adds the distinct UTF-8 filename case and replays all 14 ACP requests. The
production-source hashes and hash binary are unchanged between those runs.
The complete Windows request count is 164. GNU retains 157 exact cases, including
its seven raw-byte argument/path cases; its platform units and strict Clippy
pass on the same production source. Final integration evidence is separate.

The ACP-specific Rust test is an explicit ignored prerequisite and is run with:
cargo test --offline --locked -p rust-llama-cli --test gguf_hash_native frozen_windows_ansi_arguments_and_labels -- --exact --ignored --nocapture

These capture scripts are inert provenance, not runtime dependencies. Earlier
UTF-8-label mismatch reports remain unchanged in gguf-hash-raw-paths.
