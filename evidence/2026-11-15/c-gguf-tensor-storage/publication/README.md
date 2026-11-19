# Frozen GGUF tensor and borrowed storage evidence

The Rust implementation adds `gguf_add_tensor`, `gguf_set_tensor_type` and
`gguf_set_tensor_data`, complete payload writes for initialized caller storage,
and the shared public `ggml_tensor` descriptor. The descriptor is 336 bytes with
8-byte alignment on the two measured x64 profiles; all fourteen field sizes and
offsets match the frozen C header. Descriptor values are copied; payload pointers
remain borrowed, so later caller payload changes are visible during writes.

Each MSVC/GNU debug/release build passes 21 GGUF and 15 scoped FFI tests. Strict
Clippy runs on both hosts. The unchanged original C++ caller executes 6,410 main
requests per library. All four complete JSON captures match the independently
captured original bytes, including 5,822 snapshots, 7,406 tensor views, 2,212
complete file observations and 1,407,622 actual output bytes per build. The
caller also verifies that source descriptors and payload bytes remain unchanged.

A second independent caller executes 936 requests per library across all 36
active tensor types and the buffer, filename, FILE and callback constructors.
All 900 snapshots, 2,736 tensor views and 252 complete metadata-only writer files
(58,194 bytes) match the frozen original on each build. All parsed descriptors
are fully initialized in Rust, and the data setter supports parsed and added
entries. Together the two corpora and checked boundaries give 29,556 native
requests and 144 unit-test invocations over four candidate libraries.

The original parsed-context full writer reads an uninitialized backend pointer.
Its observed access violation and eight partial files are retained as unvalidated
failure evidence. The defined supplement changed exactly 180 full-writer flags
to metadata-only while retaining all 936 operations. Metadata-only parity does
not establish payload consumption. Separate Rust safety tests roundtrip four
independently captured complete GGUF files, replace and mutate live data pointers,
poison constructor inputs, and verify 12 no-touch preflight rejections per build.
Those 32 complete writes and 48 rejections across four builds are explicitly a
Rust contract, without an original full parsed-write parity claim.

All 36 active GGML types are covered. Native signed shapes and arbitrary strides
remain available to metadata writers; set-type reconstructs strides and later
offsets. Positive full writes cover regular, read-only and append FILE handles,
filename output, custom loaded alignment, descriptor release and replacement
data pointers. Payloads are live initialized allocations with `buffer == NULL`.

Eleven isolated source assertion cases abort in the original. Each candidate
library instead rejects its one invalid operation, preserves context metadata,
caller storage and writer destination state, and continues to free the context.
Those 172 boundary requests across four builds are checked safety properties;
the original process aborts are not represented as invented return values.

Non-null backend buffers, GGML context allocation, uninitialized loaded-header
payloads, zero-span full writes and arbitrary partial-write failure granularity
are outside these captures. Their checked boundaries remain visible. This
component does not establish whole-port completion or close release gates.

This standalone component has the 326-export inventory: 252 llama exports,
four extensions, nine GGML exports and 61 GGUF helpers. The accepted user-model
candidate has 327: 253 llama exports, four extensions, nine GGML exports and
61 GGUF helpers. Those inventories describe different candidates. This packager
checks the GGUF capture and test contracts; it does not perform a new aggregate
export census. Later integration must preserve the user-model addition and the
current MPT contracts, and merge only the GGUF-scoped coverage fragment.

The first candidate qualification exposed a native writer regression: distinct
serialized names accepted by the original may expose identical C-string prefixes.
Its two failed retained reader tests and the reviewed one-file correction remain
in the evidence. The passing qualification uses unchanged original fixtures and
keeps the public add-tensor duplicate rejection. This failed regression run adds
no passing counts.

The next run passed every MSVC debug test, strict Clippy and both complete
original corpora, then a verifier compared the TSV empty-byte marker `-` with
the caller's canonical empty hex string. A separate pinned admission revalidated
all source, inputs, five native artifacts and 2,540 retained observation files.
Recovery adopts exactly 22 successful stages (36 test invocations and 7,369
native requests), rechecks every observation with the corrected byte comparison,
and executes only the remaining 108 tests and 22,187 native requests. The prior
failed report stays immutable; reused records retain their actual observed argv.
The failed qualification reports remain failures. Only their individually
revalidated completed stages enter the final census, and each enters once.

The following attempt copied only regular files and omitted five originally
present empty writer directories. Its failed report and complete copied bytes
remain unchanged. It reached 17 adopted stages and executed zero new native
requests or tests. Recovery now verifies and preserves all eight original writer
directories, including every empty inventory. Both harness failures and both
versions of their reviewed harnesses remain inert provenance in this package.

The two manifests bind complete logical artifact maps to exact regular data
objects in deterministic USTAR archives. Identical actual bytes share one archive
object; the complete per-call JSON and actual writer files are both retained.
Each archive contains its own logical-artifacts.json map, including explicit
directory records so empty directories remain reviewable. Source and caller text
objects use the .txt suffix and are inert provenance. Native binaries remain
external and are freshly rehashed without execution during packaging. Original
capture and layout jobs are reused, never duplicated.

Publication occurs in a fresh external directory and changes no product source,
fixtures, Git index or repository evidence. The terminal packaging report in the
parent directory must have status passed and bind the published file hashes
before these artifacts are used for later repository integration. Failed package
receipts remain diagnostic evidence. This package makes no full-port claim.
