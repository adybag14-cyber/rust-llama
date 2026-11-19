# GGUF metadata C-context evidence

The unchanged frozen-header caller captured both original native libraries
before the Rust owner was implemented. Its 110 operations produce 26
observations and 16 complete snapshots. Both original captures are exactly
identical to the pinned fixture. The actual Rust debug/release DLLs and SOs
produce those same complete bytes and expose exactly 307 symbols: 251 llama,
four diagnostics, seven GGML pool helpers and 45 GGUF metadata helpers.

`validation-index.json` is the validation entry point. Accepted runs retain
complete raw stdout/stderr, executed commands, memory preflights, compiler
identity, source guards, exact binary identities and native replay/export
receipts. Each profile ran all 20 GGUF library tests and the three new focused
FFI tests in debug and release. Strict scoped Clippy and formatting passed.

The initial full and release heavy submissions did not start and expired in admission. The first
executed debug run passed its tests but strict Clippy rejected one test-only
constant `chunks_exact` call; the subsequent accepted run uses `as_chunks`.
These attempts and the earlier incremental checks remain separate. They are
not presented as production behavior failures or as full workspace matrices.

Caller and operational driver sources are retained as inert text. No original
library, test executable, Cargo build output or duplicate model is included.
Original complete capture bytes live once in the pinned fixture; their native
capture reports and raw process logs are retained here. Native Rust replay
outputs remain with their actual library receipts. All copied file bytes are
unchanged.

This is the metadata context foundation. Four llama exports and sixteen other
GGUF helpers remain absent. See `crates/ffi/GGUF_CONTEXT.md` for exact ordering,
pointer lifetime, bounds and unsupported-platform semantics.
