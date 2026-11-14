# llama-digest

Dependency-free, safe Rust streaming SHA-256, SHA-1 and XXH64, plus the
existing validation CRC-32 helper. SHA-256 and CRC-32 were moved unchanged
from llama-conformance; that crate preserves its previous public API through
re-exports. The CLI uses this production crate without depending on the
conformance harness.

SHA-1 is retained for original model IDs and compatibility. XXH64 preserves
the frozen algorithm's seed and unsigned arithmetic. See
[the retained xxHash notice](../../licenses/frozen-xxhash.md). The frozen
Steve Reid SHA-1 and Igor Pavlov SHA-256 reference implementations identify
themselves as public domain; the product implementations are Rust.

The payload-hash command and its independent original-program corpus are
documented in [GGUF_HASH.md](../../docs/GGUF_HASH.md).
