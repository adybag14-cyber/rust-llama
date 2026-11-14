# GGUF hashing verification — 2026-11-14

The new safe Rust llama-gguf-hash tool matches **144 independent original
requests per native profile**, Windows MSVC and Linux GNU. Inputs cover all
36 active numeric formats, streaming boundaries, names, alignment, the
internal blob-name exception and manifest/exit-code behavior. Complete
expected stdout/stderr and exits are in fixtures/gguf-hash; they originate
from separately compiled unchanged frozen C++ executables.

Both profiles passed debug and release command replay and strict Clippy.
Standard SHA/XXH64 vectors and the existing conformance and CLI tests also
passed; exact invocations and outputs are retained. The windows-final-v2
directory contains the final corrected command and optimized source audit
results; linux-gnu-v2/build.json records all native build and Rust validation
exits.

The blob-name-regression directory preserves a real discrepancy discovered
during review, followed by the corrected Rust match. The windows-final
directory is the earlier 135-request validation before this addition; its
slow debug audit was canceled without claiming an audit pass. The later
optimized audit succeeded. The first GNU Clippy failure was a test-only
iterator lint and is retained separately; the corrected run passed.

Capture/build Python files are inert provenance text, outside production.
They invoked the original executables only to author independent evidence.
No original hash implementation, GGML library or Python is used by the
Rust executable. This evidence does not close the broader applications,
performance, platform or complete-port gates.
