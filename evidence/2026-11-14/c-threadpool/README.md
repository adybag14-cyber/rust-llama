# Native CPU pool checkpoint, 14 November 2026

The final Windows and GNU validation receipts both report success. Each profile
built debug and release Rust libraries, ran the unchanged frozen-header caller,
and checked the complete exported symbol table. Every library exposes exactly
251 of the 255 frozen llama functions, four Rust diagnostics, and seven real
GGML pool parameter/lifecycle helpers. The four absent llama functions remain
model_init_from_user, numa_init, opt_init and opt_epoch.

Each caller replay matches all 25 cases, 125 stages and 73,744 raw float32 words
against the independently captured native reference for its compiler profile.
The permanent Rust replay also validates actual worker partitions, and a separate
retained-owner test frees the public pool handle before context execution. The
persistent flash regression selects 56 dense and 36 mapped original graphs and
compares 163,044 default/forced words in debug and release on both hosts.

The complete FFI unit suites passed (Windows: 84 passed, one pre-existing ignored;
GNU: 82 passed, one pre-existing ignored). Core pool/quant unit tests and strict Clippy
with all targets passed on both hosts. The ignored test is not represented as
executed. The immutable final receipts contain exact commands, compiler identity,
source hashes, log hashes, library hashes, complete exports and caller-output
hashes. No original library is linked or invoked by Rust product code.

After those runs, edited Rust files were normalized from CRLF to LF. The separate
source-newline-normalization.json records before/after hashes and asserts that
line terminators are the only change. Formatting and Git whitespace checks were
then rerun. The parent integration builds revalidate the resulting merged source.

The original MSVC OpenMP build faults when an attached pool is smaller than the
requested graph thread count. Failed reference runs are retained here. The
successful source capture uses an unmodified frozen native CPU build with
OpenMP disabled, as does the GNU reference. Native build settings, original
library inventories and capture receipts preserve that distinction.

The frozen header declares ggml_threadpool_get_n_threads, but both original
native libraries omit it and the source has no definition. The failed initial
caller and original symbol inventories document why this port does not invent
that export. Default affinity/priority only are admitted; custom CPU masks,
strict placement, custom priority, NUMA and general graph/training behavior
remain outside this checkpoint. See crates/ffi/THREADPOOL.md.

The executable references stay outside the product. oracle.cpp.txt,
oracle-cmake.txt, validation-final-v1.py.txt and replay-pool-libraries.py.txt are
inert archival provenance. The reusable external driver is
C:/Users/adyba/rust-llama-reference/abi-evening-20261114/replay-pool-libraries.py.
It accepts --fixtures, a new --output directory, an optional --revision and one
or more explicit Rust library paths. It runs the existing native caller and
compares both complete observations and exports without rebuilding the oracle
or regenerating expected data.
