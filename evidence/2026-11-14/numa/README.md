# NUMA component acceptance — 14–15 November 2026

This bundle records the native Rust implementation of the frozen
`llama_numa_init` API and its CPU graph scheduling behavior. The
separately counted ggml helpers are `ggml_numa_init` and
`ggml_is_numa`. The frozen source ZIP SHA-256 is
`2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122`.

The implementation is in Rust. Original C/C++ source, oracle generators,
C clients and binaries remain outside the product at
`C:/Users/adyba/rust-llama-reference/numa-night-20261114`.
Their exact hashes are in `summary.json` and the fixture provenance.
No original library supplies the production implementation.

## Results and scope

| Validation | Native MSVC x86-64 | Native GNU/Linux x86-64 |
| --- | ---: | ---: |
| Threadpool ordinary tests, debug | 9 passed | 11 passed |
| Threadpool ordinary tests, release | 9 passed | 11 passed |
| FFI library tests | 85 passed, 1 ignored | 83 passed, 1 ignored |
| Model runtime, quant and tensor library tests | 55 passed | 55 passed |
| FFI debug and release builds | Passed | Passed |
| Strict Clippy over affected crates, all targets | Passed | Passed |
| Formatting check | Passed | Passed |
| Original-header C API cases against debug Rust library | 50 exact | 50 exact |
| Original-header C API cases against release Rust library | 50 exact | 50 exact |

The FFI ignored test requires the pinned external BGE model and is not accepted
by this component run. Child-process test output in the GNU pool logs is nested
within the ordinary tests; it is not counted twice in the table.

The 35 portable topology cases replay independently generated expected output
from unchanged frozen C source slices. Each verifies retained initialization
state, balancing diagnostics, the NUMA predicate, five worker affinity requests
and the caller cleanup request. Source, compiler, generator, binary and
fixture hashes are recorded. The fixture manifest is
`crates/cpu-threadpool/tests/fixtures/fixture-manifest.tsv`.

The GNU host exposed **one NUMA node and 16 CPUs**. A separate isolated-process
test exercised real pthread affinity with an explicitly simulated two-node
policy over the permitted CPU IDs. It checked all five strategies, four
persistent workers, ordinary strict pool affinity interaction, nesting,
panic cleanup and paused reuse. Caller-affinity call counts ensure ordinary
nested scopes do not duplicate pins, and paused nested kickoff reapplies NUMA
after caller scheduling. This establishes OS-call and policy behavior,
not physical multi-node locality or performance parity.

The Windows original has no NUMA implementation. Native C replay verifies
its observable initialization/query behavior. The source's platform guard,
rather than an invented Windows NUMA implementation, governs this target.

The frozen mapped model loader also uses NUMA state to disable prefetch and
apply random page advice. The current Rust C model loader explicitly supports
eager owned reads and rejects mapped loading modes. NUMA-aware mmap loading
remains within that existing loading-mode gap.

No global CPU, hardware, numerical, pretrained-model or complete-port release
gate is closed by this component evidence.

## Provenance and retained attempts

`summary.json` identifies the scheduling dependency, source parent, latest
validation receipts, exact candidate binary hashes, original libraries,
native probe programs, and external reproduction tools.
`component-inputs.json` hashes all Rust sources, Cargo manifests/lockfile,
optional toolchain/config files, and NUMA fixtures. Other existing test data
is inherited unchanged from the recorded parent.

Every accepted phase receipt includes compiler identity, exact command,
exit status, duration, raw log hash, and the Rust source snapshot; the runner
checked those source hashes again after that phase. The native C replay
checks reference header/source, original library and probe binary hashes
before executing the candidate, and checks candidate library stability
after execution. The raw comparison records preserve stdout and stderr.
Expected output comes only from the independently built original libraries.

The initial GNU pool run passed with a
`clashing_extern_declarations` warning: the pre-existing scheduling module
and the new NUMA module declared the same glibc function using different
private pointer types with matching layout. The narrow correction uses
`c_void` for both set-affinity declarations, without changing mask contents
or size. Its original log and receipt remain in this bundle. The final pool
and strict Clippy runs are clean.

The first full acceptance preceded a final review correction moving scalar
Context/tensor NUMA guards past preflight and removing duplicate caller pins.
Invalid or empty scalar requests therefore do not change caller affinity. All latest receipts and C replays
in the result table bind the final source. Earlier receipt paths/hashes remain
listed in the summary, with the raw files retained in the reference workspace.

The first packaging attempt stopped on a whitespace check applied to raw logs.
Its receipt and output are retained separately from the successful runtime
validation. Captured native log whitespace is preserved byte for byte; the
repository's `* -text` attributes prevent Git newline conversion. The final
formatting check covers maintained crates, documentation and fixture manifests.
Unlaunched queue expiries are recorded as infrastructure history, not test
failures.

## Replaying a merged candidate

The native probe accepts the original `llama.h` and `ggml-cpu.h` definitions.
It runs both the llama facade and direct ggml API for all 25 first/second
strategy pairs. Each case is a fresh process, preserving global initialization
semantics. Replay compares exit status, initialization/query/affinity output,
and NUMA-specific stderr exactly; unrelated original backend startup messages
remain in raw stderr and are not compared as NUMA behavior.

The reusable runner accepts explicit candidate paths. The commands below are
fully runnable against this component's accepted artifacts; replace the two
library paths with the merged candidate's actual debug/release artifacts and
use a new output name for integration evidence.

### Windows / MSVC

```powershell
python -X utf8 C:\Users\adyba\rust-llama-reference\numa-night-20261114\native_replay.py --replay --debug-library C:\Users\adyba\rust-llama-reference\numa-night-20261114\target-msvc\debug\llama_ffi.dll --release-library C:\Users\adyba\rust-llama-reference\numa-night-20261114\target-msvc\release\llama_ffi.dll --output C:\Users\adyba\rust-llama-reference\numa-night-20261114\merged-msvc-native-replay.json
```

### GNU/Linux through WSL

```powershell
python -X utf8 C:\Users\adyba\rust-llama-reference\numa-night-20261114\native_replay.py --gnu --replay --debug-library /home/tdamre/rust-llama-numa-night-target/debug/libllama_ffi.so --release-library /home/tdamre/rust-llama-numa-night-target/release/libllama_ffi.so --output /mnt/c/Users/adyba/rust-llama-reference/numa-night-20261114/merged-gnu-native-replay.json
```

The same runner can be invoked directly inside Ubuntu using
`/usr/bin/python3 /mnt/c/Users/adyba/rust-llama-reference/numa-night-20261114/native_replay.py`
without `--gnu`. GNU override paths must use Linux path syntax.

Do not recapture the original corpus when replaying a candidate. The
`--replay` mode loads the pinned original capture and verifies its input
hashes. The scripts and C client remain in the external reference workspace.

Focused policy and lifecycle tests in a merged checkout use:

```text
cargo test --offline --locked -j1 -p llama-cpu-threadpool -- --nocapture
cargo test --offline --locked -j1 --release -p llama-cpu-threadpool -- --nocapture
cargo test --offline --locked -j1 -p llama-ffi --lib
cargo test --offline --locked -j1 -p llama-quant -p llama-tensor -p llama-model-runtime --lib
cargo clippy --offline --locked -j1 -p llama-cpu-threadpool -p llama-quant -p llama-tensor -p llama-model-runtime -p llama-ffi --all-targets -- -D warnings
cargo fmt -p llama-cpu-threadpool -p llama-quant -p llama-tensor -p llama-model-runtime -p llama-ffi --check
```

The component's exact host setup and commands are also recorded in the
external `validate.py` and per-phase receipts. For isolated GNU builds,
the accepted cache was `/home/tdamre/rust-llama-hf-converter-cargo-home`,
with Rust 1.99.1 and a distinct target directory.

## Export inventory integration

`llama_numa_init` adds one previously missing frozen llama-prefixed entry
point: add it to the frozen llama export inventory, bringing the covered count
from 251 to **252 of 255**. `llama_model_init_from_user`, `llama_opt_init`, and
`llama_opt_epoch` remain outside this component. It takes the original enum's signed 32-bit ABI value
and returns void.

Count `ggml_numa_init` (signed 32-bit strategy, void return) and
`ggml_is_numa` (C bool return) separately as ggml CPU helpers. They do not
increase the frozen llama-prefixed symbol total. Preserve all existing Rust
extension/helper inventories. Export presence alone is not a full runtime
parity claim.
