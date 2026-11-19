# GGUF hash native standard-stream evidence

This package qualifies the hash tool's Windows MSVC narrow-byte C runtime
output path and preserves the investigation that led to it. The production
adapter retains the original console/text-mode behavior for stdout and stderr,
including raw redirected CRLF bytes. Every normal help, parser-error or hashing
return explicitly flushes both streams. No production code changes a console
code page, locale, stream mode, buffering setting or handle.

The maintained implementation is Rust. External Python capture/build/validation
scripts are preserved as inert `.txt` evidence; no foreign process is a product
runtime dependency. No executable, PDB, rlib or duplicate GGUF/manifest input is
included. Their identities remain in reports and `archive-members.json`.

## Accepted commands and source binding

`accepted-validation.json` selects successful commands from the following
snapshots. A snapshot with an earlier failed command is never described as a
wholly passing run.

| Snapshot | Accepted commands | Scope |
|---|---|---|
| native-stdio-msvc-v3 | platform-units, debug-hash, debug-ansi | Platform unit suite; 164 original Windows requests plus checked Rust error boundaries |
| native-stdio-msvc-v5 | release-hash, release-ansi | Same 164 requests against the release executable |
| native-stdio-msvc-v6 | debug-console, release-console, clippy, format-check | Final guarded test: 15 console observations and 5 raw-pipe requests per build; strict platform/CLI Clippy and workspace formatting |
| native-stdio-gnu-v1 | platform-units, debug-hash, clippy | Platform units, 157 original GNU requests plus bounds checks, strict platform/CLI Clippy at the v5 source inventory |

The ordinary Windows hash invocation reports six passed tests and leaves its
ANSI and console prerequisites ignored. They are invoked explicitly in the
accepted ANSI and console stages and pass there; an ignored row is not counted
as a pass. GNU's Windows console test compiles out. GNU's seven ordinary hash
tests pass. The commands use Rust 1.99.1, three Cargo build workers and one test
worker; exact arguments, timing, status and raw streams are retained.

Each v3, v5 and v6 inventory has 505 entries. They differ only at
`crates/cli/tests/gguf_hash_console.rs`; every production, Cargo and recorded
fixture identity is identical. GNU's inventory is byte-identical to v5.
`source-transitions.json` records the actual inventory and test-source hashes.
The final inventory is also retained unmodified as `source-sha256-v6.json`,
SHA-256 `d0c0e84e6ee9574feb66811d903f70269921ee1069d988fc5bcd5221b8b66b60`.
Every entry was checked against the current worktree before and after packing.
The GGUF hash fixture manifest and every file it names were also verified;
the new console fixture is bound explicitly by the inventory and comparison.

The v5-to-v6 change is a Windows-only test guard. The test now requires
`GetConsoleProcessList` to report exactly its own PID before creating the
code-page restoration guard or changing the code page. An inherited environment
marker cannot authorize a mutation of another process's console. Each actual
subprocess uses a fresh, separately owned screen buffer and bounded UTF-16
readback. No production source changed for this guard.

The full merged Windows/GNU workspace/release matrices are separate evidence.
This package does not claim that a v5 GNU debug run executed the Windows-only
v6 test or that it validates later integration edits.

## Independent original observations

The frozen ZIP SHA-256 is
`2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122`.
The unmodified original MSVC hash executable has SHA-256
`145a0a591d3b18b6d2d1953ad8c0f07d65b86a26152ee2b4f6f0bfc2b405539d`.
Its build command and external build script are retained. The accepted debug
candidate hash is `abbf442aefe19c4a5f229ce2f7b5aaaab71b7397f2c786a91c3e68e0553999f8`.
`binary-identities.json` preserves the release and GNU identities too.

`console-native-original-only-v3` executes only the frozen executable.
`console-native-after-v3` executes both original and Rust, with a new console
screen buffer for every invocation. Packaging independently compared all
original dictionaries from both runs and the permanent
`fixtures/gguf-hash/windows-console.json`; every one agrees exactly. It also
checked that every combined-run Rust dictionary equals the independent original.
The original-only report includes the candidate digest as bookkeeping metadata,
but no Rust result or Rust invocation is used to obtain an expectation.

The measured system ANSI code page is 1252. The 15 console requests are five
cases at each console output code page 437, 1252 and 65001: ASCII output, an
accepted `café.txt` manifest, raw tensor-name bytes, an acute-accent unknown
option, and an unmappable unknown option. Both stdout and stderr are exercised.
The comparison checks normalized UTF-16 cells, exact cursor coordinates, the
opposite stream's bytes, console code page and process exit status. Screen
normalization trims unused trailing spaces per console row. It does not replace
the checked cursor position. Executable argv[0] alone becomes `<EXE>` in pipe
output; no newline conversion is applied to these native-stream comparisons.

Five additional requests capture both streams as raw pipes. Their CRLF bytes
match the original exactly in both final builds. This is separate from the
historical 164/157-request corpus, whose comparison normalizes the original
Windows CRT newline conversion.

`independent-comparison.json` gives a row-level equality record and canonical
original-result digest for all 20 observations. Expected data comes from the
unmodified original executable, never from Rust self-output.

## Preserved failures and capture corrections

| Retained evidence | Observation and resolution |
|---|---|
| console-path-review-v1 | Initial real console reproduction: ACP output that the original accepted could fail through Rust's Unicode console writer. |
| console-native-before-v2 | Broader pre-adapter reproduction, including raw pipes with LF instead of the original CRLF. This first driver reused a screen buffer. |
| console-native-rust-test-before-v1 | Standalone test compile selected PATH rustc 1.91.1 against 1.99.1 rlibs and failed before execution. |
| console-native-rust-test-before-v2 | Pinned 1.99.1 compiler built the test; the old production executable reproduced the console regression. |
| native-stdio-msvc-v1 | Formatting check differed in the new test; this was a test formatting repair. |
| native-stdio-msvc-v2 | Production/ANSI checks passed, but the console test met a contaminated original expectation from the reused-buffer capture. |
| native-stdio-msvc-v3 | Fresh-buffer original capture and console test passed. Strict Clippy then required the test hex decoder's constant-sized array-chunk API. |
| native-stdio-msvc-v4 | A default-code-page write during that test-only lint edit encoded `é` as byte E9; rustfmt rejected invalid UTF-8. The explicit UTF-8 repair is recorded. |
| native-stdio-msvc-v5 | Repaired test, release hash/ANSI, console and Clippy/format checks passed. |
| native-stdio-msvc-v6 | Independent sole-console-client guard added; final debug/release console, Clippy and formatting checks passed. |

The reused buffer retained pending UTF-8 decoder state from a previous
subprocess. Comparing old and corrected original captures changes only the last
console request: `unknown-unmappable` at code page 65001. Clearing visible cells
did not reset that state. Creating a fresh buffer for each invocation fixed the
oracle, and a separate original-only capture independently verified all corrected
expectations. This capture defect is not attributed to the production adapter.
The first compiler mismatch, formatting, lint and test-file encoding repairs
are likewise kept as workflow/test history rather than production defects.

## Package integrity and replay

There are 13 deterministic lossless run archives. `archive-members.json` records
every member's byte length and SHA-256, plus excluded build/input identities.
The packer reopened every archive and verified all members. Original raw stdout
and stderr, including native CRLF and formatter escape bytes, are unchanged.
`artifacts.json` inventories the files in this evidence package; only that index
excludes itself. `source-guard.json` is the final worktree seal.

The external base remains
`C:\Users\adyba\rust-llama-reference\hash-evening-20261114`.
`capture-console-v3.py --output-name <fresh-name> --original-only` captures the
source alone; omit `--original-only` for the combined driver. These retained
drivers are tied to the measured host/profile and create their own child console.
The final permanent tests are the `debug-console` and `release-console` commands
recorded in the v6 receipts. The inert scripts preserve the exact invocation
logic; they are not maintenance code or product build dependencies.

## Scope limits

Native CRT output applies only on Windows MSVC. The measured console profile
is system ACP 1252 with output code pages 437/1252/65001; other system ACPs and
console hosts are not certified by these observations. Production uses active
native narrow bytes without changing user console state. Other targets retain
their existing Rust output path.

Output write/flush errors return 1 as checked behavior beyond the frozen tool's
ignored printf results. Broken-pipe/full-disk exit-code parity is not claimed.
This is one qualified command slice, not closure of the complete-port or broader
CLI release gates.
