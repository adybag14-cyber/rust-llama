# F16 cache component evidence — 14 November 2026

This package preserves the isolated validation of
e353d0d841168c0df83896a8165e60c1489a23d1, based on
c3225d059948e4d70c7206c744963b39c6c6b66c. The implementation reuses the
immutable decoded F16 weights already owned by Matrix. It preserves each F32
product followed by ordered F64 accumulation from positive zero, the final F32
cast, finite checks, original packed bytes, storage identity and clone ownership.
Only the F16 branch changes. See the
[implementation contract](../../../crates/model-runtime/F16_CACHE.md).

## Executed component checks

The [raw 19-stage report](validation-v1/report.json) records all commands,
timings and exit codes. Every stage passed. MSVC debug and release each passed
149 ordinary runtime/inference tests and 9 direct quant reference tests.
GNU debug and release each passed 151 and 9 respectively. Each ordinary suite
retains 15 existing external pretrained tests as explicit ignores.
Strict all-target Clippy with warnings denied passed on both hosts; formatting
passed.

Four new regressions replay 68 original F16 graphs with 6,168 exact output
floats, exercise 642 original cases spanning all 29 Matrix dtypes, and cover
arithmetic rounding, signed zero, subnormals, retained storage, clone ownership,
invalid input and the different BF16/F8 contracts. Existing expected bytes and
comparison tolerances were unchanged.

The before/after snapshots contain 17,200 input identities and are byte-for-byte
identical. Both complete snapshots are copied unchanged. The compact
[component receipt](component-receipt.json) pins their hashes, the affected Rust
files, existing fixtures, raw logs and benchmark binaries. The
[commit receipt](commit.json) identifies the clean isolated worktree that was
committed after validation. These are component receipts; merged main
validation has its own input identity and evidence.

## Matrix microbenchmark

The timed baseline is the unchanged Rust llama_quant::matvec(F16, ...)
implementation. The comparison invokes cached Matrix::multiply with identical
deterministic synthetic input bytes. Every output bit is compared before and
after timing. The recorded input and output hashes are identical on MSVC and
GNU. Packed bytes, cache pointers and owned-byte counts also remain stable.

Two warm-up calls per implementation precede nine samples of three iterations.
The invocation order alternates. The table reports median elapsed milliseconds
per call; allocation of the result is included. Loading, matrix construction,
input generation, bit verification and file writing occur outside timing.
Both release builds use thin LTO and one codegen unit without extra target-CPU
flags.

| Target | Rows × columns | Old quant ms | Cached Matrix ms | Ratio |
| --- | --- | ---: | ---: | ---: |
| MSVC | 2560 × 2560 | 31.904 | 3.729 | 8.55× |
| MSVC | 10240 × 2560 | 151.400 | 15.467 | 9.79× |
| GNU | 2560 × 2560 | 23.401 | 3.816 | 6.13× |
| GNU | 10240 × 2560 | 95.979 | 15.487 | 6.20× |

The host is an AMD Ryzen 9 7950X3D with 32 logical processors. GNU ran under WSL
Ubuntu on the same host, with other port validation work active. These paired
local measurements establish the effect on these matrix calls. Full-model
checks and their own elapsed-time definitions belong to the separate
[Phi inference evidence](../phi-inference), whose summary is
pretrained-validation.json. That continuation is outside this component timing
record. Retained F16 memory remains two bytes of packed storage plus four bytes
of decoded cache per element.

The raw [MSVC](validation-v1/msvc-benchmark.json) and
[GNU](validation-v1/gnu-benchmark.json) receipts preserve all samples and data
identities. The benchmark source is copied byte-for-byte under benchmark-source
with .txt suffixes solely for audit documentation. It is external tooling, is
not built by the product, and is not a product runtime dependency.

## Packaging and scope

The copy ledger records each source path, exact length, SHA-256 and destination.
The manifest covers every packaged file except itself, including this README,
the copy ledger and generated acceptance/index files. Original CRLF/LF bytes and
raw log whitespace are preserved; no old receipt or reference expectation was
rewritten. Large generated benchmark buffers and executables remain external,
with their identities indexed in external-artifacts.json. The Python validation
orchestration remains external.

Packaging created only this new evidence prefix. It did not build or run a
model, change source/tests/fixtures, or update any historical evidence.
The implementation's scalar arithmetic coverage does not establish new SIMD
ISA coverage or complete port parity.

## Evidence filename correction

The original capture files retain their names and bytes outside the product.
The packaged stdout/stderr copies use .stdout.log/.stderr.log, and the Rust
diff uses source.patch.txt, so the existing evidence classification accepts
them. No raw contents or historical capture reports were changed. The exact
39-path mapping and externally retained prior manifest/copy ledger are in
[packaging-correction.json](packaging-correction.json).
