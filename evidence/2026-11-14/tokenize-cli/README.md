# Standalone tokenizer CLI evidence

The native Rust command implements the local vocabulary-only slice documented
in `docs/TOKENIZE_CLI.md`. The original tokenizer source was compiled unchanged
against the frozen reference libraries on MSVC and GNU. Product execution uses
only Rust plus the documented OS/CRT boundary.

## Results

| Check | Windows MSVC | Linux GNU |
| --- | --- | --- |
| Original redirected cohort | 130 cases: 118 success, 12 expected errors | 130 cases: 118 success, 12 expected errors |
| Exact stdout and exit replay, debug/release | 124 ordinary + 6 explicit ANSI cases | 130 ordinary |
| Native console replay, debug/release | 36 exact UTF-16/cursor/codepage/status observations | Not applicable |
| Input-bound and model-before-stdin behavior | Passed | Passed |
| Strict component Clippy | Passed | Passed |

No numeric tolerance is used. These comparisons do not claim complete original
logging, help, common-parser configuration or every malformed model behavior.
The Windows active ANSI code page is 1252 in this capture; those six cases are
an explicit test prerequisite. The console runs begin at pages 437, 1252 and
65001 and all finish at the original command's UTF-8 page.

The independent original source SHA-256 is
`db0cd035294b91009250029a1435a1a688d72eb489c406b630d2293b30d6fb34`.
The MSVC executable SHA-256 is
`5263648a160173d4fa17a4c9b9e58bcd6e534808556ce8d0617ce9f91cb50953`;
the GNU executable SHA-256 is
`2405c976a28bb71dec46734cfdeb599bb290a91471d35c034f21a8d2e2bd3969`.
Build receipts retain the compiler/linker arguments and source/library identities.
The baseline archive identity is recorded in the fixture and summary records.

## Retained artifacts

- `*-raw.json` preserves every file in the independent capture directories as
  lossless hex with its original size and SHA-256. Redirected stdout/stderr,
  raw input files and both console-capture revisions remain available.
- `build-*.json` and logs retain original compiler invocation/results.
  `msvc-reference-dlls.json` records the reference DLL identities separately.
- `validation-msvc-v2`, `validation-gnu-v1` and
  `validation-msvc-final-v2` are the successful component receipts, with exact
  command vectors, exits and log hashes. The last Windows receipt covers both
  console profiles and release redirected/ANSI cases.
- `*.py.txt` are inert copies of the external reference and validation drivers;
  they are never invoked by a product build.
- `source-identity-at-completion.json` is a post-validation snapshot of the
  crate Rust source. Later merged validation must retain its own source binding
  and must not present this component run as proof of later edits.
- `artifact-manifest.json` records the size/hash of the retained evidence.
  `docs/tokenize-cli-fixture-manifest.tsv` binds the permanent fixtures.

## Preserved harness repairs

The first Windows attempt had a test-only compile error: the shared SHA-256
helper already returns a hex string. The corrected test uses that API directly.

The first console reader incorrectly required the returned UTF-16 unit count to
equal the requested console-cell count. The original Win32 API can return fewer
units for wide characters. The original-only v2 capture now records that count
and normalizes the returned UTF-16 units consistently instead of chunking Python
Unicode code points. The Rust reader compares the exact returned count, stream,
cursor and page against the recaptured original. Earlier captures and the
failed assertion remain preserved. No product output, numerical bound or
expected value was derived from Rust or adjusted to make a mismatch pass.

This is component evidence for a bounded CLI slice. Full application, platform,
all-architecture and full-port release gates remain open.
