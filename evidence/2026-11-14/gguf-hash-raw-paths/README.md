# Raw argument and path verification

Review found that the first Rust option loop decoded arguments as UTF-8 before
checking their leading dashes. A raw non-UTF-8 long option could consequently
be interpreted as a model path. The corrected parser detects and normalizes
long options on their raw bytes, and preserves diagnostic and executable-name
bytes through output.

An unchanged frozen GNU executable independently supplied seven extra cases.
The corrected Rust binaries matched all 144 shared reference cases on MSVC
and all 144 shared plus seven raw-byte cases on GNU. These are direct compiled
binary replays; the integrated Cargo acceptance additionally exercises the
permanent raw-byte test. Raw source capture is stored in
fixtures/gguf-hash/raw-unix-arguments.json.

A separate Windows ACP-1252 review preserves the original access violation
when opening an existing non-ASCII filename, and the successful Rust result.
The latter is documented as a safety extension, not original-valid-input
parity. The unknown-option correction and native-path extension do not change
any expected payload digest, fixture tolerance or original result.

The scripts in this directory are inert provenance text; no Python or original
executable is used by the shipped Rust tool.


## Final native manifest review and correction

Independent review also found C-locale vertical-tab separators, the original
Windows text-mode Ctrl-Z EOF rule, and platform-specific directory-manifest
handling. The new manifests preserve five original text-mode requests per
host and one directory request per host. Full pre-fix comparisons are retained
under independent-review, including the original accepted non-ASCII Windows
manifest-label encoding difference. The product documents UTF-8 labels for
those Windows native paths explicitly.

The permanent corpus now has 150 Windows and 157 GNU requests: original 144,
six native manifest cases, and seven additional raw Unix cases. Final focused
replay, binary identities and source checks are in ../compact-apps; all 150/157
requests and safety tests pass on actual debug binaries. The earlier raw-path
reports below remain historical receipts from before this manifest correction.
