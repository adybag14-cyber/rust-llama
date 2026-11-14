# Frozen model-save fixtures

These complete GGUF files were produced by an independent caller of the
original frozen `llama_model_save_to_file` with its original headers and library.
The same inputs were captured on Windows/MSVC and GNU x64; each accepted
complete file is byte-identical across those original builds.

`manifest.json` contains the source archive/library/oracle hashes, 22 small
replay cases, and hashes/paths for three external pretrained cases. Seven
structural inputs reuse established fixtures elsewhere in the repository;
new mutations live in `inputs/`. Each `expected/` file is copied byte-for-byte
from original capture. The vector-rank case reuses an unchanged F16-vector
expected file; `rank-capture.json` records both original calls proving that
equivalence. Source token defaulting and malformed/duplicate BPE merge ranks
make two second saves differ from their first saves; the separate
`.again.gguf` outputs preserve that behavior.

`opt-filter.json` is the original four-entry true truth table for
`llama_opt_param_filter_all`. `rejections.json` records original aborts for
vocabulary-only saving and a full model with nonempty UGM character map,
alongside Rust's checked failure. `destination-failures.json` records
missing-parent, directory and read-only destination outcomes without replacing
the original stdout, path spelling or line endings.

The frozen BERT saver omits `token_embd.weight`; its captured output fails to
reload. That omission is intentional in the expected files. No fixture claims
that BERT checkpoint roundtrip works. All supported Llama reloads and second
saves are compared against the independently captured source results.

Capture helpers and original libraries remain outside the maintained Rust
tree in
`C:\Users\adyba\rust-llama-reference\continue-20261114b\model-save`.
See `crates/ffi/MODEL_SAVE.md` for the source contract, ownership/publication
boundaries, external replay commands and additional limits.
`docs/model-save-fixture-manifest.tsv` seals every file in this fixture tree,
including this README and the provenance reports. Expected bytes are never
generated from Rust.
