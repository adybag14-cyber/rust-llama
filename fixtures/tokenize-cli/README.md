# Frozen standalone tokenizer observations

The two redirected-output JSON files contain 130 original executions each.
The Windows console JSON contains 36 observations from the original executable.
These are behavioral fixtures, not predictions made by the Rust command.

The model tables bind every input to its path, size and SHA-256. Most inputs
reuse existing tokenizer fixtures. `models/llama-spm.gguf` is an unchanged copy
of `models/ggml-vocab-llama-spm.gguf` in the frozen source archive; it contains
vocabulary metadata rather than inference weights and retains the repository's
upstream MIT notice in `LICENSE-UPSTREAM`. Synthetic family inputs retain their
existing fixture provenance.

Each profile binds the unchanged source, original executable and capture script.
The raw per-case stdout/stderr and build/validation receipts are retained in
`evidence/2026-11-14/tokenize-cli`. The original shared libraries are external
reference artifacts, never product dependencies.

Console v2 corrects the capture representation to retain the number of UTF-16
units returned by `ReadConsoleOutputCharacterW`. A wide character may occupy
multiple console cells, so the API can return fewer units than the requested
cell count. Normalization uses UTF-16 units consistently and strips only
right-hand ASCII spaces in 512-unit chunks. The earlier code-point-based
capture and failed overstrict reader are preserved in the evidence. Neither
capture obtains any expected value from Rust.

See `docs/TOKENIZE_CLI.md` for supported behavior, native prerequisites and the
explicit diagnostic/configuration limits. The companion fixture manifest
declares the size and hash of all files in this directory.
