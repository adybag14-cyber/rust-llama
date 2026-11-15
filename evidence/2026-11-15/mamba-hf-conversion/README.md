# Mamba-1 bounded HF conversion qualification

The preserved original corpus has 251 requests per host: 187 accepted and 64
rejected. The vendor-free Rust subset qualifies 120 complete accepted files
(7 with tensors and 113 vocabulary-only), 64 original rejections, and 39,134,791
exact output bytes per native build. The 67 original-accepted prepared-F32
`A_log` conversions remain missing and reject before output mutation/publication.

MSVC and GNU debug/release each execute the retained F16 arithmetic corpus:
1,080 cases, 236,579 values and all 65,536 half encodings. A separate independent
recovery corpus qualifies 11 accepted files, one original rejection and 802,304
exact bytes per build, covering ties, special values and rank boundaries. Shared
BERT/MPT/pipeline tests, GGUF writer admission, exact tokenizer package admission,
formatting and focused clippy checks also pass in both native environments.

The `qualification` directory retains complete controller/profile receipts,
source and binary bindings, stage results and raw logs. The prior v2 run stopped
after successful debug builds because two harness-required module names were
wrong; it executed no product tests. Version 3 changes only those two names and
external dependency pins. Its native pass then ran 52 active library tests
successfully but the strict harness rejected four existing ignored pretrained
tests requiring separate inputs. Version 4 verifies the complete 56-test library
listing, the exact four source-pinned ignored prerequisite names, and all 52
selected active names. Every selected test must pass exactly once with zero
ignored tests and an exact census of intentional filters. The other six suites
retain all required active tests and verify the same compiled census. The initial
v3 scheduler attempt expired before any execution. All earlier failures remain
preserved independently of successful native qualification.

The first v4 attempt passed all 170 selected MSVC debug/release tests, then failed
strict clippy on one blank line after an existing test attribute. The only source
repair removed that LF line; before/after byte hashes and token equality are
preserved. The fresh qualification-v4-lint1 run repeats both native profiles from
the final source using unchanged v4 drivers and unchanged numerical expectations.

The original recovery worktree remains protected and byte-identical to its saved
snapshot. Packed original inputs and expected output identities remain in the
declared Mamba fixtures; complete original output files and compiled executables
remain external. `drivers/*.py.txt` are inert provenance copies, not product
implementation or supported runtime scripts. F32/vendor feasibility reports are
retained separately; this change adds no provider or pretrained Mamba conversion
claim. Mamba2, FalconMamba and broader full-port release gates remain open.
