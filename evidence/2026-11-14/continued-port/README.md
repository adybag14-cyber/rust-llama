# Continued port validation - 14 November 2026

This package records the merged Phi CPU/converter, CUDA HTTP, native model saving, and exact F16 cache continuation. The full frozen-source port remains incomplete; all twenty broad mandatory gates stay open.

## Merged acceptance

| Host | Ordinary debug | Ordinary release | Ignored prerequisites | Suites |
| --- | --- | --- | --- | --- |
| windows-msvc | 801 passed | 801 passed | 56 | 153 |
| linux-gnu | 805 passed | 805 passed | 56 | 153 |

Each native host completes eleven core command stages and twenty runtime groups expanded into twenty-seven actual command stages. The summary records explicitly run pretrained tests separately from ordinary ignored prerequisites. Formatting, strict Clippy, offline locked builds, actual-cache audits, fixture integrity and both complete 4,082-file frozen trees are checked. The release check intentionally returns 1 because twenty mandatory full-port gates remain open.

## Preserved correction and execution boundaries

The first Windows core attempt failed one smoke inventory assertion that still expected eleven executable families after Phi raised the registry to thirteen. The sole selected-input change updates that assertion; implementation, numerical fixtures and tolerances are unchanged. The corrected manifest has 1,786 files. The successful debug coverage retains only the first 66 completely finished suites from twelve whole packages (410 passed, 42 ignored), then reruns all model-runtime targets and every remaining package. All partial model-runtime results from the failed run remain preserved but are excluded from successful totals. The complete release run and GNU full debug/release runs independently reconcile the aggregate counts.

The core completion index pins each retained report, raw stream, correction snapshot and per-host driver. Four initial Cargo JSON build commands bind the merged source to four FFI libraries and four server executables. Runtime Cargo test compilation subsequently regenerates release server outputs. The resulting wrapper identity-check failure is preserved separately from the successful, complete Windows native runtime report. Recovery retains those twenty-seven successful Windows steps, runs the same twenty-seven GNU steps, and performs two release-server-only Cargo JSON builds. The explicit artifact transition verifies all four C libraries and both debug server executables unchanged while recording each release server identity before and after testing and final binding. Fresh flags are preserved; these incremental bindings do not claim clean rebuilds. Supplemental sampling/context/FILE and model-save replays remain bound to the original libraries. The actual CUDA server CLI checks bind all four final executable identities and cover health, properties, ordinary completion, SSE, invalid-device rejection and insufficient-budget rejection.

Large pretrained model runs execute one host at a time. Native Windows job ownership and GNU subreaper/heartbeat supervision retain process receipts and exercised timeout/parent-loss checks. The earlier unsuccessful WSL parent-loss experiment is preserved alongside the SIGHUP/lease correction; supervision tests are tooling evidence, not product numerical acceptance. The scheduler-expired GNU submission never started a test process.

## Evidence and scope

The original 617-file dated evidence package remains byte-identical and retains its earlier claims. Seven uniform component manifests provide exact closure for the new component packages; the continuation manifest covers this package except itself. The copy ledger records byte-for-byte original sources. Executed tooling is included only as inert text. Large GGUF payloads and executable binaries remain external, with their executed receipt identity checks preserved; the external-output ledger explicitly distinguishes which small omitted payloads were freshly rehashed during packaging.

Phi has CPU Context and GGUF acceptance; this does not admit Phi into CUDA or NativeContext. Phi-3 HF conversion has synthetic weights and official-sidecar coverage, without full pretrained HF conversion acceptance. The CUDA HTTP worker supports the documented dense Llama/Qwen2/Qwen3 formats and one generation at a time. Model saving retains measured original quirks, including the unloadable BERT output behavior. The F16 arithmetic optimization retains existing decoded weights and exact scalar results; isolated benchmark and whole-test timing observations do not close end-to-end performance or memory gates.
