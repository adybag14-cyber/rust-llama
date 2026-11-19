# CUDA admission review and correction — 14 November 2026

This package follows the initial [CUDA HTTP acceptance](../cuda-server/README.md).
Independent review found a stale-validation interleaving that the initial
cleanup preflight did not fully close. The correction reserves actual provider
execution before HTTP response setup, including direct callers and independent
servers sharing a provider.

## Request ownership

The optional PreparedGeneration hook returns a single-use, Send task that
owns the exact validated request and the CUDA busy reservation. The server
obtains it after acquiring transport admission and before opening headers.
Dropping it releases unused capacity without decoding. Executing it transfers
the reservation to the existing permanent CUDA worker. That worker retains
ownership until decoding and reset finish, even if the caller cancels first.

The deterministic TCP regression pauses a successful preflight, starts and
cancels a separate direct call, holds its cleanup open, then resumes the HTTP
request. The response must be 429 before SSE headers. Separate tests cover
abandoned preparation, pre-cancelled execution and preservation of the owned
request when the caller later changes its original value.

A second review identified worker failure between an early readiness check and
successful reservation. The final correction checks readiness again after the
CAS while an owned Busy guard is in scope. Failure returns 503 and the guard
releases the reservation.

## Executed checks and exact boundaries

Windows and GNU v4 each pass 62 ordinary tests in both debug and release,
with four explicitly ignored prerequisites and eight suites per ordinary run.
Both profiles run the 35-request Llama CUDA and 37-request CPU HTTP corpus.
Each host's release run also passes all three pinned Qwen CUDA HTTP tests:
21 requests and 393 exact original generated text bytes, with token counts and
finish reasons. The actual debug/release server binaries each pass four HTTP
requests, invalid-device and insufficient-budget rejection, and graceful quit.

After the final readiness correction, v5 rechecks formatting, strict Clippy,
all 62 ordinary debug tests and both Llama CPU/CUDA HTTP paths on each host.
V5 asserts that only cuda.rs changed from v4. Its release verification is part
of the subsequent [merged workspace record](../continued-port/README.md), which
also replays the Qwen server tests against the combined implementation.

V4 asserts the exact four-file change from v3: cuda.rs, provider.rs, server.rs
and lib.rs. No inference decoder, numerical kernel, model input or original
expectation changes. The initial package and all its receipts remain unchanged.
These are explicit successive source versions; no earlier test result is
silently relabeled as running the later source.

## Evidence

Reports pin their selected source inputs, drivers and log bytes. The CLI
receipts also pin actual executable bytes. Complete before/after snapshots of
the four affected source files and the final small correction are retained.
The copy ledger verifies copied raw bytes; the manifest covers every packaged
file except itself. External Python tooling is copied as .py.txt documentation
and is not a product implementation or runtime dependency.

All actual device runs use the same RTX 4090 across Windows and WSL. Functional
acceptance does not imply other-device, batching, embedding, model/format or
performance parity. The complete port remains unfinished.
