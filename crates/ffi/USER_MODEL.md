# Native user-model initialization

`llama_model_init_from_user` constructs the admitted dense Llama model directly
from a Rust-owned GGUF metadata context and caller-filled tensor payloads. The
product does not load or link the original llama.cpp implementation. The
callback receives actual stable `ggml_tensor` descriptors and CPU-owned storage.

## Construction and ownership

Metadata is copied before tensor initialization. The caller can free its GGUF
context after construction. The model owns every descriptor and payload; an
existing context retains that owner after the caller releases its owning model
handle. Borrowed tensor/data addresses remain valid until the last model/context
owner is released.

The virtual tensor inventory follows the frozen loader's construction order,
including optional bias and scale roles and a distinct `rope_freqs.weight`
descriptor for each layer. Header tensor entries select admitted payload types;
absent entries use the source F32 default. Per-layer scales and input scales
follow their separate source creation pass. Output scale descriptors are created
only when the corresponding header entries exist. The source progress callback
is not invoked on this virtual construction path.

The initialization callback must fill the supplied payload without replacing its
descriptor, allocation or geometry. Descriptor writes other than the source
trainable-parameter flag are rejected. Concurrent payload writes and API reads
are outside the foreign pointer contract. The callback must not unwind or free
an active handle.

## Retained writes and execution

Writes through retained payload pointers are observed before subsequent model
use. A complete payload revision is validated before publishing an immutable
execution snapshot. Existing contexts adopt the current weights without
discarding their physical KV memory, sequence positions, pending copies,
adapters or execution configuration. A rejected revision leaves their previous
outputs and memory intact. New contexts and model saving use the same current
validated revision; saving preserves the actual admitted source payloads.

The preserved corpus covers mutations before and after context creation,
repeated use, memory clearing, newly created contexts, model-owner release,
metadata-owner release, and save/reload. Source callback order, descriptor
identity, scalar metadata and exact raw saved bytes are independently observed.

## Admitted domain and checked limits

The tensor factory supports dense Llama with F32, F16 and BF16 storage, valid
positive dimensions, at most 512 layers, equal full even rotary/head dimensions,
and the existing unscaled RoPE loader contract. Scale and input-scale payloads
must be F32; every rotary-factor payload value must be exactly 1.0. It preserves the source's typed
UINT32 dimension and FLOAT32 RMS-epsilon requirements. Tensor storage, decoded
weight storage and the owned GGUF image retain their existing 2 GiB bounds.
Vocabulary-only and no-allocation requests follow their separate loader paths;
they do not provide executable uninitialized weights.

Packed/block tensor factories, expert models, other tensor-model architectures,
non-unit rotary factors, general training/optimizer execution and
broader backend support remain separate requirements. Structural factory tests
do not establish pretrained-model quality, performance or complete architecture
coverage. Source-invalid null/missing-metadata requests return checked errors
through `llama_rust_last_error` instead of terminating the process.

## Current training source and historical qualification

The current source also defines `llama_opt_init` and `llama_opt_epoch` over the
retained dense Llama arena. Their context, dataset, parameter and callback
boundaries are summarized in [README.md](README.md). That source implementation
requires its own current native verification; the factory corpus below does not
qualify general training, other architectures or backend execution.

## Historical independent native verification

The frozen original C callers recorded 57 main requests and six retained-payload
requests on each host before the Rust candidate was admitted. MSVC and GNU
debug/release libraries execute the same requests:

| Observation | Verified result |
| --- | --- |
| Native libraries | Four: MSVC and GNU, debug and release |
| Selected Rust tests | 776 passed: 390 MSVC and 386 GNU |
| Native requests | 252 total |
| Complete exact replays | 240 JSON/raw-artifact comparisons |
| Checked source boundaries | 12 across the four libraries |
| Exports per library | 327: 253 llama, four diagnostics, nine GGML helpers and 61 GGUF helpers |
| Static checks | Scoped strict Clippy and formatting |
| Process/source guards | Clean owned-process completion; original and candidate inputs unchanged |

The three source assertion requests are missing feed-forward dimension, missing
attention-head count and null metadata. Their original abort receipts remain
unchanged. No numerical tolerance or replacement expected output was introduced.
Two unrelated pretrained tests are outside the selected test census; no new
pretrained acceptance is inferred from this component.

The source-bound report and complete portable evidence are in
[`evidence/2026-11-15/c-user-model-init`](../../evidence/2026-11-15/c-user-model-init/README.md).
The two archives retain every logical input/output/log identity and every
captured byte, deduplicating equal payloads by content hash. Cross-archive
references are explicit manifest records; keep both archives together. Reviewed
Rust/C/Python source provenance is inert `.txt` data. Native binaries and
toolchains stay outside the product, with their exact identities recorded.

This component adds the user-model export and incorporates its GGUF descriptor
and payload prerequisites. The separate complete GGUF tensor-writer replay has
its own qualification boundary. The optimizer exports were absent at that
checkpoint. Their current source presence does not extend these historical
results, and all mandatory full-port release gates remain open.
