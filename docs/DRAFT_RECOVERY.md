# CPU work recovered from the November integration draft

The source is [draft #1 at 24b3456](https://github.com/adybag14-cyber/rust-llama/tree/24b3456aaf84a2bbcc23bda02a7b4d0d98402706).
The integration target starts at [main at 86e8e42](https://github.com/adybag14-cyber/rust-llama/commit/86e8e422b3a5357d908b46f15caa3920ac65a66c).
Both descend from [f6d238c](https://github.com/adybag14-cyber/rust-llama/commit/f6d238cb8a8f462f9a93eeb6eb1086978b021758).
This document distinguishes **a recovered implementation**, **an old oracle used to
test current code**, and **historical evidence**. Old run logs do not certify
the new source tree.

## Why not merge the old head?

The branches diverged by 73 commits on the draft and 63 on the target.
A three-way merge with that precise base reports 79 conflicting paths,
including 59 Rust files. Of 24,388 paths changed in the draft from its
base, 22,487 are under `evidence/`; these are historical records rather than
source changes. Another 1,262 are under `fixtures/`. The 94 paths changed
by both branches had no identical resulting blobs. Replacing the whole
working tree would lose the December CPU changes.

The historical [branch run](https://github.com/adybag14-cyber/rust-llama/actions/runs/44588651044)
and [PR run](https://github.com/adybag14-cyber/rust-llama/actions/runs/44588678960)
were not green. A Windows integrity check lacked a declaration for
`fixtures/inference/qwen2moe/CORPUS.json`. The Linux byte comparison
failed in the flash-attention constructor replay
(`optional_k0_v0_mask0_sink0`). These failures must not be treated as
evidence against unrelated components, or erased by loosening tests.

## Components

* **Half-precision conversions.** The two existing scalar FP16 functions and
  seven missing scalar/row conversion entry points share one implementation.
  Original tests are augmented by exhaustive 16-bit decoding and independent
  encoding checks immediately below, at and above rounding boundaries.
  This does not change the CPU architecture count.
* **Command-line tools.** [Ordered tensor payload hashing](GGUF_HASH.md) and
  [local tokenization](TOKENIZE_CLI.md) retain their original command
  corpora. The shared Rust digest implementation is a workspace dependency;
  the registry dependency set is unchanged. The xxHash attribution is
  in [the license file](../licenses/frozen-xxhash.md). A model's payload
  digest is not its file digest.

* **Quantization.** The four chunk and lifecycle entry points now share
  releasable IQ tables. Old users keep a lease while the public cache is
  released. The existing PTQ1_0 supplement and current CPU compute types
  remain separate from the frozen chunk contract.
* **GGUF.** The earlier 22 metadata-related exports and the other 39
  names now use one owner. This keeps the model-initialization read
  lease, rejects foreign handles without dereferencing them, keeps the
  cumulative setter limits, and adds the draft's callback, file,
  borrowed storage, header-replay and raw-value functionality. The
  [CPU support page](../crates/ffi/RECOVERED_CPU.md) describes storage
  and ownership; no companion GGML context is allocated.

### Fixture integrity

Historical machine-specific directory names in the hashing, quantization and GGUF
capture metadata are replaced by `<capture-dir>/` plus the recorded basename.
Where directory names are dictionary keys, a short hash of each path disambiguates identical basenames. Only paths and build argument strings change. Each modified row
records both the SHA-256 of the archived document and that of the portable
copy. Model bytes, binary inputs and outputs, expected status codes,
tolerances and raw observation arrays have not been re-derived from Rust.

### Local CPU validation

The scoped debug run used Rust 1.99.1 on x86-64 GNU Windows, one build
job and one test thread. It was **not** a full workspace release run.
The table counts the last combined rerun only.

| Selection | Passed |
|---|---:|
| FFI: conversion, chunk, GGUF, registry, virtual model, threadpool | 36 |
| GGUF library | 22 |
| Digest library | 5 |
| Hash and tokenizer CLI integration | 10 |
| Conditional Windows argument checks, separately on actual ACP 1252 | 2 |
| Quantization lifetime and IQ ordering | 5 |
| **Total** | **80** |

Both CLI tools were also called directly, outside the tests:

```text
llama-tokenize -m fixtures/tokenize-cli/models/llama-spm.gguf -p Hello --ids
[1, 15043]
llama-gguf-hash --sha256 --no-layer fixtures/gguf-hash/all-types.gguf
0676443ce9a5ed501bd5e0af85f7275d4e145675155acb99e7c284edf647bdf7
```

A separate PE export read matched all 374 names applicable to that build
(261 llama, 52 GGML, 61 GGUF). Two llama file-stream operations have a
pre-existing MSVC or GNU/Linux target gate, not a Windows GNU gate.
A foreign caller compared an independently packed 64-byte GGUF v3 header,
zeroed the imported buffer before reading the owned value, checked six FP16
and BF16 words plus a scalar BF16 return, and verified an offset chunk,
sentinel prefix and invalid-offset rejection without mutation.

Workspace formatting, strict all-target Clippy for the five affected public
crates (`llama-ffi`, `llama-gguf`, `llama-quant`, `llama-digest`,
`rust-llama-cli`), the default dependency/source audit and the fixture
integrity check passed. The latter covered 1,244 files in 56 manifests;
it checks declarations and bytes, not numerical equivalence.

### Other work and why the old draft remains open

* Main already has later native CPU routes for the draft's CodeShell,
  Orion, InternLM2, MiniCPM, Xverse, EXAONE, Granite, Arcee, SmolLM3 and
  Qwen2-MoE families. A shared architecture name alone does not prove
  equivalent behavior. Keep the newer runtime and independently test
  draft requests against it rather than replacing the model dispatcher.
  The [recovered decoder corpora](RECOVERED_DECODER_CORPORA.md) now
  exercise the current routes using those two original host profiles.
* The [frozen scalar profile and the one-worker flash witness](FROZEN_GNU_MATH.md)
  cover the numerical dependency behind the old Linux failure. The
  tensor replay is not a qualification of the full graph-constructor ABI.
* The [server ranking route](RERANKING.md) now reuses the active scheduler,
  classifier and input accounting. This is a port of specific scoring and
  template behavior, not a replacement for every draft endpoint.
* The [descriptor-only GGML exports](../crates/ffi/DESCRIPTORS.md) and
  [threadpool context replay](THREADPOOL_REPLAY.md) cover their listed
  owners and operations, not a general graph implementation or OS affinity.
* [Phi-3 attention gain](PHI3_ATTENTION_GAIN.md) addresses a complete-file
  difference found in the old converter corpus. GNU sampler tie ordering is
  already present inline in `crates/llama-behavior/src/sampling.rs`: the
  draft's two sorting functions match after accounting for module-local
  naming and visibility. Do not register a second implementation.
* Separate integration is still needed for the graph and kernel API,
  additional converter and inference corpora, broader server features,
  optimization and training interactions. The draft's older reports
  remain historical evidence, not current test results.
* The draft includes real [historical CUDA decoder work](https://github.com/adybag14-cyber/rust-llama/blob/24b3456aaf84a2bbcc23bda02a7b4d0d98402706/evidence/2026-11-14/cuda-runtime/README.md).
  The CPU-only integration does not test or supersede that path.
  Closing the old draft on the basis of a green CPU matrix would be premature.
