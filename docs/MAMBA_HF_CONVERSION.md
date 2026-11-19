# Mamba-1 HF conversion: bounded Rust implementation

## Current source and qualification status

The converter implements the frozen `MambaForCausalLM` and `MambaLMHeadModel`
configuration, vocabulary, tensor mapping and ordered transforms for local
Safetensors input. Both retained F16 and prepared-F32 `A_log` transforms use safe
scalar Rust. Conversions without an `A_log` transform, including vocabulary-only
output, use the same bounded planner and writer as the other converter families.

Prepared-F32 includes F32 source tensors and supported non-F16 source types that
the base converter prepares as F32. The transform dispatches on that prepared
working type. It retains the separately rounded binary32/binary64 arithmetic,
NaN payload/sign rules and final GGUF bytes required by the captured reference.
The original accepted 67 prepared-F32 cases are included in complete-file tests;
they are no longer skipped as missing functionality in the two captured source
profiles, `WindowsTorch211Numpy246` and `LinuxTorch211Numpy226`. Profile admission
does not inspect installed Python or math libraries. `PortableFinite` rejects
this transform before the writer emits a header or publishes a destination.
`--dry-run` validates the structural plan; it does not qualify an unverified
source profile or floating-point mode.

Current qualification requires the standalone four-profile Rust proof and the
whole-converter checks described below on the actual integrated source. Source
presence, the independent arithmetic model and the unchanged corpus are not
native qualification results. Fresh MSVC/GNU debug/release qualification remains
pending; actual results must be recorded separately at their source and binary
identities. The historical 120-file qualification predates the prepared-F32
implementation and does not qualify the expanded source.

FalconMamba and Mamba2 remain separate unimplemented converter contracts. This
component adds no pretrained HF weight-conversion claim. The retained official
Mamba sidecars and existing pretrained runtime GGUF are different evidence from
converting an unchanged public HF checkpoint.

The implementation has no Python, Torch, SLEEF or oneMKL runtime dependency.
It does not call the original converter or load a vendor math library. Other
converter families keep their existing behavior.

## Preserved source behavior

The authority is frozen llama.cpp archive SHA-256
`2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122`.
`conversion/mamba.py` is 9,739 bytes, SHA-256
`8e11ee0c94754f0471762a6770d953c988bbf3744b6734e669a325460492059d`.
Source paths, source identities, original environments and capture identities
are retained in the fixture provenance.

| Area | Implemented contract |
| --- | --- |
| Configuration | The Mamba subclass bypasses AutoConfig for model metadata. It retains raw fields, the source's text-config merge, dimension aliases, truthy defaults and expansion-factor-two check. |
| Vocabulary | Python-style signed ceiling-to-multiple padding; tokenizer JSON first, SentencePiece second, otherwise the unchanged builtin GPT-NeoX vocabulary. The builtin path ignores unrelated tokenizer sidecars. |
| Metadata | The original field order/types, context length `2^20`, SSM dimensions, RMS epsilon and file type; no invented Transformer attention dimensions. |
| Tensor names | Frozen Mamba architecture aliases, layer bounds and insertion order. |
| Convolution | Squeeze unit axes of mapped SSM convolution weights before GGUF rank validation; convolution biases retain their source shape. Rank validation uses the source NumPy limit of 64 after that squeeze: rank-65 weights can become valid, while a rank-65 bias is rejected. The output weight dtype follows the source's forced-F32 rule. |
| Tied output | Compare prepared values and shapes only when the embedding has already appeared. Signed zeros compare equal; NaNs compare unequal; an earlier output is retained. The comparison streams bounded chunks rather than retaining two full embeddings. |
| F16 `A_log` | Apply `-exp` in the retained F16 working representation, with the frozen FMA arithmetic, explicit half rounding, quiet-NaN payload/sign handling and subsequent GGUF F32 encoding. |
| Prepared-F32 `A_log` | Apply independently written scalar `-exp` to the prepared F32 bytes, including exact NaN quieting/sign handling and rare underflow scaling, then retain the source's GGUF encoding. Admit only the two captured source profiles. |
| Unqualified F32 profile | Reject `PortableFinite` before caller-owned output mutation; `write_file` preserves an existing destination and removes only its owned temporary file. |
| Publication | The shared temporary-file writer completes, checks length, flushes and syncs before publishing. Other read, resource-limit and output errors remain bounded by the existing converter contract. |

The builtin asset is declared data at
`crates/convert/src/data/ggml-vocab-gpt-neox.gguf`: 1,771,431 bytes, SHA-256
`ae593a7f9b8bb174ed4f5019e41530463e4dac7aa06e42dee8aa650d2bdac53d`.
It contains tokenizer metadata, not model weights or implementation code. The
source-package policy admits this exact path and identity; it does not admit
arbitrary binaries under `src/data`.

## Retained independent corpus and current test requirements

The original converter was executed independently on native Windows/MSVC and
Linux/GNU reference environments. Product tests consume the unchanged packed
input bytes and complete original output hashes. Expected outputs are never
regenerated from the Rust candidate. The supplemental structural cases are
identified separately in provenance: they were captured after initial source
work, using only the unmodified original and no candidate result or relaxed
comparison rule.

| Contract, per native profile | Required observations |
| --- | ---: |
| Original complete-conversion requests | 251 |
| Original accepted conversions | 187 |
| Original rejected conversions | 64 |
| Required accepted complete files | 187 |
| Required accepted files containing tensor payloads | 74 |
| Required accepted vocabulary-only files | 113 |
| Required exact bytes in those complete files | 48,561,959 |
| Original rejections required | 64 |
| Accepted prepared-F32 complete files included above | 67 |
| Exact bytes in those 67 complete files | 9,427,168 |
| Prepared-F32 arithmetic cases / values | 6,087 / 582,837 |
| F16 operator cases | 1,080 |
| F16 working values, including all 65,536 encodings | 236,579 |
| Frozen tensor-name queries | 738 |

A separate recovery capture adds 12 original-only requests per host: 11 accepted
complete files totaling 802,304 bytes and one original rejection. It covers
F16 ties, signed zeros, NaNs, infinities, numerically equal F32/BF16/F64 heads,
shape mismatch, and convolution weight/bias ranks 64 and 65. Both original
profiles agree exactly. These added cases remain a distinct recovery corpus.
The historical implementation qualified 120 accepted files: seven with tensor
payloads and 113 vocabulary-only files, totaling 39,134,791 exact bytes. It also
replayed 64 original rejections and explicitly rejected 67 source-accepted
prepared-F32 cases as then-unimplemented functionality. The current F32 source
adds those 67 files to the required 187 accepted / 64 rejected main corpus.
These are current test requirements, not a new native passing result.

The original NumPy conversion accepts an unsqueezed 64-dimensional bias and
rejects a 65-dimensional bias. It accepts both 64- and 65-dimensional convolution
weights because the weight-only squeeze precedes NumPy materialization. The
source-conversion GGUF writer therefore serializes the retained dimensions with
checked rank, dimension-product and header-byte limits. The general native and
runtime GGUF writer keeps its four-dimensional admission limit. A converter file
matching the original does not imply that a native runtime admits that shape.

The recovery reference runs use distinct fresh Python cache prefixes with
bytecode writes disabled. They record 254 original Python source identities and
14 source-loaded original modules, verify that those source files are unchanged,
and leave the mirror's pre-existing caches untouched. The packed recovery
provenance also binds both original reports, interpreter and Torch images, the
capture/packing drivers, and every original input and accepted complete output.

The F16 operator test compares both exact retained working bytes and final
GGUF F32 bytes. Its corpus includes every F16 encoding, vector/tail lengths and
both native profiles. The portable finite profile still rejects unverified F16
NaNs before mutation. The existing F16 implementation and tests remain intact.

The prepared-F32 operator test compares 6,087 cases containing 582,837 values:
535,836 finite values, 17,585 infinities and 29,416 NaNs, including six empty
cases. It compares the exact captured working result and the final GGUF bytes.
Complete-conversion tests require all 187 accepted files, all 64 original
rejections, and the separate 12-case recovery corpus. Comparisons use exact
length and SHA-256 with no absolute/relative tolerance. Separate boundary checks
require all 67 prepared-F32 cases under `PortableFinite` to preserve a
caller-owned output prefix and retain the existing failed-publication guarantees.

The F32 implementation uses generated mathematical exp2 tables and separately
rounded binary32 arithmetic for the main path, with binary64 arithmetic and
compensated scaling for rare finite values. NaN payload quieting and sign changes
use explicit integer bits. It assumes nearest-even rounding, gradual underflow
and no compiler fast-math, reassociation or contraction. It does not change
floating-point controls or claim exception-status preservation. Current
qualification must check actual emitted IR, static imports, runtime numeric
canaries and the complete arithmetic corpus through the standalone native proof.

Historical scalar F32 exp, rounded F64 exp, and the F16 path's SLEEF arithmetic
failed exact F32 comparison and remain preserved as failed investigations. The
independent functional model for the selected arithmetic matched the complete
captured corpus, but its result does not replace compiled Rust verification.
A separately acquired oneMKL probe matched the corpus on the two measured hosts;
that retained result is external feasibility evidence. The current product uses
`crates/convert/src/mamba_f32/arithmetic.rs` and generated mathematical tables;
it does not load or link that probe or oneMKL.
No provider machine-code blob, loader, external math call or captured-input
answer table is part of the product. This evidence does not establish parity
for every possible F32 value, a different source provider or an untested target.

## Reproduce focused product checks

From the workspace root, after the normal locked dependency acquisition:

~~~console
cargo test -p llama-convert --offline --locked --lib mamba -- --nocapture
cargo test -p llama-convert --offline --locked --test mamba_conversion -- --nocapture --test-threads=1
cargo test -p llama-convert --release --offline --locked --lib mamba -- --nocapture
cargo test -p llama-convert --release --offline --locked --test mamba_conversion -- --nocapture --test-threads=1
~~~

Run these on each measured native target. The component qualification also
replays BERT and MPT complete-conversion fixtures because their config/vocabulary
paths share the merged implementation, and checks source formatting and lints.
`mamba-conversion-validation.json` records the actual accepted source/fixture
identities, toolchains, executed binaries, commands and results after those
checks complete. Preserve historical reports at their original source identities;
record the expanded source's results separately after the required checks run.
Broader architecture, backend, FFI and release gates remain separate.

## Recovery and attribution

This work began by recovering an interrupted, uncommitted Devbox implementation. Its exact
20 dirty/untracked files and ignored builtin vocabulary were preserved before
creating an isolated recovery worktree. The recovery receipt binds the original
base, full-index patch, all 21 file identities and unchanged protected inputs
before/after recovery. The protected original worktree and original captures
remain intact.

Retain `crates/convert/MAMBA_NOTICES.md`, the fixture MIT license and the existing
crate third-party notices. The SLEEF-derived Rust arithmetic retains the complete
Boost Software License 1.0 notice and source identities. The fixture manifest
lists every retained Mamba input/reference file and the builtin data asset.
