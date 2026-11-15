# Mamba-1 HF conversion: bounded Rust subset

## Scope and remaining implementation

The native converter implements the frozen `MambaForCausalLM` and
`MambaLMHeadModel` configuration, vocabulary, tensor mapping and ordered
transforms for local Safetensors input. An `A_log` tensor whose retained working
dtype is F16 uses maintained scalar Rust exponential arithmetic. Conversions
without an `A_log` transform, including vocabulary-only output, use the same
bounded planner and writer as the other implemented converter families.

**Prepared-F32 `A_log` conversion remains missing functionality.** This includes
F32 source tensors and supported non-F16 source dtypes that the frozen base
converter prepares as F32. The independent corpus has 67 source-accepted
complete conversions in that category. The current product rejects them before
writing the GGUF header or publishing a destination. These errors are not
original-converter rejections and are not counted as successful parity cases.
`--dry-run` validates the structural plan; it does not imply that this missing
numerical transform can execute.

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
| Missing F32 `A_log` | Reject before any caller-owned output mutation; `write_file` does not publish a destination. The default product does not substitute an approximate exponential. |
| Publication | The shared temporary-file writer completes, checks length, flushes and syncs before publishing. Other read, resource-limit and output errors remain bounded by the existing converter contract. |

The builtin asset is declared data at
`crates/convert/src/data/ggml-vocab-gpt-neox.gguf`: 1,771,431 bytes, SHA-256
`ae593a7f9b8bb174ed4f5019e41530463e4dac7aa06e42dee8aa650d2bdac53d`.
It contains tokenizer metadata, not model weights or implementation code. The
source-package policy admits this exact path and identity; it does not admit
arbitrary binaries under `src/data`.

## Independent acceptance corpus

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
| Implemented accepted complete files | 120 |
| Accepted files containing tensor payloads | 7 |
| Accepted vocabulary-only files | 113 |
| Exact bytes in those complete files | 39,134,791 |
| Original rejections replayed by the subset | 64 |
| Source-accepted prepared-F32 conversions retained as missing | 67 |
| F16 operator cases | 1,080 |
| F16 working values, including all 65,536 encodings | 236,579 |
| Frozen tensor-name queries | 738 |

A separate recovery capture adds 12 original-only requests per host: 11 accepted
complete files totaling 802,304 bytes and one original rejection. It covers
F16 ties, signed zeros, NaNs, infinities, numerically equal F32/BF16/F64 heads,
shape mismatch, and convolution weight/bias ranks 64 and 65. Both original
profiles agree exactly. These added cases do not change the historical
120 accepted / 64 rejected / 67 missing scope accounting above.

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

The F16 operator test compares both the exact retained working bytes and final
GGUF F32 bytes. Its corpus includes special values, payloads, vector/tail lengths
and native profiles. The portable finite profile rejects unverified F16 NaNs
before mutation. Complete conversion tests compare exact whole-file length and
SHA-256, with zero absolute/relative tolerance. Separate checks require all 67
missing prepared-F32 cases to preserve a caller-owned output prefix and require
failed file conversion to preserve an existing destination and remove only its owned staging file.

The original arithmetic capture also retains 6,087 prepared-F32 cases containing
582,837 values. Those observations are preserved for implementation work; their
presence is not evidence that the Rust product can execute them. Native scalar
F32 exp, F64 exp followed by rounding, and the F16 path's SLEEF FMA arithmetic all
failed exact F32 comparison in the preserved feasibility investigation. A
separately acquired oneMKL probe matched that corpus on the two measured hosts,
but it is external feasibility evidence only. No optional provider is implemented
or enabled by this change. Any later provider must explicitly declare its SDK,
ABI, image/dependency identities, numerical mode, thread/state effects and release
qualification, while retaining a vendor-free default library.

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
checks complete. Broader architecture, backend, FFI and release gates remain
separate.

## Recovery and attribution

This work continues an interrupted, uncommitted Devbox implementation. Its exact
20 dirty/untracked files and ignored builtin vocabulary were preserved before
creating an isolated recovery worktree. The recovery receipt binds the original
base, full-index patch, all 21 file identities and unchanged protected inputs
before/after recovery. The protected original worktree and original captures
remain intact.

Retain `crates/convert/MAMBA_NOTICES.md`, the fixture MIT license and the existing
crate third-party notices. The SLEEF-derived Rust arithmetic retains the complete
Boost Software License 1.0 notice and source identities. The fixture manifest
lists every retained Mamba input/reference file and the builtin data asset.
