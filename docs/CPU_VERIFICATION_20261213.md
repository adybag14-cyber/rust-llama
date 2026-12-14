# CPU verification · 13 December 2026

**This is a partial Rust port, not a complete replacement.** The test
targets were x86-64 Windows MSVC and x86-64 GNU/Linux, using Rust 1.99.1.
No accelerator was used. Counts below are per host unless marked
otherwise, not sums across debug/release, position, cache or OS repeats.

[GNU math profiles](GNU_MATH_PROFILES.md) records the separate newer
provider replay and the remaining glibc 2.43 limitations. Exact GNU
counts below refer to the original glibc 2.35 comparison host.

## Source and ABI boundaries

The base is [f6d238c](https://github.com/adybag14-cyber/rust-llama/commit/f6d238cb8a8f462f9a93eeb6eb1086978b021758).
This work is independent of [draft PR #1](https://github.com/adybag14-cyber/rust-llama/pull/1)
at `24b3456aaf84a2bbcc23bda02a7b4d0d98402706`. Neither branch is
a superset. The draft has additional CUDA, GGML and C API work, including
source definitions for the six llama functions still missing here.
No draft code is implicitly included in the counts below.

At checkpoint `7371736`, 73 of 205 changed paths also changed in the draft
and have different blobs. Of these, 13 were add/add cases and an isolated
three-way text comparison of the other 60 found 200 overlapping regions
in 49 paths; 11 had no textual overlap. This is not a merge or proof of
semantic compatibility. Recheck with the two `git diff --name-only` lists
against the base and `git merge-file -p` using current/base/draft blobs. Review the 22 shared FFI paths and 14 shared runtime paths
together, keeping the old and new struct layouts distinct. The 12 shared
converter paths include independently added BERT, Gemma and Mamba modules;
compare whole-file oracles rather than selecting one directory wholesale.
The other 132 paths are not automatically safe to copy: graph loaders,
tokenizers and fixtures depend on their associated data structures.

The [frozen file ledger](../ledger/baseline-files.tsv) still describes
the supplied ZIP, SHA-256
`2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122`.
[The upstream comparison](UPSTREAM_20261213.md) pins two independent
official snapshots. The later one is [261cd49c](https://github.com/ggml-org/llama.cpp/commit/261cd49cda06bcecb74380acc9c6565a22fd0a79).
These are comparison inputs, not vendored C++ or a claim that every
upstream change is ported. The later snapshot supplies the MiniMind-3
converter. The CPU model code used for the earlier pin did not change
between those revisions.

* **25 of 172** named frozen architecture entries have executable slices.
  The 15 new upstream names include [Domyn Edge](DOMYN_EDGE.md), which
  has a separate working slice. The unknown sentinel is not a model.
  Mixtral uses Llama's registry entry; conversion-only variants do not
  increase this count.
* **24 text decoder entries** have native KV execution. There is also
  a separate BERT encoder. Mamba-1 has strict Rust recurrent execution,
  not a native C recurrent cache. See [model contracts](../crates/inference/README.md).
* **249 of 255** frozen C symbols are exported. With two post-freeze
  additions, two versioned entry points and four diagnostics the
  [export list](../crates/ffi/COVERAGE.md) totals 257. Both debug and
  release PE and ELF export sets were checked. Use the [versioned context
  pair](NATIVE_DECODERS.md#which-api) for the newer layout; resolving an
  unchanged name is not a proof that two headers are ABI-compatible.
* The operation dialect distinguishes shifted IDs, including the new
  `SIGMOID_BACK` and `SLEEP`. Backend discovery is not execution.
  The [release ledger](../release/gates.tsv) still has **20 open gates**,
  including full model and operator coverage, accelerated execution,
  multimodal support, tooling, protocol and distribution work.

## What was compared

The short oracle tables and generated test inputs live in this tree.
Reference executables, pretrained weights and build products do not.

| Check | Observation |
|---|---|
| [Gemma](GEMMA_CPU.md), [RoPE](ROPE_SCALING.md), [routed experts](MOE_CPU.md), [Domyn](DOMYN_EDGE.md), [additional transformers](TRANSFORMER_CPU.md) | 7 + 14 + 15 + 12 + 45 = **93 generated GGUFs**; 23,872 ordinary logits matched exactly per scalar profile. These are not 93 pretrained checkpoints. |
| [Native C decoding](NATIVE_DECODERS.md) | 251,584 compared words per build across 11 configurations. MSVC: all exact. GNU: 250,121 exact; the remaining 1,463 are confined to windowed KV shifts, maximum absolute error `2.146e-6`. Unsupported reference flash layouts are excluded, not counted as passes. |
| [Causal embeddings](CAUSAL_EMBEDDINGS.md) | 62,832 exact F32 words across eight layouts and three pooling modes, including shared prefixes. A separate loopback HTTP test checked all 24 returned Qwen2 words. |
| [CPU sampling](../crates/ffi/BACKEND_SAMPLING.md), [stream loads](../crates/ffi/FILE_STREAMS.md), [model writes](../crates/ffi/MODEL_SAVE.md), [timing API](../crates/ffi/PERFORMANCE.md) | Tests include transactional sampler state, borrowed streams after close, save after source removal, and timing-counter/reset behavior. These do not imply general callback, thread-pool or training support. |
| [Conversion](../crates/convert/README.md) | Complete length and SHA-256 matches on 198 generated outputs: Gemma 42, routed 36, Domyn 12, additional transformer 72, [InternLM2](INTERNLM2_CONVERT.md) 18 and [Mamba](MAMBA_CONVERT.md) 18. This includes vocabulary-only and fused controls, not 198 different model families. |
| [Tokenizer refresh](UPSTREAM_20261213.md#pre-tokenizer-coverage-at-the-refresh) | 24,000 split probes and 1,712 full tokenization cases. The separate real Domyn vocabulary has 115,272 tokens and 64 native tokenization checks; no Domyn pretrained weights were evaluated. |

The Windows release CLI ran `generate -m FILE -p ab -c 24 -n 5` on
the 45 new dense graph probes. It also ran on the 24 F32 and fused F32
conversions in the transformer manifest. This exercises normal loading,
tokenization and decoding, not just constructors.

The separate GNU/Linux release checks also exercised the installed
LP64 CBLAS provider (matrix strides and outer-product reduction), all
65,536 half encodings (NaNs by class) and a strided Q4_0 matrix-vector
product against the isolated frozen GGML library. For tokenizer tests, all 19 matching GGUF vocabulary
files under the refreshed `models` directory were first verified against
the frozen file ledger. The original BPE tests checked 1,499,449
vocabulary records, 5,096 token/piece/detokenization cases and the
99-profile GPT-2 replay. Nomic, Baichuan and Phi-3 added 346,112
records and 10,412 cases.

```sh
cargo test --release --offline --locked -p llama-vendor-remote --lib external_blas -- --ignored
LLAMA_REFERENCE_LIBRARY=/path/to/frozen/libggml-base.so cargo test --release --offline --locked -p llama-portable-gpu --test frozen_quant_oracle -- --ignored
LLAMA_TEST_BPE_VOCAB_DIR="$REFRESH/models" cargo test --release --offline --locked -p llama-tokenizer --tests -- --ignored --nocapture
```

## Real checkpoints

The existing ten-file [pretrained comparison](../.github/workflows/ci.yml)
was run separately from the small generated probes. The release tests for
inference and HTTP passed, as did the separate native BERT encoder test.
The seven GPT-2, Pythia, Mamba, Qwen2, SmolLM2, Stories15M and Qwen3
comparisons reported **17,974,721 bit-identical logits**. Stories260K
reported zero maximum absolute error over a further 62,976. The eight
generators checked 256 greedy token IDs. The two BERT encodings checked
26,112 values; the native encoder separately checked 28,032 and the BGE
HTTP test compared 23,479 numbers in 27 requests. Those three checks
reported zero maximum absolute error. This run excludes the separate
BLOOM-560M jobs; the official GPT-2 derivative and platform-specific
references are described in the [inference notes](../crates/inference/README.md).

The following **additional** checks start from published Safetensors
checkpoints. Each linked page specifies the revision, source files,
reference recipe, command and scope:

* [MiniMind-3](MINIMIND.md): three full outputs, 324,376,736 bytes,
  and 172,032 CLI logit/hidden-state words matched exactly.
* [BGE small en v1.5](BERT_CONVERT.md): 171,850,784 bytes across F16,
  Q8_0 and fused F16. All 4,608 raw CLI hidden-state values matched the
  corresponding C++ reference (MSVC debug, GNU release).
* [Mamba-130M](MAMBA_CONVERT.md): **not byte-identical**. Every one of
  259,427,584 bytes outside the decay tensors matched, but 5,978 of
  589,824 decay values differed by one F32 ULP. The prebuilt GGUF in the
  ten-file test and this end-to-end conversion are different checks.

For the last comparison the independent reference used its own F16
conversion and the Rust CLI used its Rust conversion. With IDs
`1,4,5,11,3,7,4,15` and fresh contexts for logits and raw embeddings,
there were 408,384 words (8 × (50,280 + 768)). MSVC matched 18,335
exactly with maximum absolute difference `8.39234e-5`; GNU matched
22,568 with maximum `5.14985e-5`. This is a short end-to-end observation,
not an assertion that all downstream drift originates in a particular
kernel, a newly chosen tolerance, or evidence of exact recurrent parity.

## Repeat the checks

Use clean checkouts, a writable temporary directory and the pinned
toolchain. Fetch reviewed dependencies once before using offline mode.
Do not point the upstream comparison at the Rust repository or a tree
containing build outputs. See [pin preparation](UPSTREAM_20261213.md)
for the two independent reference directories.

```sh
cargo fetch --locked
cargo fmt --all -- --check
cargo test --workspace --all-targets --offline --locked --no-fail-fast
cargo test --workspace --all-targets --release --offline --locked --no-fail-fast
cargo clippy --workspace --all-targets --offline --locked -- -D warnings
cargo run --release --offline --locked -p xtask -- audit
cargo run --release --offline --locked -p xtask -- fixtures
cargo run --release --offline --locked -p xtask -- upstream-diff "$REFERENCE" ledger/upstream-4a32c88f.tsv
cargo run --release --offline --locked -p xtask -- upstream-diff "$REFRESH" ledger/upstream-261cd49c.tsv
cargo run --release --offline --locked -p xtask -- release-check
```

The final command must still exit nonzero: 26 validated ledger rows do
not cancel the 20 open ones. `xtask fixtures` covers 1,089 files through
32 integrity manifests. A matching file digest is not a numeric test.
The model comparisons above require the respective explicit environment
variables and `--ignored`; the ordinary workspace command never implicitly
downloads a model.

At `7371736`, the integrated GNU debug and release runs each passed
806 tests (40 ignored, none filtered); MSVC release passed 798 (40
ignored, four filtered). The MSVC debug run before adding the opt-in
BGE CLI test passed 798 with 39 ignored. The BGE CLI test also passed
separately on both targets. These are local runs, not a claim about
the outcome of hosted CI. Formatting and strict Clippy also passed.

The Windows test host returned error 1314 (symlink privilege unavailable).
Only the following four filters were appended after `--` on that host.
The Linux runs use **no** filters. No OS privilege or test was changed to
bypass the restriction.

```text
--skip tests::handles_failures_and_swaps
--skip tests::subdirectory_enumeration_handles_and_swaps
--skip frozen_source_index_selection_and_overwrites
--skip optional_subdirectory_links_are_explicit_errors
```
