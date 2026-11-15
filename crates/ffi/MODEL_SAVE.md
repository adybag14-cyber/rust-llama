# Native model saving and the all-parameter filter

The library exports the frozen signatures of `llama_model_save_to_file` and
`llama_opt_param_filter_all`. The saver supports fully loaded dense Llama, BERT, Qwen2 and Qwen3
models already admitted by the C API. Its implementation is native Rust:
the loaded model owns the export metadata and tensor encodings, and the saver
streams those weights into a canonical GGUF file.

**The frozen BERT saver omits the token embedding tensor.** Its output therefore
cannot reload, including the real F16 BERT model in the independent corpus.
Rust preserves those exact source bytes. This export does not claim a usable
BERT checkpoint roundtrip. Vocabulary-only saves and nonempty UGM character maps
abort in the original; Rust reports a checked error without changing the destination.

## Canonical contents

The reference is the frozen `src/llama-model-saver.cpp`, with defaults resolved
from `llama-hparams.h`, `llama-model.cpp`, `llama-model-loader.cpp`,
`models/llama.cpp`, `models/bert.cpp`, `models/qwen2.cpp`, `models/qwen3.cpp`
and `llama-vocab.cpp`. Its source archive
SHA-256 is `2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122`.

The saver reconstructs ordered, typed metadata from resolved hyperparameters and
vocabulary state. It writes source default fields, scalar-collapsed per-layer
arrays, fixed-size arrays, resolved token scores/types and special tokens,
tokenizer flags and BPE merge ranks. The original missing-pooling default is
the unsigned representation of UNSPECIFIED. Duplicate/malformed BPE merges and
the source's C-string handling are retained. Arbitrary input metadata, custom
alignment, input GGUF version, file-type tags and chat-template metadata are not
copied into the result. The result uses canonical GGUF v3, little endian, and
32-byte tensor alignment.

Tensor order follows the frozen model and layer structs. An untied Llama begins
with token embedding, output norm and output projection. A tied Llama begins
with output norm followed by the shared token embedding. Optional loaded biases
and the single shared `rope_freqs.weight` tensor retain the source positions.
BERT writes its loaded type/position embeddings, embedding normalization,
classifier and layer tensors, with the source token-embedding omission above.
Qwen2 and Qwen3 retain the same tied-output distinction. Their layer tensors
follow the frozen struct order: attention norm, Qwen3 query/key norms, separate
query/key/value projections, attention output projection, fused QKV projection,
optional attention biases, then feed-forward norm and gate/down/up projections.
A Qwen2 output bias follows its output projection. Trailing unit dimensions use
GGML's canonical rank.

F32 matrices and vectors serialize their exact owned floating-point bits. Packed
F16, BF16 and admitted quantized matrices serialize their owned encoded bytes.
The scalar runtime converts some vectors to F32 during loading, so the model
additionally retains the original non-F32 normalization/bias encodings and optional
RoPE data. It never rereads a pathname at save time. This also supports models
loaded from an anonymous FILE stream or explicitly listed GGUF shards after the
caller closes/removes those sources. Saving writes base model weights; context
LoRA/control-vector state is not folded into the model.

## Ownership, limits and publication

The additional retained vector encodings have a combined **32 MiB** limit,
checked before their payload reads. Matrix weights remain in their runtime
owners rather than being duplicated for export. Layout and metadata use the
bounded GGUF writer. Saving uses a 16 KiB conversion buffer for F32 values and
a 64 KiB output buffer; it does not allocate a complete output file in memory.

All metadata/layout/payload lengths are checked before destination side effects.
The saver writes a unique, exclusively created temporary file in the destination
directory, flushes and syncs it, verifies its length, then replaces the named
destination. A failed save removes its staging file and preserves a prior
destination. An existing regular destination must be writable, and its
permissions are preserved. The loaded model remains usable when the destination
is its own source path or a hard-link alias because every payload is owned.

Atomic publication replaces a directory entry rather than updating an existing
inode in place. Hard-link identity, owner/group and timestamps are not preserved.
Symlinks, devices and directories are rejected as destinations. The source uses
direct file writing and does not promise these atomic-failure semantics.
Windows paths use UTF-8; Unix paths retain native byte spelling. The ABI is void;
the Rust diagnostic extension `llama_rust_last_error` reports checked failures.

Saving does not expand model-loading admission. In particular:

- Vocabulary-only loading remains supported, but saving it is a checked error.
  Both original builds abort in `llama_hparams::n_expert_used` for the seven
  captured vocabulary families.
- A nonempty UGM precompiled character map is a checked error. The original
  saver aborts in its unsupported `vector<char>` metadata setter.
- Active per-tensor backend precision policies are rejected: the scalar model
  does not own the original backend's pointer-ordered precision map. Inactive
  or unmatched policy entries do not create exported tensor extras.
- Only resolved none/linear RoPE metadata for admitted dense Llama, BERT,
  Qwen2 and Qwen3 models is covered. Other architectures, training state, external foreign GGUF C
  objects and unowned backend tensor storage are outside this saver.

## Independent evidence and regression checks

`fixtures/ffi/model-save/manifest.json` records 22 small structural cases,
each captured with the original MSVC and GNU libraries. All complete expected
files are identical across the two original platforms. A further three real
pretrained models are recorded by input/output hashes and external capture
paths: stories260K, stories15M Q4_0 and BGE-small F16 BERT. The original broad
24-case capture remains unchanged; the added equivalent-vector-rank case
independently reproduces the existing F16-vector expected bytes.

The corpus covers tied/untied and biased Llama; optional BERT tensors and
classifiers; F16/BF16 vectors and matrices; packed Q4_0 weights; canonicalization
from reordered GGUF v2 input with custom alignment; resolved defaults;
SPM, BPE, WPM, UGM without character maps, RWKV, TEST, PLAMO and NONE vocabulary;
optional RoPE; first saves and supported second saves. Two source cases are
not idempotent: missing token types and duplicate/malformed BPE merge ranks
change after the first reload. Their separate second-save files are preserved,
not replaced with first-save expectations.

The Rust tests replay entire files and verify fixture hashes, source-file
removal, closed FILE streams, removed explicit shards, same-path and hard-link
saving, unchanged live/reloaded Llama logits, the pre-read retention bound,
destination preservation and staging cleanup. Destination-failure captures
independently exercise missing parents, directories and read-only files on
both original libraries and Rust. `rejections.json` preserves the source
vocabulary-only and UGM abort observations; `destination-failures.json`
preserves the failure reports.

The external capture/replay workspace is
`C:\Users\adyba\rust-llama-reference\continue-20261114b\model-save`.
Its C++ oracle includes the frozen headers and dynamically calls either the
original or a caller-supplied Rust library. No C++/Python implementation is
maintained in this Rust repository. Replaying against a new DLL or ELF library
uses the unchanged original outputs and a fresh destination directory:

```text
python -B replay_guarded.py --profile msvc --library <absolute DLL path> --out <fresh Windows directory>
python -B replay_guarded.py --profile gnu --library <absolute Linux .so path> --out <fresh Windows directory>
```

The GNU command invokes the retained Ubuntu oracle through WSL. It accepts
debug or release libraries without recapturing or rewriting expectations.
The guarded wrapper pins the tested Rust library, both original clients and
libraries, every input and expected first/second output, the authoritative ZIP
and both complete 4,082-file source trees before and after execution. Supply
`--expected-library-sha256` to require a previously recorded build identity.
The underlying `replay.py` remains unchanged.

## Validation on 2026-11-14

All 24 native complete-file replay cases passed against each of the MSVC debug,
MSVC release, GNU debug and GNU release Rust libraries. Every supported second
save also matched the unchanged original bytes and every filter call returned
the original true value. The seven focused Rust tests passed in all four
profiles. The complete FFI debug suites passed 81 tests on MSVC and 79 on GNU,
with the existing external pretrained encoder test ignored in each suite.
The separate native saver replay did include the pinned real BERT model.
Strict `cargo clippy -p llama-ffi --all-targets -- -D warnings` passed on both
platforms, and `cargo fmt -p llama-ffi --check` passed.

The final external receipts are `validation-final/report.json`,
`replay-{msvc,gnu}-{debug,release}-final/report.json` and their
`summary.json` files. The broad original capture manifest remains SHA-256
`e5fc40a4a987670efef25f47895fd4d8230073ae1e8e4d383ebb97e1bef96d54`.
The fixture integrity manifest covers all 45 added fixture files and their
1,512,105 bytes without changing original captures or line endings.

## Qwen canonical saving on 2026-11-15

The additional corpus at `fixtures/ffi/qwen-model-save/reference.json` contains
all 64 admitted unique models from the independent Qwen native C corpus and
four pooling-default controls. It covers tied and untied outputs, separate and
fused QKV, every partial bias combination, fused biases, Qwen2 output bias,
independent Qwen3 head widths, F16/BF16 and packed quantized matrices, inactive
low-precision partial biases, split files and nondefault RoPE base.

The frozen enum loader resolves an omitted pooling key to UNSPECIFIED. Its
saver emits that value as UINT32_MAX, so the Qwen causal loaders accept this
sentinel in addition to absent and explicit UINT32 zero. The four added original
controls exercise explicit zero and UINT32_MAX for each architecture. Incorrect
GGUF types and actual nonzero pooling modes remain rejected. This narrow
admission change allows the source's own canonical outputs to reload.

The original MSVC and GNU libraries each saved, reloaded and saved all 68 models.
Their complete first and second files match across platforms: 24,610,016 bytes
for each save pass per platform. The first and second expectations remain
separate. `expected.bin` deduplicates identical complete files by checked bytes;
`control-inputs.bin` stores the four derived inputs. Existing independently
hashed Qwen input slices are reused. The fixture integrity manifest is
`docs/qwen-model-save-fixture-manifest.tsv`.

The source archive and all 4,082 source files in each reference tree were checked
before and after capture. The mirror also contains ten pre-existing Python
bytecode cache files; their exact paths, sizes and hashes are separately pinned.
The C caller does not import or execute those cache files. The original-v1
preflight failure remains preserved; original-v2 is the accepted capture.

The external workspace is
`C:/Users/adyba/rust-llama-reference/qwen-save-20261115`.
`qwen-save-reference-v2.py` SHA-256
`308e63e81669efde7fe4fd851089f975e1aa8e3e7871080067b6b832c3d4d8bc`
uses the unchanged qualified C caller. The accepted capture report is
`original-v2/report.json`, SHA-256
`a117088f9b2ac08e91627a35799ec31bea71adc45bc2fb4fc377d04ce19b7e4d`.
The external validation driver runs the Rust debug and release libraries on
both hosts against these existing bytes, without recapturing expectations.

Rust qualification passed on Windows MSVC and Linux GNU, with debug and release
builds on each host. Formatting and Clippy with warnings denied passed on both
hosts. The measured ordinary test and native replay counts are:

| Host | Build | FFI tests passed | Qwen inference tests passed | Native save/reload cases |
| --- | --- | ---: | ---: | ---: |
| MSVC | debug | 104 | 8 | 68 |
| MSVC | release | 104 | 8 | 68 |
| GNU | debug | 102 | 8 | 68 |
| GNU | release | 102 | 8 | 68 |

Each run retained two ignored FFI tests and one ignored inference test. The four
native libraries completed 272 first saves, 272 reloads and 272 second saves,
matching every original file byte: 196,880,128 compared saved bytes. Rust tests
also passed source removal, closed FILE streams, removed explicit shards,
same-path and hard-link replacement, unchanged live/reloaded logit bits, typed
pooling rejection and destination failure cleanup.

The accepted external qualifier is `validation-v1/report.json`. Committed
receipts at `evidence/2026-11-15/qwen-model-save` include the original failed
preflight, accepted original captures, complete native replay reports and raw
test logs. Its `manifest.json` (SHA-256
`35a82e30bf5f411c2ac22bd3f4b2082f6604a2be98cdc2eda40dfa5b0eee245e`)
binds 1,319 copied data members, all four actual library identities and the
qualified source/driver manifest. The reviewed packager rechecked all input,
output, helper and library identities before publishing the completed evidence.

These fixtures are small structural models; they do not qualify larger
pretrained Qwen checkpoints through the C API. The existing 2 GiB decoded C
weight limit and 32 MiB retained-vector limit remain unchanged. This extension
adds no native exports.

## `llama_opt_param_filter_all`

The frozen `src/llama-context.cpp` implementation ignores both arguments and
returns true. The Rust export implements that entire function with the exact
boolean/pointer ABI and does not inspect tensor or userdata memory. Independent
original MSVC/GNU calls cover null/null, null/live, live/null and live/live
arguments. The Rust test also checks that neither live argument changes.

This helper does not initialize training or an optimizer. `llama_opt_init`
and `llama_opt_epoch` remain unimplemented and unexported.
