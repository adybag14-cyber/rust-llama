# Native CPU decoder coverage and the versioned context ABI

The native Rust cache scheduler now binds 33 text-decoder registry
entries. These are the dense and routed Llama variants (one registry
entry), Qwen 1/2/3, Qwen2-MoE, Qwen3-MoE, Gemma 1/2/3, GPT-2, GPT-NeoX,
BLOOM, Domyn Edge, Phi-2/3, StarCoder2, StableLM, InternLM2, EXAONE,
PLaMo, SmolLM3, OLMo, OLMo2, Baichuan and the [additional nine
families](SCALED_DECODERS.md) with separate native, conversion and ABI
captures. The sweep below predates those nine. BERT continues to use its
separate encoder. Mamba-1 uses a recurrent Rust executor, **not** the
dense native KV API. Registry names are not a guarantee that arbitrary
checkpoints or every upstream variant run.

## Which API?

* `Context` remains the strict Rust interface, including its checkpoint
  and logical context-limit semantics. It uses the pinned upstream model
  interpretation. It does not use the native flash path.
* `NativeContext::new`, `new_with_cache_types` and `new_with_execution`
  retain the archive's CPU precision policy. For the later model and
  kernel behaviour, construct `NativeContext::new_with_profile` with
  `NativeProfile::Upstream4a32c88f`. The precision policy is immutable
  and survives transaction staging, cancellation and graph reuse.
* The unprefixed C ABI is for the frozen header. For the [pinned
  header](https://github.com/ggml-org/llama.cpp/blob/4a32c88fe947583bd873da67a441138944e690a8/include/llama.h)
  use the following **pair** instead of the two corresponding unprefixed
  functions. Each has the exact return and argument types of its
  counterpart in that revision:

  | Pinned prototype | Rust library symbol to resolve |
  |---|---|
  | `llama_context_default_params` | `llama_rust_4a32c88f_context_default_params` |
  | `llama_init_from_model` | `llama_rust_4a32c88f_init_from_model` |

  These are Rust extensions, not two more original symbols. The removed
  `defrag_thold` field became padding on the tested x86-64 targets.
  Do not pass a newer struct to the old symbol or rely on coincidentally
  identical widths. The two Rust `repr(C)` layouts explicitly convert
  all fields; no padding is reinterpreted. The tested common calls below
  are not proof of ABI compatibility for other types or other revisions.

## What changes

The [layer bindings](../crates/model-runtime/src/context/native_model.rs)
dispatch to the same validated projection, normalization, FFN, router and
output methods as the strict executor. The scheduler retains its own
physical cell placement, interleaved sequence logic and graph scratch
budget. Hidden, query and cache widths need not coincide. Domyn Edge
pads a row to the largest active KV layer; attention and shifts address
only the actual layer's channels. Position masks follow local window,
ALiBi and soft-cap policies. GPT-2 positions, BLOOM input LayerNorm and
Gemma's token-only multiplier precede the layer loop. The model loader
retains both Phi-3 frequency tensors: native attention chooses using the
rounded per-sequence cache length, not the load request or total cache
size. Two contexts can share the model and choose different plans.

The frozen source defines four YaRN override keys but does not generally
load them. The later model loader does, and its OLMo2 legacy gain rule
also differs. The Rust rope planner retains a second set of coefficients
only when required. Identity frequency tensors are preserved for GGUF
saving without changing the semantic strict checkpoint fingerprint.

The [updated scalar flash kernel](https://github.com/ggml-org/llama.cpp/blob/4a32c88fe947583bd873da67a441138944e690a8/ggml/src/ggml-cpu/ops.cpp#L9145-L9159)
accumulates the online value numerator in **F32** even for F16 V.
The archive rounded this buffer to F16 at each rescale and multiply-add.
Changing the storage type or relaxing the assertion is not a fix: the
earlier policy differed by up to 0.026923 in the newer F16 corpus. The
Rust kernel now bounds, allocates and evaluates the appropriate scratch
type. This does not turn F16 cache entries or Q/K casts into F32.

## Independent reproduction

```console
cargo test --offline --locked -p llama-inference --test gemma --test moe --test domynedge --test transformer --test rope_scaling --test bloom
cargo test --offline --locked -p llama-ffi --lib model_save
```

Repeat with `--release`. The [test builder](../crates/inference/tests/support/tiny.rs)
uses the same 93 synthetic files whose inputs, seeds and individual
reference rows are described in [Gemma](GEMMA_CPU.md),
[MoE](MOE_CPU.md), [Domyn Edge](DOMYN_EDGE.md),
[twelve dense decoders](TRANSFORMER_CPU.md) and [rotary](ROPE_SCALING.md).
It additionally checks native-vs-strict outputs, cancellation, architecture
name, serialized state, split/resumed continuation and both numerical
dialects using the [profile digests](../fixtures/inference/native-decoders/).
BLOOM also compares grouped-query output on its own corpus.

For a fresh independent capture, use the scalar x86-64 MSVC and GNU
reference builds documented in those pages. Use the archived source ZIP
(SHA-256 `2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122`)
and [the later source](https://github.com/ggml-org/llama.cpp/tree/4a32c88fe947583bd873da67a441138944e690a8)
separately. Compile a caller against each matching header. No original
library is linked into the Rust product.

1. Set model GPU layers to zero, extra buffer types off, load mode NONE.
   Set context, batch and microbatch lengths to 512, one thread for both
   generation and prefill, no pooling. Start once with embeddings off
   for logits and again with embeddings on for embedding rows.
2. Use the extended-batch API: clear, add each token on sequence 0, set
   position and request each output. Call `llama_process` in decode mode;
   read each channel with the indexed output getter, using vocabulary or
   output embedding width. Tokens: `1 4 5 11 3 7 4 15`. Positions 0–7.
3. For `gnu.tsv` and `msvc.tsv`, process chunks of 3, 3 and 2. SHA-256
   covers little-endian IEEE binary32 words: all logit rows first, then
   all embedding rows, no padding or separators. F16 or F32 means both
   key and value storage. Only a `flash` column enables flash.
4. A dash denotes an incompatible **reference**, not a passing value.
   The archive predates the 12 Domyn Edge cases and cannot load the
   `qwen-half` layout. The newer flash implementation asserts a
   16-byte Q stride; the six-wide local head in `domynedge-nonpow2`
   fails this requirement and is checked on the nonflash path only.
5. The independent [external ABI sweep](../fixtures/inference/native-decoders/abi-checks.tsv)
   also tested debug and release DLLs / shared objects. Mode `u` uses
   the updated API, `b` nonflash F32, `h` F16 storage, `f` flash, final
   digit = chunk size. Mode `us1` uses F32 nonflash: before token 4 add
   2 to positions [2,4), before token 6 subtract 1 from [4,end); set
   new token positions to 6,7,7,8 respectively. SHA columns hash complete
   LF-normalized capture logs: the file name relative to its corpus
   root, a TAB, `meta` or `logits:N`/`emb:N`, a TAB, then either RoPE type,
   window, training frequency scale (9 significant digits), description
   or space-separated 8-digit lowercase hexadecimal binary32 words.
   File groups: gemma, moe, domynedge, transformer, rope; sort names
   inside each group. Archived Rust logs also include the extra admitted
   `qwen-half` file, so a raw file hash difference is not necessarily a
   word mismatch. Statistics compare the common loadable rows only.
6. The separate C constructor test takes model-save variant 15 (Q8_0,
   width 32), uses the same eight tokens one at a time with F16 flash,
   and hashes all 4,096 logit words. Both reference compilers agree on
   distinct hashes for the two versions.

## Results and remaining limits

Per debug/release build and per OS, the pinned C caller matched all
23,872 ordinary F32 values at chunk sizes 1 and 3, all 23,872 F16
nonflash values at size 3, and all 23,616 aligned flash values at each
of four settings. The archive matched all 20,544 values in each of its
three settings. All comparable metadata rows matched. In the additional
shift stress case, MSVC matched all 23,872 words; GNU matched 22,409
bitwise, with maximum absolute error `2.146e-6` on 17 windowed models.
This is inside the existing absolute tolerance of `3e-5`; **GNU shifted
SWA is not bit-exact**. The 11 settings total 251,584 comparisons per
build, not 251,584 distinct input examples.

The native cache retains full physical history and masks out-of-window
positions. This is not the compact dual-cache SWA allocation or its
external state format. Only Rust round trips with matching model,
profile and layout are claimed for these new families; the native
unversioned format cannot validate all of those properties. Do not
exchange state across profiles. The decoder path does not add recurrent
C memory, multimodal projectors, GPU/NUMA execution, external graph
callbacks, arbitrary MoE routing policies or full thread-pool integration.
Small generated inputs qualify the tested graph branches, not complete
family coverage, production quality or accelerator performance.
