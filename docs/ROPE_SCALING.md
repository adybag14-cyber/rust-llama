# T05: model-provided rotary scaling

The strict Rust GGUF path now executes unscaled, linear and YaRN rotation
for Llama, Qwen2, Qwen3, GPT-NeoX and Gemma 1/2/3. A factor is **not** a
request to grow a context; the caller's existing context and weight limits
still apply. There is no automatic extrapolation beyond the training limit.

* The modern factor wins over the legacy linear key. Zero means scale one.
  An explicit NONE mode disables full-context frequency scaling. Llama
  accepts a positive F32 divisor per rotary pair in `rope_freqs.weight` (as
  used for Llama 3 checkpoint conversion). Invalid rank, count, storage or
  non-finite/zero divisors are rejected.
* The model and context compute the training, full and window scales and
  compensate the kernel's separate YaRN magnitude adjustment in source
  arithmetic order. The original context defaults to the model's training
  context, not the caller's smaller sequence budget. Gemma 2 local layers
  use their training scale; Gemma 3 local layers use one. The native graph
  tests exercise both cases with window-crossing inputs.
* Rotations share one set of angles per token across Q and K heads, and
  across strict decoder layers with the same policy. Llama uses adjacent
  pairs; NeoX rotates two halves, leaving the GPT-NeoX suffix untouched.
  Effective policy and divisors feed the strict state fingerprint. A no-op
  plan preserves the pre-existing identity. The native cache keeps its
  distinct, source-compatible state format.
* The C API reports the model's training frequency scale (including NONE
  with a recorded factor), applies model defaults and rejects unsupported
  overrides instead of pretending to honour them. Scaled Llama pending
  KV shifts use signed angles and apply non-unit gain to other occupied
  rows during the same update. Other decoder families are not implicitly
  enabled for C execution.
* The checked profile requires positive finite gains and betas, an
  extension fraction in [0,1] (negative metadata requests the default),
  and base above one for an active ramp. LongRoPE, multi-axis/vision
  rotation, model-specific log multipliers, arbitrary per-layer settings
  and runtime frequency overrides are not claimed.

## Independent checks

Use `cargo test --offline --locked -p llama-inference --test rope_scaling -- --nocapture`
and `cargo test --offline --locked -p llama-ffi model_scale_getter`. The
[manifest](../fixtures/inference/rope/fixture-manifest.tsv) locks both
independent scalar profiles. Recreate the GGUFs from `scaled(case).bytes()`
in the test, then use the [Gemma reference build and capture protocol](GEMMA_CPU.md)
at [ggml-org/llama.cpp 4a32c88f](https://github.com/ggml-org/llama.cpp/tree/4a32c88fe947583bd873da67a441138944e690a8).
The relevant code is in `src/llama-model.cpp`, `src/llama-context.cpp`, `ggml/src/ggml.c`, `ggml/src/ggml-cpu/ops.cpp` and `src/llama-kv-cache.cpp`.
Inputs use width 16 (12 for Gemma), vocabulary 16, GQA, two or three layers,
and eight positions. The three GPT-NeoX rotary pairs occupy only six
channels of each eight-channel head. All local expected values come from
the external C++ CPU build. No reference code is linked or shipped.

For six additional Llama logits passes, before the fifth token add two to
the positions in [2,4) of sequence zero using `llama_memory_seq_add`. Before
the seventh, subtract one for positions >=4. Use absolute positions
0,1,2,3,6,7,7,8. Every token requests its own output; the transition tests
both positive and negative rotations and leaves other keys unshifted.

Windows x64 MSVC and Linux x64 GNU each matched 3,488/3,488 ordinary values
and 768/768 shift logits bit-for-bit on their own scalar profile. Separate
tests cover malformed metadata/vectors, cancellation-safe state identity,
legacy precedence, context limits and the C getter. The frozen Qwen3
corpus retains its original manifest: the formerly excluded scaled case now
replays the already recorded native reference, with 40 successful cases,
286,720 logits and 400 greedy tokens per profile. These tiny input checks do
not establish pretrained long-context quality or GPU parity.
