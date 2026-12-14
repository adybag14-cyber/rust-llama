# Qwen2-VL and Qwen3-VL language backbones

This is an executable CPU slice for `qwen2vl`, `qwen3vl` and
`qwen3vlmoe`. It handles text and **already projected** rows. It does
not process an image or video, run a vision tower, locate visual tokens
in a chat template, or implement an image server. The strict Rust context
supports these models; the separate native C scheduler does not.

## What runs

- The validated dense Qwen2, dense Qwen3, or Qwen3 MoE projections and
  FFNs form the language graph. Qwen3 MoE can now also use a query
  projection wider than its residual stream. Qwen3-VL-MoE requires
  an explicit uniform expert width and unit routing scale in this slice.
- Text position `p` expands to `[p,p,p,0]`. Multi-axis RoPE selects a
  position per frequency pair, not a new frequency sequence per section.
  Qwen2 uses contiguous sections. Qwen3 interleaves them: at pair `i`
  use axis `i % 3` while `i / 3 < sections[i % 3]` and axis 3 otherwise.
  Thus even a trailing section size of zero can select axis 3. For
  example, `[24,20,20,0]` uses axes 3, 3, 0 at pairs 61, 62 and 63.
- Call `Context::decode_projected_batch` with `Input::Embedding` rows,
  a `[time, y, x, z]` position per row and a cancellation callback.
  Each row contains the base embedding followed by one full-width
  residual per initial DeepStack layer, in order. Query the total via
  `QwenVlModel::projected_width()`. The residuals are borrowed, added
  after their corresponding FFNs, and never used as token IDs.
  Use ordinary `decode_batch` before or after the projected segment.
- Time must equal each row's sequential absolute cache position. All
  coordinates must be in context. Equal-time image patches, custom
  attention masks, alternate section order and mixed-type rows in a
  single call are outside this slice. Malformed rows or cancellation
  commit no cache changes. State identity includes sections, DeepStack
  depth and backbone fingerprint. A scalar external embedding without
  coordinates is rejected rather than silently treated as text.

## Reproduction

Run the small differential tests without model downloads:

```text
cargo test --offline --locked -p llama-inference --test qwen_vl
```

For the optional whole-checkpoint probes, place the following GGUFs in
the same directory. The probe verifies each exact byte length and SHA-256
before checking its host-specific reference.

| Public checkpoint | Revision | File |
| --- | --- | --- |
| [ggml-org/Qwen2-VL-2B-Instruct-GGUF](https://huggingface.co/ggml-org/Qwen2-VL-2B-Instruct-GGUF/tree/bb307c036e8a1ed7b663bbd0c35b41c4c9294cfd) | `bb307c03` | `Qwen2-VL-2B-Instruct-Q4_K_M.gguf` |
| [Qwen/Qwen3-VL-2B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/tree/52d6c8ffea26cc873ac5ad116f8631268d7eb503) | `52d6c8ff` | `Qwen3VL-2B-Instruct-Q4_K_M.gguf` |

```text
cargo run --release --locked --offline -p llama-inference --example verify_qwen_vl_models -- MODEL_DIRECTORY
rust-llama generate -m Qwen3VL-2B-Instruct-Q4_K_M.gguf -c 512 --max-weight-mib 12288 -p "def fibonacci(n):" -n 5
```

The CLI accepts text, not pictures. The explicit budget is for logical
F32-equivalent weights; packed storage is maintained. The tests and
example do not download or redistribute any model files.

## Independent reference protocol

The [receipts](../fixtures/inference/qwen-vl/) were captured from the
original [pinned C++ source](https://github.com/ggml-org/llama.cpp/tree/2b4e7f64687f56f8e25d5f89fd2be50ba7f32c5a),
not from the Rust model. Scalar x86-64 CPU profiles: Windows MSVC and
Linux GNU with glibc 2.35, 2.39 and 2.43. The latter two use their own
dynamic loaders. Disable native ISA extensions, GPU, flash attention,
offload, and extra buffer types. Use one thread, F32 K/V, non-unified
cache and context, batch and microbatch limits of 512. Reset the context
between prompts. For hidden states repeat with embeddings enabled and
pooling disabled. Record every selected row as little-endian F32 words.

1. Text: submit IDs `1,4,5,11,3,7,4,15`, selecting all eight logits
   and all eight hidden rows. The small tests stop here. On the trained
   models append the logits of four further greedy steps. In a fresh
   context, tokenize `def fibonacci(n):` with special tokens enabled
   (`750,75698,1445,1648`), append the four prompt rows and the logits
   of another four greedy steps. The fixed-ID Qwen2 continuation differs
   between the MSVC and GNU references; it is checked per host.
2. Projected: supply eight complete synthetic embedding rows using
   `((23*j + 11*i + 17) % 41 - 20) / 64` at row `j`, channel `i`,
   including residual channels. Use positions `[j,j%3,j%2,0]`. The C
   input stores the four position axes consecutively; the Rust caller
   supplies one array per row. Record all logits, then all hidden rows.
   These deterministic inputs test the projection boundary, not image
   understanding.
3. Seventeen generated models span F32, F16 and Q8_0 weights, split
   and fused QKV, optional biases, GQA, tied/untied output, wider
   queries, sparse routing and zero to three residuals. Text plus
   projected runs cover 4,352 logits and 11,008 hidden values per
   profile. Batch and single-step decoding, state bytes, truncation,
   cancellation, invalid metadata, width and coordinate errors are
   checked separately. The two actual dense checkpoints add 8,508,416
   logits and 57,344 hidden values per profile. No trained MoE claim.

### Deliberate frozen-source difference

The frozen `src/models/qwen2vl.cpp` reads rotary sections but omits
`attention.layer_norm_rms_epsilon`. The upstream pin reads that field.
For each of the five small Qwen2-VL files, replacing **only** the GGUF
epsilon with zero for the newer C++ library reproduced the frozen
library's text and projected rows bit-for-bit on MSVC and GNU 2.35.
The Rust implementation requires a positive RMS epsilon and follows the
corrected upstream behavior, not the omission. All twelve Qwen3-VL
and routed fixtures also matched the unmodified frozen library for
both types of input on the four tested profiles.
