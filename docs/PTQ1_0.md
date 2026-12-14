# PTQ1_0 on the scalar CPU path

This is the [dc93509 ternary addition](https://github.com/ggml-org/llama.cpp/commit/dc93509)
checked at [2b4e7f6](https://github.com/ggml-org/llama.cpp/tree/2b4e7f64687f56f8e25d5f89fd2be50ba7f32c5a).
All deployed code is Rust. It is an **addition** to the frozen ZIP, not a
change in the historical 36-type inventory.

## Use

```sh
cargo run --release --locked --offline -p llama-model-quant --bin llama-quantize -- \
  INPUT.gguf NEW.gguf PTQ1_0 1
```

The default planner can use higher precision for embeddings or output and
fall back to Q4_0 for incompatible widths. Use `--pure` before the input
to request the normal pure-type policy. `--output-tensor-type PTQ1_0` and
`--token-embedding-type PTQ1_0` set individual overrides. As with all
low-bit conversions, validate quality on the intended workload; bit-exact
agreement does not imply good text generation.

* GGML **tensor** ID and llama **file** type ID are both 143. The separate
  low-level `GGML_FTYPE_MOSTLY_PTQ1_0` integer 129 is neither of these.
* `DType::supported()` and `FileType::supported()` include the supplement.
  Each `ALL` constant remains its frozen reference list so that independent
  source-coverage checks keep their original denominator.
* A 128-scalar block occupies 28 bytes. The first 16 and next 8 bytes
  carry five trits per byte in separate stripes. Two bytes carry four
  trits each. Bytes 26–27 hold the maximum absolute value as binary16.
  Quantization normalizes by the unrounded F32 maximum. Importance
  weights are not used by this format.
* A packed dot uses **four Q8_0** activation blocks, not Q8_K. Each group
  of 32 signed products is accumulated as an integer. Apply each Q8_0
  scale, sum the four F32 contributions, then apply the shared weight
  scale. Moving it inside the group loop changes the low bits.
* The C entry points retain the frozen struct layout and default sentinel
  44. The optional output and token types also accept 143. Do **not** pass
  the newer, larger by-value quantization struct to the frozen ABI. The
  current upstream quantization-search and statistics options are not
  implemented by this addition. Model descriptions recognize PTQ1_0;
  the [unversioned C name helper](../crates/ffi/ENUMS.md#later-file-types)
  retains the frozen unknown string for both 143 and 1167.

## Independent checks

```sh
cargo test --locked --offline -p llama-model-quant --test ptq1
cargo test --locked --offline --release -p llama-model-quant --test ptq1
```

For the [CPU receipts](../fixtures/gguf/ptq1/cpu.tsv), build the official
CPU libraries as described in the [pin report](UPSTREAM_20261214.md).
A separate process used `ggml_cpu_init`, the `GGML_TYPE_PTQ1_0` entries in
`ggml_get_type_traits` and `ggml_get_type_traits_cpu`, and the Q8_0
reference encoder. It compared the PTQ reference encoder with
`ggml_quantize_chunk` (one row-weight vector filled with 1.25), checked
`ggml_validate_row_data`, decoded each row and called the CPU vector dot
with `nrc=1`. The two original builds returned identical arrays. Nothing
from the Rust encoder was used to create the expected bytes.

The [test](../crates/model-quant/tests/ptq1.rs) contains the exact
input formulas and hashes complete little-endian arrays, not sampled
values. There are 16 rows at each of 1, 2, 3, 7 and 32 blocks, and one
raw-code sweep (receipt 0) covering every byte value at every trit
position. In total: 124,928 decoded F32 values and 336 dot products.
Inputs include zero rows, signs and ties around ±0.5, binary16
subnormal and maximum scales, and tail-only patterns.

The same test invokes the actual `llama-quantize` binary on the pre-existing
[aligned F32 fixture](../crates/model-quant/tests/fixtures/inputs/694867b88f5718d56508c8a255a2a342d72688913010f4ab943e8ea511135390.gguf).
The comparison is against complete files written independently by
`llama_model_quantize` at the supplemental revision, with `nthread=1`
and default, pure, or two explicit overrides. No C compiler, original
library, model download or network access is required to run those tests.

These checks establish scalar behavior only, not SIMD, accelerators,
all models or a full ABI.

## Pretrained and file-level comparison (opt-in)

[Model receipts](../fixtures/gguf/ptq1/models.tsv) name each external input,
its SHA-256, quantization policy, complete output byte count and SHA-256,
number of actual PTQ1_0 tensors and, when exercised, the full logit digest
for each tested x86-64 CPU math profile. Source models are **not** bundled;
see [preparation](../fixtures/pretrained-preparation/README.md) and
[public inference inputs](../fixtures/inference/README.md). Use the exact
filenames and hashes from the receipt. Build dependencies must be cached.

```sh
LLAMA_RUST_PTQ_MODELS=/path/to/inputs \
  cargo test --release --locked --offline -j1 -p llama-ffi --test ptq_models -- --ignored
```

At `2b4e7f6` the original C API independently wrote seven GGUF files
(180,149,216 bytes combined) on Windows MSVC and Linux GNU. Pythia 14M
covers default, pure and explicit input/output overrides. The other
inputs cover GPT-2, BGE Small, SmolLM2 135M requantization from Q4_K_M
and the no-PTQ fallback on Stories260K. **Only six outputs contain
PTQ1_0 tensors.** The two non-default Pythia policies produce the same
bytes here. The separately loaded C-consumer BGE check covers the complete file;
the Rust API additionally checks the original encoder's embeddings.

The original one-thread CPU decoder read each of the other six outputs
and decoded token IDs `1 4 5 11 3 7 4 15` in groups of 3, 3 and 2 from
position 0, selecting all rows. Context, batch and microbatch limits were
512, K/V were F32, pooling and flash attention were off. SHA-256 covers
all little-endian F32 logits in order, 2,006,664 values across the six
runs. The Rust test checks the input hash before re-encoding and compares
every output against the appropriate original capture, **not** another
Rust run. Both the portable Rust API and a separate C consumer loading
the Rust release DLL/shared object matched those captures on the tested
hosts. Different platform math libraries can yield different logit bits;
a different libc or target is not certified by this comparison.

## Encoder and [byte-order](GGUF_ENDIAN.md) checks

The same opt-in test also compares the BGE Small result with **all 3,072
unpooled F32 components** emitted by `llama_encode` in the original CPU
library (token IDs `101 1996 3007 1997 2605 2003 3000 102`, one batch,
noncausal attention, 384 features, otherwise the same thread, cache and
context options). Both profile-specific hashes in the test are SHA-256 of
eight consecutive little-endian F32 rows from `llama_get_embeddings_ith`.
On both hosts, the current API's deprecated `llama_decode` fallback to
the encoder produced the identical capture. This does not qualify a
separate Rust C encoder entry point.

Four independently byte-swapped model files are checked via the new Rust
GGUF conversion path. The two Pythia policies (default, pure), SmolLM2
and BGE Small match gguf-py byte for byte. With the big-endian inputs
the CPU API matches the same **1,198,080 decoder logits** and **3,072
encoder components** as before the byte swap.
