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
  implemented by this addition.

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
