# Checked CPU projections

This change optimizes the native Rust scalar-profile products without ISA
intrinsics, unsafe code, a backend change or new threads. It does **not**
make the CLI an optimized GPU or high-throughput inference server.

For K superblocks the decoder now works on fixed-width groups and separates
unpacking from scaling. The eight lane totals, separate minimum correction,
half conversions, per-block rounding and final addition order are the same
as in the generic CPU implementation. A group can safely sum four products
of magnitude at most `32 × 128` in a signed 16-bit temporary before applying
its scale in 32 bits. Q2_K uses 16 products of at most `3 × 128`.
Q4/Q5 and Q8 legacy block layouts use fixed-width pairs of half-blocks.
The floating paths read weights in place instead of allocating and
decoding a vector for each row. The BF16 input is still rounded once.
Only F8_E4M3 uses a binary32 accumulator; other floating dots multiply in
binary32 and accumulate sequentially in binary64.

## Independent long-row oracle

[The fixture](../fixtures/inference/projection/rows.bin) is 114,688 bytes,
SHA-256 `a1b2cd48f56ddeddbea940ddb9bab496ad07159de5b12ed0a42841341c69c7d5`.
It holds 28,672 little-endian float32 outputs, not Rust-generated expected
values. Four original builds yielded identical files: the frozen ZIP
(`2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122`)
and [upstream 2b4e7f6](https://github.com/ggml-org/llama.cpp/tree/2b4e7f64687f56f8e25d5f89fd2be50ba7f32c5a)
on both Windows x64 MSVC and Linux x64 GNU using the scalar CPU profiles
described in [CPU checks](CPU_DECODERS_20261214.md).

To regenerate outside this tree, use the [input generator and dtype
order](../crates/quant/tests/projection.rs). For each dtype, reset the
wrapping u32 generator to `0xf0ad1234 XOR ggml_type`. Advance it once per
byte (`1664525 * state + 1013904223`, high byte). Generate one 2048-element
activation first, `(byte - 128) / 128`, then 2048 rows of packed data.
Normalize the individual scale fields as in the test after overwriting
the first four rows with constant bytes (zero, 255, 128 and 127); still
consume the generator for those rows.

Call `ggml_cpu_init` on the original library. For each dtype query
`ggml_get_type_traits_cpu`. Convert the activation once with the CPU
`from_float` for `vec_dot_type` (F32 is already in the correct format).
Call its weight `vec_dot` for each row with length 2048, single-row
`nrc=1` and zero strides, and append the float output. No backend code
or original binary is part of the Rust test. Debug checks 64 rows per
type. Release checks all 2048. Timing is optional and requires exact
output on every iteration.

```text
cargo test --locked --release -p llama-quant --test projection
cargo test --locked --release -p llama-quant --test projection -- --ignored --nocapture
```

## Real-model comparison

The [Qwen3.5-0.8B Q4_K_M](QWEN35.md) high-level CLI test used Rust 1.99.1,
the workspace release profile and the same Windows host (native MSVC
and WSL GNU). Compare `9674617` (A) with the updated kernels (B).
Launch a fresh process each time, capture stdout and read the elapsed
`generation_seconds` from stderr. This is **prompt plus generation**,
not a pure decode rate; it excludes initial model loading. The host was
shared with other CPU activity and no core frequency was pinned.

```text
rust-llama generate -m Qwen3.5-0.8B-Q4_K_M.gguf --ctx-size 512 --max-weight-mib 3072 -p "def fibonacci(n):" -n 5
```

| Environment | Order | A times (s) | B times (s) | Median ratio A/B |
| --- | --- | --- | --- | ---: |
| Windows | ABBABAAB | 12.1895, 11.8529, 12.1638, 11.5432 | 2.8373, 3.3598, 2.9459, 3.0914 | 3.98× |
| Linux | BAABABBA | 9.8373, 10.3824, 9.1298, 9.6485 | 2.1111, 2.0824, 2.0812, 2.0934 | 4.67× |

All sixteen runs reported four prompt and five completion tokens.
The twelve stdout bytes had SHA-256
`959cc3f6f4081019be72267eda5ea5ee7d47874ce1fbdd8b3b89bbab9805bc14`.
These medians apply to this short prompt, file, build and CPU only. The
separate full-logit check in QWEN35.md is the numerical test; matching
generated text alone would not be enough.
