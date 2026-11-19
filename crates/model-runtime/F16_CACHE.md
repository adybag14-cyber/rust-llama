# Cached F16 matrix execution

## Contract

Matrix::from_quantized already decodes F16 weights into its immutable F32
values buffer, validates that they are finite, and retains their original
packed bytes. Matrix::multiply now reuses that buffer for F16. This removes the
previous per-row allocation, zeroing and half conversion in llama_quant::matvec,
and the bit-preserving F32 activation serialization roundtrip.

The arithmetic remains the established scalar F16 contract:

1. Keep the input activation's F32 value without rounding it to F16.
2. Multiply each decoded F16 weight and activation as F32.
3. Widen that already rounded product to F64.
4. Add products in column order to an explicit positive-zero F64 accumulator.
5. Cast the completed sum once to F32.

This matches the scalar branch of the frozen ggml_vec_dot_f16_f32 and the
existing Rust quant implementation. It does not change the separate ISA-specific
reductions in the reference source or claim new ISA coverage.

Dimensions, checked allocation, input/output finite checks, original packed
storage, device-upload bytes, storage identity, fallible cloning and owned-byte
accounting retain their existing behavior. F16 weights still retain their
2-byte packed representation and 4-byte decoded cache. This change reduces
repeated work; it does not reduce that retained memory.

Other dtypes keep their existing dispatch. In particular BF16 still rounds
activations to BF16, F8 retains its F32 accumulator, and packed quant formats
continue using their native activation encoders and dot kernels.

## Independent numerical validation

tests/f16_cache.rs replays the existing independently captured reference bytes
through Matrix, with no new or regenerated expected values:

- The 68 original F16 graph records require all 6,168 output floats to match bit
  for bit. They cover conversion/reduction tails and batched BERT projection
  shapes. [F16 provenance](../quant/tests/fixtures/f16-matmul-provenance.json).
- The 162 original matvec records plus 480 extended records exercise all 29
  admitted Matrix dtypes. Packed generic outputs and all extended graph outputs
  retain their exact-bit requirements; the first corpus's native graph comparison
  retains its original 2e-5 * (1 + abs(expected)) tolerance.
  [Initial provenance](../quant/tests/fixtures/matvec-provenance.json) and
  [extended provenance](../quant/tests/fixtures/matvec-extended-provenance.json).
- Arithmetic edge cases distinguish F32 product rounding from F64 multiplication,
  F64 summation from F32 summation, the positive-zero seed, untouched F32
  activations, and half subnormals.
- Storage checks retain packed bytes and allocation identities across execution,
  exercise independently owned clones after the original is dropped, and check
  shape/nonfinite failures plus BF16/F8 dispatch.

The existing direct quant reference tests and ordinary runtime/inference tests
also passed under Rust 1.99.1 / LLVM 23.1.1 on both compiler targets:

| Target | Profile | Runtime and inference | Quant reference |
| --- | --- | --- | --- |
| MSVC | debug | 149 passed, 15 existing external tests ignored | 9 passed |
| MSVC | release | 149 passed, 15 existing external tests ignored | 9 passed |
| GNU | debug | 151 passed, 15 existing external tests ignored | 9 passed |
| GNU | release | 151 passed, 15 existing external tests ignored | 9 passed |

Strict clippy for llama-model-runtime and llama-inference with all targets and
-D warnings passed on both targets. Formatting passed. Existing external
pretrained tests remain explicit ignored tests in this component suite; the
separately captured Phi pretrained comparison is an independent integration
check, not included in these counts.

## Controlled release measurement

The external Rust benchmark compares unchanged llama_quant::matvec(F16, ...)
with cached Matrix::multiply on identical fixed input bytes. It compares every
output bit before and after timing. It also checks that packed storage, cache
pointers and owned-byte counts remain stable. The recorded input and output
files have identical SHA-256 identities on MSVC and GNU.

Each shape uses two warm-up calls per implementation, followed by nine samples
of three iterations. The order alternates between implementations. Table values
are the median per-call elapsed milliseconds; output allocation is included,
while loading, data generation, bit checks and file writing are outside timing.
Both builds use the workspace's release settings (thin LTO, one codegen unit)
without extra target-CPU flags.

| Target | Rows × columns | Old quant ms | Cached Matrix ms | Ratio |
| --- | --- | ---: | ---: | ---: |
| MSVC | 2560 × 2560 | 31.904 | 3.729 | 8.55× |
| MSVC | 10240 × 2560 | 151.400 | 15.467 | 9.79× |
| GNU | 2560 × 2560 | 23.401 | 3.816 | 6.13× |
| GNU | 10240 × 2560 | 95.979 | 15.487 | 6.20× |

Host: AMD Ryzen 9 7950X3D, 32 logical processors. GNU ran under WSL Ubuntu on the
same host. These are local matrix measurements with other port validation work
active, not isolated-host or end-to-end model throughput claims. The alternating
order and paired data constrain the comparison without establishing broader
hardware or workload performance.

## Evidence identities

The complete validation used an isolated worktree from
c3225d059948e4d70c7206c744963b39c6c6b66c, without changing the main, saver or
active Phi baseline worktrees. Every tracked worktree file, the new regression
source and the external benchmark/launcher sources were hashed before and after
the run; the identities were unchanged.

External evidence is retained at
C:\Users\adyba\rust-llama-reference\continue-20261114b\f16-cache:
validation-v1/report.json, per-stage stdout/stderr, source-before.json,
source-after.json, summary.json, and both *-benchmark.json files contain
commands, compiler identities, complete raw timings and data/binary hashes.
component-receipt.json provides the compact index. The benchmark source and
generated data remain outside the product.

| Input | SHA-256 |
| --- | --- |
| `crates/model-runtime/src/math.rs` | `06d274edb427ee72416dfccc11c1d520cb7b73a3944705b3529d35218e1c1938` |
| `crates/model-runtime/tests/f16_cache.rs` | `55d87c65005aa40554a4b9e3724f7b40c9ffa37ddd4a6913391c762063601986` |
| `crates/quant/src/matvec.rs` | `642c8259350aa68214fd83c74b8620366bf3d108f8bdd31c95cd39dcaa3e27f1` |
| `f16-matmul-reference.bin` | `879883caabd39c68fcf9fabb8ef9c2a0664bd53b9d37f55044fd833e74a50dd6` |
| `matvec-reference.bin` | `a556025bdb90641c354e0fd0d2a0f7934e48cfec097eddd4f3ed5fcfca2cdc53` |
| `matvec-extended-reference.bin` | `d9e6a403a3bc967223c64067d8cc2c9c4792833e9b301dc63ab2566862565574` |
| External benchmark source | `ccedb50f25b20b889e0acab60db7d7bd81b225155b1f820bef9c2f12eb0bd263` |
| External validation launcher | `f97a6cd9a4980a769320f5625c6f828a25d242dcdee83997d883146cf5013f4d` |
