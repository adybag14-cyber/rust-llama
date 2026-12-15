# Recovering the GNU scalar profile and the original softcap witness

The pinned CPU fixture is an oracle, not a tolerance target. A newer system
math library can return a slightly different, even more accurate, value and
still violate this profile.

## Why this change

On the November integration draft, the [branch](https://github.com/adybag14-cyber/rust-llama/actions/runs/44588651044)
and [merge simulation](https://github.com/adybag14-cyber/rust-llama/actions/runs/44588678960)
both failed on the one-worker replay named `optional_k0_v0_mask0_sink0`.
The two logged actual arrays agreed, as did the expected arrays. 103 of 216
F32 words differed; maximum absolute error was 8.940696716308594e-8.
An independent scalar replay of the strided input changed only the
rounding of tanh at 55 of 168 capped scores. This switched the output from
the 216 logged words to the 216 frozen reference words. That diagnostic
locates the dependency; the checked-in tests are against the archived
captures, not the diagnostic implementation.

Keep the current flash layout, pooling and operation ordering. Route its
one scalar softcap operation through the preserved x86-64 GNU/Linux
arithmetic. Other targets still use their ordinary tanh. This does not
claim a general replacement for all system-math operations or reclassify
the draft's public graph-constructor ABI as implemented.

## Independent inputs

All files come from [draft #1 at 24b3456](https://github.com/adybag14-cyber/rust-llama/tree/24b3456aaf84a2bbcc23bda02a7b4d0d98402706).
The [first capture](https://github.com/adybag14-cyber/rust-llama/tree/24b3456aaf84a2bbcc23bda02a7b4d0d98402706/fixtures/gnu-math)
contains 165,496 F32 inputs with exact tanhf and expm1f outputs. The
[expanded capture](https://github.com/adybag14-cyber/rust-llama/tree/24b3456aaf84a2bbcc23bda02a7b4d0d98402706/fixtures/gnu-math-expanded)
contains 262,459 primary and 388,118 intermediate records for erf, exp,
log1p, the exp/log1p composition, softplus and scaled erf. The independent
provider was glibc 2.35, nearest-even rounding with gradual underflow.
No expected word was regenerated. This is not exhaustive F32 coverage.
The assumption excludes errno and floating-point exception flags.

The maintained Rust translation preserves the Sun permission notice in
[gnu_math.rs](../crates/quant/src/gnu_math.rs) and Arm optimized-routines
attribution and license under [the fixture notices](../fixtures/gnu-math-expanded/).
It does not load an old runtime, install a shim, or link reference code.

## Reproduction

Run the following on x86-64 GNU/Linux in the pinned toolchain, then repeat
with `--release`. The current GNU CI job records its system provider and
executes both modes in addition to the pre-existing inference tests.

```sh
cargo test --offline --locked -p llama-quant --lib gnu_math:: -- --show-output
cargo test --offline --locked -p llama-tensor --test flash_attention -- --show-output
```

The tensor suite checks 114 original graphs (689,820 default and forced
F32 words combined), unsupported cases and constructor rejection paths.
An additional test uses exactly the 49 eligible base captures selected by
the draft constructor test (single-chunk rows or empty outputs). With one
worker, both default and forced runs must match all 9,936 words per mode,
including that named witness. It does not compare a newer result to itself.
