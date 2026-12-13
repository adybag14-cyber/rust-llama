# GNU scalar reference profiles

A target triple alone does not identify a math library. The original
[CPU run](https://github.com/adybag14-cyber/rust-llama/actions/runs/49162513023)
reported a Gemma 2 pooling mismatch after `ubuntu-latest` moved to Ubuntu
26.04. The same test binary on this host reproduced the hosted result
when only the loader and glibc libraries changed. No model weights,
product code, tolerances or output filters changed in this correction.

## Independent controls

All three x86-64 GNU profiles were probed with the same C++ programs.
The newer packages were unpacked in isolation, not installed on top of
the system. Their SHA-256 values were checked against the corresponding
Ubuntu archive package indexes and signed release metadata.

| Ubuntu glibc | SHA-256 of `libm.so.6` | C `tanhf` words for 1/128, 1/8 |
|---|---|---|
| 2.35-0ubuntu3.15 | `3dd5511ae94785c9f921429b0f2b2f7aabb461b6f0e6de6dfdbef15f24bdfee6` | `3bfffeaa 3dfeacca` |
| 2.39-0ubuntu8.13 | `9f251faba7797b5ff70da47a84169d1d1d3f31516660f55cf301bb5647222416` | `3bfffeaa 3dfeacca` |
| 2.43-2ubuntu2.8 | `5b6e6e88a31ee02d3b4587bdfe7a116a4cb21b941b1b3af09d03ff59b2212cb0` | `3bfffeab 3dfeacc9` |

The two inputs are exact binary fractions. The C++17 control used
`-O2 -fno-builtin-tanhf`, volatile inputs and `memcpy` to read each F32
word. The [test-only selector](../crates/platform-loader/tests/support/gnu_math.rs)
probes those same values **before** comparing results. Neither model
outputs nor the ERF function being tested can select a convenient
reference. Unknown pairs fail explicitly. This is a fingerprint for
the tested profiles, not a version detector; a matching pair cannot
override any mismatching model or ERF words.

### System ERF

Use the [original GNU corpus](../crates/platform-loader/tests/fixtures/system-erf-gnu-reference.bin)
as an input stream. Verify `ERFSYS01`, read the little-endian u64 count
and then the first 502,058 little-endian F32 words. In a standalone C++17
program compiled with `-O2 -fno-builtin-erff -ffp-contract=off`, call the
system `::erff` once on each input and write the resulting binary32
word in order, with no header. The output digests are:

* 2.35 and 2.39: `1aebeda01eedc6fa544b89130513db8204ca880ff32cb90a2ebcea261d1d928c`.
* 2.43: `03d4cbf2bedd2ba334beb3f4f57b193a532acd1de8b26cd4f3ca3c85c6d0d6dc`.

The [14,337 changed words](../crates/platform-loader/tests/fixtures/system-erf-gnu-243.tsv)
are stored by zero-based index, old bits, new bits. The test checks
every old value, ordering and cardinality before comparing **all**
502,058 outputs bitwise, including signed zero, subnormals and NaNs.

### Decoder and pooling outputs

Repeat [native decoding](NATIVE_DECODERS.md) and [causal pooling](CAUSAL_EMBEDDINGS.md)
with the same compiled reference applications, 93 GGUFs and corresponding
GNU providers. Use the two pinned C++ libraries for their own cache
profiles. For strict rows, use the newer F32 nonflash output at chunk
size three, logits then unpooled embeddings, token positions 0–7.
The 2.35 output reproduced all previously recorded ordinary rows and
the cache and pooling digests. Compare 2.43 to that control; record
all 16 rows of each changed case, not only differing values.

* Five cases changed: `gemma2`, `gemma2-default`, `gemma3` and their
  two YaRN cases. [Complete rows](../fixtures/inference/native-decoders/gnu-243-rows.tsv)
  contain 495 changed F32 words across these cases; the other 88
  models retain their previous reference.
* The [four cache and two pooling digests](../fixtures/inference/native-decoders/gnu-243-native.tsv)
  use the identical concatenation rules as the original tables. The
  full Gemma 2 pooling digest changed from
  `ac95875df9f06f8787519a306236f21b50c77f67b3642df3c30f91fffcd06b43`
  to `a80e83bae5853b68eae837f8fef76aa946f4c25d2e45ae51f80e59077e9ca223`.
  The latter was independently obtained from the upstream library,
  not copied from the failing Rust test.

## CI boundary

The complete debug and release suite, audits and pretrained checks stay
on Windows and the compatible Ubuntu 24.04 profile. In an isolated
2.39 replay, the original system ERF, Gemma, scaled rotary, flash, mapped
rows and tensor row-policy targets all passed without changing expected
words. The additional Ubuntu 26.04 job exercises **all** inference and
platform-loader test targets in debug and release. With the isolated
2.43 provider, each local invocation passed 67 tests (12 external
model tests marked ignored, none filtered). The separate 2.39 replay
of the eight affected test targets passed 30 tests, none filtered or
ignored. These package-level results are not hosted CI results. Qwen, GPT and BLOOM jobs
remain on the current Linux and Windows runners.

```sh
cargo test --offline --locked --no-fail-fast -p llama-inference -p llama-platform-loader --tests
cargo test --release --offline --locked --no-fail-fast -p llama-inference -p llama-platform-loader --tests
```

This does **not** certify the complete workspace against every newer
GNU math library. The historic exact-output `llama-quant` flash and
mapped-row captures and `llama-tensor` flash, shared-map and row-policy
captures still differ with 2.43. They continue to run in the full
reference jobs. A complete 2.43 run needs separate native captures for
those targets; the current-model job is not a substitute for them.
