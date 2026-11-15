# Frozen GNU scalar math profile

The original GNU numerical profile was measured with glibc 2.35. Newer glibc changed `tanhf` and caused three existing Gemma tests to differ by one or two ULPs. An independent experiment with unchanged old Rust and original C++ binaries reproduced those failures under private glibc 2.43; the experiment and original captures are preserved in `fixtures/gnu-math`.

The maintained Rust arithmetic reproduces the frozen tanh, error-function and log1p calculations, with private expm1 and exponential helpers. GNU tensor GELU_ERF/GEGLU_ERF and softplus now use the preserved profile. Seven existing Gemma, BERT, model-runtime GELU and tensor TANH/GELU calls share the tanh selector. The surrounding operations and existing reference expectations are unchanged; other platforms retain their previous selections.

## Numerical contract

The contract assumes nearest-even rounding and gradual underflow. Signed zeros, subnormals, infinities and quieted NaN sign/payloads are represented in the independent corpus. The helper uses safe Rust and explicit unsigned exponent-bit arithmetic. It does not promise errno or floating exception flags, exhaustive coverage of all 2^32 inputs, or a frozen implementation of every other libm function.

The Sun Microsystems permission notice covers the translated tanh/expm1/erf/log1p source. The private exponential follows MIT Arm optimized-routines v21.02 at commit 6798b507248ad22a289d40668848fc49b2ca5c29, with all 32 table words and five fused operation sites verified against the captured GNU dispatch. Explicit Rust `mul_add` preserves one binary64 rounding at each fused site; squaring, scaling and F32 narrowing remain separate. Both complete license notices and the exact source text are retained. The reference source/probe/controller files are inert provenance; no separately compiled or loaded reference math code or preload shim is required by the product.

## Observed qualification

| Native profile | Build and runtime | Selected tests passed |
|---|---|---:|
| msvc | debug/native | 94 |
| msvc | release/native | 96 |
| gnu | debug/native | 95 |
| gnu | debug/glibc243 | 95 |
| gnu | release/native | 97 |
| gnu | release/glibc243 | 97 |

Every declared primitive run matches 165,496 unchanged tanh and 165,496 unchanged private expm1 outputs, plus all six selected output columns across 650,577 expanded original records: erf, exp, log1p, log1p(exp), softplus and scaled erf. The scaled argument is also checked directly. All seven ordinary Gemma tests ran in debug and release with bit-exact numeric comparisons. The same GNU executables also ran through the pinned glibc 2.43 loader, with actual library resolution captured and no preload shim.

Shared quant, model-runtime and tensor reference/extended/row-policy/vision-loss tests and strict Clippy passed on both native profiles. The separately declared two pretrained Gemma tests were not counted. Both little-endian and big-endian trained BERT tests executed in release using the existing independent corpus and existing numerical tolerance; that result is distinct from bit-exact primitive and Gemma coverage.

The complete compiled all/ignored/selected test censuses, ordered executions, metrics, source snapshots, binary hashes and ownership/cleanup receipts are in `evidence/2026-11-15/gnu-math`. `docs/gnu-math-validation.json` binds this scope to the full source patch and evidence manifest. All original captures and the prior GNU 74cc executables were retained unchanged.

The first qualification exposed additional provider changes in error-function and log1p paths; it remains preserved as a failure. A separate original-only capture froze 262,459 primary and 388,118 intermediate records before the expanded Rust implementation. It measured no exponential changes and attributed all 2,456 primary softplus differences to log1p. The successful rerun retains every existing tensor row expectation. A second preparation run stopped only on whitespace in two exact inert original files; those files remain unchanged and are explicitly identity-bound outside whitespace lint, while every maintained source retains strict checks.

This closes the measured tanh/error-function/softplus GNU portability defects for the qualified scope. It does not establish whole-port completion, exhaustive F32 coverage or portability of unrelated libm functions.
