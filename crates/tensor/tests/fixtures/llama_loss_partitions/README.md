# Llama loss reduction regression inputs

These two files preserve complete F32 output tensors from the already captured
`llama-output-o0-full-train` request, epoch0 callbacks0 and1. Original and candidate
artifact manifests record identical 524,288-byte logits for each callback.
The original expected corpus and the failed candidate evidence are unchanged.

The probe initializes labels before every evaluation: token sequence
`[1, 403, 407, 261, 378]`, shifted by `callback + 1`, expanded into 512-class
one-hot rows. The test reconstructs those initialized labels. It compares the
entire loss scalar exactly; no numerical tolerance is used.

The original fresh CPU backend retains four workers until ordinary decode first
applies context thread settings. A one-worker reduction produced the failed
candidate values; the four-worker reductions produce the original values.

| Callback | Logits SHA-256 | One partition bits | Original four partition bits |
|---|---|---|---|
| 0 | 1f0544ebaffad3e486275739548e59c4fd8e516b840ac42c914596cd97a3ee0b | `0x40c8effd` | `0x40c8effb` |
| 1 | 605e483256d3f5c1163eb0e636c2255811aac28f14d20b7866a2b18666c768df | `0x40c8e162` | `0x40c8e164` |

Source request SHA-256:
`4c827df2422d448d7a7008946448e949e1b9dff74fe04ed4572c8fabd4cb6465`.
Original output root:
`training-optimizer-resume-20261115/original-v3/msvc/llama-output-o0-full-train`.
Candidate output root:
`training-candidate-qualification-20261115/combined-v19-gnu-successor/msvc-debug/main/llama-output-o0-full-train`.

An independent extraction of the unmodified frozen C/C++ loss and vector
functions reproduces all four exact scalar values on these same inputs. The
source adapter calculates independent partitions serially with worker0 last;
it does not alter any numerical expression or reduction order. Fifteen further
literal source cases cover uneven rows and empty worker partitions. Their fixed
expected bits appear in the Rust regression tests.

These tensors are numerical outputs of the repository's existing small model
fixture. No original C/C++ implementation is included in the product.
