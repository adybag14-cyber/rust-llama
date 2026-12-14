# Negative exponential in SSM weight conversion

This concerns `A_log` → `ssm_a`, not the recurrent activation exponential
in the inference graph. For half inputs, the converter rounds the double
exponential through F32 and F16 before promotion to the GGUF F32 tensor.
For bfloat-grid F32 inputs, Rust uses binary64 exp rounded to binary32
and applies the last-bit direction at 45 exceptional inputs from the
exhaustive CPU profile. This decision uses only a number with a zero low
word, not a model identity, position, layer or digest. Other finite F32
inputs retain the binary64 path. As [Mamba-1](MAMBA_CONVERT.md) shows,
that is not a guarantee of exact agreement for arbitrary F32 values.

## Independent capture

GNU x86-64, torch 2.11.0+cpu and NumPy 2.2.6, one CPU thread. Use every
unsigned 16-bit pattern in order, once as IEEE half and once as the high
word of IEEE single with low word zero. Mask nonfinite inputs and
substitute zeros for them in the native call. Compute `-torch.exp(x)`
without changing the dtype. Keep only words with both finite original
input and finite output. Nonfinite inputs and overflow are errors in the
Rust converter. Hash retained little-endian results in index order:

| Source | Retained words | Dtype | SHA-256 |
|---|---:|---|---|
| Half | 50,572 | F16 | `45a89870cbdd4793c1d42b3de0f38e64213dac23317e15e6dfd571ea5ef07d79` |
| Widened bfloat | 49,714 | F32 | `9ed6107cc9ab7e1aa086e5d4c5a9f975ae8a2dde6c934dcb4278343b94317ce9` |

For each retained widened-bfloat input, subtract the bit pattern of
the once-rounded double baseline from the CPU result as unsigned
32-bit integers. Only 45 differences are nonzero, all ±1. Six additional
shuffled chunking probes (NumPy generator seed `0x32975`, one permutation
at nominal sizes 1, 6, 17, 32, 121 and 1024) matched the original bfloat
enumeration after reordering. This measures one Torch CPU profile even
when the test is replayed on Windows. Other builds may round differently.
No Torch or vendor library is linked into the product.

The [trained Qwen3.5 conversion](QWEN35.md#native-rust-hf-conversion)
contains 288 decay values, all on the bfloat grid. The uncorrected
baseline differed at three, each by one ULP. The complete model SHA
compares against an independently generated original GGUF.
