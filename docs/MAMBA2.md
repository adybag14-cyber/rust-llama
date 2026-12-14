# Mamba-2 CPU decoder

`rust-llama generate`, `logits` and `embed` and the Rust `Model`/`Context`
path now accept a pure Mamba-2 GGUF. This is a separate graph from
[Mamba-1](MAMBA_CONVERT.md). It does **not** admit hybrid attention/MLP
models, folded Falcon-H1 variants, native C scheduler contexts or a GPU
backend. A full CPU path for one checkpoint does not establish support
for every variant.

```text
rust-llama generate -m mamba2-130m-f16.gguf -p "def fibonacci(n):" -n 4 -c 64 --temperature 0 --ssm-math log1p
cargo test --locked -p llama-inference --test mamba2
cargo run --locked --release -p llama-inference --example verify_ssm_models -- /path/to/checkpoints
```

The default `--ssm-math frozen` implements the ZIP's `logf(1 + expf(x))`.
`log1p` matches the [2b4e7f6 CPU source](https://github.com/ggml-org/llama.cpp/tree/2b4e7f64687f56f8e25d5f89fd2be50ba7f32c5a)
using `log1pf(expf(x))`. Both return x above 20. This small difference
changes real recurrent outputs. It is not encoded in the GGUF. Rust callers
can select `SsmMath::Log1p` before sharing the runtime. The profile is part
of the state fingerprint; cross-profile restores fail without mutation.
Changing the math does not claim compatibility with other source changes.

## Graph and memory

For each layer, split the input projection into `z, x, B, C, dt`. Causally
convolve the **combined** x/B/C channels, add bias and apply SiLU. B/C are
shared by contiguous groups of heads. The positive, biased time step and
exponential decay are per head; the selective recurrence and skip contribution
are per channel. Gate with SiLU(z), then apply weighted RMS by group, project
and add the residual. The output projection may be tied to input embeddings.
See [mamba2.rs](../crates/model-runtime/src/mamba2.rs).

For inner width I, state length S, groups G and kernel K, the two retained
arrays per layer and sequence contain `I*S + (I + 2*G*S)*(K - 1)` F32 values.
They do not grow with prompt length. Budgeting also accounts for retained
checkpoint/transaction copies. The loader checks exact dimensions, positive
counts, whole heads per group, all expected tensors, and consumed names.
Tests cover cancellation, fork/replay, binary state round trips, incompatible
profiles and malformed metadata/weights.

## Independent references

The frozen and newer original shared libraries were built without GPU,
BLAS or native ISA selection. The scalar x86-64 build and toolchains follow
[the CPU probes](CPU_DECODERS_20261214.md). Reference programs used the
matching original headers, CPU only (`n_gpu_layers=0`, extra buffers and
offload disabled), one sequence, one worker, context/batch/microbatch 512, F32 state,
flash disabled, all positions selected and
`LLAMA_POOLING_TYPE_NONE`. Logits and hidden rows were collected in separate
contexts using `llama_get_logits_ith` and `llama_get_embeddings_ith`. No
original C/C++ implementation is linked or bundled with the Rust product.

The [small captures](../fixtures/inference/mamba2/logits.tsv) use the five
deterministic, two-layer inputs in [the test](../crates/inference/tests/mamba2.rs).
Each row identifies the exact input hash, then lists every F32 word in
hexadecimal: eight 16-way logits rows followed by eight hidden rows for
token IDs `1 4 5 11 3 7 4 15` at positions 0..7. They test one/two/four
groups, odd vector tails, F32, F16 and Q8_0 projection matrices, tied and
independent output weights. Each host/profile checks 1,504 values. Single
token and whole-prompt Rust execution must also agree on the state bytes.

The captures cover MSVC, GNU glibc 2.35 and 2.39 (same words), and 2.43.
For the [same Ubuntu providers](GNU_MATH_PROFILES.md), `log1pf` changed
independently of `tanhf`. A separate C probe (`-O2 -fno-builtin-log1pf`)
used volatile F32 arguments 51/4096 and 176/4096, recovering the result
bits using `memcpy`. The 2.35/2.39 pair is `3c4abd8c 3d2c52de`; the 2.43
pair is `3c4abd8d 3d2c52dd`. Three small captures and both trained
checkpoints differ on the newer algorithm. The test chooses its reference
**before** decoding and requires exact words on all captured x86-64 hosts.
Other platforms only compare the small models at 3e-5 absolute tolerance;
the optional pretrained check rejects unsupported platforms.

## Reproducing the trained inputs

No model weights are committed. The example expects:

* `mamba-130m-hf.f16.gguf`, the [existing independent reference](../fixtures/inference/mamba-130m-f16-provenance.json).
* `mamba2-130m-f16.gguf`, 337,548,224 bytes, SHA-256
  `fdc0953951c7b47955d35d61d32269f8789bd0a1bd6ff6bccea7d97d06ebe93a`.

For the second file use [state-spaces/mamba2-130m](https://huggingface.co/state-spaces/mamba2-130m/tree/3a5aea0c25d0fb43cc360e2c2aac82c26e3eed49).
Verify the raw `config.json` (330 bytes,
`b4ff95783684446fdaa9633244f7d2f8f9b3809a29f70f24ddb0803f344bc561`)
and `pytorch_model.bin` (258,059,314 bytes,
`f786aff903d8b6f2cef67ff2b1db06a9f44e7780340e6ea6d3dead16b52fc501`)
before any conversion. The independent offline preparation used PyTorch
2.11 CPU, restricted weights-only loading, and contiguous Safetensors data,
making a separate copy of the shared `lm_head.weight`. The resulting
219-tensor `model.safetensors` was 335,245,488 bytes
(`223b29b7cc482d7d313ffbc3348c33996c6eaf938be2f0d47f4656dac545ed0b`).
The reference used the original 2b4e7f6 converter, its bundled GPT-NeoX
vocabulary, Transformers 4.57.6 and NumPy 2.2.6:

```text
convert_hf_to_gguf.py mamba2-130m --outfile mamba2-130m-f16.gguf --outtype f16 --no-lazy --model-name mamba2-130m
```

For each [trained receipt](../fixtures/inference/mamba2/pretrained.tsv),
hash little-endian F32 rows in this order:

1. All eight fixed prompt logits as above, then all eight 768-dimensional
   embeddings, then logits from four successive one-token greedy decodes.
2. In a fresh sequence, tokenize `def fibonacci(n):` adding special tokens
   (`1545 5713 251 42401 9 79 2262`), hash seven logits rows and the next
   four greedy rows. No hidden rows in this part.

That is **1,156,440 logits for Mamba-1** (50,280 vocabulary) and
**1,156,624 for Mamba-2** (50,288), plus 6,144 embedding components
per model, per reference profile. The five greedy maxima on the second
prompt are `187 50274 32488 187 50274` and `187 50274 2309 295 2462`
respectively. The release CLI reproduced the four-token continuation on
Windows and Linux with both profiles (13 bytes, SHA-256
`74eb336d7d17c68651166d5c8af69302c6bc279de866813b5ed2b407a24545e4`).
This is a short deterministic regression, not a claim about
generation quality, throughput, or long trajectories.
