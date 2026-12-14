# Mamba-1 HF conversion

The native Rust converter admits the Mamba-1 layout used by
`MambaForCausalLM`, `MambaLMHeadModel` and `FalconMambaForCausalLM`.
It emits zero attention heads, the state/rank/kernel/inner dimensions,
Falcon's DT/B/C normalization flag and the fixed context-length metadata
in upstream order. The vocabulary is padded to the checkpoint multiple
(default 8). An explicit BPE tokenizer is preferred over SentencePiece.
No implicit GPT-NeoX tokenizer is downloaded or assumed.

The tensor plan flattens depthwise convolution kernels, retains those
weights and all state decay values in F32, and compares the output head
against the earlier embedding by value using bounded chunks. As in the
original writer, an equal head is omitted. The sign and exponent of
`A_log` are transformed before output quantization. Half inputs incur a
half rounding step. See [SSM decay](SSM_DECAY.md) for the current
exhaustive F16 and bfloat-grid rounding policy. Off-grid F32 inputs use
a double exponential rounded to F32.
This is **not** a bitwise emulation of all Torch vector math libraries.

## Ordinary checks

```text
cargo test --release --offline --locked -p llama-convert --test mamba
```

The three tiny two-layer Safetensors checkpoints are constructed in
`crates/convert/tests/mamba.rs`. Their 18 whole-file SHA-256 values in
`fixtures/inference/mamba-convert/reference.tsv` came from
[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/tree/261cd49cda06bcecb74380acc9c6565a22fd0a79)
at the pinned revision. Reproduce with `convert_hf_to_gguf.py MambaProbe`
and `--model-name MambaProbe`, a separate `--outfile` and `--outtype`
set to `f32`, `f16`, `bf16`, `q8_0`, or `f32` plus either `--fuse-qkv`
(a no-op) or `--vocab-only`. Source tensor order, values, special-token
IDs and 128-piece vocabulary are explicit in the test. Invalid expansion,
padding, epsilon, hybrid layout and convolution geometry are also exercised.

## Published checkpoint comparison

The external opt-in test needs the five independently hashed input files
from [state-spaces/mamba-130m-hf](https://huggingface.co/state-spaces/mamba-130m-hf/tree/1e76775f628fbf1350fbe4dbb3d971ba64af25a1):
`config.json`, `generation_config.json`, `tokenizer_config.json`,
`tokenizer.json`, `model.safetensors`. Use a clean `MambaProbe` directory
and set `LLAMA_TEST_MAMBA_HF` to it. Use the pinned Python reference
outside this workspace with `--outtype f16 --model-name MambaProbe`;
set `LLAMA_TEST_MAMBA_F16_ORACLE` to the resulting GGUF (SHA-256
`9802ddaf4297d103f7d9472e5ffef07c3f74c524d8dd0238b4b63d028912264f`).

```text
cargo test --release --locked -p llama-convert --test mamba -- --ignored --nocapture
```

For this public model the Rust output has 242 tensors and 261,786,880
bytes. Every descriptor, metadata byte, alignment byte and non-decay
tensor byte matches: **259,427,584 bytes**. Among the 589,824 F32 entries
in the 24 `ssm_a` tensors, **583,847 are exact and 5,977 differ by one
ULP**. These differences are confined to the exponential; no other
tensor or metadata tolerance is applied. This is not a complete file
hash match. The test locates ranges using the independently hashed
reference, not the converter's own descriptor table.

[Mamba-2](MAMBA2.md#native-safetensors-conversion) uses a separate path.
This Mamba-1 path does not admit multi-head state-space hybrids, arbitrary
inner expansion, unspecified tokenizer fallbacks, or a guarantee of
identical long recurrent trajectories. No external model files or scripts
are included.
