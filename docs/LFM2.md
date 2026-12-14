# LFM2 and LFM2-MoE on the Rust CPU runtime

The causal GGUF text path is available in Rust through `Model`, `Context`
and the existing `generate`, `logits` and `embed` commands. No C++ runtime,
accelerator or Python environment is needed for inference.

```text
rust-llama generate -m LFM2-350M-Q4_K_M.gguf -c 512 -p "def fibonacci(n):" -n 5
cargo test --offline --locked -p llama-inference --test lfm2
cargo run --offline --locked --release -p llama-inference --example verify_ssm_models -- MODEL_DIRECTORY --lfm2-only
```

## What executes

- A zero entry in the per-layer KV-head vector selects a short convolution.
  The three consecutive projections are B, C and x. Each channel retains
  the prior `kernel - 1` samples of B × x. Its current output is the
  oldest-first convolution including the new sample, multiplied by C
  **after** the sum. There is no delta-rule matrix or recurrent activation.
- Attention layers run grouped-query attention with separate or fused QKV,
  learned per-head query and key RMS normalization and full NeoX rotation.
  The nonzero KV head count must be constant. Only KV layers grow with
  the token position. Both kinds of state are copied, cancelled, forked,
  serialized and restored in one operation. Rewinding a recurrent history
  requires a checkpoint rather than dropping the latest KV rows.
- The gated dense FFN can give way to independent stacked experts after
  the configured dense prefix. Sigmoid or softmax routing ranks **biased**
  probabilities but normalizes **unbiased** weights over selected experts.
  Both original LFM2-MoE loaders leave `expert_weights_scale` at its
  no-scaling default. A synthetic fixture deliberately includes 1.25 in
  metadata to catch an accidental activation of another family's policy.

The graph rejects noncausal/decision and sliding-window models, unsupported
gates, malformed geometry and unconsumed weight tensors. This is not the
retrieval, audio or vision stack. It does not enable the separate dense
native C context. There is no large pretrained MoE result here.

## Reproduction and evidence

Two official LiquidAI Q4_K_M GGUF files were downloaded separately and
verified against the SHA-256s in [pretrained.tsv](../fixtures/inference/lfm2/pretrained.tsv).
They are inputs to the optional example and not part of this repository:

- [LFM2-350M](https://huggingface.co/LiquidAI/LFM2-350M-GGUF/tree/8fdc9d526b7ed346b19257551b05816c7912ecc2),
  `LFM2-350M-Q4_K_M.gguf`, 229,309,376 bytes.
- [LFM2.5-350M](https://huggingface.co/LiquidAI/LFM2.5-350M-GGUF/tree/657e078c94084481950a2d555a941481f715536b),
  `LFM2.5-350M-Q4_K_M.gguf`, 229,312,224 bytes.

Independent reference captures came from the frozen llama.cpp ZIP (SHA-256
`2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122`)
and upstream `2b4e7f64687f56f8e25d5f89fd2be50ba7f32c5a` using scalar CPU,
no extra buffers, flash off, one thread, 512-token context and F32 KV.
For each model:

1. Feed `1 4 5 11 3 7 4 15` and capture all eight logits rows and all
   eight hidden rows (the latter from a separate embeddings context).
2. Continue greedily for four one-token steps and append their logits.
3. Start fresh, tokenize `def fibonacci(n):` with special tokens enabled
   (seven IDs), append all prompt logits and the next four greedy rows.
   The oracle loop intentionally continues through a selected end token.
   The normal CLI instead stops on EOS, as seen with LFM2.5.
4. Hash the concatenated little-endian F32 words. The Rust replay checks
   both chains of top IDs, input hashes, tokenizer IDs and **every word**
   through the digest: 1,507,328 logits and 8,192 embedding values per
   model. The Windows MSVC and Linux GNU results each matched their own
   upstream capture. The Linux runs included glibc 2.35 and extracted
   2.39 / 2.43 loaders and libraries on the same x86-64 host.

The [small fixtures](../fixtures/inference/lfm2/logits.tsv) use the same
eight fixed IDs and both capture modes without continuation. Six dense
and six routed fixtures cover two to five causal taps, different layer
orders, tied/untied output, grouped KV, fused QKV, F32/F16/Q8_0 and one
through three selected experts. Source GGUF hashes and exact expected
words guard against moving the oracle. Together these are 1,536 logits
and 2,560 hidden values per profile. Separate tests check malformed input,
state-budget accounting, interruption, forks and changed kernels or biases.

## Native HF → GGUF conversion

For the dense text graph the Rust converter accepts the original
`full_attn_idxs` list or an explicit `layer_types` schedule. It derives the
adjusted gated FFN width with two truncations and a multiple-of round-up,
writes a per-block KV head vector, squeezes only the singleton input
channel of the depthwise convolution and leaves its taps in F32. It
checks operator-specific shapes, the tied-output policy and complete
canonical names. Unsupported biases, QKV fusion and the MoE **source**
format are not represented as successful dense conversions.

The official tokenizer uses the Llama-3 split expression. The converter's
bounded native splitter now groups up to three Unicode Number scalars.
Cases with combining marks, CRLF, Arabic-Indic digits, superscript-like
symbols and four-byte digits are checked against tokenizers 0.22.2.

```text
convert-hf-to-gguf LFM2-350M --outtype f16 --max-working-mib 128 --outfile LFM2-350M-F16.gguf
cargo run --release --locked --offline -p llama-inference --example verify_ssm_models -- . --lfm2-f16
cargo test --offline --locked --release -p llama-convert --test lfm2
```

Use the unmodified [LiquidAI/LFM2-350M source directory](https://huggingface.co/LiquidAI/LFM2-350M/tree/f37d3f5c8c5484bc01dad379a595cf4c68c4e70e)
including the model card and tokenizer files. No weights are bundled.
The Safetensors SHA-256 is
`387638dc889ff1a1395c3c2ab9605211e4c7e16f2d375361dd4e423b909a254e`.
The explicit optional test `published_lfm2` reads `LLAMA_TEST_LFM2_HF`.
Comparisons against the original `convert_hf_to_gguf.py` at upstream
`2b4e7f6` used Python 3.10, Transformers 4.57.6 and CPU PyTorch 2.11.0.

| Original artifact | Bytes | Whole-file SHA-256 |
| --- | ---: | --- |
| F16, vocabulary only | 2,377,742 | `2b52321b1723861f570cf38367023c41219ac3aa43800af18c75657d287f7c6a` |
| F16, 148 tensors | 711,485,216 | `97922fd6d8c2a630d48b6ebbb36dcfc3299283a76ebfa92e2f54c22775acfdb3` |

Both files matched on Windows and Linux. A separate replay of the trained
F16 output uses the same [per-host CPU comparison](../fixtures/inference/lfm2-convert/pretrained.tsv)
as the quantized models above. The 128 MiB setting is a per-tensor working
budget, not a cap on the entire process or a claim that inference requires
that little memory.

Three synthetic HF directories use the pinned GPT-2 tokenizer fixture,
32-wide hidden states and two to four layers. Upstream `--no-lazy`,
`--model-name LiquidProbe` and vocabulary/F32/F16/BF16/Q8_0 modes produced
[15 independent file hashes](../fixtures/inference/lfm2-convert/reference.tsv),
85,713,794 bytes in total. Each of the twelve weight-bearing files was
also decoded by both reference builds. The resulting [4,824,672 logits
and 3,072 hidden values](../fixtures/inference/lfm2-convert/cpu.tsv) per
profile exercise the Rust writer, GGUF reader and decoder together.
