# Qwen3.5, Qwen3.5-MoE and Qwen3-Next text on the Rust CPU runtime

The `qwen35` GGUF loader, high-level `generate`, `logits` and `embed` commands
and strict Rust `Context` can run a dense hybrid model without loading
llama.cpp. The checkpoint below uses 24 alternating gated-delta and full
attention blocks (18 and 6 respectively). Its logical F32 weight budget
is 3,009,572,096 bytes, so raise the default 2 GiB limit even though the
projection matrices and tied embedding stay packed.

```text
rust-llama generate -m Qwen3.5-0.8B-Q4_K_M.gguf -c 512 --max-weight-mib 3072 -p "def fibonacci(n):" -n 5
cargo test --locked -p llama-inference --test qwen35
cargo run --locked --release -p llama-inference --example verify_ssm_models -- /path/to/checkpoints --qwen35-only
```

## Execution and state

- Gated full attention splits **each** projected head into a query and
  gate. It applies the two learned RMS vectors, rotates the prefix only,
  uses F32 grouped-query KV and scales the output by a sigmoid gate. For
  a text token all three interleaved axes have the same position. No
  image, video, audio or independently positioned axis is accepted.
- The linear block combines grouped QKV, depthwise causal convolution,
  SiLU, L2 normalization via RMS and a subsequent scale, softplus decay,
  sigmoid learning rate and rank-one state update. Q and K repeat
  cyclically across the value heads. The output applies per-head RMS,
  a second SiLU gate and an output projection. The binary32 products
  in the fused delta dot are accumulated in binary64. Both reference
  revisions use `log1pf` in this operator, independent of the Mamba
  SSM-scan selector.
- `attention.recurrent_layers` can select the block types explicitly.
  Otherwise every `full_attention_interval`-th block (default 4) has full
  attention. At least one of each is required. All weights must be
  consumed. The loader validates the rotary section layout, grouped
  dimensions, convolution and graph-specific F32 storage.
- Strict contexts own a hybrid memory record (state v1, kind 2) with
  full layers first, then delta layers, each in execution order. Only
  the KV portion grows with token position. The delta portion keeps a
  fixed convolution history and a transposed square state per value
  head. Both count towards the same byte budget, checkpoints and
  transactional rollback. Restoring a checkpoint, not trimming the KV
  alone, is necessary to rewind recurrent state.

No NextN/MTP, vision, nonstandard scale, cache quantization, native
C scheduler, flash or GPU parity is claimed for this path.

## Sparse variants

The high-level Rust context also accepts `qwen35moe` and `qwen3next`
text checkpoints with the same hybrid state contract. For both, rank
the softmax probabilities, select and renormalize the top k, and
accumulate the selected expert outputs in order. A separate shared
SwiGLU branch is scaled by its own sigmoid, including a well-defined
gain of 0.5 at zero. This is distinct from the original Qwen2-MoE gate.
The loader accepts expert-major rank-three projections with either
separate gate and up tensors or a merged gate-then-up panel per expert.
Both layouts preserve packed storage. Per-expert adapters and
nonstandard expert grouping or rescaling are outside this slice.

The two sparse architectures are not aliases. Qwen3-Next splits the
`ssm_ba` rows by key group before extracting beta/alpha, explicitly
repeats each key head contiguously and applies ordinary partial NeoX
rotary attention. Qwen3.5-MoE projects alpha and beta separately, uses
cyclic key repetition and has the same interleaved text rotary contract
as dense Qwen3.5. Legacy Qwen3-Next `ssm_in` (unsplit QKVZ) is not
supported. The checkpoint fingerprint distinguishes architectures and
routing parameters, but equivalent gate/up panel layouts yield the
same state.

[Twelve additional synthetic cases](../crates/inference/tests/qwen35.rs)
test four experts with one, two or three active, nonuniform shared and
routed widths, a zero shared gate, explicit layer flags and F32, F16 and
Q8_0 projections. Repeat the two original capture procedures below on
each generated file. The [split](../fixtures/inference/qwen35/routed.tsv)
and [merged](../fixtures/inference/qwen35/fused.tsv) rows cover 1,536
logits and 2,816 embedding values per CPU profile. The F16 and Q8_0 pairs
were also checked for exact equivalence under both original revisions.
This is synthetic evidence, **not** a trained large MoE quality,
throughput or memory test.

## Independent comparison

Reference A: frozen `llama.cpp-master.zip` SHA-256
`2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122`.
Reference B: [upstream 2b4e7f6](https://github.com/ggml-org/llama.cpp/tree/2b4e7f64687f56f8e25d5f89fd2be50ba7f32c5a).
Compare `src/models/qwen35.cpp` and the fused gated-delta kernel in
`ggml/src/ggml-cpu/ops.cpp`. Build each original separately with the
[scalar CPU profiles](CPU_DECODERS_20261214.md). No original library,
weights or reference code is linked or executed by Rust.

In each original, use one thread and one sequence, `n_ctx=n_batch=n_ubatch=512`,
CPU-only F32 K/V, flash disabled, op/KQV offload and extra buffers disabled.
Request each row in an explicit batch at positions 0..7 with IDs
`[1,4,5,11,3,7,4,15]`. Read all logits with `llama_get_logits_ith` and
repeat in a fresh embeddings context with pooling NONE using
`llama_get_embeddings_ith`.

[Five deterministic models](../crates/inference/tests/qwen35.rs) cover
default and explicit schedules, tied and untied weights, cyclic grouping,
and F32, F16 and Q8_0 projections. The original libraries agreed within
each host profile on all 640 logits and 1,024 embedding values. The
[rows](../fixtures/inference/qwen35/logits.tsv) store raw binary32 bits,
not rounded decimals. The test compares every word on captured profiles,
compares batched and incremental outputs and states, and tests cancellation,
fork, checkpoint restore, bounded state and invalid inputs. As with
[Mamba-2](MAMBA2.md), the GNU provider is selected by an independent
`log1pf` probe, not by examining the model output. Other platforms use
a tolerance on the small fixtures only.

For the real checkpoint use
[Unsloth Qwen3.5-0.8B Q4_K_M](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/tree/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0)
(532,517,120 bytes, SHA-256
`bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517`).
Append four greedy continuation rows after the fixed batch. Then in a
fresh logits context tokenize `def fibonacci(n):` with special tokens
enabled (`727,73111,1393,1590`), prefill and append four more greedy
rows. The top IDs, starting with the final prompt row, are five 15s
and `198,262,4071,198,262` respectively. Hash in order: eight fixed logits
rows, eight fixed embedding rows, four continuation logits rows, four
text prompt logits rows and four text continuation logits rows, each
value little-endian binary32. The [digests](../fixtures/inference/qwen35/pretrained.tsv)
cover 4,966,400 logits and 8,192 hidden values (19,898,368 bytes).
Both references agree on native Windows MSVC and GNU Linux glibc 2.35;
the frozen library and Rust also agree under isolated glibc 2.39 and
2.43 loaders. This is exact output evidence for those inputs, not a
benchmark or a quality guarantee for arbitrary generations.

## Joined projections in newer dense GGUFs

The `2b4e7f6` alignment also admits `attn_qkv_gate.weight` (all Q, K, V
then gate rows) and `ssm_beta_alpha.weight` (all beta then all alpha).
Each pair can be joined independently. This is *not* `ssm_ba`'s per-group
row layout. The loader checks both shapes, rejects leftover halves and
binds adapter targets and cache fingerprints to the actual projections.
On the five dense fixtures, each of the three additional projection
combinations was also run through that original CPU implementation:
4,992 F32 words exactly matched the corresponding split results per
math environment. The Rust test reconstructs and checks all three layouts.

For the larger F16 case, use the unmodified
[Qwen3.5-0.8B snapshot](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)
(single Safetensors file, SHA-256
`04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696`).
The reference GGUF is the **text** output of that revision of
[llama.cpp](https://github.com/ggml-org/llama.cpp/tree/2b4e7f64687f56f8e25d5f89fd2be50ba7f32c5a)
with `--outtype f16 --no-mtp` on Linux (Transformers 4.57.6, torch
2.11.0+cpu, NumPy 2.2.6). Keep the directory name `Qwen3.5-0.8B`,
model card, tokenizer files and chat template. The output contains
284 tensors and 45 keys (1,516,742,752 bytes). Name the file
`Qwen3.5-0.8B-F16.gguf` and run the same example with `--qwen35-f16`
instead of `--qwen35-only`. Same inputs and hashing layout, greedy IDs
`15,15,15,15,15` and `198,262,413,307,2564`. The new
[receipts](../fixtures/inference/qwen35/joined.tsv) match the original
on MSVC and all three GNU loaders, not the older frozen reference
which does not support this layout. No multimodal or MTP execution
is tested or implied.

## Native Rust HF conversion

Use `convert-hf-to-gguf --no-mtp` or `Conversion::prepare_without_mtp`.
This explicit, text-only policy omits auxiliary predictions and the
visual tower. Keep the exact snapshot and directory name above.

```text
cargo run --locked --release -p llama-convert --bin convert-hf-to-gguf -- /data/Qwen3.5-0.8B --no-mtp --outtype f16 --max-working-mib 128 --outfile /data/Qwen3.5-0.8B-F16.gguf
cargo test --locked --release -p llama-convert --test qwen35
cargo run --locked --release -p llama-inference --example verify_ssm_models -- /data --qwen35-f16
```

Set `LLAMA_TEST_QWEN35_HF` to the input directory and run
`cargo test --locked --release -p llama-convert --test qwen35 -- --ignored`
for the optional official snapshot replay. It checks the source hash
first and hashes both complete Rust streams without retaining extra
copies. The 10,942,908-byte vocabulary output must match
`848675bba3dccd0d163a749c493903f8c087791a2a3b2e7d20c147ee776bccff`.
The F16 file must match
`2ed47c38825fa519143e69f698ce2d0ff4d7d01eb0f03bf92c9da368308ce947`
over **all 1,516,742,752 bytes**, including alignment, metadata and
752,393,024 stored parameters. The 128 MiB setting is a per-tensor
allocation budget, **not** a process RSS limit. Large plain contiguous
F32, BF16 and F16 matrices use a reusable buffer of complete rows.
Per-block quantization boundaries and component-level promotion tails
are preserved. Concatenated or permuted projections still use the
whole-component budget.

The converter checks source geometry, layer lists or periodic schedules,
canonical names, required tensors and both halves of shared projections.
It rearranges grouped value-head order to cyclic order for QKV, Z, rates,
decay, time bias, convolution and output columns. Q and K prefixes stay
unchanged. Norm offsets exclude the linear output norm.
See [state decay](SSM_DECAY.md) for the rounding policy. Only plain dense
sources with equal key/value state sizes, default rotary scaling and the
supported attention layout are admitted. No multimodal inference,
adapter export, prequantized inputs, MoE conversion or `--fuse-qkv` for
full attention is claimed.

The tokenizer recognizes the exact Qwen3.5 expression, which extends
letter spans with Unicode marks but leaves the optional prefix unchanged.
Native Tokenizers 0.22.2 `Split` captures removed `\p{M}+` and `\P{M}+`
independently over all Unicode scalars in 32,768-scalar chunks, skipping
surrogates. These partitioned the input exactly. Tests cover the entire
1,114,112-byte mark indicator (surrogates zero, 2,501 marks) plus ten
independent boundary probes.

### Independent conversion fixtures

`crates/convert/tests/qwen35.rs` reconstructs three untrained
`HybridProbe` sources with the pinned GPT-2 test vocabulary: tied dense,
untied grouped, and periodic text. The two wrapped cases include unused
vision and MTP weights. Run the original `2b4e7f6` converter with
`--no-lazy --no-mtp --model-name HybridProbe`, one file for each
`--outtype` (f32, f16, bf16, q8_0) and a separate `--vocab-only --outtype f32`.
The [15 whole-file hashes](../fixtures/inference/qwen35-convert/reference.tsv)
cover 86,105,063 bytes. The original CPU library ran the same eight-token
batch above on the 12 non-vocabulary files. [CPU receipts](../fixtures/inference/qwen35-convert/cpu.tsv)
hash eight logits rows followed by eight hidden rows (4,824,672 logits
and 3,072 hidden values across those files per math environment). GNU
2.35 and 2.39 matched one another; GNU 2.43 and MSVC use separate keys.
