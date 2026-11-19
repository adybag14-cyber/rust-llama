# Qwen3-MoE CPU implementation

This source slice adds `qwen3moe` loading and autoregressive execution to the
Rust inference facade and strict transactional `Context`. It reuses the dense
Qwen3 attention implementation and the maintained tensor engine for expert
routing and arithmetic. Registering this slice does not close the full model,
native C context, CUDA, pretrained, application or full-port requirements.

## Frozen source contract

The reference is the user's frozen llama.cpp archive, SHA-256
`2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122`.
The architecture file is `src/models/qwen3moe.cpp`, SHA-256
`b8bf18886ed22dbf79bed46211e41a0923858dbdf07a020b2e68ddde9d9caa2f`.
The generic loader, `create_tensor_qkv`, `build_moe_ffn`, CPU indexed matrix
kernel and full argsort implementation supply the shared contracts. The existing
upstream license and notice apply to this translation.

The architecture uses the Qwen3 attention graph: independent query width,
learned per-head query/key RMS normalization, equal key/value head widths,
full-head NeoX RoPE and the source attention scale. Separate projections apply
each present bias. Fused QKV uses its own bias if present; otherwise all three
separate biases must exist before any is applied. The output projection may
reuse the token embedding or have separate weights.

For every normalized token, the expert graph preserves this order:

1. Multiply by `ffn_gate_inp.weight` and apply softmax across all experts.
2. Execute full descending argsort over all expert probabilities, then view
   its first selected-count indices with the full sorted row's strides. This
   is the frozen `ggml_argsort_top_k` contract. The distinct `ggml_top_k`
   operation's partial-sort/first-two-swap behavior is not used by this model.
3. Gather the selected probabilities, sum the selected row, clamp that sum to
   at least `6.103515625e-5`, and divide each selected probability by the sum.
4. Run indexed gate/up matrices, compute `SiLU(gate) * up`, then run the indexed
   down matrix. Each bank keeps its storage type, so activation conversion and
   packed dot-product arithmetic use the same maintained indexed kernel.
5. Multiply each selected expert's output by its normalized routing weight.
   Start with slot zero and add later slots from left to right in F32. The
   single-slot path explicitly makes its view contiguous.

The frozen Qwen3-MoE loader leaves expert weight scale at zero, which means no
extra scaling, and does not load a SwiGLU clamp override. Arbitrary GGUF keys
with those names remain ignored. Applying them would alter the frozen graph.

`Qwen3MoeModel::trace_experts` exposes the router logits, all probabilities,
selected IDs, normalized selected weights, weighted expert outputs and ordered
sum. It executes the same expert DAG used by normal decoding, with additional
targets retained for independent comparisons.

## Loading and admitted shapes

The loader accepts 1 through 512 layers, 1 through 1024 experts and a positive
selected count no greater than the expert count. The expert count is a UINT32
scalar. Selected counts, expert feed-forward lengths, ordinary feed-forward
lengths and query/KV head counts may be UINT32 scalars or uniform UINT32 arrays
whose length equals the layer count. Varying layer arrays are explicitly
unsupported in this slice.

The effective expert width is the explicit nonzero
`qwen3moe.expert_feed_forward_length`. Otherwise it is ordinary feed-forward
length divided by selected expert count using integer division. The original
does not require divisibility; a positive explicit expert width also permits
the ordinary feed-forward metadata to be absent.

Expert group counts zero or one use ordinary selection, subject to the
source's requirement that the group count be smaller than the expert count.
Group counts above one require a separate group-selection graph and are
explicitly unsupported. The typed group-used metadata is inactive for counts
zero or one, as in the frozen graph.

Required expert tensors have GGML shapes `[embedding, expert_ff, experts]` for
gate/up and `[expert_ff, embedding, experts]` for down. They are immutable,
contiguous tensor banks. The router is `[embedding, experts]`. Active norms and
biases require F32 storage. Inactive partial fused-bias groups preserve the
dense Qwen3 loader's original handling.

Expert banks use the existing scalar CPU matrix type admission. F32 is loaded
through the endian-aware GGUF reader; F16/BF16 big-endian words are converted
to the kernel's byte order, and the supported byte-sized F8 encoding needs no
word swap. Other big-endian packed banks are explicitly unsupported. Admission
of a storage format alone is not independent qualification of every possible
model and quantization combination.

The shared `GgufSet` owns primary metadata and per-shard tensor offsets. All
remaining tensors are checked after loading. Unconsumed scale/input-scale
tensors, expert adapters, additional projection tensors and other unsupported
arrangements return errors instead of being silently omitted. Expert LoRA
matrices are not exposed as ordinary two-dimensional adapter destinations;
supported attention, router and output matrices retain the shared adapter
mechanism.

Noncausal attention, nonzero sliding-window metadata, unequal key/value head
lengths, partial or scaled RoPE, pooling/reranker modes and nonuniform layer
dimensions remain outside this route. Shared load preflight also rejects
unimplemented auxiliary model types and graph features.

## State and resource behavior

Strict `Context` uses the actual `kv_heads * head_dim` width for cache growth,
truncation, sequence copying, checkpoints and serialization. The model
fingerprint includes the architecture tag, effective dimensions, all ordinary
weights, expert bank types/shapes/bytes and layer count. States cannot be
restored into a model with changed expert weights.

The existing transactional context machinery commits complete batches.
Cancellation is checked at the existing per-layer attention/FFN boundaries
and before final output; expert DAG evaluation itself does not add finer
callback points. Cancellation and execution failures discard the transaction.

The inference decoded-weight budget counts every expert's logical F32 bytes
before loading. Compact expert banks retain their original bytes; validation
may temporarily decode one bank to check finite values. The decoded-weight
allowance does not cover all packed bytes, execution scratch, tokenizer state,
outputs or allocator overhead. The strict context's separate state budget
continues to cover its owned state and copies, with the existing exclusions.

Native C-compatible `NativeContext` and CUDA intentionally do not admit this
variant yet. They need their own physical cache, scheduling, scratch-resource
and independent numerical contracts. This implementation does not claim
server admission through a native-context-only provider.

## Independent comparison

The source change includes ordinary runtime/loader regressions, the
`qwen3moe_original` corpus test and a separate `qwen3moe_check` verifier.
These definitions are not a native-pass claim.
Numerical qualification requires a successful replay of separately captured
original outputs under each declared host profile.

The frozen original-first recipe defines 21 small deterministic GGUF variants.
The original GGUF writer and quantizers generate the model bytes once; both
the MSVC and GNU original callers consume those identical bytes. Cases cover
top-1/2/3/all-expert routing, tied router logits, cancellation-sensitive slot
addition, F32/F16/Q4_0 expert banks, F16/Q4_0 attention matrices, separate/fused
bias precedence, tied/untied output, independent head width, explicit expert
width, floor-division fallback, uniform arrays and ignored metadata keys.

For each layer, three fixed normalized inputs capture every observable expert
stage. Both complete-model schedules use eight fixed tokens: one token at a
time and a four-token prefill followed by single-token decode. Every vocabulary
logit and greedy ID is retained. The verifier requires exact F32 words and IDs
for the expert graph stages. Model logits use the predeclared bound
`2e-4 + 2e-5 * abs(reference)` with exact greedy IDs; it also reports exact-word
counts and the largest error. Neither tolerance nor expected data is derived
from Rust output.

The verifier requires full lowercase SHA-256 values for both inputs, checks
them before and after execution, bounds input sizes and geometry, and rejects
missing, reordered or trailing capture data. Its `msvc`/`gnu` profile argument
must match the independently compiled target. Reference provider paths,
library hashes, compiler flags and owner/process closure remain external
qualification evidence; the verifier alone cannot establish those facts.

The [retained corpus](../fixtures/inference/qwen3moe/README.md) contains all
21 common models and 42 original captures. Its 65 files, including README and
provenance, have exact length/hash declarations in
[qwen3-moe-fixture-manifest.tsv](qwen3-moe-fixture-manifest.tsv), discovered by
`cargo xtask fixtures`. The ordinary test invokes the same comparison routine
as the standalone verifier and does not run an original provider.

Run focused checks through the existing bounded build owner:

```sh
cargo test --offline --locked -p llama-model-runtime --test qwen3moe --test qwen3 --test runtime
cargo test --offline --locked -p llama-inference --test qwen3moe_loader --test qwen3moe_original --test qwen3
cargo build --offline --locked -p llama-inference --example qwen3moe_check
qwen3moe_check MODEL.gguf MODEL_SHA256 ORIGINAL.bin ORIGINAL_SHA256 msvc
```

Use `gnu` with the matching GNU executable and original capture. The five
runtime regressions exercise invalid banks/counts, prefill/decode equivalence,
cache growth, cancellation rollback across multiple sequences, checkpoint and
fork/truncate behavior, changed-expert state rejection and unsupported expert
LoRA/native-context admission. Four loader groups check metadata precedence,
uniform arrays, invalid types/counts, ignored source keys, unsupported options,
extra tensors, active norm storage and the decoded-weight budget. Existing
dense Qwen3 tests remain required after extracting the shared QKV loader.

No pretrained Qwen3-MoE weights or quality claim are included. Small original
fixtures can qualify the measured graph domain within the workspace storage
limit; pretrained validation and all broader port gates remain open.
