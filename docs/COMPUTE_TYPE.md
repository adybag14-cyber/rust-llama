# Captured matrix output types on the scalar CPU

[Reference build](UPSTREAM_20261214.md): official llama.cpp
[e1d0e16f](https://github.com/ggml-org/llama.cpp/tree/e1d0e16f7e9c7cc7917258709e21989f0ecfd093).
The [Rust graph](../crates/tensor/src/graph.rs) defaults to F32.
`Graph::set_compute_type` selects F32 or BF16 for **subsequent**
matrix products. `Graph::set_type` changes one such node before another
node consumes it. Invalid types and foreign IDs are errors. Existing
evaluated tensors and input views stay immutable. A logits projection can
therefore keep F32 output in an otherwise BF16 matrix chain.

```rust
use llama_tensor::{DType, Graph, Op, Result, Tensor};

fn project(w: Tensor, q: Tensor, out: Tensor) -> Result<Tensor> {
    let mut g = Graph::new();
    let w = g.input(w);
    let q = g.input(q);
    let out = g.input(out);
    g.set_compute_type(DType::BF16)?;
    let hidden = g.op(Op::MatMul, &[w, q])?;
    let logits = g.op(Op::MatMul, &[out, hidden])?;
    g.set_type(logits, DType::F32)?;
    g.evaluate(logits)
}
```

The [CPU path](../crates/tensor/src/cpu_matmul.rs) addresses strided
weight rows directly. It packs an activation once per RHS row and reuses
it across all channels and broadcast expert slots. It does not materialize
a full expert bank or an intermediate F32 output tensor for a BF16 result.
F32 and BF16 activations can be packed to the native dot type; dense
products also admit F16 when the dot type is F32. Routed F16 input is
not supported. A missing expert (ID -1) leaves positive zero.
`MatMulScaled` accepts a third F32 tensor with one global or one
per-channel multiplier. `MatMulIdScaled` accepts a fourth F32 tensor,
global, per-expert, or indexed by channel and expert. These are weight
scales only: for BF16, **store and round the dot first, then multiply and
round again**. The separate fill path also accepts BF16.

This is the Rust graph API, not new ggml C exports. No claim covers an
activation scale argument, fused tile kernels, SIMD backends, changed
convolution lowering, all operators consuming BF16, or device parity.

## Independent complete-output test

```sh
cargo test --locked --offline -p llama-tensor --test compute_type
cargo test --locked --offline --release -p llama-tensor --test compute_type
```

The [test](../crates/tensor/tests/compute_type.rs) compares complete
little-endian data, not statistics, tolerances or only selected outputs.
Separate official MSVC and GNU shared-library builds gave identical
[output bytes](../fixtures/tensor/compute-e1d0e16f/rows.bin) for all
179 graphs (56,964 elements, 170,472 bytes, SHA-256
`1210eee2c8d1636fde81e46ae9ce90ca0144a7a579e59f083a5c5d3aa4a606e6`).
The Rust test also checks invalid type transitions, foreign IDs,
noncontiguous scales, offset views, empty products, invalid routes,
cancellation and composition.

To reproduce without using a Rust expectation:

1. Use the two builds described in the reference document. A temporary
   external consumer of `ggml.h`, `ggml-cpu.h`, `ggml-alloc.h` and
   `ggml-backend.h` sets one CPU thread. For each case initialize
   a 1 MiB no-allocation context with default compute type F32. Allocate
   via `ggml_backend_alloc_ctx_tensors` **after** building the nodes,
   then populate the inputs. Submit a graph with only the target's
   dependencies. Synchronize, check contiguous storage and append all
   `ggml_nbytes` of the result, without framing.
2. Loop in order over left dtypes F32, F16, BF16, Q4_0, Q8_0 and Q4_K;
   then RHS F32 and BF16; then dense and routed; then output F32 and
   BF16; then scale mode 0, 1, 2 plus 3 for routed only. Width K is
   256 for Q4_K, 32 otherwise. Use `ggml_mul_mat_ext` for dense
   [K,19,2,1] × [K,3,4,2], and `ggml_mul_mat_id_ext` for routed
   [K,19,3,1] × [K,2,3,1] with I32 IDs [4,3] stored as
   `2 0 1 -1 0 1 2 1 -1 2 2 0`. Set no RHS scale. At flat index
   i, use `((53*i + 17*floor(i/7) + 13*salt + i*i%31)%251 - 125)/64`
   with salt 3 on weights and 5 on RHS. Use F32 directly or
   `ggml_quantize_chunk` on all complete rows with no importance
   matrix. For mode 0 omit the left scale; otherwise use [1] for mode 1,
   [19] dense or [3] routed for mode 2, [19,3] for mode 3. Factor i
   is `(73 + (17*i + 3)%55)/128`, negated when i%3 equals 1.
3. For even modes set the compute type to the requested output before
   creating the product. For odd modes use the opposite, verify the
   initial type and then call `ggml_set_type`. Change the context
   default to the opposite type and verify the existing type and
   innermost stride. Append four extra dense products with F16 RHS:
   for each F32 then BF16 output, use F32 weights with scale mode 2,
   then F16 weights with mode 1.
4. Append seven `ggml_fill` outputs using BF16 [5,3,2,2], salt 8,
   and values +0, -0, 257/256, -257/256, 259/256, -259/256,
   0.00001234567, each converted to F32 before the call.
