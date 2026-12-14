# Causal decoder embeddings and sequence pooling

The Rust `Model::embed_tokens` API, `rust-llama embed` command and
`llama-server --embeddings` now expose the final normalized hidden states
of the admitted causal decoders. These are **not** generation logits or
classifier scores. This does not turn a generative model into a trained
retrieval model, and does not make its attention bidirectional. BERT
continues through its own encoder and optional classifier.

```console
cargo run --release --offline --locked -p rust-llama-cli --bin rust-llama -- embed -m fixtures/inference/tiny-qwen2-separate.gguf --tokens 1,4,5,11,3,7,4,15 --pooling mean
```

* The high-level API pools the complete request along one continuous
  sequence. Input chunks are at most 512 tokens; prior KV/recurrent state
  is carried forward. Raw output storage has a separate 256 MiB payload
  bound. The runtime state budget is unchanged. Empty inputs, out-of-range
  IDs, over-context prompts and decoder ranking are rejected. Cancellation
  returns no partial response.
* GGUF `ARCH.pooling_type` must be UINT32. Values 0/1/2/3 select per-token,
  mean, first or last. Missing or UINT32_MAX means unspecified; absent
  an override that resolves to per-token output. The CLI prints raw values.
  The HTTP routes keep their established normalization and shape rules.
* The C ABI uses the **native microbatch** contract, not the high-level
  complete-request reduction. Enable embeddings and select `MEAN`, `CLS`
  or `LAST`. `llama_get_embeddings_seq` returns the latest pool for each
  participating sequence, or null for a missing sequence. Ask for per-token
  embeddings with `NONE` instead. CLS chooses the first row at the smallest
  position; LAST chooses the last row at the largest position. MEAN uses a
  rounded F32 reciprocal and F32 products summed in F64. Every shared prefix
  row contributes to each participating sequence.
* A second pass through the exact native planner runs inside the decode
  transaction. The additional indices, sequence vectors, map overhead and
  scratch are budgeted before execution. Pooling failure or downstream
  rejection does not commit KV state or replace successful pooled outputs.
  A causal C context still requires an admitted native decoder; this is
  not a recurrent C cache implementation. No decoder rank/classifier head
  or noncausal embedding architecture is inferred.

## Independent reproduction

The [normal decoder builders](NATIVE_DECODERS.md) supply 93 generated
GGUFs. For each, use the 261cd49c C header and the unchanged scalar CPU
engine from the [first pin](UPSTREAM_20261213.md). Use one thread, F32 K
and V, flash off, context and logical batch 512, all eight output flags set,
and one `llama_decode` of IDs `1 4 5 11 3 7 4 15`. Each pooling mode starts
in a fresh context. Read `llama_get_embeddings_seq` for each sequence in
ascending order, and check an absent sequence separately. Serialize the
F32 words as little-endian bytes without a header. Within each layout use
MEAN, then CLS, then LAST.

| Layout | Physical microbatch sizes in order |
| --- | --- |
| Sequence 0, positions 0 through 7, separate KV | 8, 3 |
| Interleaved 0/1 with position i/2, separate KV | 8, 4 |
| Same, unified KV | 8, 4 |
| Shared prefix at 0 and 1, then interleaved at i/2 + 1, unified KV | 8, 4 |

The [digests](../fixtures/inference/native-decoders/causal-pooling.tsv)
cover the first layout at size 8 alone (complete), then all eight settings
in table order (microbatches). Both Windows MSVC and Linux GNU release
libraries matched their own 62,832 C++ words exactly; the host-specific
math is not interchangeable. An attempted additional separate-stream
control with two sequences and microbatch size 3 asserted in the C++
graph builder, so it provides **no** oracle and is excluded. No thresholds
were fitted. A separate real loopback server test compares all 24 raw
Qwen2 word bits over three OpenAI-compatible base64 responses.

```console
cargo test --release --offline --locked -p llama-inference --test gemma --test moe --test rope_scaling --test domynedge --test transformer
cargo test --release --offline --locked -p llama-server --test embedding_http causal_qwen2
```
