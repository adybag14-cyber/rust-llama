# Reuse of explicitly materialized F16 weights

The C++ comparison data are the existing GGQH0001, GGQM0001 and GGQX0001
corpora in the quant crate. The four Rust tests were adapted from
[draft #1](https://github.com/adybag14-cyber/rust-llama/blob/24b3456aaf84a2bbcc23bda02a7b4d0d98402706/crates/model-runtime/tests/f16_cache.rs).
All expected words and the old generic-versus-graph comparison rules remain
unchanged. These are synthetic scalar contracts, not throughput benchmarks.

A multiply of packed F16 weights **does not** allocate a dense matrix.
Without an existing decoded view, it still streams half words through
the ordinary packed dot. Once a caller has requested and published that
view, projection can skip the repeated half conversion. Reading the
immutable cache is opportunistic: a racing first decode never blocks
a cold reader and either route returns the same bits. Both routes round
each product to binary32, add in binary64 from positive zero and round
the result to binary32. BF16, F8 and block formats still use their own
activation and accumulation rules even when the cache is populated.

Run `cargo test -p llama-model-runtime --test f16_cache`. The 68 batched
graphs compare 6,168 output words on both cold and warm paths, including
two seven-column BERT inputs. Two further corpora exercise 642 cases
across all 29 matrix dtypes before and after materialization. Shape,
overflow, subnormal and signed-zero checks and independent owned clones
cover non-graph edges. The output reserve remains fallible. No new
weight storage, eager cache, persistent state format or model family
is implied.
