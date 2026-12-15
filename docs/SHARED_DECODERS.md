# Shared generation through a fresh decoder session

Recovered from [draft #1](https://github.com/adybag14-cyber/rust-llama/pull/1)
at `24b3456aaf84a2bbcc23bda02a7b4d0d98402706`, scoped to CPU generation.
No CUDA backend or dynamic plugin is linked by this change.

Most callers should use `Model::generate`. It uses a lazy, private CPU
session and the same sampling, UTF-8 and stop handling as the optional
`Model::generate_with_session` entry point. The trait's external caller
must already have equivalent weights, tokenizer IDs, final vocabulary
order and context semantics. Shape compatibility does not check identity.
Passing an arbitrary implementation is *not* a sandbox or a loader.

The initial session must be empty, have the exact model vocabulary
and at least the model's context capacity. The normal zero-generation
limit reports prompt usage without calling the decoder. Otherwise the
first call consumes the whole prompt; later calls consume a single sampled
token only when the next row is needed. The driver validates both the
committed token count and every finite vocabulary logit before sampling.
It does not evaluate the last emitted token merely to fill a cache.
Discard the session after any call, including errors or cancellation;
earlier streamed text cannot be taken back.

Run `cargo test --offline --locked -p llama-inference --test generation_session --test session_adapter`.
This includes the preserved tiny Qwen2/EOS and BERT validation regressions,
plus an independently implemented in-process CPU caller using the public
logit API. The caller compares seeded generation, exact stop behaviour,
reuse rejection, early cancellation, invalid dimensions, missing commits
and malformed logits on both prefill and decode. The latter tests check
interface contracts, not a second native numerical reference.
