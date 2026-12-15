# CPU Gemma native-context replay

These are **synthetic** native C context inputs. They are not a Gemma-2B
checkpoint run and do not add a new architecture to the decoder count.

[Original corpus](https://github.com/adybag14-cyber/rust-llama/tree/24b3456aaf84a2bbcc23bda02a7b4d0d98402706/fixtures/ffi/gemma-context)
and [operation checker](https://github.com/adybag14-cyber/rust-llama/blob/24b3456aaf84a2bbcc23bda02a7b4d0d98402706/crates/ffi/src/gemma_context_reference_tests.rs).
The archived JSON and packed expected bytes remain unchanged. The
[manifest](gemma-ffi-cpu-fixture-manifest.tsv) covers their hashes. They
use the unchanged draft Gemma synthetic input pool (37,734,048 bytes), included in this manifest. Loading
the data checks sizes and digests before interpreting offsets or passing
any input to the C functions.

Each profile has 75 requests:

* 52 positive cases on 18 tiny models. Require 524 decodes and compare
  all 458,240 logit words, 14,060 embedding words and 17,327,064 bytes
  of context state exactly. Check sequence transformations, continuation
  after 250 snapshot saves, and 123 session saves. Verify packed caches
  were not materialized by execution.
* Three checked cancellation/invalid-input cases, with nine decode
  steps and 4,096 expected logit words.
* Twenty deliberately **unsupported** non-flash multiworker requests:
  the original accepts these, while this port requires rejection with
  a clear diagnostic. Do not add them to the positive parity tally.

The historical archive predates native Gemma2 window support. Its old
Gemma2 rejection input is now an admission test, not a differential
claim. Saving a Gemma model through the dense Llama saver is still an
error and must leave no file. These current controls are independent
of the 75 synthetic requests.

Run the following in both debug and release on Windows x86-64 MSVC
and GNU/Linux x86-64. Windows GNU is not a measured flash profile.
On that extra target, require exact non-flash replay against the Windows
archive (18 positive cases: 180 decodes, 160,768 logit and 4,460 embedding
words, 606 context states; plus two checked cases). Assert the specific
unmeasured-profile diagnostic for the other 35 automatic/flash requests
and the Gemma2 flash context, not just a null return. Keep the 20
multiworker rejection controls. Neither refusal is execution parity.
Windows MSVC and GNU/Linux retain the full positive and checked counts.

~~~sh
cargo test --offline --locked -p llama-ffi --lib gemma_context_reference_tests:: -- --test-threads=1
cargo test --offline --locked --release -p llama-ffi --lib gemma_context_reference_tests:: -- --test-threads=1
~~~

## Rust-owned stream controls

The five `llama-gguf` integration tests adapt draft #1’s
`crates/gguf/tests/owned_file.rs` to the current API. The physical file
length and shard data offset include the prefix; **alignment is relative to
the GGUF magic**. A rename-and-replace after parsing must not retarget
subsequent tensor reads. Both owned handles and memory images reject
declarations for missing siblings, even if the configured shard budget is
larger. This deliberately preserves the current single-source contract;
the draft tolerated incomplete split declarations. Range, truncation and
metadata/tensor resource limits remain enforced. These tests are separate
from the following borrowed C-stream cases.

~~~sh
cargo test --locked -p llama-gguf --test owned_file
~~~

## Embedded model and adapter streams

The draft's [GNU and MSVC captures](https://github.com/adybag14-cyber/rust-llama/tree/24b3456aaf84a2bbcc23bda02a7b4d0d98402706/fixtures/ffi/file-pointer) add cases not covered by the existing stream checks. Keep the current duplicate-handle reader, byte budgets and caller ownership. Use the measured CPU alignment rule **only** for automatic model loading: `load_mode = -1` requires a 32-byte aligned absolute tensor offset. This also applies to vocabulary-only calls. The current shard parser includes the prefix in that offset already. Adding it twice would incorrectly admit a 16-byte prefix.

The two archived JSONs are unchanged, including the compact output table.
The [manifest](embedded-file-c-fixture-manifest.tsv) pins the published
files; the original provenance hashes instead describe larger captures
before repeated output rows were deduplicated. The replay indexes into
the five archived vectors, not a newly generated output.
During import, expanding every output and mapping native_position to
position reproduced the full objects in the original [captures](https://github.com/adybag14-cyber/rust-llama/tree/24b3456aaf84a2bbcc23bda02a7b4d0d98402706/evidence/2026-11-13/c-context-file-api), checked against both raw source digests. Each profile has 48 model cases, 24 adapter cases and two null-argument controls. The loader comparisons exercise 38 output rows/tables, totalling 14,956 F32 words after the source stream has closed. The reader retains explicit cursor restoration; incidental positions in the original implementation are not an API guarantee. Truncated inputs are tested with and without the corpus suffix. The suffix is part of the container in the first case; it is not diagnostic data the reader should discard.

The separate portable check validates the prefix and absolute-offset arithmetic against both model tables and an additional 16-byte control. It does **not** qualify a foreign CRT. The actual borrowed-stream tests run on x86-64 Linux GNU and Windows MSVC only. No real weights or remote service are used.

~~~sh
cargo test --offline --locked -p llama-ffi --lib file_stream -- --test-threads=1
cargo test --release --offline --locked -p llama-ffi --lib file_stream -- --test-threads=1
~~~
