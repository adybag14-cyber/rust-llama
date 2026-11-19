# Frozen native CPU threadpool corpus

These expected values were captured independently from unmodified frozen
llama.cpp/ggml libraries. They were not generated from Rust outputs.

`reference-msvc.json` and `reference-gnu.json` contain the real C layout/default
observations, parameter comparisons, model inputs, pool settings, context worker
settings and stage results. The corresponding `.bin` files concatenate the
original raw float32 words in little-endian order. Every stage has a byte
`offset` and a float32-word `count` into its profile's binary file. Each profile
has 25 cases, 125 execution stages, and 73,744 words.

The settings array is `[generation_workers, batch_workers, generation_capacity,
batch_capacity, poll, paused]`, optionally followed by `[flash, microbatch]`.
Absent optional entries select flash enabled and microbatch eight. Capacity zero
means a null pool. The five stages execute 4, 1, 3, 2 and 1 tokens respectively:
initial attachment; explicit generation pause/resume; swapped context worker
settings; detachment; reattachment with a null batch pointer. The final Llama
case uses two-token microbatches. A separate case per family uses admitted
single-thread nonflash execution.

`provenance.json` records the frozen archive digest, source and oracle hashes,
input model hashes, library hashes, exact invocation arguments, original capture
hashes and packing description. The small Llama and BERT input models already
live at `fixtures/ffi/native-context-model.gguf` and
`fixtures/ffi/encoder/plain.gguf`; their original fixture provenance remains
applicable. The source/reference builds and executable caller remain outside
the product. An inert caller text and bounded validation records are retained
under `evidence/2026-11-14/c-threadpool`.

Both profiles use the native CPU threadpool with OpenMP disabled. The earlier
MSVC OpenMP reference faults when a pool is smaller than requested graph
threads, and is not the source of these native-threadpool expectations.
See `crates/ffi/THREADPOOL.md` for scheduling, ownership and admitted behavior.

The permanent Rust replay is `threadpool_reference_tests` in `llama-ffi`. It
compares every word exactly for the current compiler profile and separately
checks actual Llama worker partitions. The local fixture manifest covers all
retained files in this directory and is discovered by `cargo xtask fixtures`.
