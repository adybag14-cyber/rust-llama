# Embedded model and adapter streams

`llama_model_load_from_file_ptr` and `llama_adapter_lora_init_from_file_ptr`
use the exact frozen signatures on 64-bit Windows/MSVC and Linux/GNU. The
caller provides a binary, seekable, regular file from the same CRT. The
logical position must point at the GGUF magic. Keep the stream exclusively
available throughout the call (including callbacks). No ownership changes:
only the caller closes it. The returned model and adapter own the loaded
values; closing and removing the source **before** decoding is supported.

AUTO mode (-1) additionally requires the first shard's absolute tensor
data offset to be aligned to 32 bytes, including for vocabulary-only
loads. Set load mode 0 for ordinary embedded, unaligned input. This is
the measured CPU admission rule, not a claim of memory mapping. Adapter
loads continue to use the ordinary mode. See the [embedded replay](../../docs/GEMMA_C_REPLAY.md).

The Rust reader obtains a duplicate of the actual open OS handle, not the
filename. It accounts for CRT read-ahead before reading. Header offsets and
alignment are relative to the embedded magic; tensor seeks are absolute and
validated against the entire file. Header budgets exclude container prefixes.
Single-file loading rejects requests for additional shards. It does not scan
for a magic value, negotiate a container format, mmap, retain the FILE*, or
make an unbounded copy. The end of the file, not a caller-implied subrange, is
the outer bound. The ordinary model/adapter and tensor limits still apply.
The native header makes no promise about the final cursor: use an explicit
seek before a subsequent read. The Rust guard attempts to restore the starting
position on both success and failure. This deliberately differs from incidental
buffer positions observed on the two source platforms.

## Reproduction

1. Use `fixtures/ffi/adapters/inputs/model-four.gguf`. For each offset
   0, 1, 13, 32, 65, prepend that many ASCII x bytes and append ASCII tail.
   Do the same separately for `multi-0-1.5`, `embedding-1`, `multi-30-None`,
   `metadata` and `bad-arch` adapters (all `.gguf`). Seek to one byte before
   a nonzero offset and consume one byte with `fgetc` to exercise read-ahead.
2. Load with zero GPU layers, eager load mode 0 and no extra buffers. Close
   each stream after reading. Check vocabulary size 512, adapter scalar counts
   4, 4, 3, 19 and rejection for the mismatched architecture. Test vocabulary
   mode at each offset, wrong starting position for every nonzero prefix,
   and null streams.
3. For each accepted adapter, create a fresh n_ctx=64, n_batch=n_ubatch=8,
   one-worker F32 KV context, no flash or offload. Set scale 0.7f, decode
   [1,2,3,4] and read the final logits. The platform-specific SHA-256 values
   over little-endian F32 words are in `src/file_stream.rs`.
4. Run `cargo test -p llama-ffi --lib file_stream` and
   `cargo test -p llama-gguf --test split_limits embedded_`. The latter also
   checks a 65,539-byte prefix, header limit, out-of-file and truncated
   tensor ranges, physical lengths, and refusal to discover siblings.

The external frozen-header caller produced 34 status/vocabulary/adapter rows
and 10,240 compared logit words per build. Both Rust debug and release matched
the corresponding original per host, for MSVC and GNU x86-64. Source files
used to rebuild the old reference were verified against the frozen file
ledger; header SHA-256 `a806cb05ff2f218945acefc0d5e49681f41d76af5d7ef7613d954fc18c81fe2a`.
The GNU reference requires the documented scalar profile: no native ISA
selection, AVX, AVX2, FMA, SSE4.2, BMI2, F16C or OpenMP. A separate GNU run
with SSE4.2/F16C/BMI2 enabled gave the same statuses but different numeric
words. There is no cross-ISA bit-equality claim.
