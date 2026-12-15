# Initializing a model from a tensor callback

`llama_model_init_from_user` now constructs a real dense Llama CPU model
without a weight file, temporary directory or C/C++ runtime. The C ABI
uses the **frozen** headers. This is a restricted producer-facing slice,
not a general implementation of gguf, ggml or every virtual architecture.

## Input and ownership

Use one Rust shared library throughout. The metadata handle must be from
its `gguf_init_empty` or an [owned GGUF header constructor](RECOVERED_CPU.md).
The latter imports a **header**, not payloads. Set `gguf_init_params.ctx`
to null: no companion `ggml_context` is created. Strings, arrays, names,
types and metadata are owned copies. The original file or input bytes need
not survive the import. The corresponding metadata handle can be freed
after initialization with `gguf_free`; keep it live and unchanged for the
duration of the call itself.

The [supporting functions](COVERAGE.md#user-model-helpers) cover the
primitive GGUF setters, string and primitive arrays, key lookup/removal,
and dtype replacement for an existing tensor name. Replacing a key moves it
to the end. Array inputs are native C scalars or a pointer list for strings;
data and key pointers must be valid for the given lengths. Invalid writes
leave prior fields unchanged. Void functions use the existing thread-local
diagnostic: clear before calling, check afterward.

For example, a small manual CPU fixture uses the following metadata:

| Key | GGUF type | Example |
|---|---|---|
| `general.architecture` | STRING | `llama` |
| `tokenizer.ggml.model` | STRING | `no_vocab` for integer-token input |
| `llama.vocab_size` | UINT32 | 128 |
| `llama.context_length` | UINT32 | 256 |
| `llama.embedding_length` | UINT32 | 256 |
| `llama.block_count` | UINT32 | 2 |
| `llama.attention.head_count` | UINT32 | 2 |
| `llama.attention.head_count_kv` | UINT32 | 2 |
| `llama.feed_forward_length` | UINT32 | 384 |
| `llama.attention.layer_norm_rms_epsilon` | FLOAT32 | 0.00001 |

`no_vocab` has no public token-text table. Its nominal output width
nonetheless controls logit addressing, sampling and extended batches.
A regression test requests every output of 3/1/4-token microbatches;
formerly the first row repeated within each multi-token call.

## Callback contract and supported scope

Use the regular model defaults with CPU placement. The virtual path
overrides file mode, disables extra buffer types and skips file-progress
callbacks. Vocab-only mode requires no tensor callback. The model's
file-backed parameter count and size are **zero**, matching the original
empty weights map; that does not mean the model uses zero memory.
The model saver rejects virtual models and projection-scale tensors
rather than lose their semantics.

For a full load the callback is synchronous on the calling thread. Each
borrowed `ggml_tensor` describes one dense, contiguous allocation, initially
zeroed and aligned to 64 bytes. A callback must fill its bytes through
`tensor->data` or `ggml_backend_tensor_set`. Its shape, name, pointers,
type and all other descriptor fields are read-only. The buffer field is a
non-null **opaque tag**, never a native backend. The transfer helpers,
`ggml_get_name`, `ggml_nelements` and `ggml_nbytes` are for the active
descriptor on that thread only. Do not retain pointers or reenter, mutate
or free borrowed objects. Bounds, failed transfers, changed descriptors
and inconsistent repeated rotary payloads abort construction. The caller
still owns the validity and exclusivity of all memory it supplies. A
failed model load cannot undo any external side effects of a callback.

The implementation follows the frozen virtual model order, not the input
file's tensor list. Positive optional dimensions **do** produce tensors:
output, Q/K/V and other biases, rotary factors, projection scales and
input scales. Each layer gets a `rope_freqs.weight` callback; the supported
shared rotary plan requires identical factors across layers. Matrix types
default to F32; input descriptors can override to F16, BF16, Q4_0 or
Q8_0. Shapes come from hyperparameters; vectors and scalars require F32.
Fill scales and rotary divisors with 1 for identity, biases with 0 for
none. Never leave rotary divisors at zero.

For both ordinary files and callbacks, dense Llama projection `.scale`
multiplies the attention base product **before** LoRA and bias. The FFN
scales act **after** LoRA and bias, before activation or residual addition.
The frozen graph creates `.input_scale` fields without using them for these
types. They are shape/type/finite checked but are not multiplied a second
time. Distinct effective scales affect CPU state fingerprints; all-identity
scales preserve the original fingerprint.

Only standard dense Llama dimensions, causal attention, shared ordinary
rotary factors and the existing CPU tokenizer/load restrictions are
qualified. No MoE, LongRoPE, custom placement, split files or per-layer
shape arrays. The implementation requires little-endian 64-bit targets.
Limits include 256 layers, 8,192 tensors, 32,768 metadata fields, one
million metadata values, a 32 MiB wire header, a 256 MiB assembled image
and 128 MiB single tensor scratch. Setter writes are also cumulatively
bounded (including replacements). These are separate limits, **not** a
total RSS estimate: owned metadata, final model storage and parser
allocations coexist. A complete checked memory image feeds the same GGUF
and CPU loader as file-based inference.

## Independent verification, 14 December 2026

A separate consumer used the original, unmodified x86-64 C declarations,
one library per process. It compared the frozen CPU libraries to Rust GNU
and MSVC debug/release libraries. The original archive is pinned in
[THREADPOOLS.md](THREADPOOLS.md). The 336-byte tensor's data, name and
extra offsets are 248/256/320; the GGUF parameter pair occupies 16 bytes.
We checked both split backend uploads/readback and direct pointer writes.
Numbers below concern **synthetic callback weights**, not the published
pretrained payloads, even when a published GGUF supplied metadata.

| Input | Tensor callbacks | Logits compared per profile |
|---|---:|---:|
| `fixtures/ffi/native-context-model.gguf` | 65 | 4,096 |
| `stories260K.gguf` header | 158 | 4,096 |
| `stories15M-q4_0.gguf` header (includes Q8_0 output) | 189 | 256,000 |
| Vocab-only tiny | 0 | 0 |
| Tiny from overwritten buffer, unmodified / F16 / BF16 | 65 each | 4,096 each |
| Built from scratch, test and no-vocab tokenizers | 65 each | 1,024 each |

All rows match the original per host. The tiny header capture and its
unmodified buffered variant intentionally duplicate one graph. The
[fixture manifest](../../fixtures/ffi/user-model/fixture-manifest.tsv)
records exact independent captures for replay. For each callback the
record stores I32 type/flags/op/name length, name bytes, four I64 extents,
four U64 strides and I32 byte and element counts. Then come I32 vocabulary
width/call count, U64 model bytes/parameters, I32 description length and
bytes, and all F32 logits for tokens `1+(11*i+7)%(vocab-2)`, i=0…7,
chunks 3/1/4. All fields are little endian. The test reproduces the seeded
input generator, not reference results. The half-precision helper probe
also matched all 65,536 F16 inputs, their round trips and 65,536 additional
F32 bit patterns per host.

```text
cargo test --offline --locked -p llama-ffi --lib user_model
cargo test --offline --locked -p llama-model-runtime --lib base_projection_scale
cargo test --offline --locked -p llama-gguf --lib owned_image
```
