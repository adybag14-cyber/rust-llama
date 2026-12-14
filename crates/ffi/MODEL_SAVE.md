# Saving a loaded dense Llama model

`llama_model_save_to_file(model, path)` writes the pinned upstream
`4a32c88fe947583bd873da67a441138944e690a8` projection, not a copy of the
input file. The function follows the void C signature. Check
`llama_rust_last_error()` immediately for a refusal or I/O error. An
existing destination is replaced only after the completed temporary file in
the same directory has been flushed, length-checked and synced. This is not
a directory-fsync or power-loss guarantee.

The Rust `ModelHandle::save_gguf_as` method also accepts `SaveDialect::Frozen`
for reproducing the original project's `llama-model-saver.cpp` outputs. Two
extra keys in the new spelling are `llama.router_hidden_size` and
`llama.attention.latent_norm_rms_epsilon`. The original dense Llama loader
did not consume four global YaRN settings; the old spelling therefore emits
-1/1/32/1 defaults for extension, attention and the two beta factors.
**Use the current default to preserve those settings.** The GGUF rotary
scaling factor is recovered in the native reciprocal order, including the
zero sentinel for unit scale.

## Contract

* Loaded dense Llama weights only. Reconstruct tensor descriptors in native
  order, including the tied token/output alias, optional biases and a single
  rotary divisor vector shared across layers. Borrow packed matrix storage
  without requantizing it; stream dense scalar rows with bounded scratch.
  Norm and bias storage is limited to F32, F16 and BF16.
* Rebuild the vocabulary from effective token texts, scores, whole attribute
  words, flags, special IDs and ranked BPE pairs. First duplicate merge wins;
  inner rank gaps survive, trailing duplicates do not extend the array.
  The model owns these data and does not need the original path or stream.
* Only the supported `llama` SentencePiece and `gpt2` BPE vocabularies,
  at most 16,384 descriptors, 128-byte tensor names, 1 MiB source name and
  pre-tokenizer strings and a 256 MiB projected vocabulary budget.
  Unsupported saves (including vocabulary-only, BERT, precompiled character
  maps and tensor precision overrides) fail instead of emitting a partial
  model. The independent GGUF writer limits still apply.
* This is a model export, not a general archival round trip. Like the
  reference saver, it does not retain arbitrary metadata, training state,
  attached LoRA adapters, KV entries or split boundaries.

## Checks

`cargo test --locked -p llama-ffi --lib model_save` generates 16 synthetic
variants from the repository's `fixtures/ffi/native-context-model.gguf`.
Cases 0–7: original, no biases, tied output, F16 matrices, altered training
context/RMS/linear scale, padding and token flags, one layer, three layers.
Cases 14–19: explicit YaRN overrides, 32-wide Q8_0 matrices with F32 attention
output, GPT-2 merges, F16 vectors, repeated BPE ranks, FIM/EOT/EOM IDs.
Cases 20 and 21: a single explicit identity frequency divisor and a
non-unit divisor. The identity vector must survive saving even though
its inference fingerprint is equivalent to the implicit default.
Each case removes the input after loading, saves **both** profiles, checks
the entire GGUF SHA-256 against external C++ captures and reloads the
current output with an identical runtime model fingerprint. Separate cases
protect the prior destination on rejected saves and late I/O failure.

For the independent captures, build the frozen and pinned source as CPU
libraries and use the matching header for each. In a C caller use default
model parameters with zero GPU layers, extra buffer types disabled and load
mode NONE. Load each variant, call `llama_model_save_to_file`, then load the
result. Check the parameter count and hash the complete written file,
including inter-tensor padding. On x86-64 MSVC and GNU/Linux both original
libraries agreed across OS for each profile. The same client also exercised
six additional generated models (cases 8–13 from the
[rotary suite](../../docs/ROPE_SCALING.md): blend, frequency divisors,
legacy linear, linear, explicit none and YaRN). The Rust C export matched
the original 20 current-source files byte for byte on both targets in debug and
release. No C/C++ implementation or model weights are linked into this code.
