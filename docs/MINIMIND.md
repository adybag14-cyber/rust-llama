# MiniMind-3: from a published checkpoint to CLI outputs

This checks the first new converter introduced between the two December
pins in [the upstream audit](UPSTREAM_20261213.md). No weights, network
access, Python, or C++ are necessary for the normal Rust test suite.
The optional tests do not fetch anything, run remote code or execute a
model's Python files.

Use [jingyaogong/minimind-3 at f92512d4](https://huggingface.co/jingyaogong/minimind-3/tree/f92512d4cd6142fa9acc0d6022375049a8974bf6).
Copy only `chat_template.jinja`, `config.json`, `generation_config.json`,
`special_tokens_map.json`, `tokenizer.json`, `tokenizer_config.json` and
`model.safetensors` into one directory. The last file (63,912,192 F16
parameters, 127,834,168 bytes) must hash to
`3adf69402b5d22e693151cabadc12528f923c4ba6bf343738aaf13f0892162e8`.
The Rust tests check all seven digests before using the files.

## Reproducing the captures

Set `LLAMA_TEST_MINIMIND_TOKENIZER` and `LLAMA_TEST_MINIMIND_HF` to
that directory. First run:

```text
cargo test --release --locked -p llama-convert --test minimind -- --ignored
```

The expected outputs came independently from ggml-org/llama.cpp at
`261cd49cda06bcecb74380acc9c6565a22fd0a79`. Use a directory named
`MiniMindProbe`, network disabled, the seven files above, and
`convert_hf_to_gguf.py MiniMindProbe --model-name MiniMindProbe`
plus the following arguments (or use the native converter with the same
name and options). Keep the three output files in a separate directory.

| Arguments | GGUF bytes |
|---|---:|
| `--outtype f16 --outfile f16.gguf` | 128,093,888 |
| `--outtype q8_0 --outfile q8_0.gguf` | 68,189,888 |
| `--outtype f16 --fuse-qkv --outfile fused.gguf` | 128,092,960 |

Set `LLAMA_TEST_MINIMIND_GGUF` to that output directory. Run:

```text
cargo test --release --locked -p rust-llama-cli --test minimind -- --ignored
```

The CLI test verifies all GGUF hashes and invokes the actual `logits`
and `embed` commands using `--tokens 1,4,5,11,3,7,4,15`. The output
digest covers logits first (8 × 6,400), then raw final hidden states
(8 × 768), each row in input order, little-endian F32. For the independent
C++ comparison use the CPU build in [native decoders](NATIVE_DECODERS.md),
one thread, context/batch/microbatch 512, flash attention off, F32 KV,
one batch with every output requested. Start a fresh context for unpooled
embeddings. The C++ inference code at the earlier pin is unchanged here.

On both x86-64 MSVC and GNU/Linux the Rust converter matched all
324,376,736 GGUF bytes and the CLI matched all 172,032 F32 words against
the same host's reference. The two hosts have different half-precision
reference digests, recorded separately in the test. This is a conversion
and numerical check for one fixed batch, not a language-quality, sampling,
training, long-context or GPU claim.
