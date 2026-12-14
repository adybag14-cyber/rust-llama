# InternLM2 grouped projections and SentencePiece conversion

This is the text `InternLM2ForCausalLM` checkpoint path. HF groups
`num_attention_heads / num_key_value_heads` query heads with one K
and one V head. Copying the first third of the source into Q would
silently scramble it. Instead, the plan validates head counts and rank,
slices one span per KV group with checked seeks from the retained file
owner, and undoes the rotary permutation separately for Q and K. V keeps
the original row order. The source tensor is never expanded three times
in memory. Output descriptor limits apply **after** the 1-to-3 split.

SentencePiece conversion reads `NormalizerSpec.add_dummy_prefix`,
including its default, marks `[UNUSED` prefixes, appends the keys of
`added_tokens.json` in order, and applies the config and tokenizer JSON
overlays in that order. An explicit `<|im_end|>` overlay replaces the
existing EOS ID without moving the metadata field. Inputs without a
model, a valid EOS, or with out-of-range overlays are not accepted.

```text
cargo test --offline --locked -p llama-convert --test internlm2 --test moe
```

The reference uses [ggml-org/llama.cpp 261cd49c](https://github.com/ggml-org/llama.cpp/tree/261cd49cda06bcecb74380acc9c6565a22fd0a79).
Use the three explicit two-layer sources in `crates/convert/tests/internlm2.rs`
and `convert_hf_to_gguf.py InternProbe --model-name InternProbe`. Generate
`f32`, `f16`, `bf16`, `q8_0` and two `f32` variants (one with `--fuse-qkv`,
one with `--vocab-only`) to distinct `--outfile` paths. The original
packed input produces **separate** Q, K and V tensors even when fusion
is requested. `fixtures/inference/internlm2-convert/reference.tsv` contains
all 18 independently generated complete-file byte counts and SHA-256s.
The three cases exercise grouped F16, equal-head F32, and grouped F32 with
an appended ID and chat overrides. The ordinary MoE tests additionally
verify that the shared span reader preserves packed expert gate/up order.

No production-scale checkpoint or multimodal projector is implied.
