# Tiny original Qwen3-MoE corpus

These model files and expected captures come exclusively from the frozen
original llama.cpp provider. The original GGUF writer and quantizers generated
21 deterministic models once, and both original native profiles consumed
those same bytes. No Rust execution generated or adjusted expected values.
`provenance.json` records all input/capture lengths and SHA-256 values, the
frozen caller manifest, original provider/runtime pins and final capture
report identities.

The original V2 capture stages passed independently on MSVC and GNU. Each
profile has 21 cases, 126 expert traces, 14,148 expert F32 output words, 276
selected expert IDs, 172,032 complete-model logit words and 336 greedy IDs.
Every capture stage exited successfully with its owned process closed, and
both captures recorded unchanged product source. These facts establish the
original data's provenance; Rust qualification requires a successful replay.

The 21 common models occupy 3,076,640 bytes. Each profile's captures occupy
767,916 bytes, for 4,612,472 asset bytes in total. Fourteen capture pairs are
byte-identical across profiles, but both profile paths remain explicit.

The cases cover top-1/2/3/all-expert routing, tied router logits, slot-order
cancellation, F32/F16/Q4_0 banks, compact ordinary matrices, separate/fused bias
precedence, tied/untied output, independent attention width, optional expert
width and floor fallback, uniform metadata arrays and ignored source keys.
Each two-layer model uses width 32 and vocabulary 512. Both complete-model
schedules use the fixed tokens `[1, 7, 2, 11, 3, 5, 0, 13]`: eight single-token
steps or a four-token prefill followed by four single-token steps.

`crates/inference/tests/qwen3moe_original.rs` selects its expected profile from
the independently compiled x86_64 MSVC/GNU target. It uses the same parser and
comparison routine as the standalone `qwen3moe_check` example. It verifies
whole-file hashes before and after execution, exact expert-stage F32 words and
IDs, complete-model logits under the predeclared
`2e-4 + 2e-5 * abs(reference)` bound, and exact greedy IDs. Missing or malformed
fixture data is an error. The test does not launch a reference executable or
load an original library.

```sh
cargo test --offline --locked -p llama-inference --test qwen3moe_original
```

Unmeasured targets have no admitted original-profile test here. Pretrained
Qwen3-MoE quality, other expert types/configurations, grouped routing, native
physical-context scheduling, CUDA and full-port qualification remain open.
See `docs/QWEN3_MOE_IMPLEMENTATION.md` for the implemented source boundary.
