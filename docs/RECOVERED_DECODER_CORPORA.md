# Original decoder corpora on the current CPU runtime

These small independent inputs test ten **already supported** families from
[the November draft](https://github.com/adybag14-cyber/rust-llama/tree/24b3456aaf84a2bbcc23bda02a7b4d0d98402706).
Their presence is not ten new architectures. They exercise the current
GGUF reader, dispatcher, tensor selection, attention and cache paths.
None of the models is pretrained.

## What to compare

| Family group | Models | Complete logit words | Greedy IDs | Earlier stage |
| --- | ---: | ---: | ---: | --- |
| Xverse, InternLM2, EXAONE, SmolLM3, Granite, MiniCPM, Arcee, Orion, CodeShell | 119 | 974,848 | 1,904 | 423 rotary probes, 6,900 words |
| Qwen2-MoE | 21 | 172,032 | 336 | 168 expert traces |

Counts are **per host profile**. Compare both eight-token schedules. Every
logit must satisfy `abs(error) <= 0.0002 + 0.00002 * abs(reference)` and
every greedy ID must agree. This is not bitwise logit equality.

* The rotary test uses the real loaded layer, not a synthetic replacement
  for that layer. Check the mode, original context, scaling, gain and
  frequency factors before comparing the resulting F32 words. The 36
  disabled probes (588 words) also count: a skipped operation must preserve
  the original input.
* The MoE trace checks the selected experts and finite stage words exactly;
  for gate-dependent NaNs compare classification, not the NaN payload or
  sign. This diagnostic exposes intermediate values without weakening the
  ordinary inference checks.
* The separate admission and state tests cover malformed active tensors,
  incomplete inactive bias groups, cancellation, sequence forks, truncation,
  byte limits, explicit embeddings and LoRA ordering. Negative controls use
  private in-memory copies. For example, replacing an active F32 vector
  with equal-width I32 retains the GGUF offsets and targets the storage
  check rather than an earlier file-layout check.

## Source and integrity

The two host profiles are x86-64 Windows MSVC and x86-64 GNU/Linux.
Do not use a different host's closest numerical output to select an oracle.
The numerical tests are intentionally scoped to the matching native
target; an empty target on another platform is not a passing replay.

See the [serial manifest](serial-original-fixture-manifest.tsv) and
[MoE manifest](qwen2moe-original-fixture-manifest.tsv) for file hashes and
sizes. The captured model and numerical payloads remain the original
Git blobs. Some textual provenance uses portable paths in place of
capture-machine prefixes. The immutable [serial originals](https://github.com/adybag14-cyber/rust-llama/tree/24b3456aaf84a2bbcc23bda02a7b4d0d98402706/fixtures/inference/serial)
and [MoE originals](https://github.com/adybag14-cyber/rust-llama/tree/24b3456aaf84a2bbcc23bda02a7b4d0d98402706/fixtures/inference/qwen2moe)
remain the reference for historical source paths. File integrity alone
does not certify execution. No C or C++ model implementation is linked.

## Reproduction

With the repository's pinned toolchain and dependencies available, run:

```sh
cargo run --offline --locked -p xtask -- fixtures
cargo test --offline --locked -p llama-inference --test recovered_dispatch --test recovered_state
cargo test --offline --locked -p llama-inference --test serial_original --test serial_rotary --test qwen2moe_original
cargo test --release --offline --locked -p llama-inference --test serial_original --test serial_rotary --test qwen2moe_original
```

Check the executed test counts for each supported target. These fixtures
do not certify large checkpoints, arbitrary architectures, accelerator
execution, C ABI parity or the entire earlier integration branch.
