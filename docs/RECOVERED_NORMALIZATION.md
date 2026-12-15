# Native OLMo and Qwen3-MoE captures

This replay uses three families the current CPU implementation already
dispatches. It adds no architectures to the public support count. No large
model, CUDA backend, adapter or throughput result follows from these tests.

## Inputs and pass criteria

The source is draft [#1](https://github.com/adybag14-cyber/rust-llama/pull/1),
tree at commit `24b3456aaf84a2bbcc23bda02a7b4d0d98402706`.
The [252-file manifest](expert-and-normalization-fixture-manifest.tsv) covers
23 OLMo, 40 OLMo2 and 21 Qwen3-MoE tiny synthetic models. Every case pairs
a GGUF with two independent binary reference records: Windows x86-64 MSVC
and Linux x86-64 GNU. The original size and SHA-256 checks in the case
tables are a second check on the payloads. The Rust code does not write
the reference records.

Use `cargo test --locked -p llama-inference --test olmo_original --test olmo2_original --test qwen3moe_original`
on each measured host. The example replay readers use the regular loader,
decoder, token and cache schedules. Every expected logit must be finite and
satisfy the archived bound `abs(error) <= 0.0002 + 0.00002 * abs(expected)`.
Greedy choices are exact. Qwen3-MoE also compares router logits, probabilities,
selected IDs and weights, weighted branch words and the reduction, in order.
An equal-probability trace and malformed trace inputs are exercised separately.
The diagnostic trace is restricted to one layer, a finite vector of the
correct width and at most 1,048,576 materialized weighted elements.

OLMo2 uses the explicit F32, nonflash NativeProfile::Frozen for both
schedules of every capture. The archive applied metadata gain after
the YaRN correction. Modern OLMo2 interprets a non-unit YaRN gain as
already including the model gain. Those conventions differ, for example,
at a 2x context factor and metadata gain 0.75. Each case also compares
the current strict Context with NativeProfile::Upstream4a32c88f word by
word. This is a separate internal consistency check, not a second original
capture. The default runtime and original tolerances are unchanged.

For OLMo and OLMo2 the examples alone are **not** proof of primitive
normalization. Run `cargo test --locked -p llama-model-runtime --lib normalization_tests`
for the native unweighted and learned RMS bit comparisons. The separate
`normalization_inputs` integration test only exercises loader, bounds and
two-token execution across all 84 models on other hosts.

## Scope of the loader changes

Ordinary loading still rejects a negative OLMo attention clamp. Only the
explicit `Model::load_olmo_with_legacy_clamp(path, &options)` method permits
a finite negative F32 threshold to disable clamping. It admits only OLMo
and retains the existing decoded-weight cap and metadata checks. The
23 OLMo replays use that mode, including the original negative-clamp
fixture. Neither OLMo2 nor any other family is routed through it.

The old independent model implementations are not restored. The replay
adapters resolve the current Transformer and Moe variants, retaining current
embedding, pooling and scaling paths. Enabled OLMo2 windows accept the
documented scalar or typed layer pattern; positive windows with no local
layer fail before execution. Ignored settings are not silently promoted
to graph options. Finite reversed linear scaling is specific to the OLMo2
family, not a general YaRN override. The text Qwen3-MoE path accepts uniform
unsigned layer dimensions and explicit expert widths without requiring
an unused dense width. Unsupported group routing still fails explicitly.

Run `cargo test --locked -p llama-inference --test olmo_loader --test olmo2_loader --test qwen3moe_loader --test normalization_inputs`
and `cargo test --locked -p llama-model-runtime --lib olmo2_scales` for
the additional admission, shape, source precedence, ownership, budget and
compatibility checks. Run both debug and release in the full native suites.
