# OLMo2 CPU loader and strict Context

This slice implements the frozen `src/models/olmo2.cpp` family through the Rust
GGUF loader and owned CPU `Context`. Registry entry 71 selects `Olmo2DenseF32`.
It is separate from [OLMo](OLMO_IMPLEMENTATION.md), entry 70, and establishes the
nineteenth admitted high-level family. Original capture success and source
admission do not substitute for qualification of the merged Rust source.

## Source graph

The graph starts with the token embedding and projects Q/K/V directly from each
layer's current residual. There is no attention prenormalization. Separate and
fused projections retain the shared original bias contract: a fused-own bias
takes precedence; otherwise the fused route applies separate biases only if
all three exist. The separate projection route applies optional biases
individually. OLMo2 does not load the OLMo `attention.clamp_kqv` setting.

| Stage | Required learned tensor and operation |
| --- | --- |
| Flat query | `blk.N.attn_q_norm.weight`, RMS over the full model width |
| Flat key | `blk.N.attn_k_norm.weight`, RMS over the full KV width |
| Attention branch | `blk.N.post_attention_norm.weight`, RMS after the attention output projection and before residual addition |
| FFN branch | `blk.N.post_ffw_norm.weight`, RMS after the down projection and before residual addition |
| Final output | `output_norm.weight`, RMS before the required output matrix |

Q and K are normalized before their head reshapes, then receive full-head NeoX
RoPE. This whole-vector normalization differs from independently normalizing
each attention head. Attention is causal and supports equal head counts or GQA,
with scale `1/sqrt(head_width)`. The normalized attention branch is added to its
residual. The FFN uses that sum directly, computes `SiLU(gate) * up`, projects
down, normalizes the branch and adds it to the residual. Control vectors apply
after this second addition. The final learned RMS feeds `output.weight`, which
is required; there is no tied-output fallback in the frozen OLMo2 tensor loader.

The implementation reuses the maintained `PhiQkv`, `PhiRope`, matrix,
normalization, SiLU and attention primitives. It does not add a numerical kernel
or a product dependency on the original library. Embedding and output adapter
targets use their ordinary untied contracts. Existing adapter/control behavior
has state and rollback tests; the new original corpus contains no adapter
qualification claim.

## Sliding windows and per-layer rotary behavior

An absent or zero `olmo2.attention.sliding_window` disables SWA. The source then
ignores `attention.sliding_window_pattern` and `rope.freq_base_swa`. With a
positive window, the loader resolves the pattern exactly as the frozen source:

- A scalar UINT32 period defaults to four. Period zero selects every layer;
  otherwise layer `i` is sliding when `i % period < period - 1`.
- BOOL, UINT32 and INT32 arrays may contain at most 512 entries. Nonzero entries
  select sliding layers. Missing array tail entries remain false; entries after
  the model's last layer do not change its graph.
- A positive window with no active sliding layer is rejected because the
  original full-context constructor asserts `is_swa_any()`. A zero window cannot
  be paired with active sliding layers in a directly constructed Rust model.
- The checked window is at most `INT32_MAX`: the native standard mask casts
  the UINT32 metadata window to signed I32. Wrapped negative mask widths are
  outside this checked execution domain.

At token position `p`, a standard window of size `w` keeps positions
`max(0, p + 1 - w)..=p`. The strict Context retains full K/V history for every
layer. It slices the visible K/V rows for attention while keeping their absolute
column indices in the source's 256-padded score row. Removing those masked
columns would change the original GNU SSE softmax grouping. The original
callers explicitly set `swa_full=true`; physical ring-cache reuse, shifted
positions and native unified-cache scheduling remain separate requirements.

Full-attention layers use the shared source-resolved NeoX rotary configuration:
NONE, linear, YaRN and longrope-without-factor-tensors are admitted. The new
scaling factor takes precedence over the legacy linear factor; zero resolves to
one frequency scale, and NONE overrides frequency scaling. Original context
zero falls back to the training context. Existing Phi arithmetic preserves the
source's YaRN gain operations and FLOAT32 rounding order.

The OLMo2 override always uses the global rotary base for every layer, even when
`rope.freq_base_swa` is present. A sliding layer forces frequency scale one,
no YaRN extension and unit rotary amplitude. For a positive window the separate
SWA-base metadata is still read as finite FLOAT32, but its value does not change
the executed graph. The mixed-layer corpus distinguishes these overrides from
the global scaling, gain and base values.

## Loader and state boundaries

Dimensions use exact UINT32 metadata. Head counts, KV head counts and FFN widths
may be scalars or uniform UINT32 arrays with one entry per layer. Layer count
is 1 through 512. Omitted KV heads default to query heads; omitted K/V/rotary
widths default to the complete head width. The checked graph requires a full,
positive even rotary head, equal K/V widths and causal language-model attention.
The requested context is capped by training context and native signed positions.

All five kinds of active norm vectors and active biases require F32 storage.
Ignored partial fused bias groups may keep supported lower-precision storage;
they remain owned and fingerprinted. Required matrices use the existing matrix
storage and resource checks. Tiny originals exercise F32, F16, BF16, Q4_0 and
Q8_0 matrices in this architecture; other shared encodings need their own
numerical evidence. Unconsumed extra tensors, including rotary-factor tensors,
additional scales, prenorm tensors, FFN biases or an output bias, fail explicitly.

Owned vectors and configuration must be finite, and epsilon is strictly
positive. Epsilon zero is accepted by the raw source normalization kernel but
is outside the shared checked runtime. Nonuniform per-layer dimensions,
noncausal/pooling/expert/MTP modes, unsupported storage and nonfinite
intermediates remain explicit failures. Model identity includes all effective
rotary/window decisions, learned vectors, stored matrix representations and
optional biases.

The established strict Context owns full F32 KV histories, independent sequences,
forks, truncation, checkpoints, cancellation and transactional batch publication.
State and retained-checkpoint reservations use its existing budget path.
Sliding masks do not evict those histories; regression tests truncate and replay
beyond the window boundary. A late error or cancellation preserves all prior
sequences and releases staged reservations. Physical `NativeContext`, the native
C model/context ABI, CUDA, converters and pretrained OLMo2 acceptance are outside
this slice and do not inherit this synthetic corpus's evidence.

## Independent originals and ordinary regressions

The original-only caller captured 40 common tiny GGUF models with the original writer/quantizers,
then used the exact same model bytes on the retained MSVC and GNU scalar CPU
providers. All original calls passed with source/provider/input rechecks and
complete process closure. The two preserved reports are:

| Profile | Report bytes | SHA-256 |
| --- | ---: | --- |
| MSVC original v1 | 225,674 | `d4deba5ed0992a266c00e2df0fdd40a2124731c56c5a8d315dc86e8896f7a54a` |
| GNU original v1 | 134,241 | `83d3c8672bd13a6fa32b93c2e549929da9bcbc14e4a5350251b970c8cd908a60` |

The 120 original binary assets total 10,003,408 bytes. Each host contributes
200 learned-RMS rows with 5,674 output words, 327,680 complete-vocabulary logits
and 640 greedy IDs. The direct normalization caller reads the real norm vectors
from each common model, then runs original RMS followed by original MUL. The
actual private `math::rms_norm` helper must match every output word exactly.
The full-model verifier also binds captured norm-vector bits to the loaded
model's real five vectors, while explicitly reporting that its own norm records
are parsed rather than evaluated by a duplicate implementation.

Both decode schedules request all logits: eight individual tokens, and four-token
prefill followed by four individual tokens. Complete-model acceptance was fixed
before candidate execution at `2e-4 + 2e-5 * abs(original)`, with exact greedy IDs.
The test selects the matching host profile and never regenerates expectations or
adjusts tolerance after failure. The corpus README and provenance join all
120 assets in the 122-row [fixture catalogue](olmo2-fixture-manifest.tsv).

Twenty-six ordinary tests cover ten Context integrations, three private graph
and cache boundaries, the exact original RMS helper, eleven loader boundaries
and the complete 40-model replay. Source definitions and original success still
require the native owner's merged-source formatting, strict Clippy, fixture
audit and Rust numerical receipts. No broad architecture, backend, platform or
release gate is closed by this document.
