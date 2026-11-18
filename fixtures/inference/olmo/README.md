# Independent original OLMo corpus

These files preserve 23 tiny models generated with the frozen original GGUF
writer and quantizers, plus 23 MSVC and 23 GNU reference captures. The same
model bytes were used on both hosts. No expected numerical value was generated
by Rust, recomputed during packaging, or changed to fit a candidate result.

`provenance.json` binds the source archive, original callers, actual providers,
capture reports and common model manifest. Every file in this directory is
registered in `docs/olmo-fixture-manifest.tsv`. The original binary assets total
4,188,536 bytes: 2,611,712 model bytes and 788,412 capture bytes per profile.
The two successful original reports do not establish a Rust candidate pass.
Candidate compilation and numerical replay must be recorded against the merged
source by the native verification owner.

## Cases and fixed acceptance

The cohort covers separate and fused QKV projections, fused-own bias,
all-or-none separate bias groups in the fused route, independently optional
separate-projection biases, positive clipping after biases, disabled zero and
negative clipping, GQA and MHA, tied and untied output, uniform layer arrays,
default head metadata, a larger normalization epsilon, another RoPE base,
ignored partial F16 biases and a six-wide normalization tail. Complete matrix
sets exercise F32, F16, BF16, Q4_0 and Q8_0 storage.

Each capture contains five unweighted standard-normalization records followed
by complete-vocabulary inference for two cache schedules. The token sequence is
`[1, 7, 2, 11, 3, 5, 0, 13]`; schedules are eight single tokens and a four-token
prefill followed by four single tokens. Both use the original CPU provider with
one worker, F32 K/V and flash attention disabled.

Per profile, the corpus retains **115 normalization rows with 3,550 output
words**, **188,416 complete logits** and **368 greedy token IDs**. The private
model-runtime unit test calls the actual `layer_norm_unweighted` helper and
requires exact normalization bits, including signed zero. The ordinary
inference corpus test invokes the same read-only consumer as `olmo_check` and
requires every finite logit to satisfy:

`abs(actual - original) <= 0.0002 + 0.00002 * abs(original)`

Greedy IDs must match exactly. These limits were fixed before capture and are
not widened in response to candidate results. The example explicitly reports
that it parses and pins normalization records without evaluating them; the
private runtime test supplies that separate exact comparison.

Use the capture for the compiled host profile. Although the captured
normalization records are identical across these two original hosts, complete
logits and some greedy IDs differ between them. Their separate references must
remain distinct. Only little-endian x86_64 Windows MSVC and Linux GNU original
profiles are represented here.

## Binary contract

All integers and F32 words are little endian. A capture starts with the eight
bytes `OLMOOR1\0`, then six U32 values: width, vocabulary, layers, query heads,
KV heads and feed-forward width. U32 value five introduces normalization
records. Each record stores its U32 variant, F32 epsilon, `width` F32 input
words and `width` original output words.

U32 value two introduces the inference schedules. Each stores a U32 chunk
count, that many U32 chunk sizes, U32 token count eight, eight U32 token IDs,
then eight rows containing 512 F32 logits and one U32 greedy ID each. No bytes
follow the final row. Width-32 captures are 34,324 bytes; the width-six capture
is 33,284 bytes. Packaging checked every length and SHA-256, parsed every
record to EOF, checked finite values, and verified each saved greedy ID against
its captured row. Packaging did not evaluate a model or normalization kernel.

This corpus qualifies no pretrained model, OLMo2, native physical C context,
CUDA path, other compiler profile, additional ISA or untested model variant.
