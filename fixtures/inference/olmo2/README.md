# Independent original OLMo2 corpus

These files preserve 40 common tiny models generated once with the frozen
original GGUF writer and quantizers, plus 40 MSVC and 40 GNU original captures.
The same model bytes were used on both hosts. No Rust output was used to create
an expectation, and packaging does not recalculate numerical outputs.

The 120 binary assets total **10,003,408 bytes**: 7,222,112 model bytes and
1,390,648 capture bytes per profile. `provenance.json` binds the original source,
callers, actual providers, successful reports and unchanged assets. The 122-row
`docs/olmo2-fixture-manifest.tsv` includes every file here, including this README
and provenance. Original success does not establish a merged Rust candidate pass.

The cohort covers flat learned Q/K RMS, post-attention and post-FFN RMS, the
required independent output matrix, QKV bias precedence, GQA/MHA, F32/F16/BF16/
Q4_0/Q8_0 matrices, uniform/default metadata, a normalization tail, and ignored
OLMo clipping. Sliding-window cases cover default/scalar/BOOL/U32/I32 patterns,
all-sliding and mixed layers, short arrays and ignored extra tails. Mixed rotary
cases distinguish global scaling/gain from sliding layers' scale1/gain1/no-YaRN
override, including the source's ignored separate SWA base.

Each host retains **200 learned-RMS rows / 5,674 output words**, **327,680 complete
logits**, and **640 greedy IDs**. The actual private runtime `math::rms_norm`
helper must match captured normalization bits exactly. The inference verifier
also compares each captured norm weight with the loaded model's actual vector;
it reports normalization_evaluated=false because the separate private unit test
performs the numeric helper comparison. All complete logits must satisfy the
fixed pre-capture budget `abs(actual-original) <= 0.0002 + 0.00002*abs(original)`;
greedy IDs must be exact. Keep the host references separate, even where individual
records happen to agree. No tolerance is adapted to a candidate result.

The schedules are eight individual tokens and four-token prefill followed by
four individual tokens, using `[1,7,2,11,3,5,0,13]` and every vocabulary logit.
Original settings are one CPU worker, one sequence, context64, F32 K/V, no flash
or offload, and explicit `swa_full=true`. This agrees with strict Context full
history retention plus absolute window masks. It does not qualify physical
ring-cache scheduling, native C contexts, CUDA, converters, pretrained quality,
other compiler/ISA profiles or all variants.

## Binary contract

All fields are little endian. Magic `OLM2OR1\0` precedes six U32 fields: width,
vocabulary, layers, query heads, KV heads, FFN width. U32 five introduces norm
records. Each has U32 role, U32 row width, F32 epsilon, then F32 input, learned
weight and original output arrays of that row width. Roles0/1/2/3/4 select flat
Q, flat K, post-attention, post-FFN and final norm. Only role1 uses KV width;
the others use model width.

U32 two introduces schedules. Each has U32 chunk count, its U32 chunk sizes,
U32 token count8, eight token IDs and eight rows of512 F32 logits plus a U32
greedy ID. Exact total size is `33064 + 12*(4*width + width/heads*kv_heads)`.
The package rechecked every length/SHA, parsed finite records to exact EOF and
verified every saved greedy ID against its own captured row, without running
any model or normalization kernel.
