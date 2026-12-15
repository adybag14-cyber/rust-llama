# Bounded text reranking

These routes run the Rust CPU model locally. The implementation and
pre-existing conformance cases come from [the draft](https://github.com/adybag14-cyber/rust-llama/pull/1)
at 24b3456aaf84a2bbcc23bda02a7b4d0d98402706. This change does not
import its alternative scheduling, backend or compact-weight paths.

The Rust server provides `/rerank`, `/reranking`, `/v1/rerank` and
`/v1/reranking` for its admitted dense BERT models. Start with `--model` and
`--reranking` (alias `--rerank`), or with `--embeddings --pooling rank`.
The model's classifier executes in Rust. The response score is the first raw
classifier output; it is not a probability and receives no sigmoid or vector
normalization. `--embd-normalize` affects embedding responses only.


For a tiny local example (from the repository root):

~~~sh
cargo run --offline --locked -p llama-server -- \
    --model fixtures/ffi/encoder/rank-full.gguf --reranking \
    --bind 127.0.0.1:8080 --ctx-size 8 --max-weight-mib 1
~~~

Then, in a second terminal:

~~~sh
curl -sS http://127.0.0.1:8080/v1/rerank \
    -H 'Content-Type: application/json' \
    -d '{"query":"hello","documents":["hello","world","hello world","test"]}'
~~~

Send 'quit' on standard input to shut down. This synthetic model
tests execution, not real-world relevance. For example, a negative score is
a perfectly valid first output of this unnormalized classifier.

## Request and response

The source contract comes from the frozen archive's
`tools/server/server-context.cpp::handle_rerank_impl` and
`tools/server/server-common.cpp::format_response_rerank`.

`query` is required. `documents` is a nonempty array. The TEI alias `texts`
serves as the fallback when `documents` is absent or null. Presence of `texts`
selects the TEI response shape even if `documents` supplies the evaluated list.

Each query/document may be a string or an object with a `text` member. Text
arrays concatenate in order without a separator; absent/null text is empty.
Absent/null images and an empty image array do not add media. Image strings
and nonempty image arrays need a multimodal runtime and return an explicit
unsupported error. The
source rejects `video`, `fps` and `max_frames` keys in rerank items.

The Jina shape has `model`, `object: "list"`, `usage` and `results`. Each result
has its original `index` and `relevance_score`. TEI returns an array of `index`
and `score`, adding concatenated `text` when `return_text` is a JSON boolean
true. A request `model` string is an output label, as in the frozen
single-model route; it does not load another model.

`top_n` defaults to the document count and is capped at that count. A negative
effective integer is rejected. Zero returns no results while still executing
every document and charging every token. Null and non-arithmetic values retain
the source default. Boolean `false` and `true` convert to 0 and 1, respectively.
Floating values truncate toward zero. Integer values and truncated floating
values must fit in a signed 32-bit integer; wider native conversions remain
outside the admitted scope pending independent native evidence.

Scores sort descending. Ties up to 16 documents retain input order. The original
captures show that larger all-equal requests have different native order:
MSVC preserves input order, while GNU uses its median-pivot partition order.
The candidate handles the all-equal domain through 64 documents on those two
targets. Equality includes positive and negative zero. Mixed ties above 16
documents and all-equal requests above 64 remain explicit unsupported domains;
larger requests with distinct scores remain admitted. Nonfinite or missing
classifier outputs fail before any success response is sent.

## Pair formatting and named templates

Without a named template, query and document tokenize independently with both
special insertion and special parsing disabled. The pair adds the model's
conditional BOS, query, conditional EOS, conditional SEP, document and
conditional EOS. EOS falls back to SEP when unavailable. The separate flags
are preserved, including WordPiece configurations whose generic tokenizer
special insertion has different defaults.

`tokenizer.chat_template.rerank` is independent of the ordinary chat template.
A single forward scan replaces each `{query}` and `{document}` occurrence;
inserted user text is never recursively substituted. The formatted bytes are
tokenized with special parsing enabled and automatic special insertion
disabled. Raw template bytes, empty-present templates and the native C-string
prefix before an embedded NUL are preserved. Named lookup scans the primary
raw metadata in its serialized order and skips arrays before selecting the
first scalar with the requested C-string key prefix. An earlier array alias
therefore does not hide a later scalar alias. This is independent of the
ordinary semantic metadata projection. Integer and boolean scalar metadata uses
the source text representation. On the frozen x64 GNU/Linux and MSVC/Windows
profiles, floating scalar templates use the existing shared native metadata
formatter: six fractional digits for finite values and the measured signed
zero, infinity and NaN spellings. Its full original IEEE-pattern corpus is
retained in the FFI policy tests. Other targets reject floating rerank templates
explicitly. Named-template HTTP glue qualification remains separate from those
formatter arithmetic observations. Ordinary model loading/chat admission is
unchanged.

## Bounds and request lifecycle

`--max-embedding-inputs` bounds document count as well as embedding inputs
(default 64; maximum 4096). `--max-rerank-tokens` bounds all retained pair-token
IDs in one request (default 262144; maximum 4194304). Each pair must fit the
loaded model's context and vocabulary. The sum of expanded/raw pair-prompt
bytes cannot exceed the configured HTTP
body-byte limit; each expansion is checked against the remaining aggregate
budget before allocation and tokenization. The existing tokenizer also has a
4 MiB input ceiling per invocation. Pair preparation runs in the admitted
worker, with cancellation checked between pairs. Ordinary HTTP body/header,
authentication, CORS, response-size, connection and active-generation limits
apply.

The non-streaming worker owns its admission permit until execution and cleanup
finish. Timeout, disconnection and shutdown signal cancellation; responding
to a timed-out client does not prematurely release an active model permit.
Provider exceptions, malformed output, failure or response overflow produce
one complete error response without a partial success body. Reranking uses
fresh encoder work per pair and introduces no prompt-cache state.

## Evidence boundaries

Transport tests use an explicitly controlled score provider and establish no
model numerical claim. Direct runtime tests reuse the unchanged independent
`fixtures/ffi/encoder` MSVC/GNU corpus and its existing synthetic tolerance for
the full, one-output, no-bias and dense-only classifier variants. They verify
that the server adapter returns the first original classifier result and
bypasses normalization. That pre-existing budget is an absolute error of
`2e-6 + 2e-6 * abs(reference)` for these tiny synthetic fixtures. Original HTTP
captures for score/order, JSON, aliases and rejection paths are preserved in
`fixtures/server/rerank`. They contain 142 cases for each profile: 135 reranking
HTTP cases and seven tokenizer witnesses, including 20 expected HTTP errors.
All five tiny classifier variants are represented. Each implementation revision
requires its own replay evidence and corresponding native qualification.

The ordinary `rerank_oracle` test consumes every case from the corresponding
sealed profile; it is not ignored and does not omit unsupported cases. The GNU
all-equal implementation reduces the inspected GNU 11 median-pivot algorithm
to its all-comparisons-false domain. No table of observed permutations is used.
MSVC's stable all-equal behavior is directly observed at 2, 16, 17, 24, 32 and
64 documents. The equivalent stable branch exists in inspected adjacent 14.44
and 14.52 STL headers. The original server records toolset 14.51, whose header
bytes were not retained. Generalizing that MSVC branch between measured sizes
is an inference; original-header identity and arbitrary-size sort parity remain
open. The inspected GNU header also was not byte-pinned at the original build.

`verify_rerank_oracle` accepts an independently sealed original `record.json`,
its expected SHA-256 and the tiny fixture directory. It checks source archive,
native profile, capture completion, unchanged inputs and exact fixture hashes
before starting the Rust server. Every recorded reranking case must match its
HTTP status and JSON fields, indices and ordering. Only classifier scores use
the unchanged synthetic encoder error budget above; exact float words and
maximum errors are also reported. An unsupported case is a replay failure,
never a skipped pass. Recorded `/tokenize` witnesses exercise the
underlying tokenizer component with their exact flags; they do not qualify the
existing tokenizer HTTP option surface. Run debug and release on each original
capture's matching native profile after compiling the candidate.

The implementation does not establish pretrained reranker acceptance,
non-BERT architectures, decoder reranking, CUDA/other backend reranking,
multimodal ranking, full native-sort domains or complete server parity.

## Portable records and reproduction

Only the host directory prefix was replaced, with the literal
"@fixture-root/", in the original captured paths, command metadata and
retained log excerpts. The replacements round-trip to the original hash.
Each request/response case is unchanged, including raw bytes recorded as
text, status, score words, tokenization witnesses and input hashes.
The portable file hash (not the original capture hash) is the sealed
input to rerank_oracle. Additional digests in the log metadata describe
the original logs, not the edited excerpts.

| Profile | Prefix replacements | Draft capture SHA-256 | Portable file SHA-256 |
|---|---:|---|---|
| windows-msvc | 110 | b09f55d4564f22a7cd379d1722a27b12c9793a7ac85aeefa9809d57bf1c277c3 | 8299f587e3f2ed301f2c764499da2aea0614c0233593c35b6a9377d4babd83ee |
| linux-gnu | 139 | 0d176dddb18c846faa80c31c54b1ff9f25c5e23929a6a8fb6c3bb02dc49c6b46 | d0f092918c1056ec8b2627f24fa86556b3448d786d628b1516baaa2925cfa3d9 |

On each matching native profile run:

~~~sh
cargo test --offline --locked -p llama-server --test rerank_oracle
cargo test --offline --locked -p llama-server --test rerank_oracle --release
~~~

The native test is compiled only on x86-64 Windows MSVC and x86-64
Linux GNU. A zero-test result elsewhere is not a pass for that profile.
