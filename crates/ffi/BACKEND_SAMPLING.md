# Sequence-attached C sampling on the Rust CPU backend

The frozen `llama_sampler_seq_config` entries in `llama_context_params` and
`llama_set_sampler(ctx, sequence, chain)` select the same execution path.
Supply a nonempty, independently owned chain per attached decoder sequence.
Null detaches. Freeing the context also releases the borrow, **not** the chain:
free the chain separately. A live attachment rejects a second owner,
removing/adding children, copying into it, and freeing it. Reset and accept
remain available. As elsewhere in this ABI, never access a context, its
borrowed chain tree or their returned buffers concurrently or reentrantly.

## Execution

* Decode dispatches the graph-capable prefix on the workspace CPU tensor
  executor. It runs **before** committing staged KV state, does not need
  foreign ggml handles and never calls external backends. Staged distribution
  RNGs are committed only once every participating row succeeds.
* The prefix supports ordinary temperature (including a one-row gather at
  nonpositive temperature), top-k, top-p and min-p, then greedy or seeded
  distribution selection. A filter-only prefix is also supported. Gathered
  token IDs follow every permutation, including consecutive top-k gathers.
  Top-k uses GGML's ordering (including the first-pair exchange); argmax
  resolves ties differently from ordinary CPU greedy. Top-p sorts descending,
  retains the CDF crossing and masks the rest. Min-p uses a strict threshold in
  log space. These graph filters mask with negative infinity and do **not**
  apply CPU `min_keep` truncation. Distribution uses F32 softmax, F32 cumulative
  probabilities and the sampler's own MT19937 double draw rounded to F32.
* `llama_sampler_sample` accepts an already selected token once, without another
  RNG draw. For an incomplete prefix it rebuilds the candidate array and
  runs the remaining CPU stages only. Pass the attached chain to sample it.
  Unsupported prefix operations do not silently bypass later CPU stages.
* The seven `llama_get_sampled_*_ith` accessors use the normal batch-index
  and negative-output-row maps. Selected-token sentinel: -1. A transformed row
  is also the pointer returned by `llama_get_logits_ith`; use the *sampled*
  count, not the vocabulary size. With no transformed row the sampled-logit
  pointer is null but its count is the vocabulary size. With no explicit ID
  gather the candidate count is zero but its pointer supplies the identity
  list. Probability count/pointer are zero/null unless a distribution ran.
  The full `llama_get_logits` buffer remains the Rust dense decoder output.
  Treat every result pointer as borrowed and read-only until the next decode,
  sampler change or context destruction.

## Evidence and limits

A C++ ABI client built against the frozen headers first ran against a clean
scalar build of the frozen source, then against the Rust dynamic library.
The model is the existing `fixtures/ffi/native-context-model.gguf`. Parameters:
512 slots, batch 16, microbatch 4, four unified sequences, F32 K/V, one thread,
flash off, no device offload. Inputs: [1,2,3,4], [1], [1]; inspect rows 3,
-1, -1 respectively. Test both configuration-array and later attachment.

The eleven cases in `src/sampler/backend/tests.rs` include unattached and
attached greedy, temp 0, temp 0.7 then k=7, distribution before/after
filtering with seed 42, repeated k=12/3, k=17 with ordinary CPU typical-p
then greedy, and k=9 followed by top-p or min-p. Ties in the typical-p
suffix expose the GNU versus MSVC standard-library sort policies. This
also corrects the previously stable GNU fallback for native sampler sorting.
On each x86-64 MSVC and GNU/Linux target, all **66** observations match
their local scalar oracle in debug and release, including **19,344** payload
words (logit bits, probability bits and token IDs) and every status field.
These are not claims of cross-ISA or vectorized math identity.

Recheck via `cargo test --locked -p llama-ffi sampler::backend` and
`cargo test --locked -p llama-model-runtime failed_output_consumer`.
The test SHA-256 inputs concatenate three rows of little-endian 32-bit
words: case, step, token, sample return, accepted count, three counts
(logits, probabilities, IDs), three pointer-presence flags, pointer alias
flag for `get_logits_ith`, then any pointed-to F32 logits and probabilities,
then IDs (full vocabulary if count is zero). The two attachment paths must
produce the same digest. Ownership, duplicate sequences, rollback, reset and
mixed sequence ordering have separate Rust tests.

Bounded profile: decoder only, one unshared output per attached sequence per
decode, at most 256 IDs, the ordinary candidate limit and a separate 512 MiB
sampling preflight. Use filter cutoffs strictly between zero and one, k within
the current width, a terminal selector last and finite model logits. Wider
output plans, tensor splits, native backend callback ABI, per-device offload,
multi-microbatch RNG advancement for inactive sequences, and arbitrary
foreign graph samplers are **not** covered. The scalar tensor sort profiles
target Windows/MSVC and Linux/GNU. This is not GPU or full server parity.
