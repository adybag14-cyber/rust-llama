# Frozen GGUF metadata-context observations

The native MSVC and GNU reference libraries produced the identical
`reference.json` before the Rust metadata-context implementation was written.
`requests.tsv` is the 110-operation input to the unchanged frozen-header C++
caller. The output contains 26 observations and 16 complete snapshots covering
45 GGUF helper functions.

The fixture includes all numeric scalar/array types, strings/string arrays,
empty and one-/three-element arrays, bit-exact floating-point payloads,
native byte views, input ownership, replacement/removal ordering, independent
copies, C-string prefixes/non-UTF-8 bytes, the frozen alignment-metadata quirk,
and complete padded output with destination guard checks. It contains no model
weights, original library binary or executable implementation.

`provenance.json` retains both original capture reports, frozen source/header
identities, the caller identity and the Rust starting revision.
`fixture-manifest.tsv` pins every fixture file. The component contract is
[`crates/ffi/GGUF_CONTEXT.md`](../../../crates/ffi/GGUF_CONTEXT.md).

The original complete output is 157,854 bytes with SHA-256
`fb64f382383b2494ffb18bc276d907fc3598037a04eede44fccb453701026dee`.
The source archive identity is
`2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122`.
Source-invalid calls are not included in this reference corpus. The Rust
boundary's checked-error extensions are tested separately.
