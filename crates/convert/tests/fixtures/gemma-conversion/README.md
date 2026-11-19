# Independent Gemma conversion fixtures

The frozen llama.cpp archive identified in provenance.json is the behavioral
authority. Original source execution produced these references independently
of the Rust implementation.

- pipeline.bin holds 302 deduplicated source-input blobs (23,763,919 bytes).
  Every bundled numerical tensor is synthetic.
- pipeline.json describes 421 original requests per native profile:
  339 accepted complete files totaling 45,474,704 bytes and 82 original
  rejections. Every input blob and complete expected output has an exact
  length and SHA-256 identity. Original Windows/GNU complete-file hashes agree.
- The synthetic cohorts cover 416 requests. Five additional requests use
  unchanged public Gemma SentencePiece/tokenizer sidecars. One of these also
  retains the public Gemma2 config unchanged for vocabulary-only output;
  other configs and all numerical weights are disclosed synthetic inputs.
- aliases.json records 1,334 original tensor-map queries. Both native profiles
  agree on captured aliases and config-default tables after JSON newline
  normalization; provenance.json retains their original raw identities.
- public-sidecar-acquisition.json records pinned public mirror revisions,
  Git/LFS object identities, URLs, downloaded hashes and matching official
  SentencePiece API metadata. No pretrained numerical weights are bundled.
- The source MIT and reference-dependency Apache-2.0 licenses are retained.
  Gemma data separately retains the full Gemma Terms of Use, incorporated
  Prohibited Use Policy, required Gemma notice and unchanged source model card.
  Use and redistribution of that data is governed by those Gemma terms.
- provenance.json records source files, native package environments, original
  capture/report identities, native class-source identities and capture
  program hashes. Numerical expectations are original output identities,
  never Rust-produced expected outputs.

All original capture programs, reference environments and generated GGUF
outputs remain external. This corpus establishes conversion behavior and
real-tokenizer compatibility, not unchanged pretrained HF-weight conversion
or inference quality. The portable arithmetic profile rejects unverified
NaN norm operations rather than borrowing an unmeasured native profile.

See docs/GEMMA_HF_CONVERSION.md and crates/convert/GEMMA_NOTICES.md.
