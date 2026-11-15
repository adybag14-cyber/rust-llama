# Independent MPT conversion fixtures

The frozen llama.cpp archive identified in provenance.json is the behavioral
authority. Original source execution produced the references independently
of the Rust implementation.

- pipeline.bin holds 175 deduplicated source-input blobs (11,129,535 bytes).
  All bundled numerical weights are synthetic.
- pipeline.json describes 183 original requests per native profile:
  126 accepted complete files totaling 143,549,601 bytes and 57 rejections.
  Every input and complete expected output has an exact length and SHA-256.
  Windows and GNU accepted output identities agree.
- aliases.json records 630 original tensor-map queries. Both native profiles
  agree on the queries and captured mapping/default tables after JSON newline
  normalization; provenance.json retains their original raw identities.
- gpt2-sidecar-provenance.json records the reused checksum-pinned GPT-2 BPE
  sidecars and their upstream GPT-2 Modified MIT license.
- pretrained-reference.json records native original F16/Q8_0/auto output
  identities from the unchanged hishab/titulm-mpt-1b-v1.0 checkpoint. The
  explicitly ignored Rust test uses these; pretrained weights are external.
- pretrained-acquisition.json records the pinned model revision, immutable
  URLs and verified Git/LFS identities. TITULM_MODEL_CARD.txt is unchanged.
- The source MIT, reference-dependency/model Apache-2.0 and GPT-2 Modified MIT
  license texts are retained.
- provenance.json records source file identities, native package environments
  and original capture/report hashes. No Rust-produced file is used as an
  expected numerical output.

The frozen source's activation-scale checkpoint rejection, raw versus
normalized attention configuration, and SentencePiece fallback's forced
special IDs are intentional captured behavior. See docs/MPT_HF_CONVERSION.md
and crates/convert/MPT_NOTICES.md for exact boundaries and reproduction.
