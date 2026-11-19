# Independent Phi conversion fixtures

The frozen llama.cpp archive in provenance.json is the behavioral authority.
Original source execution produced these references before Rust comparison.

- pipeline.bin holds 216 deduplicated source-input blobs
  (16,617,202 bytes). Numerical tensors are synthetic.
- pipeline.json describes 220 original requests per native profile:
  168 accepted complete files / 143,520,895 bytes, and
  52 original rejections. Every input and complete expected
  output has an exact length and SHA-256 identity.
- aliases.json records 1,332 original tensor-map queries.
  Windows/GNU results and captured mapping/default tables agree after JSON
  newline normalization; both raw identities are in provenance.json.
- pretrained-reference.json pins three complete F16/Q8_0/auto GGUF files
  from the unchanged official microsoft/phi-2 checkpoint on each native host:
  14,084,232,576 exact output bytes per profile.
- official-phi2-acquisition.json and official-phi3-acquisition.json preserve
  immutable URLs, revisions, Git/LFS object identities and downloaded hashes.
- gpt2-sidecar-provenance.json records reused original GPT-2 tokenizer data.
- The complete source MIT, Apache-2.0, GPT-2 Modified MIT and Microsoft Phi
  MIT licenses are included. Original Phi model cards and Phi-2 NOTICE are
  retained without rewriting.
- provenance.json records the source files, native package environments
  and immutable capture identities for the general and official-sidecar cohorts.

All capture programs, pretrained numerical weights and generated GGUF outputs
remain external. Phi-3 ordinary cases use official sidecars with synthetic
weights and do not establish unchanged pretrained HF conversion.

See docs/PHI_HF_CONVERSION.md and crates/convert/PHI_NOTICES.md.
