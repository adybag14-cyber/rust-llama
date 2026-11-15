# Independent Mamba-1 converter observations

These data files come from the unmodified frozen llama.cpp converter and its
recorded native CPU dependencies. They are comparison inputs and observations;
no original Python/C/C++ implementation or compiled runtime is shipped here.

- `pipeline.json` indexes 251 original conversion requests per host and their
  accepted complete-file hashes or rejection records. `pipeline.bin` contains
  222 deduplicated input/reference blobs (12,844,235 bytes). Each blob has an
  individual byte length and SHA-256.
- `provenance.json` pins the frozen archive, exact source/capture programs,
  original Windows/GNU environments, supplementary case timing and licenses.
- `tables.json` records the original Mamba tensor-name registry.
  `aliases.json` contains 738 independent name queries.
- `math.json`, `math.tsv` and `math.bin` bind original contiguous Torch CPU
  preparation, exponential and final GGUF encoding observations. Both native
  captures agree exactly. F16 has 1,080 cases/236,579 values; prepared F32 has
  6,087 cases/582,837 values.
- `recovery.json` and `recovery.bin` add 12 original-only tie/rank requests per
  host: 11 accepted files/802,304 exact bytes and one original rejection.
  The payload has 15 deduplicated input blobs (974,350 bytes). Both native
  profiles agree. `recovery-provenance.json` binds the complete original
  captures, fresh private bytecode policy, source inventory and file identities.
- `LICENSE.MIT.txt` is the frozen ggml authors' complete MIT notice. Additional
  Torch/SLEEF/Tokenizer attribution is retained in the crate's notices.

The native Rust subset must reproduce 120 accepted complete files and 64
original rejections per native profile. The accepted files total 39,134,791
exact bytes. **67 additional original-accepted prepared-F32 A_log conversions
are missing functionality**, retained in these fixtures and checked for an
explicit pre-output error. They are neither skipped evidence of success nor
source-side rejections. The operator's retained F32 observations likewise do
not assert product support.

The unchanged builtin GPT-NeoX tokenizer asset is retained separately at
`crates/convert/src/data/ggml-vocab-gpt-neox.gguf`, with its source identity,
license and exact package admission declared in `MAMBA_NOTICES.md` and the
Mamba fixture manifest. Test-only generators and original runtimes remain
outside the product source tree.

See `docs/MAMBA_HF_CONVERSION.md` for scope, numerical policy and commands,
`docs/mamba-conversion-fixture-manifest.tsv` for complete file identities, and
`docs/mamba-conversion-validation.json` for actual qualified executions.
