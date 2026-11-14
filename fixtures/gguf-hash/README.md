# Frozen GGUF hashing corpus

Synthetic GGUF inputs and manifests are passed to the unmodified frozen
`examples/gguf-hash/gguf-hash.cpp` executable. The two original-program
captures contain 144 requests each and are byte-identical after documented
Windows newline and executable-path normalization. Expected bytes are
hex-encoded so raw tensor names remain lossless.

These files exercise parsing, tensor order and payload hashing. They are not
pretrained weights or architecture-quality fixtures. Manifest files use a
`.txt` extension to identify plain reference data in the existing source
audit. The extension has no command semantics. See provenance.json,
fixture-manifest.tsv and docs/GGUF_HASH.md.
