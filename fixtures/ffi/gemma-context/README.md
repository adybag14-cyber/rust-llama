# Gemma1 native C reference fixtures

See [Gemma1 native C contexts](../../../docs/gemma-native-context.md) for scope, counts, bounds and commands.

reference.json and data.bin preserve original MSVC/GNU results for 75 requests per profile: 52 supported lifecycles, three checked input/cancellation cases and 20 explicit Rust nonflash-multiworker rejections. The 18 synthetic models are exact references into ../../inference/gemma/tiny-inputs.bin; no second copy is stored here.

pretrained-reference.json and pretrained-data.bin preserve the separate public Gemma 2B native C state/batch acceptance. The optional pretrained_gemma test requires the exact external GGUF identified in provenance.json and checks its complete SHA-256 before loading. No pretrained weights are redistributed.

All packed payloads retain the original bytes. Whole-file SHA-256 records and the component manifest bind the data. The source, caller, library, request, acquisition and validation receipts are linked from provenance.json; raw capture/build/validation records and inert external tool sources are in ../../../evidence/2026-11-14/gemma-native-context.
