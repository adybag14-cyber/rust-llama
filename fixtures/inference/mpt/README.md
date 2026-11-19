# MPT independent model fixtures

The tiny corpus contains original GGUF-writer synthetic models and independent frozen original CPU outputs. `tiny-inputs.bin` holds only the 63 synthetic GGUF inputs. `provenance.json` records the source/archive hashes, input contract, generator and quantizer identities, original MSVC/GNU requests, library identities and portable build profiles.

The pretrained references identify `hishab/titulm-mpt-1b-v1.0` at revision `f12166bd26a3097ef84c606b2e79827674d53869`, captured in original F16 and Q8_0 storage on both hosts. The full checkpoint stays outside git. `pretrained-provenance.json` records exact model hashes, source conversion/acquisition identities, requests and fixed numerical policy. The two ignored tests require the corresponding `LLAMA_TEST_MPT_F16_MODEL` and `LLAMA_TEST_MPT_Q8_0_MODEL` paths and verify the complete GGUF content hash before loading.

All expected float rows originate in the unchanged original and are packed losslessly as little-endian F32. Identical rows are deduplicated by hash plus byte equality. Rust execution never supplies expected outputs. Exact synthetic and pretrained replay results, supported configurations and explicit remaining boundaries are documented in `docs/mpt-inference-port.md` and `evidence/2026-11-14/mpt-inference/`.

The frozen original is MIT licensed; its original notice is retained in `LICENSE.llama-cpp.MIT.txt`. The pretrained checkpoint declares Apache-2.0; acquisition receipts, unchanged model card and full Apache license are retained with the MPT converter fixtures under `crates/convert/tests/fixtures/mpt-conversion/`. These CPU profiles do not establish complete backend or architecture-family acceptance.
