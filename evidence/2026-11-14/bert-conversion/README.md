# Dense BERT conversion evidence

This evidence seals the bounded BERT HF conversion slice against the frozen
original archive 2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122.

Final source identities are in summary.json. Every captured final Rust check
used exactly those converter Rust source bytes and exited successfully.
MSVC Windows and GNU/Linux each passed the complete converter release suite:
73 tests passed, 13 ignored, no failures. The ordinary ignored tests require
separate external pretrained checkpoints; the two BERT ignored tests were
then explicitly run and passed on both hosts.

Both profiles also passed all 48 library tests in debug (four external-model
tests ignored), both BERT complete-file debug tests and strict all-target
Clippy. Formatting verification passed. The new complete converter corpus
checks 173 accepted files / 94 original rejections / 112,964,056 exact output
bytes per profile. The unchanged BGE checkpoint produces three exact native
files / 171,854,080 bytes / 197 tensors each, and its converted F16 file passes
13,056 exact F32 embedding values, including token IDs and all pooling modes.

independent-pretrained-review.json records another agent's read-only
verification of both new native captures and the historical reference hashes:
13,056 identical F32 words per profile. Historical tolerance tests are unchanged.

Native driver receipts and small pretrained reports/requests are retained in
native-drivers/ and native/. Complete native input/output packs and provenance
are in crates/convert/tests/fixtures/bert-conversion. Capture programs, native
builds, full independent reports and model weights remain outside the product,
with external program identities recorded here. All logs preserve original
bytes, including native line endings.

development-history.json records prior diagnostic runs separately from final
acceptance; it is not an assertion that an earlier failing development attempt
passed. The source-independent oracle inputs and expected outputs were not
weakened to make the implementation pass.

See docs/BERT_HF_CONVERSION.md for exact scope, commands, license provenance and
remaining boundaries. Full project release/conversion gates remain open.
