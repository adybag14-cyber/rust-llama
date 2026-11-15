# Qwen2/Qwen3 canonical model saving

The unchanged original MSVC and GNU libraries each completed all 68 first-save,
reload and second-save cases. Every complete output agreed across the two source
platforms. The Rust MSVC/GNU debug/release libraries then completed the same 68
cases each, with exact original first and second bytes: 272 native cases and
196,880,128 compared saved bytes across four Rust builds. Separate Rust tests
cover source ownership, removed paths/shards, closed FILE streams, same-path and
hard-link replacement, live/reloaded logit bits, typed pooling errors, actual
pooling rejection and atomic destination-failure cleanup.

The corpus contains 64 admitted Qwen native models and four explicit pooling
controls. Omitted pooling resolves to UINT32_MAX in the frozen enum loader;
explicit zero and UINT32_MAX are both qualified. Actual pooling modes remain
rejected. The C decoded-weight cap remains 2 GiB and retained vectors remain
capped at 32 MiB. These are structural fixtures, not pretrained C qualification.
No native symbols are added by this saver extension.

The preserved original-v1 failure occurred before any C call because the source
mirror had ten pre-existing bytecode cache files. Version2 separately pins those
exact cache paths/sizes/hashes while continuing to verify all 4,082 original
source files in each tree. No cache file is executed or removed.

`manifest.json` records every copied JSON/log/txt member and its original path,
size and SHA-256, plus exact native library identities and derived test counts.
Raw log and receipt bytes retain their native line endings. Complete expected
GGUF files are deduplicated in the declared qwen-model-save fixture pool; actual
native outputs and all C/Python drivers stay in the external reference workspace
`C:/Users/adyba/rust-llama-reference/qwen-save-20261115`.
