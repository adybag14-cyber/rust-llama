# Independent parsed-header GGUF tensor observations

These request bytes and complete reference JSON were captured from the pinned original C implementation before the Rust ownership extension.

Each native profile contains 936 ordered requests across 36 cases, covering all 36 active types, with nine cases for each of buffer, filename, FILE pointer and callback construction. Every profile includes 900 complete context snapshots, 2,736 tensor views and 252 complete metadata-only writer files.

Seed GGUF bytes come from the earlier independent original tensor/storage capture; provenance is recorded in input-manifest.json. Payload replacements, type changes, null reset followed by metadata writing, live mutations, mixed parsed/added tensors and descriptor destruction are exercised without transferring payload ownership.

All parsed writers in this capture use only_meta=true. The preserved v1 original access violation exposed indeterminate info.t.buffer in frozen gguf.cpp; successful parsed full payload writes are not claimed. Defined full payload parity is covered by the separate explicitly added-descriptor corpus. Any safe Rust parsed full-write roundtrip is documented separately.

The native callers, libraries, input/source bindings, actual writer files and reports were rehashed before freezing. No Rust code executed and no expected output was synthesized during the freeze. Original reports and bindings are retained in the external frozen snapshot and data-only evidence package.
