# Pretrained Gemma CPU acceptance

Both licensed public inputs pass independent native-profile acceptance with compact Rust loading. All four runs require exact F32 bits in addition to the unchanged absolute 0.0002 plus relative 0.00002 budget. Token IDs, token pieces, detokenized text and high-level generation are exact.

| Profile | Model | Compared floats | Exact greedy IDs | Load (s) | Peak RSS (bytes) | Complete test (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| msvc | gemma | 5,406,720 | 9 | 14.487 | 1,725,607,936 | 179.867 |
| msvc | gemma2 | 5,410,560 | 9 | 14.914 | 1,804,156,928 | 187.567 |
| gnu | gemma | 5,406,720 | 9 | 25.375 | 1,752,694,784 | 214.359 |
| gnu | gemma2 | 5,410,560 | 9 | 23.738 | 1,811,898,368 | 218.701 |

All profiles together compare 144 rows, 21,634,560 F32 values, and 36 greedy IDs; every compared float is bitwise equal and maximum absolute error is zero.

The logical F32 sizes are checked accounting values, not measured eager-process RSS. The compact tests assert that all non-F32 matrices remain packed through generation. Whole-process memory includes metadata, F32 vectors, KV state, scratch and test fixtures in addition to the retained matrix payload.

Timing includes hashing, loading, output validation and repeated generation. It is not an isolated throughput benchmark. Original capture timings use a different workload and are retained only as provenance.

Input revisions, model hashes, preserved Gemma terms/policy/notice and unmodified model cards are in fixtures/inference/gemma/pretrained-provenance.json and the adjacent files. No pretrained weights are in git. Expected original rows are losslessly packed in the adjacent F32 fixtures; the large raw JSON captures remain external and are hash-bound in the native capture reports.

The reports bind Rust source identities, exact release binaries, commands, outputs, preflight headroom and measured resources. GNU /usr/bin/time -v records peak RSS; Windows samples GetProcessMemoryInfo peak working set and private commit. External-tools contains inert evidence copies, outside the maintained Rust product.

The initial GNU Python-version and worktree-path driver failures occurred before inference/build respectively and are preserved. The resource guard was revised from 6 GiB to 4 GiB for the GNU Rust replays only after both measured Windows peaks stayed below 1.81 GB; the unchanged 4 GiB host commit guard and sequential schedule remain explicit in the reports. No unrelated process was stopped and no numeric budget or expected value changed.
