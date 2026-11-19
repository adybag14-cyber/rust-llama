# Original GGUF buffer evidence

original-captures.tar.gz contains only synthetic request data, complete captured
JSON, raw process streams and owned-process receipts. Its exact regular members
are declared by original-artifacts.json. No executable, shared library or object
file is included.

The successful v2 capture has independent MSVC and GNU outputs. The failed-v1
members preserve the first original assertion and its exact inputs/receipts.
The v1 preservation receipt also identifies externally retained source snapshots
and a caller executable; those binaries and unqualified source snapshots are not
members of this data archive.

source-text contains byte-exact, deliberately inert .py.txt/.cpp.txt/CMake text
copies of the executed external reference helpers, supervisor and evidence
packager. They are provenance, not maintained product implementations or test
runners. Their original absolute paths and SHA-256 identities are in the
manifest. The maintained runtime and tests are Rust. Reproduction requires the
separately pinned original archive/libraries; nothing here links original code
into the Rust product.

The frozen ggml source/header contract is from archive SHA-256
2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122,
Copyright (c) 2023-2026 The ggml authors, under its included MIT notice.
The project/reference orchestration is under the repository MIT license,
Copyright (c) 2026 adybag14-cyber. Both exact notices are retained in source-text.

This index certifies the original-only captures. Candidate qualification remains
a separate result and is not inferred from these originals.
