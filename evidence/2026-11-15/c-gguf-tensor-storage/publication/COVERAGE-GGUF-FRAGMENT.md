# GGUF-only coverage fragment

Merge this component record into the current coverage document; preserve all existing user-model and MPT records.

| Component | Qualified domain | Evidence |
| --- | --- | --- |
| GGUF tensor/storage | 61 helper caller contract; copied public descriptors and borrowed positive payloads; defined parsed metadata parity; separate Rust parsed full-file safety tests; 144 unit invocations and 29,556 native requests across four MSVC/GNU debug/release libraries | qualification.json, validation.json, original-artifacts.json, candidate-artifacts.json |

Qualification SHA256: `e1ef83b02721a61d7df0897495ba2fe23fae8c3c7b4af1483017f8ffde79aaea`. Source revision: `a6879280517ad3bfd13456649bce1f20d9b7e557`.

Retain the accepted user-model 327-export inventory (253 llama + 4 extensions + 9 GGML + 61 GGUF). The standalone GGUF 326-export inventory (252 + 4 + 9 + 61) is a different candidate and must not replace it. These figures are integration context; this package does not run an aggregate export census.

This record does not cover original full parsed-write parity, non-null backend buffers, GGML context allocation, zero-span full writes, arbitrary partial-write failure granularity, or whole-port completion.
