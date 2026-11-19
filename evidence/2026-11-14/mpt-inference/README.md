# MPT focused and pretrained qualification

See `summary.json` for exact final source, model and result identities; `docs/mpt-inference-port.md` explains the admitted graph and remaining scope.

| Host | Mode | Corpus | Compared rows | Compared F32 values | Exact F32 bits | Greedy IDs | Max absolute error |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| MSVC | test | 48 executable MPT variants / 15 checked boundaries | 2,829 | 915,148 | 915,148 | 573 | 0.0 |
| MSVC | release | 48 executable MPT variants / 15 checked boundaries | 2,829 | 915,148 | 915,148 | 573 | 0.0 |
| MSVC | pretrained | titulm-mpt-1b-f16 | 60 | 1,849,152 | 1,849,152 | 12 | 0.0 |
| MSVC | pretrained | titulm-mpt-1b-q8_0 | 60 | 1,849,152 | 1,849,152 | 12 | 0.0 |
| GNU | test | 48 executable MPT variants / 15 checked boundaries | 2,829 | 915,148 | 915,148 | 573 | 0.0 |
| GNU | release | 48 executable MPT variants / 15 checked boundaries | 2,829 | 915,148 | 915,148 | 573 | 0.0 |
| GNU | pretrained | titulm-mpt-1b-f16 | 60 | 1,849,152 | 1,849,152 | 12 | 0.0 |
| GNU | pretrained | titulm-mpt-1b-q8_0 | 60 | 1,849,152 | 1,849,152 | 12 | 0.0 |

Original requests, diagnostics and library identities remain under `original/` and `pretrained-original/`. The initial Q/K normalization abort captures and pre-comparison corrections are preserved. No reference executable, generator or full pretrained model is shipped.
