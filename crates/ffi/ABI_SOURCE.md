# Current C ABI source inventory

This document records a reviewed source declaration census of the GGML/optimizer
successor and scheduler lifetime fix. The five training-node and four additional backward-node
constructors and the seven remaining RoPE family wrappers are included.
It does not report a compiled
candidate symbol-table result or establish behavioral compatibility. Existing
component evidence remains bound to its own source and binary revisions.

The source defines **737 unique C ABI symbols**: 255 frozen llama functions,
417 GGML names, 61 GGUF names and four Rust diagnostics. The census explicitly
expands the reviewed export macros, including both exports emitted by each GGUF
`scalar_api!` invocation; it excludes test-only modules and finds no duplicate
export definitions. [ffi-abi-source-inventory.tsv](../../docs/ffi-abi-source-inventory.tsv) records
every frozen public-header declaration, every original CPU-provider C symbol and
the source location of every current definition. A `-` source cell means absent.
The source-location column identifies declarations, not a guarantee that all
original configurations are accepted by their implementations.

## Frozen public headers

| Header | Declared functions | Source definitions | Missing definitions | Present in original CPU DLLs |
|---|---:|---:|---:|---:|
| `llama.h` | 255 | 255 | 0 | 255 |
| `ggml.h` | 379 | 296 | 83 | 379 |
| `ggml-backend.h` | 122 | 48 | 74 | 122 |
| `ggml-alloc.h` | 13 | 13 | 0 | 13 |
| `ggml-opt.h` | 37 | 37 | 0 | 37 |
| `ggml-cpu.h` | 65 | 22 | 43 | 64 |
| `gguf.h` | 61 | 61 | 0 | 61 |
| Optional backend headers | 95 | 0 | 95 | 0 |

Across the frozen public headers, **732 of 1,027** distinct names have
source definitions and **295** do not. Optional backend declarations
remain part of the frozen full-port scope even though this CPU reference build
does not export them. `ggml_threadpool_get_n_threads` is declared by `ggml-cpu.h`
but is undefined in the frozen implementation and absent from the original
native CPU libraries; the inventory preserves that distinction.

`ggml_rope_get_truncate` is exported by the original `ggml-base.dll` and defined
in this Rust source, but absent from the frozen public-header declarations. It
is not a Rust-only extension. The four Rust-only diagnostic names remain listed
in COVERAGE.md.

## Actual existing original PE exports

The existing original MSVC providers were inspected read-only, without loading
them or building new libraries. The reader used the pinned `pe_exports` function
from `continue-night-20261114/integration/replay-metadata-libraries-v1.py`
(SHA-256 `eecdf78281b2a9a55c662118552b474a4b000997534cb45f27a0b99e915fe6dc`).
The function was extracted by AST without importing or running its driver.

| Original DLL | All export names | llama_/ggml_/gguf_ names | Present in reviewed Rust source |
|---|---:|---:|---:|
| `llama.dll` | 294 | 255 | 255 |
| `ggml.dll` | 16 | 16 | 0 |
| `ggml-base.dll` | 701 | 618 | 456 |
| `ggml-cpu.dll` | 64 | 64 | 22 |

The union contains **953** C symbol names with these prefixes; **733**
have Rust source definitions and **220** are absent. This union also
includes original internal C exports outside the public headers. Mangled C++
exports are recorded by the raw provider census but are outside the public C
inventory. These original PE observations do not replace current Rust PE/ELF
export checks or independent native behavioral replay.

Original provider pins:

- `llama.dll`: 3,211,264 bytes; SHA-256 `42689f712beaaa3fbcada31b10a05e62730e6ca3e5f7e46a9d741cc5c41f63f3`.
- `ggml.dll`: 62,464 bytes; SHA-256 `d82325253eaa91ee5d252b022c7f39ad9b34249a837656b9288d51d1d81f57b7`.
- `ggml-base.dll`: 718,336 bytes; SHA-256 `601b1ce74fd6ee86b597b2bce5665940f826f7c77a9d7c1e6b71e384aa750756`.
- `ggml-cpu.dll`: 878,592 bytes; SHA-256 `21ff5c920ae9ab639830b3400eb1ce0f3b9ba8e6b607daf14099644f9547199f`.

## Release-gate interpretation

`complete-public-abi` remains `implementing`. All 255 llama names being present
in source does not establish complete llama semantics, full GGML/backend
coverage, hardware execution, training correctness or compatibility across all
architectures and storage domains. No other broad gate changes status from this
inventory update.

`cargo xtask audit` checks source language and dependency ownership.
`cargo xtask fixtures` separately checks fixture integrity. Neither command
expands these FFI macros or inspects native export tables.
`cargo xtask release-check` must continue to fail while mandatory rows remain
open. The native export replay must inspect the actual current debug/release
MSVC and GNU artifacts and preserve the previously qualified symbols.
