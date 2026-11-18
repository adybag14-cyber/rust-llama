# Current target and runtime evidence

Updated 18 November 2026. This matrix replaces the host-only matrix inherited
from the standalone T09–T12 archive. The [import manifest](imports/manifest.json)
retains that archive's identity. Current executable scope is recorded in
[PORT_STATUS.md](PORT_STATUS.md); full requirements remain in the
[original plan](plan.md) and [release gates](../release/gates.tsv).

## Tested configurations

| Surface | Verified scope | Evidence boundary |
| --- | --- | --- |
| Windows x86_64 MSVC, Rust 1.99.1 | Recorded offline debug/release workspace gates and separately bound later native component comparisons. | [Expanded runtime verification](../evidence/2026-11-09/expanded-runtime/README.md) binds its dated checkpoint; [continuation integration](../evidence/2026-11-15/continuation-integration/README.md) binds subsequent checks. Native GUI/client and other Windows architectures remain separate requirements. |
| Linux x86_64 GNU under Ubuntu/WSL, Rust 1.99.1 | Recorded workspace gates, explicit pretrained comparisons and CLI/HTTP execution with native GNU references. | The [earlier verification](../evidence/2026-11-09/expanded-runtime/README.md) and [continuation integration](../evidence/2026-11-15/continuation-integration/README.md) retain their own source identities. Other distributions, libc versions and CPU ISAs require their own checks. |
| CPU model inference on these hosts | Nineteen source-admitted high-level families, including the bounded strict-context Qwen3-MoE, OLMo and OLMo2 routes, pretrained MPT F16/Q8_0 generation, Gemma/Gemma2 compact generation, Mamba-1 recurrence and BERT embeddings. | [Inference contracts](../crates/inference/README.md) and [current status](PORT_STATUS.md) distinguish synthetic and pretrained results. [Qwen3-MoE](QWEN3_MOE_IMPLEMENTATION.md), [OLMo](OLMO_IMPLEMENTATION.md) and [OLMo2](OLMO2_IMPLEMENTATION.md) preserve separate original-capture corpora and candidate replay requirements; OLMo2 adds 40 common models with learned RMS, patterned SWA and per-layer NeoX RoPE. Source admission does not inherit earlier native qualification. Falcon, Qwen3-MoE, OLMo and OLMo2 pretrained acceptance, all family variants and all 172 named architecture entries remain separate requirements. |
| Scalar tensor execution on these hosts | 100 operation IDs with Rust execution plus NONE input leaves; source-derived independent numerical corpora. | [CPU operation inventory](../crates/tensor/CPU_SUPPORT.md) states dtype/shape/stride restrictions. FLASH_ATTN_BACK has no executable constructor; the frozen public constructor aborts. Complete mutable-storage, autograd and optimized ISA behavior remain open. |
| Native C ABI source and host evidence | Current source and both measured debug named-export sets contain exactly 812 names: 255 frozen llama, 492 GGML, 61 GGUF and four diagnostics. The header/provider intersections are 807/1,027 and 808/953. | The 18 November 2026 quantization/rerank batch passed 698 MSVC / 697 GNU tests, with two existing external-model prerequisites ignored per host, strict Clippy and fresh FFI/server builds. FFI totals are 577/576; each host also passed 71 quant, five template, 33 server and 12 rerank tests. The bounded rerank fixture test matched all 142 retained observations per profile; the 14-model metadata/glue supplement remains pending, and empty-token input returns a controlled Rust error without an original-abort parity claim. Both public libraries matched all 119 quantization observations and 48 importance queries against their corresponding originals, with actual provider/module witnesses. [Current receipt pins](../crates/ffi/README.md#current-source-qualification) bind source map `fe943331f20f3e13bb82ec883a3ff91d75549d3bc0a0205eac0c953f0d7760b8` (2,444 entries), exact libraries, closed owners and named-export census. The dated 808-definition graph/typed checkpoint retains its earlier 563/562 FFI tests, eight tensor tests per host and 56 graph plus 289 typed public observations; those are not new tensor/public replays in this batch. [Source inventory](../crates/ffi/ABI_SOURCE.md), [coverage](../crates/ffi/COVERAGE.md), [ABI contract](../crates/ffi/README.md), [quantization](../crates/ffi/GGML_QUANTIZATION.md), [reranking](RERANKING.md), [user models](../crates/ffi/USER_MODEL.md), [MPT contexts](mpt-native-context.md), [state](../crates/ffi/STATE.md), [NUMA](../crates/ffi/NUMA.md) and [GGUF tensor/storage](../crates/ffi/GGUF_TENSOR_STORAGE.md) retain their semantic limits. The PE census covers named exports only; ordinal-only entries, duplicate name-table entries and forwarders are unqualified. Release exports/behavior, full clean-HEAD core/workspace/consumer qualification, full workspace planning, parsed full-write/backend-buffer domains, multi-node placement and native mapped loading remain open. |
| CUDA device slice | Native dense Llama/Qwen2/Qwen3 single-sequence model execution on RTX 4090, plus independently checked kernels. | [CUDA runtime](CUDA_RUNTIME.md) and [server contract](CUDA_SERVER.md) state F32/F16/Q4_0/Q8_0 and HTTP/SSE boundaries. All architectures, operations, scheduling modes and hardware remain separate requirements. |
| OpenCL device slice | Selected Rust-generated kernels executed on NVIDIA and AMD devices. | [T07 evidence](T07-STATUS.md) records the exercised device/compiler configuration. Other GPU frontends remain partial foundations. |
| Other Linux architectures / musl | Not validated by this checkpoint. | No successful target execution is inferred from the x64 GNU results. |
| Apple/macOS/iOS | Not validated by this checkpoint. | Apple SDK, native client and Metal execution requirements remain open. |
| Android | Not validated by this checkpoint. | Target/SDK, device and application lifecycle requirements remain open. |
| Browser/WASM | Not validated by this checkpoint. | The server's diagnostic HTML page does not supply the browser application, WASM runtime, bindings or storage migrations. |

The linked verification report associates its totals with a specific execution
fingerprint. A later source revision or added regression needs its own recorded
validation; this matrix does not transfer earlier results to changed inputs.
Frozen C/C++ libraries are external comparison tools. They are not linked or
loaded by the Rust product.

## Backend closure

Every backend in the original plan remains in scope. Current device and scalar
results establish bounded slices; no complete backend gate is closed here.

| Backend | Owner | Remaining execution and integration requirements |
| --- | --- | --- |
| CPU | T03 | Complete tensor operators, ISA implementations/dispatch, scheduler and model integration, numerical and performance checks across supported hosts. |
| CUDA | T06 | Full tensor/backend scheduler and model integration, remaining operation/dtype coverage, memory/collective modes and optimized-kernel/device parity. |
| HIP | T06 | Complete host/device implementation, actual AMD execution and full integration/parity. |
| MUSA | T06 | Complete host/device implementation, actual MUSA execution and full integration/parity. |
| Metal | T07 | Complete Rust host/device implementation and Apple target/device evidence. |
| Vulkan | T07 | Complete host/IR lowering, device execution, scheduler integration and parity. |
| OpenCL | T07 | Complete operation/dtype coverage and scheduler/model integration beyond the measured kernels. |
| WebGPU | T07 | Complete host/IR lowering and actual browser/device execution. |
| BLAS | T08 | Complete adapter semantics, supported vendor ABI matrix and independently exercised end-to-end integration. |
| CANN | T08 | Complete Rust backend and intended accelerator execution. |
| ET | T08 | Complete backend/compiler/firmware contract and runner evidence. |
| SYCL | T08 | Complete backend/compiler strategy and target execution. |
| zDNN | T08 | Complete Rust backend and IBM target execution. |
| Hexagon | T08 | Complete host/DSP implementation and FastRPC/HMX/QuRT execution; parser and rewrite fixtures do not establish DSP execution. |
| ZenDNN | T08 | Complete Rust backend, validated vendor ABI/behavior and target execution. |
| OpenVINO | T08 | Complete graph/state frontend and target execution. |
| RPC | T08 | Complete wire/client/server semantics and integration beyond the checked RPC 8.0.1 scalar graph subset. |
| VirtGPU | T08 | Complete guest/host implementation and real shared-buffer synchronization. |

Model quality and performance across the full corpus, complete browser/native
clients and all media/model paths remain explicit release requirements.
Hardware discovery or successful compilation does not establish device execution.
