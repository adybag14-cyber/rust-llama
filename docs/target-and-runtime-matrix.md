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
| Native C ABI source and host evidence | Current source inventory defines 808 exports: 255 frozen llama, 488 GGML, 61 GGUF and four diagnostic extensions. Dated native evidence covers admitted Llama/Gemma-1/Qwen2/Qwen3/MPT contexts, dense Llama user-model construction, BERT encoding, persistent pools and NUMA. | The [source inventory](../crates/ffi/ABI_SOURCE.md) records definitions. The 795-definition checkpoint passed 18 November 2026 MSVC/GNU debug focused checks (401/402 GGML tests) and all 108 same-profile HC public observations; its PE/ELF tables contain exactly those 795 source names. [Receipt pins](../crates/ffi/README.md#current-source-qualification) bind this bounded result and preserve the earlier recurrent 83-observation/791-export checkpoint. Four later [auxiliary constructors](../crates/ffi/ATTENTION_AUX.md) add ten tests over 639 vision/loss and 1,406 Lightning controls plus 116 fresh public observations per original scalar host, with distinct NaN profiles. Their subsequent checkpoint passed 411/412 GGML tests and 116 public observations per host with exact 799-name debug exports. Five [graph-control APIs](../crates/ffi/GRAPH_CONTROL.md) add staged selection/copy and a bounded source-zero workspace domain; four [typed numerical APIs](../crates/ffi/TYPED_AUXILIARY.md) add real scalar/packed ADD, signed timestep and Hadamard execution. Current 808-name debug PE/ELF sets match the source inventory; MSVC/GNU passed 563/562 FFI library tests (two ignored each), eight tensor library tests each, and all 56 graph plus 289 typed public observations per host. The 15-test targeted repeats are excluded from full-library totals; release and wider clean-HEAD qualification remain pending. Release-artifact exports and full four-profile behavioral qualification remain pending. [Coverage](../crates/ffi/COVERAGE.md), [ABI contract](../crates/ffi/README.md), [user models](../crates/ffi/USER_MODEL.md), [MPT contexts](mpt-native-context.md), [state](../crates/ffi/STATE.md) and [NUMA](../crates/ffi/NUMA.md) retain explicit semantic limits. The [GGUF tensor/storage component](../crates/ffi/GGUF_TENSOR_STORAGE.md) passes its four-library defined-write and parsed-metadata qualification; original full parsed-write parity and backend-buffer domains remain outside that evidence. Physical multi-node placement and native mapped loading remain open. |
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
