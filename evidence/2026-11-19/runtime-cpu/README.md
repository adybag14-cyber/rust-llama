# Runtime and CPU qualification — 19 November 2026

This checkpoint qualifies ten additional bounded Rust CPU model routes, five
CPU backend transfer entrypoints, and the current debug named-export sets on
Windows x86_64 MSVC and Ubuntu/WSL x86_64 GNU. It does not complete the full port.
All twenty broad completion gates remain open.

## Actual source and sequence

The 698 runtime, fixture and CPU paths first passed both native 15-command
cohorts on the same 3,130-entry selected source:
`535a3847a0777fda40a4c6d11f4f0917d1aa00d856783671ad1efb637acfdee1`.
The two reviewed registry files then activated the already qualified routes,
increasing the registry from 19 to 29. Both native five-command follow-ups
passed on the resulting selected source:
`899ed2215af89bfec36c9b93cb46890a53a12049d7e22dbc8a17edab10f997c6`.

The [complete selected-source manifest](selected-source.json) binds that final
source. Tests ran before the checkpoint commit with parent HEAD
`9affe295ae5338e237f9d17bdf8f7d9e33d87a9e`. The source manifest, rather than a
predicted future commit identifier, binds the tested bytes. The external commit
receipt separately checks the committed source and clean worktree.

## Native test results

| Check | MSVC | GNU |
| --- | ---: | ---: |
| Focused runtime/loader/original-comparison tests | 45 passed | 45 passed |
| Focused CPU transfer tests | 25 passed | 25 passed |
| Shared quick regressions | 83 passed | 83 passed |
| Complete unfiltered FFI library suite | 602 passed, 2 historical ignores | 601 passed, 2 historical ignores |
| Postactivation runtime integration | 29 passed | 29 passed |
| Postactivation family identity and native boundary | 2 passed | 2 passed |
| Strict Clippy for all targets of the three changed crates | Passed | Passed |
| Final offline, locked FFI library build | Passed | Passed |

These rows describe separate test invocations; the focused CPU tests also
appear in the complete FFI suite. They must not be summed as unique new tests.
The 83 quick shared tests contain no ignored tests. The explicit pretrained
Qwen test is a separate requirement. The two historical FFI ignores require
the pinned pretrained little-endian BGE and Gemma-1 models.

The [runtime/CPU paired review](runtime-cpu-paired-review.json) rechecked 207
evidence pins, exact test names, per-binary summaries and actual process
closure. The [postactivation review](registry-post-paired-review.json)
rechecked 128 pins and all 31 follow-up test names on each platform. Complete
owner reports and their exact stdout/stderr bytes are included under
`reports/` and `streams/`; the manifest maps each copied file to its retained
native provenance. Earlier lint-failure attempts and their exact style-only
corrections remain preserved in the native continuation checkpoint records.

## Model and transfer scope

The new routes are Qwen2-MoE, CodeShell, Orion, InternLM2, MiniCPM, Xverse,
Exaone, Granite, Arcee and SmolLM3. The
[nine-family serial corpus](../../../fixtures/inference/serial/README.md)
contains 119 common synthetic models per native profile. Its paired captures
cover 974,848 full-model logit words, 1,904 greedy token IDs and 6,900 helper
words per profile. The
[Qwen2-MoE corpus](../../../fixtures/inference/qwen2moe/README.md)
contains 21 common synthetic models per profile, 172,032 logit words,
336 greedy IDs and 2,730 NaN classifications. Each Rust comparison uses the
capture from its matching native host. The retained fixture contracts specify
the full-model tolerances, exact IDs/helper observations and zero-input NaN
classification; this checkpoint does not replace them with generated expected
values or claim universal bit equality for full-model logits.

These are bounded high-level CPU routes. They do not admit every family
configuration, quantization, pretrained model, C-compatible NativeContext,
public C model factory, adapter arrangement or device backend.

The five added exports are `ggml_backend_tensor_set_async`,
`ggml_backend_tensor_get_async`, `ggml_backend_tensor_set_2d_async`,
`ggml_backend_tensor_get_2d_async` and `ggml_backend_tensor_copy_async`.
Their admitted CPU behavior is the blocking fallback for the CPU backend's
absent asynchronous hooks. The 25 Rust tests include checked extents, pitches,
copy and partial-prefix behavior and reuse 16 independently captured
synchronous CPU cases. This checkpoint does not claim a new direct original
async capture, queued device work or non-CPU backend support.

## Actual named-export census

Both freshly built debug libraries and the current source have exactly
817 names: 255 frozen `llama_` names, four diagnostic extensions, 497 `ggml_`
names and 61 `gguf_` names. There are no missing expected or extra named
exports. The intersections are 812 of 1,027 frozen header names and 813 of
953 original provider names. The source inventory changes only the five
CPU transfer rows' declaration and export-macro cells.

The [complete census](named-export-census.json) preserves both ordered name
sets, source declarations, all 149 inspected input pins and the exact GNU
`nm` invocation. The [final review](named-export-review.json) rechecked 186
pins, the complete raw `nm` names, final unchanged source and closed owner.
The GNU command completed naturally within its owned process group. Windows
builds distinguish natural Job Object closure from the separately reviewed
cleanup of exact owned VCTIP telemetry processes.

The final library identities are:

| Library | Bytes | SHA-256 |
| --- | ---: | --- |
| MSVC `llama_ffi.dll` | 11,487,232 | `a5c65147f082d251b047f0e1ef28885aeae507ef6fe8d1c69dbeca79a58bb41e` |
| GNU `libllama_ffi.so` | 19,372,536 | `ee4affe7422ac910de037e6db041a3b8b206fe376fbbc067b27197bb43141914` |

The final builds recorded actual parent and effective environment hashes
before the unchanged owned helper ran, then rechecked them after closure.
Only allowlisted nonsecret selectors and whole-environment hashes are
retained. The independently reviewed wrapper also enforces canonical uppercase
Windows environment keys. The standalone earlier census admissions remain
preserved; the accepted V2 launch is bound to this exact wrapper and these
actual closed builds. No retrospective environment receipt is invented for
the earlier runtime cohorts.

This census verifies named sets. It does not execute public ABI calls, qualify
release libraries, or certify ordinal-only PE exports, duplicate PE name-table
entries or forwarders. Header presence is not a semantic-conformance claim.

## Storage and remaining work

The user limit is 50,000,000,000 bytes across the llama workspace. Existing
reservations bound the complete native and shared cloud workspace to
49,765,761,568 bytes. The native outside-output baseline includes the reserved
source/control/Git allowance; it is not added a second time. Each owner checks
its complete retained output directory, including temporary files and reports.

The remaining 39 GNU OLMo original conversions, the reviewed converter
composition, required pretrained reruns, release/clean-HEAD workspace and
consumer gates, wider ABI semantics, other architectures, devices and
applications remain separate work. No completed component or export count
closes those broad requirements.
