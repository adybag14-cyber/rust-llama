# Native integration acceptance at 74cc3335

These reports qualify source revision `74cc3335747f5780daa9b4fa9134422e2131a572`.
The selected execution-input manifest binds 1,936 files with SHA-256
`a5fa16c7a276407da97c87c2eebacd369a8819811150cab6e09c1bcdadb56aec`.
They precede the later GGUF buffer and Qwen model-saving integration; their
results must not be presented as a full run on a newer revision.

All twenty mandatory full-port release gates remain open. This evidence does
not establish complete architecture, backend, multimodal, tools or client parity.

## Five completed acceptance stages

| Stage | Windows MSVC | Linux GNU | Scope |
| --- | --- | --- | --- |
| Ordinary release workspace | 879 passed, 68 ignored, 171 suites | 886 passed, 64 ignored, 171 suites | Zero failures; external/device prerequisites stay explicit. |
| Scoped debug workspace and separate unit groups | 716 passed, 58 ignored | 723 passed, 54 ignored | Includes separate quant/tensor and converter/Gemma/BERT/MPT unit groups; six additional Windows console prerequisite tests passed separately. |
| Native classic and GGUF metadata replay | Debug and release libraries passed | Debug and release libraries passed | 400 classic cases; separate 440 GGUF requests, 104 observations and 64 snapshots across four libraries, each with 310 exports. |
| Native Qwen context replay | Debug and release libraries passed | Debug and release libraries passed | 488 requests: 432 exact executions and 56 checked rejections; 3,687,520 exact F32 words and 118,719,976 exact binary bytes across four libraries. |
| MPT/BERT pretrained acceptance | Five tests passed | Five tests passed | Twelve complete converted outputs, 13,737,952,064 bytes; 7,396,608 exact MPT F32 words, 48 greedy IDs and 26,112 exact BERT values across both hosts. |
| Qwen high-level pretrained acceptance | Two tests passed | Two tests passed | 21,271,040 exact F32 words and 96 greedy IDs across both hosts. |

The first two rows belong to the one workspace matrix stage. The matrix also
passed formatting, strict workspace Clippy, complete debug and release builds,
the source/dependency audit, and integrity checks for 1,393 fixture files with
1,408 declarations in 46 manifests. The expected negative release-gate result
retained all twenty open gates. The 24 sealed build artifacts and relevant
source/model/test-binary inputs were rechecked by their stage controllers.

The native C Qwen corpus uses small synthetic models. The high-level pretrained
Qwen tests explicitly use their existing 3 GiB decoded-weight allowance; the
native C 2 GiB limit is unchanged. This is not pretrained native C acceptance.
The native NUMA observations used one physical node; simulated two-node GNU
observations remain separately labeled in their reports.

## Preserved failed attempt

`pretrained-failed-v1.tar.gz` is a failed acceptance attempt. Its MPT conversion
child succeeded and produced three exact files totaling 6,697,121,952 bytes.
The external wrapper then failed because it required a test name immediately
adjacent to `ok`, although normal nocapture metrics appeared between them.
No subsequent pretrained stage ran in that attempt. Its status remains failed,
and it does not claim a complete after-run source/input guard.

The versioned v2 parser recognizes the actual ordered test-result grammar and
was independently checked, including negative cases. Numerical expectations
and Rust implementation were unchanged. The completed v2 run independently
rehashes its own inputs, binaries and outputs; it does not relabel v1 as passed.

## Archive and provenance review

`collection-report.json` binds six archives: five successful stages and the
separate failed v1. Each archive contains its exact member manifest. The
independent `archive-review.json` checks all 25,337 regular members, including
every payload hash, safe canonical paths, exact inventories and gzip completion.
The compressed archives total 22,805,374 bytes and contain 215,691,267 payload
bytes. The review parses JSON, checks captured log roles and binds all 22,744
Qwen state/session/F32 binary captures to the sizes and roles in their native
trace documents. The 170 small synthetic GGUF inputs have checked GGUF framing.
No member is extracted or executed by this review.

Fifteen large converted models totaling 20,435,074,016 bytes remain in the
external reference workspace. Their complete identities and locations are
retained in the manifests and reports; twelve belong to the successful run,
and three belong to the failed wrapper attempt. Model payloads and native
executables are not included in these evidence archives.

The `.py.txt` files preserve the actual external drivers as inert provenance.
They are not product implementation or runtime dependencies. The additional
`gguf-buffer-archive-review.json` independently rechecks the two separately
committed GGUF component archives before their exact package-audit admission.
That component evidence remains distinct from this older integration run.
