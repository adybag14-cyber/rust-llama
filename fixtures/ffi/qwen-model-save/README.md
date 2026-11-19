# Qwen canonical model-save fixtures

These bytes come exclusively from the unchanged original native saver and its
qualified external C caller, built from frozen source ZIP
`2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122`. Both MSVC and GNU independently loaded,
saved, reloaded and saved all 68 inputs. Their complete first and second files
agree across platforms. First and second results are retained separately.

The corpus reuses all 64 admitted unique models from the fixed Qwen native C
corpus, including tied/untied outputs, separate/fused QKV, every partial bias
combination, independent Qwen3 head widths, packed matrices, inactive packed
biases, shards and nondefault RoPE base. Four derived controls add explicit
UINT32 NONE (0) and UNSPECIFIED (4294967295) for each architecture. The omitted
pooling key resolves to UNSPECIFIED in the frozen enum loader; its saver emits
that same UINT32 sentinel. Actual pooling modes remain outside the causal LM
admission contract.

`expected.bin` is a deduplicated byte pool of complete original files; each
`reference.json` first/second descriptor includes offset, length and SHA-256.
The first results total 24,610,016 bytes and second results total
24,610,016 bytes per platform. `control-inputs.bin` contains only the four
derived control inputs. The other model data remains in its existing independently
hashed corpus. The reference identifies every input file/slice and exact native
caller/library/source/capture bytes.

The external capture and replay code stays in
`C:/Users/adyba/rust-llama-reference/qwen-save-20261115`.
It does not ship as a product runtime dependency. The 2 GiB C load and 32 MiB
retained-vector limits are unchanged. This fixture contains small structural
models, not a pretrained C checkpoint qualification.
