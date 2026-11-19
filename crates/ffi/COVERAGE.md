# Frozen C ABI export coverage

The frozen header declares 255 llama C functions, and the original DLL contains
those 255 unmangled symbols. Its 39 additional mangled C++ exports are outside
this public C-header inventory. The current Rust source contains definitions for
**all 255 llama functions** and **four diagnostic/layout extensions**. The complete
reviewed source census contains **812 C exports**: 255 llama, 492 GGML, 61 GGUF
and four diagnostics. The preceding 795-definition checkpoint passed focused
MSVC/GNU debug checks and all 108 HC public observations per host on
18 November 2026. Its read-only PE/ELF census found exactly 795 names in each
artifact; [the receipts](README.md#current-source-qualification) bind the source,
binary hashes and name sets. The subsequent auxiliary checkpoint passed its
411/412 GGML tests, 116 public observations per host and exact 799-name debug
export sets. The earlier 808-definition graph/typed checkpoint on 18 November 2026 passed 563/562 MSVC/GNU FFI library tests (two ignored each), eight tensor library tests each, and all 56 graph plus 289 typed public observations per host. Its debug PE/ELF name sets matched that checkpoint's 808 source definitions. The 15 targeted repeats were excluded from its full-library totals. Those source, artifact and receipt identities remain in the [dated qualification](README.md#earlier-808-definition-graphtyped-checkpoint--18-november-2026); they do not add tensor tests or public graph/typed replays to the later quantization/rerank batch.
The 18 November 2026 quantization/rerank debug batch passed 698 MSVC and 697 GNU tests, with two existing external-model prerequisites ignored on each host. The same qualified libraries matched all 119 quantization observations and 48 importance queries per profile. Their complete measured named-export sets contain exactly the 812 current source names. [Current-source qualification](README.md#current-source-qualification) binds the selected source, complete test scopes, public providers and census receipts; release and wider clean-HEAD qualification remain pending.
Release exports and full behavioral compatibility remain separate qualifications. [ABI_SOURCE.md](ABI_SOURCE.md) records the frozen-header and actual
original-provider intersections, including every missing name in the accompanying
inventory. Accepted configurations and behavioral limits remain in README.md,
SAMPLERS.md, STATE.md, EXECUTION.md, SPLITS.md, ENUMS.md, METADATA.md, CHAT.md, BATCH_EXT.md, PERFORMANCE.md, CONTEXT_PERFORMANCE.md, FILE_POINTER.md, ADAPTERS.md, ENCODER.md, BACKEND_SAMPLING.md, MODEL_SAVE.md, THREADPOOL.md, NUMA.md, GGUF_CONTEXT.md, GGUF_BUFFER.md, GGUF_IO.md, GGUF_TENSOR_STORAGE.md and USER_MODEL.md.

The historical user-model checkpoint adds `llama_model_init_from_user` with actual
Rust-owned tensor descriptors, caller-initialized payloads and retained
mutable weights. [USER_MODEL.md](USER_MODEL.md) records the admitted dense
Llama contract, callback order, lifetime rules and checked boundaries. Four
native libraries pass 252 requests: 240 complete exact replays and 12 checked
source boundaries. The selected Rust test census is 776 passes. Each library
exposes 327 symbols: 253 llama, four diagnostics, nine GGML and 61 GGUF.
The independently qualified [GGUF tensor/storage component](GGUF_TENSOR_STORAGE.md)
passes 144 focused test invocations and 29,556 native requests across four
libraries. Its source and evidence remain separately identified; neither
component establishes the remaining optimizer or full-port requirements.

The Qwen native-context checkpoint expands existing decode and state functions
without adding symbols. [Its contract](../../docs/qwen-native-context.md)
records dense Qwen2/Qwen3 physical caches, independent head geometry, native
batch/state/session comparisons and explicit unsupported domains. The unchanged
2 GiB C weight cap excludes the cached public Qwen models; high-level pretrained
acceptance does not establish native C pretrained acceptance.

The MPT native-context checkpoint also expands existing model loading, decode,
memory, state and session APIs without adding symbols. [Its contract](../../docs/mpt-native-context.md)
records 190 independent original requests per profile, with each of four native
libraries repeating 154 exact executions and 36 explicit checked boundaries.
It retains the 2 GiB decoded C weight cap, 32 MiB temporary bound and single-worker
nonflash policy. Active Q/K normalization reserves one microbatch token and one
sequence. MPT model saving and pretrained native C inference remain outside this
component. Its isolated qualification inventory stays at 310 exports.

The context-performance and FILE-pointer checkpoint adds seven real exports.
CONTEXT_PERFORMANCE.md records measured context timing, synchronization/reset
boundaries, dense warmup behavior and truthful runtime feature information.
The direct executor reports zero GGML graph allocation/reuse counts.
FILE_POINTER.md records anonymous embedded model/LoRA loading, caller ownership,
independent MSVC/GNU fixtures and the explicit coherent-cursor behavior boundary.

The quantization checkpoint adds `llama_model_quantize_default_params` and
`llama_model_quantize` with native Rust model-file conversion. The original
64-byte parameter layout and typed override/importance arrays are independently
checked through frozen-header C callers on Windows and GNU debug/release
libraries. Each profile replays 88 requests and 76 exact complete output files.
The [model quantization contract](../model-quant/README.md) records its eight
admitted file families, bounded resource policy, independent metadata corpus
and explicit unsupported domains. Full quantizer/architecture coverage remains
a separate release requirement.

The encoder checkpoint adds `llama_encode`, `llama_get_embeddings_seq`,
`llama_model_n_cls_out` and `llama_model_cls_label` with real complete-batch
BERT execution, native sequence grouping, pooling and optional classifier
heads. It admits full BERT loading and context ownership. ENCODER.md records
the independently captured MSVC/GNU ordering, numerical, output-lifetime and
bounded-error contract. Decoder-only memory, state and adapter execution are
not extended to BERT.

The adapter checkpoint adds ten real LoRA/control-vector functions. Owned GGUF
weights, scalar metadata, invocation-token storage, native ordered composition
and retained partial control vectors are independently checked on MSVC/GNU.
ADAPTERS.md records source behavior, numerical fixtures and resource/lifetime
boundaries. FILE_POINTER.md extends loading to caller-owned FILE streams.

The sampler-performance checkpoint adds real per-chain CPU time/counts and
three perf functions, plus two global logger functions. PERFORMANCE.md records
no_perf, reset/clone/copy rules, callback ownership and independent MSVC/GNU
captures. Context timing is covered separately in CONTEXT_PERFORMANCE.md;
context-attached sampling is covered separately in BACKEND_SAMPLING.md.

The extended batch checkpoint checks debug/release PE and ELF tables: exactly
211 frozen exports, four extensions and 44 absent exports. The original-header
client passes on all four Rust libraries; see `evidence/2026-11-11/c-batch-ext`.
It adds twelve public builders and llama_process
for the existing admitted dense Llama decode contexts. BATCH_EXT.md records
source builder side effects, owned embedding storage, mixed input, output rules
and the independently captured Windows/GNU corpus. The subsequent encoder checkpoint is scoped separately in ENCODER.md;
BERT extended-batch processing and other native context architectures remain open.

The model-metadata/chat extension adds five scalar metadata exports and two
byte-oriented chat exports. Their independent fixtures and native client checks
are documented in METADATA.md and CHAT.md. Symbol presence does not remove their
explicit platform, resource or semantic boundaries.

At the 10 November checkpoint, integrated debug/release PE and ELF export tables were inspected on
both hosts and contained exactly 198 frozen exports and four extensions.
At that checkpoint, 57 exports remained absent. The independent original
libraries still expose the complete 255-symbol set. Original-header chat,
metadata and raw-name clients pass against all four integrated Rust builds;
see `evidence/2026-11-10/continued-port`.

Earlier debug/release PE and ELF export tables were checked against the original
255-symbol inventory. The static enum-helper checkpoint added only
`llama_ftype_name`, `llama_flash_attn_type_name`, `llama_load_mode_name` and
`llama_load_mode_from_str`. Its independent native results and complete symbol
sets are recorded in `evidence/2026-11-09/c-enum-api`. Descriptive helper
availability does not enable an execution, quantizer or loading mode.

The explicit-split checkpoint added `llama_model_load_from_splits`,
`llama_split_path` and `llama_split_prefix`, reaching 187 source exports and
four extensions. Its retained C caller evidence is in
`evidence/2026-11-09/c-split-api`. No absent function is represented by a
placeholder export. Symbol presence does not close all behavioral or platform
requirements.

The earlier native microbatch/flash checkpoint retained 184 source C exports
and the same four extensions. It expanded existing context, worker, decode
and state behavior; its PE/ELF evidence remains unchanged in
`evidence/2026-11-09/native-flash-context`. Earlier native-context, sampler-cpu
and sampler-ffi inventories are also preserved as historical checkpoints.
The separate native C++ symbol surface is not claimed here.

The context-sampling checkpoint adds eight exports with real Rust CPU prefix
execution, source-defined CPU suffixes and context-owned sampled outputs.
BACKEND_SAMPLING.md records supported stages, exact original MSVC/GNU accessor
observations, per-sequence limits, checked attachment lifetimes and remaining
backend-stage gaps. That checkpoint's debug/release PE and ELF inventory was
247 frozen exports plus four extensions; no absent API has a placeholder symbol.

The model-save checkpoint adds `llama_model_save_to_file` and the unconditional
`llama_opt_param_filter_all` callback helper, reaching 249 source exports.
MODEL_SAVE.md records canonical metadata, owned streaming weights, complete-file
original MSVC/GNU captures, bounded publication, and the frozen BERT/vocabulary
exceptions. The optimizer/training runtime was unexported at that checkpoint.

The native CPU threadpool checkpoint adds real `llama_attach_threadpool` and
`llama_detach_threadpool` execution, reaching 251 source exports. Seven frozen
GGML pool parameter/lifecycle helpers are listed separately below. THREADPOOL.md
records persistent worker ownership, native Windows/GNU scheduling, exact native
MSVC/GNU context replays and the OpenMP source boundary.

The NUMA checkpoint adds `llama_numa_init` and the separate GGML
`ggml_numa_init` / `ggml_is_numa` helpers. [NUMA.md](NUMA.md) records GNU
topology discovery, process-global initialization, graph-time worker/caller
affinity and cleanup, together with the frozen Windows no-op contract.
Independent policy fixtures and original-header C clients qualify the documented
slice. Physical multi-node locality/performance and NUMA-aware mapped loading
remain open.

## Implemented frozen exports

| Symbol |
|---|
| `llama_adapter_get_alora_invocation_tokens` |
| `llama_adapter_get_alora_n_invocation_tokens` |
| `llama_adapter_lora_free` |
| `llama_adapter_lora_init` |
| `llama_adapter_lora_init_from_file_ptr` |
| `llama_adapter_meta_count` |
| `llama_adapter_meta_key_by_index` |
| `llama_adapter_meta_val_str` |
| `llama_adapter_meta_val_str_by_index` |
| `llama_add_bos_token` |
| `llama_add_eos_token` |
| `llama_attach_threadpool` |
| `llama_backend_free` |
| `llama_backend_init` |
| `llama_batch_ext_add` |
| `llama_batch_ext_add_embd` |
| `llama_batch_ext_add_seq` |
| `llama_batch_ext_add_token` |
| `llama_batch_ext_clear` |
| `llama_batch_ext_free` |
| `llama_batch_ext_init` |
| `llama_batch_ext_set_embd_state` |
| `llama_batch_ext_set_embd_token` |
| `llama_batch_ext_set_output_embd` |
| `llama_batch_ext_set_output_logits` |
| `llama_batch_ext_set_pos` |
| `llama_batch_free` |
| `llama_batch_get_one` |
| `llama_batch_init` |
| `llama_chat_apply_template` |
| `llama_chat_builtin_templates` |
| `llama_context_default_params` |
| `llama_copy_state_data` |
| `llama_decode` |
| `llama_detach_threadpool` |
| `llama_detokenize` |
| `llama_encode` |
| `llama_flash_attn_type_name` |
| `llama_free` |
| `llama_free_model` |
| `llama_ftype_name` |
| `llama_get_causal_attn` |
| `llama_get_embeddings` |
| `llama_get_embeddings_ith` |
| `llama_get_embeddings_seq` |
| `llama_get_logits` |
| `llama_get_logits_ith` |
| `llama_get_memory` |
| `llama_get_model` |
| `llama_get_sampled_candidates_count_ith` |
| `llama_get_sampled_candidates_ith` |
| `llama_get_sampled_logits_count_ith` |
| `llama_get_sampled_logits_ith` |
| `llama_get_sampled_probs_count_ith` |
| `llama_get_sampled_probs_ith` |
| `llama_get_sampled_token_ith` |
| `llama_get_state_size` |
| `llama_init_from_model` |
| `llama_load_mode_from_str` |
| `llama_load_mode_name` |
| `llama_load_model_from_file` |
| `llama_load_session_file` |
| `llama_log_get` |
| `llama_log_set` |
| `llama_max_devices` |
| `llama_max_parallel_sequences` |
| `llama_max_tensor_buft_overrides` |
| `llama_memory_can_shift` |
| `llama_memory_clear` |
| `llama_memory_seq_add` |
| `llama_memory_seq_cp` |
| `llama_memory_seq_div` |
| `llama_memory_seq_keep` |
| `llama_memory_seq_pos_max` |
| `llama_memory_seq_pos_min` |
| `llama_memory_seq_rm` |
| `llama_model_chat_template` |
| `llama_model_cls_label` |
| `llama_model_decoder_start_token` |
| `llama_model_default_params` |
| `llama_model_desc` |
| `llama_model_free` |
| `llama_model_ftype` |
| `llama_model_get_vocab` |
| `llama_model_has_decoder` |
| `llama_model_has_encoder` |
| `llama_model_init_from_user` |
| `llama_model_is_diffusion` |
| `llama_model_is_hybrid` |
| `llama_model_is_recurrent` |
| `llama_model_load_from_file` |
| `llama_model_load_from_file_ptr` |
| `llama_model_load_from_splits` |
| `llama_model_meta_count` |
| `llama_model_meta_key_by_index` |
| `llama_model_meta_key_str` |
| `llama_model_meta_val_str` |
| `llama_model_meta_val_str_by_index` |
| `llama_model_n_cls_out` |
| `llama_model_n_ctx_train` |
| `llama_model_n_embd` |
| `llama_model_n_embd_inp` |
| `llama_model_n_embd_out` |
| `llama_model_n_head` |
| `llama_model_n_head_kv` |
| `llama_model_n_layer` |
| `llama_model_n_layer_nextn` |
| `llama_model_n_params` |
| `llama_model_n_swa` |
| `llama_model_quantize` |
| `llama_model_quantize_default_params` |
| `llama_model_rope_freq_scale_train` |
| `llama_model_rope_type` |
| `llama_model_save_to_file` |
| `llama_model_size` |
| `llama_n_batch` |
| `llama_n_ctx` |
| `llama_n_ctx_seq` |
| `llama_n_ctx_train` |
| `llama_n_embd` |
| `llama_n_head` |
| `llama_n_layer` |
| `llama_n_rs_seq` |
| `llama_n_seq_max` |
| `llama_n_threads` |
| `llama_n_threads_batch` |
| `llama_n_ubatch` |
| `llama_n_vocab` |
| `llama_new_context_with_model` |
| `llama_numa_init` |
| `llama_opt_epoch` |
| `llama_opt_init` |
| `llama_opt_param_filter_all` |
| `llama_perf_context` |
| `llama_perf_context_print` |
| `llama_perf_context_reset` |
| `llama_perf_sampler` |
| `llama_perf_sampler_print` |
| `llama_perf_sampler_reset` |
| `llama_pooling_type` |
| `llama_print_system_info` |
| `llama_process` |
| `llama_sampler_accept` |
| `llama_sampler_apply` |
| `llama_sampler_chain_add` |
| `llama_sampler_chain_default_params` |
| `llama_sampler_chain_get` |
| `llama_sampler_chain_init` |
| `llama_sampler_chain_n` |
| `llama_sampler_chain_remove` |
| `llama_sampler_clone` |
| `llama_sampler_copy` |
| `llama_sampler_free` |
| `llama_sampler_get_seed` |
| `llama_sampler_init` |
| `llama_sampler_init_adaptive_p` |
| `llama_sampler_init_dist` |
| `llama_sampler_init_dry` |
| `llama_sampler_init_grammar` |
| `llama_sampler_init_grammar_lazy` |
| `llama_sampler_init_grammar_lazy_patterns` |
| `llama_sampler_init_greedy` |
| `llama_sampler_init_infill` |
| `llama_sampler_init_logit_bias` |
| `llama_sampler_init_min_p` |
| `llama_sampler_init_mirostat` |
| `llama_sampler_init_mirostat_v2` |
| `llama_sampler_init_penalties` |
| `llama_sampler_init_temp` |
| `llama_sampler_init_temp_ext` |
| `llama_sampler_init_top_k` |
| `llama_sampler_init_top_n_sigma` |
| `llama_sampler_init_top_p` |
| `llama_sampler_init_typical` |
| `llama_sampler_init_xtc` |
| `llama_sampler_name` |
| `llama_sampler_reset` |
| `llama_sampler_sample` |
| `llama_save_session_file` |
| `llama_set_abort_callback` |
| `llama_set_adapter_cvec` |
| `llama_set_adapters_lora` |
| `llama_set_causal_attn` |
| `llama_set_embeddings` |
| `llama_set_n_threads` |
| `llama_set_sampler` |
| `llama_set_state_data` |
| `llama_set_warmup` |
| `llama_split_path` |
| `llama_split_prefix` |
| `llama_state_get_data` |
| `llama_state_get_size` |
| `llama_state_load_file` |
| `llama_state_save_file` |
| `llama_state_seq_get_data` |
| `llama_state_seq_get_data_ext` |
| `llama_state_seq_get_size` |
| `llama_state_seq_get_size_ext` |
| `llama_state_seq_load_file` |
| `llama_state_seq_save_file` |
| `llama_state_seq_set_data` |
| `llama_state_seq_set_data_ext` |
| `llama_state_set_data` |
| `llama_supports_gpu_offload` |
| `llama_supports_mlock` |
| `llama_supports_mmap` |
| `llama_supports_rpc` |
| `llama_synchronize` |
| `llama_time_us` |
| `llama_token_bos` |
| `llama_token_cls` |
| `llama_token_eos` |
| `llama_token_eot` |
| `llama_token_fim_mid` |
| `llama_token_fim_pad` |
| `llama_token_fim_pre` |
| `llama_token_fim_rep` |
| `llama_token_fim_sep` |
| `llama_token_fim_suf` |
| `llama_token_get_attr` |
| `llama_token_get_score` |
| `llama_token_get_text` |
| `llama_token_is_control` |
| `llama_token_is_eog` |
| `llama_token_nl` |
| `llama_token_pad` |
| `llama_token_sep` |
| `llama_token_to_piece` |
| `llama_tokenize` |
| `llama_version` |
| `llama_vocab_bos` |
| `llama_vocab_cls` |
| `llama_vocab_eos` |
| `llama_vocab_eot` |
| `llama_vocab_fim_mid` |
| `llama_vocab_fim_pad` |
| `llama_vocab_fim_pre` |
| `llama_vocab_fim_rep` |
| `llama_vocab_fim_sep` |
| `llama_vocab_fim_suf` |
| `llama_vocab_get_add_bos` |
| `llama_vocab_get_add_eos` |
| `llama_vocab_get_add_sep` |
| `llama_vocab_get_attr` |
| `llama_vocab_get_score` |
| `llama_vocab_get_suppress_tokens` |
| `llama_vocab_get_text` |
| `llama_vocab_is_control` |
| `llama_vocab_is_eog` |
| `llama_vocab_mask` |
| `llama_vocab_n_tokens` |
| `llama_vocab_nl` |
| `llama_vocab_pad` |
| `llama_vocab_sep` |
| `llama_vocab_type` |

## Current backend and tensor constructor source additions

These 75 source definitions are included in the 812-definition census. Their
presence is separate from qualification of current compiled exports and native
behavior. The frozen-header intersections are now 352/379 `ggml.h`, 66/122
`ggml-backend.h` and 23/65 `ggml-cpu.h`; all other header counts are unchanged.

| Source family | Added definitions | API scope |
|---|---:|---|
| Direct CPU backend/device | 19 | Identity, borrowed device queries, conservative support/offload predicates, synchronous direct/async graph entry points, and graph plans |
| Indexed expert constructors | 2 | `ggml_add_id`, `ggml_mul_mat_id` |
| Forward flash attention | 6 | `ggml_flash_attn_ext`, `ggml_flash_attn_ext_rows`, `ggml_flash_attn_ext_set_prec`, `ggml_flash_attn_ext_get_prec`, `ggml_flash_attn_ext_set_n_kv_max`, `ggml_flash_attn_ext_add_sinks` |
| Direct spatial constructors | 9 | `ggml_conv_transpose_1d`, `ggml_conv_transpose_2d_p0`, `ggml_conv_2d_direct`, `ggml_conv_2d_dw_direct`, `ggml_conv_3d_direct`, `ggml_pool_1d`, `ggml_upscale`, `ggml_upscale_ext`, `ggml_interpolate` |
| Composite convolution and extraction | 12 | `ggml_conv_1d`, `ggml_conv_1d_ph`, `ggml_conv_1d_dw`, `ggml_conv_1d_dw_ph`, `ggml_conv_2d`, `ggml_conv_2d_sk_p0`, `ggml_conv_2d_s1_ph`, `ggml_conv_2d_dw`, `ggml_conv_3d`, `ggml_im2col_3d`, `ggml_im2col_back`, `ggml_col2im_1d` |
| Recurrent and gated attention | 6 | `ggml_ssm_conv`, `ggml_ssm_scan`, `ggml_rwkv_wkv6`, `ggml_gated_linear_attn`, `ggml_rwkv_wkv7`, `ggml_gated_delta_net` |
| DSV4 hyper-connections | 4 | `ggml_dsv4_hc_comb`, `ggml_dsv4_hc_pre`, `ggml_dsv4_hc_pre_gated`, `ggml_dsv4_hc_post` |
| Relative-position, triangular solve and Lightning | 4 | `ggml_add_rel_pos`, `ggml_add_rel_pos_inplace`, `ggml_solve_tri`, `ggml_lightning_indexer` |
| Graph control | 5 | `ggml_build_forward_order`, `ggml_build_forward_select`, `ggml_graph_cpy`, `ggml_graph_add_node`, `ggml_graph_get_tensor` |
| Typed arithmetic and matrix metadata | 4 | `ggml_add_cast`, `ggml_timestep_embedding`, `ggml_mul_mat_set_prec`, `ggml_mul_mat_set_hint` |
| Quantization lifecycle and chunks | 4 | `ggml_quantize_init`, `ggml_quantize_free`, `ggml_quantize_requires_imatrix`, `ggml_quantize_chunk` |

The direct CPU path uses one worker. Plans borrow graph pointer tables and
payload owners, capture counts/worker policy, and observe live input bytes and
retained pointer entries. Capability predicates intentionally admit a narrower
metadata domain than graph execution. Indexed and flash output/input aliases
are checked errors; MUL_MAT_ID and flash also reject self-overlapping output
rows or planes. Input/input reuse remains admitted. Nonempty FFI flash rejects
zero-logical-span sinks even when a canonical owner has sufficient backing.
[README.md](README.md#direct-cpu-backend-and-graph-plans) gives the full current
constructor, execution, ownership and empty-output boundaries.

The flash C-boundary regression reuses 46 nonempty one-chunk and three empty
graphs from the existing independently captured tensor flash corpus, totaling
9,936 F32 output words. Expected bytes are not generated by the new Rust code.
The one-chunk captures assign whole independent query rows to three original
workers; the C replay uses one worker and does not claim multiworker support.
Its test source and the separate external one-worker public-API probes must be
verified on the actual candidate artifacts before recording qualification.
No new fixture file, tensor-kernel implementation or broad validated gate is
implied by this source-only inventory update.

`ggml_flash_attn_back` remains a missing definition; its original constructor
aborts unconditionally. The inventory preserves this source behavior rather
than inferring backward-flash execution from the six forward APIs.

The spatial C-boundary source adds 15 tests, including 535 unchanged original
graph cases totaling 218,824 output bytes from the base, edge and signed-geometry
convolution fixtures. It reuses existing numerical kernels. The current scalar,
one-worker execution domain retains F32 destination, dtype/geometry/resource
checks, canonical transpose/pool output and source-selected depthwise layout,
and rejects output/input overlap. Direct/resize output scatter requires aligned,
nonoverlapping scalar addresses; permitted input/input sharing is tested.
Constructor metadata and empty-output admission remain separate from nonempty
execution checks. [README.md](README.md#direct-convolution-pooling-and-resize-constructors)
records the complete boundary and the 565-observation external probe design.
No passing current artifact, matrix or original/candidate replay result is
inferred from these test definitions or the nine new source locations.

The composite cohort adds twelve test definitions and a compact fixture derived
from fresh public calls to both unchanged-original native scalar providers.
Each capture passed 48 metadata and 44 numerical observations; their normalized
records agree exactly, including 650 descriptors and 88,760 logical payload
bytes across all intermediate and final tensors. The converter packs recorded
values and does not compute expected outputs. The tests also reuse 104 earlier
extraction cases with 253,358 output bytes. Actual compound graph nodes,
intermediate dtypes, context allocation order and view/owning results are retained.
The two shared-kernel admission fixes preserve source-defined packed 3D
remainders and positive-output zero-column folding without changing numeric
loops. Nonempty extraction/folding output requires contiguous active axes;
BACK checks `nb[0] == 4`, COL2IM rechecks source contiguity even when empty, and
output/source aliases are rejected before foreign writes. Existing kernel dtype,
shape, declared-span and resource limits remain checked. Empty public outputs
skip numerical lowering after graph descriptor/storage admission. See
[README.md](README.md#composite-convolution-and-extraction-constructors).
Original-only capture success and source presence do not establish current Rust
library replay, native export census or full-matrix qualification.

The six recurrent constructors add eleven FFI tests using 1,394 retained
recurrent and 331 GDN original/boundary cases. Their compact public corpus adds
83 observations, 612 descriptor records and 36,712 logical bytes per original
profile. On 18 November 2026 the corrected source passed focused offline locked
Clippy, 393 MSVC / 394 GNU GGML tests and native debug-library rebuilds; each
public library then matched all 83 same-profile original observations exactly.
[Current-source qualification](README.md#current-source-qualification) records
the source map, artifacts and four owner receipts. [RECURRENT.md](RECURRENT.md)
retains the metadata deferrals, snapshot/count restrictions, empty-output rules,
destination/input alias checks and scalar kernel limits. The unchanged separate
backend capability whitelist and broad release gates do not inherit closure.

The four HC functions add eight tests over 625 retained original graphs and
108 new public observations per original host. The retained domain has 577
exact accepted outputs (117,828 bytes) and 48 explicit nonfinite rejections.
Both public original profiles agree on 415 descriptors, 13,852 logical bytes
and 2,784 physical output bytes, including raw scale/gate words, empty outputs,
view ownership and graph metadata transitions. Output/input aliases reject;
descriptor-admitted aligned destination self-overlap follows one-worker source
write order. [HYPERCONNECTION.md](HYPERCONNECTION.md) preserves the narrower
scalar and storage boundaries. The 795-definition checkpoint subsequently
passed 401/402 GGML tests and all 108 public observations on MSVC/GNU debug
artifacts. Its export census found exactly 795 names in each. The retained
receipts bind this bounded result; broad gates remain open.

The four auxiliary functions add ten tests over the existing numerical paths:
639 vision/loss graphs, 1,406 Lightning graph controls and 116 new public
observations per original scalar profile. The new cohort contains 60 metadata
and 56 numerical cases, with nine empty computes inside the metadata cases.
Both compact profiles retain 492 descriptors, 23,686 initial physical bytes,
23,224 final logical bytes and 6,856 physical destination bytes. Six NaN cases
remain profile-specific. Canonical inplace score aliases, output/input
disjointness, flat solve matrices, aligned destination scatter, graph metadata
transitions and pre-publication numeric failures are explicit in
[ATTENTION_AUX.md](ATTENTION_AUX.md). Kernels, codecs and the direct-backend
capability whitelist are unchanged. Its native debug checkpoint passed all ten
tests within the 411/412 GGML totals and all 116 exact public observations per
host; the measured 799-name sets retain their source/artifact identity.

### Earlier graph/typed qualification — 18 November 2026

The graph-control family adds nine tests, including exact replay of all 56
original observations and eight focused control/ownership/failure tests. Its
463,068-byte fixture preserves every captured descriptor, graph table and
physical byte. Staged flags/visitation, raw duplicate writes, inactive storage,
checked copy admission and the bounded zero-work context objects are documented
in [GRAPH_CONTROL.md](GRAPH_CONTROL.md); full original workspace planning remains
open. Product diagnostics continue to retain an earlier error until cleared.

The typed family adds fifteen tests and two original 847,805-byte profiles,
each retaining 289 observations. Six scalar ADD type combinations, admitted
packed decoders/CPU encoders, signed timestep behavior and actual Hadamard
execution keep the checked boundaries in [TYPED_AUXILIARY.md](TYPED_AUXILIARY.md).
The ten differing timestep cases stay bound to their respective host math
profiles. The earlier 808-definition graph/typed checkpoint on 18 November 2026 passed 563/562 MSVC/GNU FFI library tests (two ignored each), eight tensor library tests each, and all 56 graph plus 289 typed public observations per host. Its debug PE/ELF name sets matched that checkpoint's 808 source definitions. The 15 targeted repeats were excluded from its full-library totals. Those source, artifact and receipt identities remain in the [dated qualification](README.md#earlier-808-definition-graphtyped-checkpoint--18-november-2026); they do not add tensor tests or public graph/typed replays to the later quantization/rerank batch.

### Current quantization lifecycle/chunk qualification

The four quantization exports have real synchronized cache ownership and checked
chunk writes across 29 defined formats. [GGML_QUANTIZATION.md](GGML_QUANTIZATION.md)
records immutable cache leases, free/reinitialize behavior, importance-row
selection, host-specific IQ1 chunk sorting and resource/alias boundaries. The
current debug batch passed 71 quant tests and 577/576 MSVC/GNU FFI tests (two
external-model prerequisites ignored per host), with all 119 public chunk/IQ1
observations and 48 importance queries matching the corresponding original
profile. Ordinary CRT sort fixture controls add no public Rust case count.
The selected source and exact rebuilt artifacts are bound by the current
qualification receipts. Complete CPU/ISA and release-profile work remains open.

## Historical GGML CPU helper qualification

These nine independently qualified symbols are outside the 255-function llama
C-header inventory. The current GGML source census is broader; its complete
symbol inventory and remaining gaps are recorded in [ABI_SOURCE.md](ABI_SOURCE.md).

| Symbol |
|---|
| `ggml_is_numa` |
| `ggml_numa_init` |
| `ggml_threadpool_free` |
| `ggml_threadpool_new` |
| `ggml_threadpool_params_default` |
| `ggml_threadpool_params_init` |
| `ggml_threadpool_params_match` |
| `ggml_threadpool_pause` |
| `ggml_threadpool_resume` |

`ggml_threadpool_get_n_threads` is declared in the frozen header but is undefined
in the original source and unexported by both original native CPU libraries.

## Implemented frozen GGUF metadata, descriptor and I/O helpers

These 61 symbols are outside the 255-function llama C-header inventory. They
implement Rust-owned empty/loaded metadata contexts, typed values/arrays,
ordered mutation/copying, padded metadata output, tensor descriptor queries,
caller-backed tensor entries and defined tensor-payload writing. Buffer loading
still requires `params.ctx == NULL`; that reader does not create a general
GGML context or tensor allocation. GGUF_CONTEXT.md, GGUF_BUFFER.md and
GGUF_IO.md preserve the earlier component contracts and independent original
corpora. USER_MODEL.md covers the later Rust-owned model tensor factory.
The later [tensor/storage qualification](GGUF_TENSOR_STORAGE.md) adds three
tensor mutation APIs and complete initialized borrowed-payload writes. Across
four MSVC/GNU debug/release libraries, its 144 focused test invocations and
29,556 native requests pass: 25,640 added-tensor requests, 3,744 parsed-metadata
requests and 172 boundary requests containing 44 checked invalid operations.
Its standalone 326-export inventory belongs to that source revision; the
combined historical user-model inventory above is 327. Original full parsed-write
parity, non-null backend buffers and general GGML allocation remain outside
this component. Separate Rust parsed full-file roundtrips establish 32 complete
writes and 48 no-touch preflight rejections, without original parity claims.

The buffer/descriptor checkpoint passed focused debug/release qualification on
both MSVC and GNU/Linux. Each actual library exposes exactly 318 names
(252 llama, four diagnostics, nine GGML and 53 GGUF) and reproduces the complete
384-request buffer corpus and 110-request historical metadata corpus.
The four builds passed 104 focused unit-test invocations. GGUF_BUFFER.md links
the exact source, native-library and capture identities; checked rejection of
the separate GGML-allocation requests remains an explicit boundary.

The subsequent file/callback checkpoint adds five APIs for the same owned
header domain, including measured FILE ownership, callback read traces and
metadata-only output. It passed 120 focused test invocations and 6,008 native
requests across MSVC/GNU debug/release libraries. Each main capture reproduces
all 1,498 original requests and 52,300 callback calls for its own host profile.
GGUF_IO.md records the exact evidence, two original pipe differences and checked
rejection of full tensor writes without defined payload storage.

| Symbol |
|---|
| `gguf_add_tensor` |
| `gguf_find_key` |
| `gguf_find_tensor` |
| `gguf_free` |
| `gguf_get_alignment` |
| `gguf_get_arr_data` |
| `gguf_get_arr_n` |
| `gguf_get_arr_str` |
| `gguf_get_arr_type` |
| `gguf_get_data_offset` |
| `gguf_get_key` |
| `gguf_get_kv_type` |
| `gguf_get_meta_data` |
| `gguf_get_meta_size` |
| `gguf_get_n_kv` |
| `gguf_get_n_tensors` |
| `gguf_get_tensor_name` |
| `gguf_get_tensor_ne` |
| `gguf_get_tensor_offset` |
| `gguf_get_tensor_size` |
| `gguf_get_tensor_type` |
| `gguf_get_val_bool` |
| `gguf_get_val_data` |
| `gguf_get_val_f32` |
| `gguf_get_val_f64` |
| `gguf_get_val_i16` |
| `gguf_get_val_i32` |
| `gguf_get_val_i64` |
| `gguf_get_val_i8` |
| `gguf_get_val_str` |
| `gguf_get_val_u16` |
| `gguf_get_val_u32` |
| `gguf_get_val_u64` |
| `gguf_get_val_u8` |
| `gguf_get_version` |
| `gguf_init_empty` |
| `gguf_init_from_buffer` |
| `gguf_init_from_callback` |
| `gguf_init_from_file` |
| `gguf_init_from_file_ptr` |
| `gguf_remove_key` |
| `gguf_set_arr_data` |
| `gguf_set_arr_str` |
| `gguf_set_kv` |
| `gguf_set_tensor_data` |
| `gguf_set_tensor_type` |
| `gguf_set_val_bool` |
| `gguf_set_val_f32` |
| `gguf_set_val_f64` |
| `gguf_set_val_i16` |
| `gguf_set_val_i32` |
| `gguf_set_val_i64` |
| `gguf_set_val_i8` |
| `gguf_set_val_str` |
| `gguf_set_val_u16` |
| `gguf_set_val_u32` |
| `gguf_set_val_u64` |
| `gguf_set_val_u8` |
| `gguf_type_name` |
| `gguf_write_to_file` |
| `gguf_write_to_file_ptr` |

All 61 frozen GGUF helper names are exported. General GGML allocation,
unsupported foreign descriptor layouts and the stated resource and ownership
boundaries remain separate from symbol availability.

## Rust extensions

| Symbol |
|---|
| `llama_rust_abi_layout` |
| `llama_rust_clear_error` |
| `llama_rust_last_error` |
| `llama_rust_sampler_abi_layout` |

## Remaining public ABI and training scope

`llama_opt_init` and `llama_opt_epoch` now have Rust source implementations;
all 255 frozen llama names are present in the source census. This does not close
`complete-public-abi` or the training, tensor-engine, architecture and backend
gates. Their independent original-provider replay, admitted configuration
boundaries, mutable storage and callback behavior must be assessed on the actual
current artifacts. [ABI_SOURCE.md](ABI_SOURCE.md) distinguishes missing frozen
GGML declarations from names absent in the original CPU providers. USER_MODEL.md
retains the separate factory's architecture, packed tensor and resource bounds.
