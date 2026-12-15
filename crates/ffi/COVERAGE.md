# Frozen C ABI export coverage

The frozen header declares 255 llama C functions, and the original DLL contains
those 255 unmangled symbols. Its 39 additional mangled C++ exports are outside
this public C-header inventory. The Rust library now exports **all 255 names**
with the scoped semantics below. It adds **4 diagnostic/layout extensions**, **2 opt-in versioned context entry points** and
**2 post-freeze upstream functions**. This is symbol
coverage; see the [versioned context contract](../../docs/NATIVE_DECODERS.md)
for the two new entry points. Accepted configurations and behavioral limits remain in README.md,
SAMPLERS.md, STATE.md, EXECUTION.md, SPLITS.md, ENUMS.md, METADATA.md, CHAT.md, BATCH_EXT.md, PERFORMANCE.md, ADAPTERS.md and ENCODER.md.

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
boundaries. The [file stream checkpoint](FILE_STREAMS.md) additionally implements both FILE* loaders on 64-bit GNU/Linux and MSVC/Windows.

The sampler-performance checkpoint adds real per-chain CPU time/counts and
three perf functions, plus two global logger functions. PERFORMANCE.md records
no_perf, reset/clone/copy rules, callback ownership and independent MSVC/GNU
captures. A separate native graph scheduler now provides the context counters,
printer, reset and deprecated dense warmup setter. A frozen-header caller
replayed 80 snapshots and 32 log messages per MSVC/GNU debug/release library.
See [context performance](PERFORMANCE.md#context-performance-and-synchronization).
Backend-attached sampling is a separate capability.

The extended batch checkpoint checks debug/release PE and ELF tables: exactly
211 frozen exports, four extensions and 44 absent exports. The original-header
client passes on all four Rust libraries; see `evidence/2026-11-11/c-batch-ext`.
It adds twelve public builders and llama_process
for the existing admitted dense Llama decode contexts. BATCH_EXT.md records
source builder side effects, owned embedding storage, mixed input, output rules
and the independently captured Windows/GNU corpus. The subsequent encoder checkpoint is scoped separately in ENCODER.md;
BERT extended-batch processing remains separate; later native decoder additions are described above.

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

See [BACKEND_SAMPLING.md](BACKEND_SAMPLING.md) for the eight sequence-attached CPU sampling functions.

The accept-all optimizer parameter predicate is independent of optimizer setup or training. `llama_print_system_info` reports compile-time ISA flags for the Rust CPU implementation. It never advertises unlinked C-only LLAMAFILE, REPACK or OpenMP support; a portable baseline build can return just `CPU : `.

See [MODEL_SAVE.md](MODEL_SAVE.md) for the loaded dense-Llama save path, its two versioned layouts and complete file comparisons.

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

## Post-freeze upstream functions

These are additions at the [current source pin](../../docs/UPSTREAM_20261213.md),
not part of the 255-function denominator. They use the same opaque Rust model
handles. See [retained string arrays](METADATA.md#post-freeze-tts-string-arrays).

| Symbol |
|---|
| `llama_model_meta_arr_n` |
| `llama_model_meta_arr_str` |

## Rust extensions

| Symbol |
|---|
| `llama_rust_4a32c88f_context_default_params` |
| `llama_rust_4a32c88f_init_from_model` |
| `llama_rust_abi_layout` |
| `llama_rust_clear_error` |
| `llama_rust_last_error` |
| `llama_rust_sampler_abi_layout` |

## Additional supporting CPU exports

[CPU pool handles and first-party NUMA initialization](THREADPOOLS.md)
use ten `ggml_` functions outside the frozen `llama_` inventory.
The original CPU header declares `ggml_threadpool_get_n_threads`
but the original libraries tested here did not export it.

| Symbol |
|---|
| `ggml_is_numa` |
| `ggml_numa_init` |
| `ggml_threadpool_free` |
| `ggml_threadpool_get_n_threads` |
| `ggml_threadpool_new` |
| `ggml_threadpool_params_default` |
| `ggml_threadpool_params_init` |
| `ggml_threadpool_params_match` |
| `ggml_threadpool_pause` |
| `ggml_threadpool_resume` |

## User-model helpers

[Callback-based model initialization](USER_MODEL.md) adds seven `ggml_`
and 22 `gguf_` functions in addition to the ten CPU functions above.
Payload transfers and name access require live user-model callback tensors on
the invoking thread or registered training tensors. Byte and element queries
also support live, caller-owned descriptors as described below.
These are outside the 255-symbol denominator.

| Symbol |
|---|
| `ggml_backend_tensor_get` |
| `ggml_backend_tensor_set` |
| `ggml_fp16_to_fp32` |
| `ggml_fp32_to_fp16` |
| `ggml_get_name` |
| `ggml_nbytes` |
| `ggml_nelements` |
| `gguf_find_key` |
| `gguf_free` |
| `gguf_get_n_kv` |
| `gguf_init_empty` |
| `gguf_init_from_buffer` |
| `gguf_init_from_file` |
| `gguf_remove_key` |
| `gguf_set_arr_data` |
| `gguf_set_arr_str` |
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

## Descriptor queries and platform clocks

These 47 additional names use the frozen C metadata vocabulary and the
existing tensor layout. See [contracts and limits](DESCRIPTORS.md).
They bring the GGML subtotal to 99 names, including numeric helpers below.

| Symbol |
|---|
| `ggml_are_same_shape` |
| `ggml_are_same_stride` |
| `ggml_blck_size` |
| `ggml_can_repeat` |
| `ggml_element_size` |
| `ggml_get_glu_op` |
| `ggml_get_unary_op` |
| `ggml_glu_op_name` |
| `ggml_is_3d` |
| `ggml_is_contiguous` |
| `ggml_is_contiguous_0` |
| `ggml_is_contiguous_1` |
| `ggml_is_contiguous_2` |
| `ggml_is_contiguous_channels` |
| `ggml_is_contiguous_rows` |
| `ggml_is_contiguous_to_1` |
| `ggml_is_contiguous_to_2` |
| `ggml_is_contiguous_to_3` |
| `ggml_is_contiguously_allocated` |
| `ggml_is_empty` |
| `ggml_is_matrix` |
| `ggml_is_permuted` |
| `ggml_is_quantized` |
| `ggml_is_scalar` |
| `ggml_is_transposed` |
| `ggml_is_vector` |
| `ggml_is_view` |
| `ggml_n_dims` |
| `ggml_nbytes_pad` |
| `ggml_nrows` |
| `ggml_op_desc` |
| `ggml_op_name` |
| `ggml_op_symbol` |
| `ggml_prec_get_acc` |
| `ggml_prec_get_src` |
| `ggml_prec_set_acc` |
| `ggml_prec_set_src` |
| `ggml_row_size` |
| `ggml_status_to_string` |
| `ggml_time_init` |
| `ggml_time_ms` |
| `ggml_time_us` |
| `ggml_type_name` |
| `ggml_type_size` |
| `ggml_type_sizef` |
| `ggml_unary_op_name` |
| `ggml_unravel_index` |

## Portable numeric helpers

Seven additional conversion functions complement the two FP16 scalars
above. The four chunk-quantization functions share the CPU quantization
and importance-weight logic. This adds eleven `ggml_` names, not eleven
model architectures. See [contracts and test scope](RECOVERED_CPU.md).

| Symbol |
|---|
| `ggml_bf16_to_fp32` |
| `ggml_fp32_to_bf16` |
| `ggml_fp16_to_fp32_row` |
| `ggml_fp32_to_fp16_row` |
| `ggml_bf16_to_fp32_row` |
| `ggml_fp32_to_bf16_row_ref` |
| `ggml_fp32_to_bf16_row` |
| `ggml_quantize_init` |
| `ggml_quantize_free` |
| `ggml_quantize_requires_imatrix` |
| `ggml_quantize_chunk` |

## Extended GGUF helpers

The same Rust metadata owner supplies 39 additional functions beyond
the 22 listed above. This brings the GGUF inventory to **61 C names**.
Read the [storage, lifetime and I/O restrictions](RECOVERED_CPU.md)
before using borrowed pointers or attaching external storage.

| Symbol |
|---|
| `gguf_add_tensor` |
| `gguf_find_tensor` |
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
| `gguf_init_from_callback` |
| `gguf_init_from_file_ptr` |
| `gguf_set_kv` |
| `gguf_set_tensor_data` |
| `gguf_type_name` |
| `gguf_write_to_file` |
| `gguf_write_to_file_ptr` |

## Dynamic training helpers

[Dense F32 Llama training](TRAINING.md) adds 24 `ggml_opt_` functions for the
two frozen `llama_opt_` entry points. Dataset and result handles belong to
this library. This is not a static graph API or a claim of general GGML ABI
compatibility.

| Symbol |
|---|
| `ggml_opt_context_optimizer_type` |
| `ggml_opt_dataset_data` |
| `ggml_opt_dataset_free` |
| `ggml_opt_dataset_get_batch_host` |
| `ggml_opt_dataset_init` |
| `ggml_opt_dataset_labels` |
| `ggml_opt_dataset_ndata` |
| `ggml_opt_get_constant_optimizer_params` |
| `ggml_opt_get_default_optimizer_params` |
| `ggml_opt_inputs` |
| `ggml_opt_labels` |
| `ggml_opt_loss` |
| `ggml_opt_ncorrect` |
| `ggml_opt_optimizer_name` |
| `ggml_opt_outputs` |
| `ggml_opt_pred` |
| `ggml_opt_result_accuracy` |
| `ggml_opt_result_free` |
| `ggml_opt_result_init` |
| `ggml_opt_result_loss` |
| `ggml_opt_result_ndata` |
| `ggml_opt_result_pred` |
| `ggml_opt_result_reset` |
| `ggml_opt_static_graphs` |

## Not implemented / not exported

No missing frozen C-header names. The platform, architecture, resource and
behavioral restrictions documented above still apply. The separately
versioned upstream interface is not the frozen interface.

### Windows GNU file-stream exception

The full symbol inventory above is for the supported x64 Windows MSVC
and GNU/Linux profiles. The existing `file_stream` module is conditional
on those platforms. A Windows GNU build does **not** supply
`llama_model_load_from_file_ptr` or `llama_adapter_lora_init_from_file_ptr`.
This is different from the GGUF header-stream functions: see
[the CRT ownership rules](RECOVERED_CPU.md). Do not pass a CRT stream
across incompatible runtime instances.
