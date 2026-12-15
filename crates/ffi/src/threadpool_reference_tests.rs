//! Independent frozen-header native-threadpool replay. Reference outputs come
//! from unmodified source CPU builds with OpenMP disabled, not from Rust.
use crate::{
    context::{encoder::llama_encode, *},
    model::*,
    threadpool::*,
    vocab::*,
    *,
};
use llama_behavior::json::{self, Value};
use std::mem::{align_of, offset_of, size_of};
use std::path::Path;

#[cfg(target_env = "msvc")]
const REFERENCE: &str = include_str!("../../../fixtures/ffi/threadpool/reference-msvc.json");
#[cfg(target_env = "msvc")]
const DATA: &[u8] = include_bytes!("../../../fixtures/ffi/threadpool/reference-msvc.bin");
#[cfg(target_env = "gnu")]
const REFERENCE: &str = include_str!("../../../fixtures/ffi/threadpool/reference-gnu.json");
#[cfg(target_env = "gnu")]
const DATA: &[u8] = include_bytes!("../../../fixtures/ffi/threadpool/reference-gnu.bin");

fn field<'a>(value: &'a Value, key: &str) -> &'a Value {
    value.get(key).unwrap()
}
fn array(value: &Value) -> &[Value] {
    value.as_array().unwrap()
}
fn integer(value: &Value) -> i64 {
    value.as_i64().unwrap()
}
fn number(value: &Value, key: &str) -> i64 {
    integer(field(value, key))
}
fn clean() {
    unsafe {
        llama_rust_clear_error();
    }
}
fn okay() {
    let error = unsafe { CStr::from_ptr(llama_rust_last_error()) };
    assert!(error.to_bytes().is_empty(), "{}", error.to_string_lossy());
}
struct ModelOwner(*mut ModelHandle);
impl Drop for ModelOwner {
    fn drop(&mut self) {
        unsafe {
            llama_model_free(self.0);
        }
    }
}
struct ContextOwner(*mut ContextHandle);
impl Drop for ContextOwner {
    fn drop(&mut self) {
        unsafe {
            llama_free(self.0);
        }
    }
}
struct PoolOwner(*mut std::ffi::c_void);
impl PoolOwner {
    fn new(count: i32, poll: u32, paused: u8) -> Self {
        if count == 0 {
            return Self(ptr::null_mut());
        }
        let mut params = unsafe { ggml_threadpool_params_default(count) };
        params.poll = poll;
        params.paused = paused;
        let pool = unsafe { ggml_threadpool_new(&mut params) };
        okay();
        assert!(!pool.is_null());
        Self(pool)
    }
}
impl Drop for PoolOwner {
    fn drop(&mut self) {
        unsafe {
            ggml_threadpool_free(self.0);
        }
    }
}

#[test]
fn native_threadpool_frozen_parameters_and_context_outputs() {
    clean();
    let corpus = json::parse(REFERENCE).unwrap();
    let expected_layout: Vec<_> = array(field(&corpus, "layout"))
        .iter()
        .map(integer)
        .collect();
    assert_eq!(
        expected_layout,
        [
            size_of::<GgmlThreadpoolParams>() as i64,
            align_of::<GgmlThreadpoolParams>() as i64,
            offset_of!(GgmlThreadpoolParams, cpumask) as i64,
            offset_of!(GgmlThreadpoolParams, n_threads) as i64,
            offset_of!(GgmlThreadpoolParams, prio) as i64,
            offset_of!(GgmlThreadpoolParams, poll) as i64,
            offset_of!(GgmlThreadpoolParams, strict_cpu) as i64,
            offset_of!(GgmlThreadpoolParams, paused) as i64
        ]
    );
    for expected in array(field(&corpus, "defaults")) {
        let params = unsafe { ggml_threadpool_params_default(number(expected, "n") as i32) };
        assert_eq!(i64::from(params.n_threads), number(expected, "n"));
        assert_eq!(i64::from(params.prio), number(expected, "prio"));
        assert_eq!(i64::from(params.poll), number(expected, "poll"));
        assert_eq!(
            params.strict_cpu != 0,
            field(expected, "strict").as_bool().unwrap()
        );
        assert_eq!(
            params.paused != 0,
            field(expected, "paused").as_bool().unwrap()
        );
        assert_eq!(
            params.cpumask.iter().map(|&v| i64::from(v)).sum::<i64>(),
            number(expected, "selected_cpus")
        );
        let mut initialized = params;
        initialized.cpumask.fill(0x55);
        initialized.paused = 0x55;
        unsafe {
            ggml_threadpool_params_init(&mut initialized, params.n_threads);
        }
        assert_eq!(
            unsafe { ggml_threadpool_params_match(&params, &initialized) },
            u8::from(field(expected, "init_matches").as_bool().unwrap())
        );
        assert_eq!(
            initialized.paused != 0,
            field(expected, "init_paused").as_bool().unwrap()
        );
    }
    let first = unsafe { ggml_threadpool_params_default(3) };
    for (edit, expected) in array(field(&corpus, "matches")).iter().enumerate() {
        let mut next = first;
        match edit {
            1 => next.paused = 1,
            2 => next.n_threads = 2,
            3 => next.prio = -1,
            4 => next.poll = 0,
            5 => next.strict_cpu = 1,
            6 => next.cpumask[0] = 1,
            7 => next.cpumask[63] = 1,
            8 => next.cpumask[511] = 1,
            _ => {}
        }
        assert_eq!(
            unsafe { ggml_threadpool_params_match(&first, &next) },
            u8::from(expected.as_bool().unwrap())
        );
    }
    okay();
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/ffi");
    assert_eq!(array(field(&corpus, "defaults")).len(), 6);
    assert_eq!(array(field(&corpus, "matches")).len(), 9);
    assert_eq!(array(field(&corpus, "cases")).len(), 25);
    let mut seen_stages = 0usize;
    let mut observed_words = 0usize;
    for (case_number, case) in array(field(&corpus, "cases")).iter().enumerate() {
        let encoder = field(case, "family").as_str().unwrap() == "bert";
        let settings: Vec<_> = array(field(case, "settings")).iter().map(integer).collect();
        let path = fixtures.join(if encoder {
            "encoder/plain.gguf"
        } else {
            "native-context-model.gguf"
        });
        let path = CString::new(path.to_str().unwrap()).unwrap();
        let model_params = LlamaModelParams {
            n_gpu_layers: 0,
            load_mode: 0,
            use_extra_bufts: 0,
            ..LlamaModelParams::default()
        };
        let model = ModelOwner(unsafe { llama_model_load_from_file(path.as_ptr(), model_params) });
        okay();
        assert!(!model.0.is_null());
        let flash = settings.get(6).copied().unwrap_or(1) as i32;
        let microbatch = settings.get(7).copied().unwrap_or(8) as u32;
        let context_params = LlamaContextParams {
            n_ctx: 64,
            n_batch: 64,
            n_ubatch: microbatch,
            n_threads: settings[0] as i32,
            n_threads_batch: settings[1] as i32,
            type_k: 0,
            type_v: 0,
            flash_attn_type: flash,
            no_perf: 1,
            embeddings: u8::from(encoder),
            pooling_type: 0,
            ..LlamaContextParams::default()
        };
        let context = ContextOwner(unsafe { llama_init_from_model(model.0, context_params) });
        okay();
        assert!(!context.0.is_null());
        let generation = PoolOwner::new(settings[2] as i32, settings[4] as u32, settings[5] as u8);
        let batch_pool = PoolOwner::new(settings[3] as i32, settings[4] as u32, settings[5] as u8);
        unsafe {
            llama_attach_threadpool(context.0, generation.0, batch_pool.0);
        }
        okay();
        let vocabulary = unsafe { llama_vocab_n_tokens(llama_model_get_vocab(model.0)) } as usize;
        let width = unsafe { llama_model_n_embd(model.0) } as usize;
        let layers = unsafe { llama_model_n_layer(model.0) } as usize;
        assert_eq!(array(field(case, "stages")).len(), 5);
        assert_eq!(
            field(case, "generation_present").as_bool(),
            Some(!generation.0.is_null())
        );
        assert_eq!(
            field(case, "batch_present").as_bool(),
            Some(!batch_pool.0.is_null())
        );
        for expected in array(field(case, "stages")) {
            let stage = number(expected, "stage");
            assert_eq!(stage as usize, seen_stages % 5);
            seen_stages += 1;
            unsafe {
                if stage == 1 && !generation.0.is_null() {
                    ggml_threadpool_pause(generation.0);
                    ggml_threadpool_resume(generation.0);
                }
                if stage == 2 {
                    llama_set_n_threads(context.0, settings[1] as i32, settings[0] as i32);
                }
                if stage == 3 {
                    llama_detach_threadpool(context.0);
                }
                if stage == 4 {
                    llama_attach_threadpool(context.0, generation.0, ptr::null_mut());
                }
            }
            okay();
            let mut tokens: Vec<_> = array(field(expected, "tokens"))
                .iter()
                .map(|v| integer(v) as i32)
                .collect();
            let mut flags = vec![1i8; tokens.len()];
            let batch = LlamaBatch {
                n_tokens: tokens.len() as i32,
                token: tokens.as_mut_ptr(),
                embd: ptr::null_mut(),
                pos: ptr::null_mut(),
                n_seq_id: ptr::null_mut(),
                seq_id: ptr::null_mut(),
                logits: flags.as_mut_ptr(),
            };
            let status = unsafe {
                if encoder {
                    llama_encode(context.0, batch)
                } else {
                    llama_decode(context.0, batch)
                }
            };
            okay();
            assert_eq!(
                i64::from(status),
                number(expected, "status"),
                "case {case_number} stage {stage}"
            );
            let configured: Vec<_> = array(field(expected, "configured"))
                .iter()
                .map(integer)
                .collect();
            assert_eq!(
                configured,
                [
                    i64::from(unsafe { llama_n_threads(context.0) }),
                    i64::from(unsafe { llama_n_threads_batch(context.0) })
                ]
            );
            let offset = number(expected, "offset") as usize;
            let count = number(expected, "count") as usize;
            let mut actual = Vec::new();
            unsafe {
                if encoder {
                    let output = llama_get_embeddings(context.0);
                    assert!(!output.is_null());
                    actual.extend(
                        slice::from_raw_parts(output, tokens.len() * width)
                            .iter()
                            .map(|v| v.to_bits()),
                    );
                } else {
                    for row in 0..tokens.len() {
                        let output = llama_get_logits_ith(context.0, row as i32);
                        assert!(!output.is_null());
                        actual.extend(
                            slice::from_raw_parts(output, vocabulary)
                                .iter()
                                .map(|v| v.to_bits()),
                        );
                    }
                }
            }
            okay();
            assert_eq!(offset, observed_words * 4);
            assert_eq!(actual.len(), count);
            for (index, (&actual, bytes)) in actual
                .iter()
                .zip(DATA[offset..offset + count * 4].as_chunks::<4>().0)
                .enumerate()
            {
                assert_eq!(
                    actual,
                    u32::from_le_bytes(*bytes),
                    "case {case_number} stage {stage} word {index}"
                );
            }
            if !encoder && flash != 0 {
                let stats = unsafe { &*context.0 }.decoder().unwrap().execution_stats();
                let mut expected_partitions = 0;
                for chunk in tokens.chunks(microbatch as usize) {
                    let requested = configured[usize::from(chunk.len() > 1)] as usize;
                    let capacity = if stage == 3 {
                        0
                    } else if chunk.len() > 1 && stage != 4 && settings[3] != 0 {
                        settings[3]
                    } else {
                        settings[2]
                    } as usize;
                    expected_partitions += if capacity == 0 {
                        requested
                    } else {
                        requested.min(capacity)
                    };
                }
                assert_eq!(
                    stats.configured_worker_partitions,
                    expected_partitions * layers
                );
                assert_eq!(
                    stats.threads_executing_partitions,
                    expected_partitions * layers
                );
            }
            observed_words += actual.len();
        }
        unsafe {
            llama_detach_threadpool(context.0);
        }
        drop(context);
        drop(batch_pool);
        drop(generation);
        drop(model);
    }
    assert_eq!((seen_stages, observed_words), (125, 73_744));
    assert_eq!(observed_words * 4, DATA.len());
}

#[test]
fn attached_context_retains_workers_after_public_pool_handle_is_freed() {
    clean();
    let corpus = json::parse(REFERENCE).unwrap();
    let expected_case = array(field(&corpus, "cases"))
        .iter()
        .find(|case| {
            field(case, "family").as_str() == Some("llama")
                && array(field(case, "settings"))
                    .iter()
                    .map(integer)
                    .collect::<Vec<_>>()
                    == [4, 5, 2, 0, 0, 0]
        })
        .unwrap();
    let expected = &array(field(expected_case, "stages"))[0];
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/ffi/native-context-model.gguf");
    let path = CString::new(path.to_str().unwrap()).unwrap();
    let model = ModelOwner(unsafe {
        llama_model_load_from_file(
            path.as_ptr(),
            LlamaModelParams {
                n_gpu_layers: 0,
                load_mode: 0,
                use_extra_bufts: 0,
                ..LlamaModelParams::default()
            },
        )
    });
    okay();
    assert!(!model.0.is_null());
    let context = ContextOwner(unsafe {
        llama_init_from_model(
            model.0,
            LlamaContextParams {
                n_ctx: 64,
                n_batch: 64,
                n_ubatch: 8,
                n_threads: 4,
                n_threads_batch: 5,
                type_k: 0,
                type_v: 0,
                flash_attn_type: 1,
                no_perf: 1,
                ..LlamaContextParams::default()
            },
        )
    });
    okay();
    assert!(!context.0.is_null());
    let pool = PoolOwner::new(2, 0, 1);
    unsafe {
        llama_attach_threadpool(context.0, pool.0, ptr::null_mut());
    }
    okay();
    drop(pool);
    let mut tokens: Vec<_> = array(field(expected, "tokens"))
        .iter()
        .map(|v| integer(v) as i32)
        .collect();
    let mut flags = vec![1i8; tokens.len()];
    let status = unsafe {
        llama_decode(
            context.0,
            LlamaBatch {
                n_tokens: tokens.len() as i32,
                token: tokens.as_mut_ptr(),
                embd: ptr::null_mut(),
                pos: ptr::null_mut(),
                n_seq_id: ptr::null_mut(),
                seq_id: ptr::null_mut(),
                logits: flags.as_mut_ptr(),
            },
        )
    };
    okay();
    assert_eq!(i64::from(status), number(expected, "status"));
    let vocabulary = unsafe { llama_vocab_n_tokens(llama_model_get_vocab(model.0)) } as usize;
    let offset = number(expected, "offset") as usize;
    let count = number(expected, "count") as usize;
    let words = DATA[offset..offset + count * 4].as_chunks::<4>().0;
    assert_eq!(words.len(), vocabulary * tokens.len());
    for (row, expected) in words.chunks_exact(vocabulary).enumerate() {
        let output = unsafe { llama_get_logits_ith(context.0, row as i32) };
        okay();
        assert!(!output.is_null());
        // SAFETY: the successful, live decoder owns this output row until its
        // next mutation. Every input requested an output of this width.
        let actual = unsafe { slice::from_raw_parts(output, vocabulary) };
        for (actual, word) in actual.iter().zip(expected) {
            assert_eq!(actual.to_bits(), u32::from_le_bytes(*word));
        }
    }
    unsafe {
        llama_detach_threadpool(context.0);
    }
    okay();
    drop(context);
    drop(model);
}
