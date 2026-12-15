use super::*;
use llama_behavior::json::{self, Value};
use std::mem::{align_of, offset_of, size_of};

fn field<'a>(value: &'a Value, key: &str) -> &'a Value {
    value.get(key).unwrap_or_else(|| panic!("missing {key}"))
}

fn amount(value: &Value, key: &str) -> f64 {
    field(value, key).as_f64().unwrap()
}

fn captured_data(p: &Value) -> LlamaPerfContextData {
    LlamaPerfContextData {
        t_start_ms: amount(p, "t_start_ms"),
        t_load_ms: amount(p, "t_load_ms"),
        t_p_eval_ms: amount(p, "t_p_eval_ms"),
        t_eval_ms: amount(p, "t_eval_ms"),
        n_p_eval: amount(p, "n_p_eval") as i32,
        n_eval: amount(p, "n_eval") as i32,
        n_reused: amount(p, "n_reused") as i32,
        n_reallocs_same: amount(p, "n_reallocs_same") as i32,
        n_reallocs_diff: amount(p, "n_reallocs_diff") as i32,
    }
}

#[test]
fn original_report_bytes_include_indeterminate_rates_and_zero_time() {
    for (spelling, text) in [
        (
            "-nan",
            include_str!("../../../../../fixtures/ffi/context-perf/gnu-printing.json"),
        ),
        (
            "-nan(ind)",
            include_str!("../../../../../fixtures/ffi/context-perf/msvc-printing.json"),
        ),
    ] {
        let captures = json::parse(text).unwrap();
        let cases = captures.as_array().unwrap();
        assert_eq!(cases.len(), 7);
        for case in cases {
            let data = captured_data(field(case, "perf"));
            let expected = field(case, "messages").as_array().unwrap();
            assert_eq!(expected.len(), 6);
            // Total time is a separate wall measurement. Reinject only that
            // decimal duration; field width, punctuation and count must match.
            let total = field(&expected[3], "message")
                .as_str()
                .unwrap()
                .split_once("total time = ")
                .unwrap()
                .1
                .split_whitespace()
                .next()
                .unwrap()
                .parse::<f64>()
                .unwrap();
            assert!(total.is_finite() && total >= 0.0);
            let lines = report_lines(data, total, spelling);
            for (actual, entry) in lines.iter().zip(expected) {
                assert_eq!(amount(entry, "level"), 2.);
                assert_eq!(
                    actual.as_bytes(),
                    field(entry, "message").as_str().unwrap().as_bytes()
                );
            }
        }
    }
}

#[test]
fn original_context_report_abi_null_counts_and_platform_spelling() {
    let cases = json::parse(include_str!(
        "../../../../../fixtures/ffi/context-perf/reference.json"
    ))
    .unwrap();
    let abi = field(&cases, "abi");
    let null = unsafe { llama_perf_context(std::ptr::null()) };
    assert_eq!(null, captured_data(field(&cases, "null")));
    assert_eq!(
        size_of::<LlamaPerfContextData>(),
        amount(abi, "size") as usize
    );
    assert_eq!(
        align_of::<LlamaPerfContextData>(),
        amount(abi, "align") as usize
    );
    let expected = field(abi, "offsets").as_array().unwrap();
    let actual = [
        offset_of!(LlamaPerfContextData, t_start_ms),
        offset_of!(LlamaPerfContextData, t_load_ms),
        offset_of!(LlamaPerfContextData, t_p_eval_ms),
        offset_of!(LlamaPerfContextData, t_eval_ms),
        offset_of!(LlamaPerfContextData, n_p_eval),
        offset_of!(LlamaPerfContextData, n_eval),
        offset_of!(LlamaPerfContextData, n_reused),
        offset_of!(LlamaPerfContextData, n_reallocs_same),
        offset_of!(LlamaPerfContextData, n_reallocs_diff),
    ];
    assert_eq!(actual.len(), expected.len());
    for (field, offset) in actual.iter().zip(expected) {
        assert_eq!(*field, offset.as_f64().unwrap() as usize);
    }
    let output = report_lines(null, 0.0, report_indeterminate());
    #[cfg(all(target_arch = "x86_64", target_os = "linux", target_env = "gnu"))]
    assert!(output[1].contains("(    -nan ms per token,     -nan tokens per second)"));
    #[cfg(all(target_arch = "x86_64", target_os = "windows", target_env = "msvc"))]
    assert!(output[1].contains("(-nan(ind) ms per token, -nan(ind) tokens per second)"));
    assert!(output[3].contains("      0.00 ms /     0 tokens"));
}

#[test]
fn queued_context_accounting_matches_all_captured_counter_transitions() {
    let captures = json::parse(include_str!(
        "../../../../../fixtures/ffi/context-perf/reference.json"
    ))
    .unwrap();
    let scenarios = field(&captures, "scenarios").as_array().unwrap();
    assert_eq!(scenarios.len(), 6);
    let mut seen = 0;
    for scenario in scenarios {
        let disabled = field(scenario, "no_perf").as_bool().unwrap();
        let pooled =
            field(scenario, "encoder").as_bool().unwrap() && amount(scenario, "pooling") != 0.;
        let mut prior_vectors = false;
        let mut state = Performance::new(monotonic_time_us(), 0, disabled);
        for event in field(scenario, "events").as_array().unwrap() {
            seen += 1;
            let name = field(event, "name").as_str().unwrap();
            // Accepted encodes with pooled output replace prior vectors.
            // Drive the same boundary as the actual encoder, never consult
            // expected counters to decide whether a synchronization occurs.
            if pooled && (name.ends_with("_queued") || name == "pending_before_reset") {
                state.before_output_clear(prior_vectors, monotonic_time_us());
                prior_vectors = true;
            }
            match name {
                "prompt_queued" => state.queue(3, monotonic_time_us()),
                "final_prompt_queued" => state.queue(2, monotonic_time_us()),
                "single_a_queued"
                | "single_b_queued"
                | "single_c_queued"
                | "warmup_queued"
                | "pending_before_reset"
                | "state_sequence_queued" => state.queue(1, monotonic_time_us()),
                "two_singles_sync"
                | "prompt_logits"
                | "warmup_output"
                | "embeddings_sync"
                | "pending_sync"
                | "sequence_embeddings_sync"
                | "state_data_sync"
                | "state_sequence_data" => state.sync(),
                "reset" | "pending_reset" => state.reset(NativeGraphStats::default()),
                "warmup_on" => state.warmup = true,
                "warmup_off" => state.warmup = false,
                "initial"
                | "state_size_no_sync"
                | "state_restore"
                | "state_sequence_size"
                | "empty_rejected" => {}
                _ => panic!("unknown accounting boundary: {name}"),
            }
            let data = state.snapshot(NativeGraphStats::default());
            assert_eq!(data.n_eval, amount(event, "n_eval") as i32, "{name}");
            assert_eq!(data.n_p_eval, amount(event, "n_p_eval") as i32, "{name}");
            if disabled {
                assert_eq!((data.t_p_eval_ms, data.t_eval_ms), (0., 0.));
            }
        }
    }
    assert_eq!(seen, 124);
}

// The original C capture exercised getters, borrowed sequence outputs and
// state transfers in addition to the isolated counter state machine.
#[cfg(all(
    target_arch = "x86_64",
    any(
        all(target_os = "windows", any(target_env = "msvc", target_env = "gnu")),
        all(target_os = "linux", target_env = "gnu")
    )
))]
mod native {
    use super::*;
    use crate::context::encoder::{llama_encode, llama_get_embeddings_seq};
    use crate::context::*;
    use crate::model::{llama_model_free, llama_model_get_vocab, llama_model_load_from_file};
    use crate::state::*;
    use crate::vocab::llama_vocab_n_tokens;
    fn int(v: &Value, k: &str) -> i32 {
        amount(v, k) as i32
    }
    fn boolean_field(v: &Value, k: &str) -> bool {
        field(v, k).as_bool().unwrap()
    }
    struct Trace<'a> {
        context: *mut ContextHandle,
        expected: &'a [Value],
        cursor: usize,
        no_perf: bool,
    }
    impl Trace<'_> {
        fn record(&mut self, name: &str, status: i32) {
            let expected = &self.expected[self.cursor];
            assert_eq!(field(expected, "name").as_str().unwrap(), name);
            assert_eq!(int(expected, "status"), status, "{name}");
            let p = unsafe { llama_perf_context(self.context) };
            assert_eq!(
                (p.n_p_eval, p.n_eval),
                (int(expected, "n_p_eval"), int(expected, "n_eval")),
                "{name}"
            );
            assert!(p.t_start_ms >= 0.0 && p.t_load_ms >= 0.0);
            assert!(p.t_p_eval_ms >= 0.0 && p.t_eval_ms >= 0.0);
            assert!(p.n_reused >= 0 && p.n_reallocs_same >= 0 && p.n_reallocs_diff >= 0);
            if self.no_perf {
                assert_eq!((p.t_p_eval_ms, p.t_eval_ms), (0.0, 0.0), "{name}");
            }
            self.cursor += 1;
        }
        fn eval(&mut self, encoder: bool, position: &mut i32, n: i32, name: &str) {
            let mut tokens = vec![3; n as usize];
            let mut positions: Vec<i32> = (0..n)
                .map(|i| if encoder { i } else { *position + i })
                .collect();
            let batch = LlamaBatch {
                n_tokens: n,
                token: tokens.as_mut_ptr(),
                embd: ptr::null_mut(),
                pos: positions.as_mut_ptr(),
                n_seq_id: ptr::null_mut(),
                seq_id: ptr::null_mut(),
                logits: ptr::null_mut(),
            };
            let status = unsafe {
                if encoder {
                    llama_encode(self.context, batch)
                } else {
                    llama_decode(self.context, batch)
                }
            };
            assert_eq!(
                status,
                0,
                "{}",
                unsafe { CStr::from_ptr(llama_rust_last_error()) }.to_string_lossy()
            );
            *position += n;
            self.record(name, status);
        }
    }

    // Capture only on this test's thread. No pointer into the caller's
    // stack is published, and the callback itself never asserts or panics.
    thread_local! {
        static WARMUP_MESSAGES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }
    unsafe extern "C" fn receive_warmup(
        level: i32,
        message: *const c_char,
        data: *mut std::ffi::c_void,
    ) {
        let _ = WARMUP_MESSAGES.try_with(|seen| {
            let n = seen.get();
            let expected = if n.is_multiple_of(2) {
                c"set_warmup: value = 1\n"
            } else {
                c"set_warmup: value = 0\n"
            };
            let valid = level==1 && data.is_null() && !message.is_null()
                // SAFETY: the logger gives a live NUL-terminated C string.
                && unsafe{CStr::from_ptr(message)}==expected;
            seen.set(if valid {
                n.saturating_add(1)
            } else {
                usize::MAX
            });
        });
    }
    struct SavedLogger(LogCallback, *mut std::ffi::c_void);
    impl Drop for SavedLogger {
        fn drop(&mut self) {
            // SAFETY: the test lock still guards the previous registration.
            unsafe {
                logging::llama_log_set(self.0, self.1);
            }
        }
    }
    #[test]
    fn original_perf_getters_drive_counters_via_public_batches() {
        let _exclusive = logging::TEST_LOGGER_LOCK.lock().unwrap();
        let mut prior = None;
        let mut userdata = ptr::null_mut();
        // SAFETY: outputs are disjoint, and both remain live until copied.
        unsafe {
            logging::llama_log_get(&mut prior, &mut userdata);
        }
        let _restore = SavedLogger(prior, userdata);
        WARMUP_MESSAGES.with(|seen| seen.set(0));
        // SAFETY: receive_warmup has static lifetime and borrows no user data.
        unsafe {
            logging::llama_log_set(Some(receive_warmup), ptr::null_mut());
        }

        let reference = json::parse(include_str!(
            "../../../../../fixtures/ffi/context-perf/reference.json"
        ))
        .unwrap();
        let mut checked = 0;
        let mut refusals = 0;
        // SAFETY: fixture handles are created and released once, output borrows
        // end before further mutations. The expected model and archive are pinned.
        unsafe {
            llama_rust_clear_error();
            for scenario in field(&reference, "scenarios").as_array().unwrap() {
                let encoder = boolean_field(scenario, "encoder");
                let no_perf = boolean_field(scenario, "no_perf");
                let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(if encoder {
                    "../../fixtures/ffi/encoder/plain.gguf"
                } else {
                    "../../fixtures/ffi/native-context-model.gguf"
                });
                let path = CString::new(path.to_str().unwrap()).unwrap();
                let model = llama_model_load_from_file(
                    path.as_ptr(),
                    LlamaModelParams {
                        n_gpu_layers: 0,
                        load_mode: 0,
                        ..LlamaModelParams::default()
                    },
                );
                assert!(
                    !model.is_null(),
                    "{}",
                    CStr::from_ptr(llama_rust_last_error()).to_string_lossy()
                );
                let context = llama_init_from_model(
                    model,
                    LlamaContextParams {
                        n_ctx: 512,
                        n_batch: 64,
                        n_ubatch: 64,
                        n_threads: 1,
                        n_threads_batch: 1,
                        type_k: 0,
                        type_v: 0,
                        flash_attn_type: 0,
                        no_perf: no_perf as u8,
                        embeddings: encoder as u8,
                        pooling_type: int(scenario, "pooling"),
                        ..LlamaContextParams::default()
                    },
                );
                if encoder && cfg!(all(target_os = "windows", target_env = "gnu")) {
                    assert!(context.is_null());
                    let reason = CStr::from_ptr(llama_rust_last_error()).to_string_lossy();
                    assert!(reason.contains("native BERT sequence ordering requires a measured x64 MSVC or GNU profile"),"{reason}");
                    llama_model_free(model);
                    refusals += 1;
                    continue;
                }
                assert!(
                    !context.is_null(),
                    "{}",
                    CStr::from_ptr(llama_rust_last_error()).to_string_lossy()
                );
                let mut trace = Trace {
                    context,
                    expected: field(scenario, "events").as_array().unwrap(),
                    cursor: 0,
                    no_perf,
                };
                let mut position = 0;
                trace.record("initial", 0);
                trace.eval(encoder, &mut position, 3, "prompt_queued");
                llama_get_logits(context);
                trace.record("prompt_logits", 0);
                let first_load = llama_perf_context(context).t_load_ms;
                trace.eval(encoder, &mut position, 1, "single_a_queued");
                trace.eval(encoder, &mut position, 1, "single_b_queued");
                llama_synchronize(context);
                trace.record("two_singles_sync", 0);
                llama_perf_context_reset(context);
                trace.record("reset", 0);
                assert_eq!(llama_perf_context(context).t_load_ms, first_load);
                llama_set_warmup(context, 1);
                trace.record("warmup_on", 0);
                trace.eval(encoder, &mut position, 1, "warmup_queued");
                if encoder {
                    llama_get_embeddings(context);
                } else {
                    llama_get_logits_ith(context, -1);
                }
                trace.record("warmup_output", 0);
                llama_set_warmup(context, 0);
                trace.record("warmup_off", 0);
                trace.eval(encoder, &mut position, 1, "single_c_queued");
                llama_get_embeddings(context);
                trace.record("embeddings_sync", 0);
                trace.eval(encoder, &mut position, 1, "pending_before_reset");
                llama_perf_context_reset(context);
                trace.record("pending_reset", 0);
                llama_synchronize(context);
                trace.record("pending_sync", 0);
                trace.eval(encoder, &mut position, 2, "final_prompt_queued");
                if encoder {
                    llama_get_embeddings_seq(context, 0);
                    trace.record("sequence_embeddings_sync", 0);
                } else {
                    let n = llama_state_get_size(context);
                    trace.record("state_size_no_sync", 0);
                    let mut state = vec![0u8; n];
                    let wrote = llama_state_get_data(context, state.as_mut_ptr(), state.len());
                    trace.record("state_data_sync", if wrote == n { 0 } else { -9 });
                    let restored = llama_state_set_data(context, state.as_ptr(), state.len());
                    trace.record("state_restore", if restored == n { 0 } else { -9 });
                    trace.eval(encoder, &mut position, 1, "state_sequence_queued");
                    let n = llama_state_seq_get_size(context, 0);
                    trace.record("state_sequence_size", 0);
                    state.resize(n, 0);
                    let wrote =
                        llama_state_seq_get_data(context, state.as_mut_ptr(), state.len(), 0);
                    trace.record("state_sequence_data", if wrote == n { 0 } else { -9 });
                }
                let empty = LlamaBatch {
                    n_tokens: 0,
                    token: ptr::null_mut(),
                    embd: ptr::null_mut(),
                    pos: ptr::null_mut(),
                    n_seq_id: ptr::null_mut(),
                    seq_id: ptr::null_mut(),
                    logits: ptr::null_mut(),
                };
                let status = if encoder {
                    llama_encode(context, empty)
                } else {
                    llama_decode(context, empty)
                };
                trace.record("empty_rejected", status);
                assert_eq!(trace.cursor, trace.expected.len());
                checked += trace.cursor;
                let performance = llama_perf_context(context);
                if !no_perf {
                    assert!(performance.t_p_eval_ms > 0.0 && performance.t_eval_ms > 0.0);
                }
                assert_eq!(
                    performance.t_load_ms, first_load,
                    "later evaluations/reset retain first load time"
                );
                if !encoder {
                    let expected = field(scenario, "logits").as_array().unwrap();
                    let vocab = llama_model_get_vocab(model);
                    assert!(!vocab.is_null());
                    assert_eq!(
                        expected.len(),
                        usize::try_from(llama_vocab_n_tokens(vocab)).unwrap()
                    );
                    let values = llama_get_logits_ith(context, -1);
                    assert!(!values.is_null());
                    for (actual, expected) in slice::from_raw_parts(values, expected.len())
                        .iter()
                        .zip(expected)
                    {
                        assert_eq!(actual.to_bits(), expected.as_f64().unwrap() as u32);
                    }
                }
                llama_free(context);
                llama_model_free(model);
            }
        }
        assert_eq!(
            (checked, refusals),
            if cfg!(all(target_os = "windows", target_env = "gnu")) {
                (48, 4)
            } else {
                (124, 0)
            }
        );
        assert_eq!(
            WARMUP_MESSAGES.with(std::cell::Cell::get),
            2 * (6 - refusals)
        );
    }

    #[test]
    fn replacing_decoder_sequence_vectors_drains_only_prior_pooled_work() {
        struct Owned(*mut ModelHandle, *mut ContextHandle);
        impl Drop for Owned {
            fn drop(&mut self) {
                // SAFETY: this exclusively owned pair is freed in dependency order.
                unsafe {
                    llama_free(self.1);
                    llama_model_free(self.0);
                }
            }
        }
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/ffi/native-context-model.gguf");
        let path = CString::new(path.to_str().unwrap()).unwrap();
        // Pooling is fixed on the context, but the emissions can change
        // between batches. The vectors from the *first* batch matter here.
        let mut observed = Vec::new();
        for pool in [0, 1, 2, 3] {
            for first in [0u8, 1] {
                for second in [0u8, 1] {
                    // SAFETY: the model and context remain unique to this case;
                    // the one-token input and position live through each call.
                    unsafe {
                        let model = llama_model_load_from_file(
                            path.as_ptr(),
                            LlamaModelParams {
                                n_gpu_layers: 0,
                                load_mode: 0,
                                ..LlamaModelParams::default()
                            },
                        );
                        assert!(
                            !model.is_null(),
                            "{}",
                            CStr::from_ptr(llama_rust_last_error()).to_string_lossy()
                        );
                        let c = llama_init_from_model(
                            model,
                            LlamaContextParams {
                                n_ctx: 512,
                                n_batch: 64,
                                n_ubatch: 64,
                                n_threads: 1,
                                n_threads_batch: 1,
                                type_k: 0,
                                type_v: 0,
                                flash_attn_type: 0,
                                no_perf: 1,
                                embeddings: first,
                                pooling_type: pool,
                                ..LlamaContextParams::default()
                            },
                        );
                        assert!(
                            !c.is_null(),
                            "{}",
                            CStr::from_ptr(llama_rust_last_error()).to_string_lossy()
                        );
                        let _keep = Owned(model, c);
                        let submit = |n_tokens: i32, position: i32| {
                            let mut pos = position;
                            let mut token = 3;
                            let batch = LlamaBatch {
                                n_tokens,
                                token: &raw mut token,
                                embd: ptr::null_mut(),
                                pos: &raw mut pos,
                                n_seq_id: ptr::null_mut(),
                                seq_id: ptr::null_mut(),
                                logits: ptr::null_mut(),
                            };
                            llama_decode(c, batch)
                        };
                        assert_eq!(submit(1, 0), 0);
                        let previous = pool != 0 && first != 0;
                        assert_eq!(
                            !reference(c).unwrap().decoder_sequences.is_empty(),
                            previous,
                            "pool={pool} first={first}"
                        );
                        let retained = reference(c).unwrap().decoder_sequences.clone();
                        assert_eq!(reference(c).unwrap().perf.pending, 1);
                        assert_eq!(submit(0, 1), -1);
                        assert_eq!(reference(c).unwrap().decoder_sequences, retained);
                        assert_eq!(reference(c).unwrap().perf.pending, 1);
                        llama_set_embeddings(c, second);
                        assert_eq!(submit(1, 1), 0);
                        assert_eq!(
                            !reference(c).unwrap().decoder_sequences.is_empty(),
                            pool != 0 && second != 0
                        );
                        let pending = reference(c).unwrap().perf.pending;
                        llama_synchronize(c);
                        let p = llama_perf_context(c);
                        assert_eq!((p.t_p_eval_ms, p.t_eval_ms), (0., 0.));
                        let outcome = (pending, p.n_p_eval, p.n_eval);
                        let expected = if previous { (1, 1, 2) } else { (2, 2, 1) };
                        observed.push((pool, first, second, outcome, expected));
                    }
                }
            }
        }
        assert_eq!(observed.len(), 16);
        let failures: Vec<_> = observed
            .iter()
            .filter(|(_, _, _, actual, expected)| actual != expected)
            .collect();
        assert!(
            failures.is_empty(),
            "pooled replacement counters: {failures:?}"
        );
    }
}

#[test]
fn pooled_boundaries_charge_only_disjoint_intervals() {
    let mut state = Performance::new(100, 0, false);
    state.queue(1, 110);
    state.before_output_clear(false, 180);
    assert_eq!((state.pending, state.eval), (1, 0));
    state.before_output_clear(true, 205);
    assert_eq!(
        (state.pending, state.eval, state.n_eval, state.load),
        (0, 95, 1, 105)
    );
    state.queue(3, 205);
    state.before_output_clear(true, 245);
    state.before_output_clear(true, 290);
    assert_eq!(
        (state.pending, state.prompt, state.n_prompt, state.load),
        (0, 40, 3, 105)
    );
    assert_eq!(state.eval + state.prompt, 245 - 110);
}
