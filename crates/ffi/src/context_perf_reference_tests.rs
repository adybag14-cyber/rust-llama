//! Frozen pre-port MSVC/GNU observations. Never regress the queue to direct
//! call counting or substitute repeated batch sizes for scheduler events.
use super::{LOGGER_TEST, LogState, RestoreLogger, field, logger};
use crate::{
    context::perf::*,
    logging::{llama_log_get, llama_log_set},
    *,
};
use llama_behavior::json::{self, Value};
use std::mem::{align_of, offset_of, size_of};
use std::path::Path;

#[cfg(target_env = "msvc")]
const CAPTURE: &str =
    include_str!("../../../evidence/2026-11-11/context-perf-prerequisite/windows-v1/original.json");
#[cfg(not(target_env = "msvc"))]
const CAPTURE: &str =
    include_str!("../../../evidence/2026-11-11/context-perf-prerequisite/linux-v1/original.json");

struct OwnedContext(*mut ContextHandle);
impl Drop for OwnedContext {
    fn drop(&mut self) {
        unsafe { context::llama_free(self.0) }
    }
}
fn create(no_perf: bool, flash: i32) -> OwnedContext {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/ffi/native-context-model.gguf");
    let path = CString::new(path.to_str().unwrap()).unwrap();
    unsafe {
        let m = model::llama_model_load_from_file(
            path.as_ptr(),
            LlamaModelParams {
                n_gpu_layers: 0,
                load_mode: 0,
                ..LlamaModelParams::default()
            },
        );
        assert!(!m.is_null());
        let cp = LlamaContextParams {
            n_ctx: 512,
            n_batch: 16,
            n_ubatch: 4,
            n_seq_max: 4,
            n_threads: 1,
            n_threads_batch: 1,
            type_k: 0,
            type_v: 0,
            flash_attn_type: flash,
            kv_unified: 1,
            no_perf: u8::from(no_perf),
            offload_kqv: 0,
            op_offload: 0,
            ..LlamaContextParams::default()
        };
        let c = context::llama_init_from_model(m, cp);
        model::llama_model_free(m);
        assert!(!c.is_null());
        OwnedContext(c)
    }
}
fn decode(c: &OwnedContext, n: i32) -> i32 {
    assert!((0..=4).contains(&n));
    let mut tokens = [1, 2, 3, 4];
    unsafe { context::llama_decode(c.0, batch::llama_batch_get_one(tokens.as_mut_ptr(), n)) }
}

fn assert_event(event: &Value, data: LlamaPerfContextData, no_perf: bool) {
    let expected = field(event, "perf");
    for (key, observed) in [
        ("n_p_eval", data.n_p_eval),
        ("n_eval", data.n_eval),
        ("n_reused", data.n_reused),
        ("n_reallocs_same", data.n_reallocs_same),
        ("n_reallocs_diff", data.n_reallocs_diff),
    ] {
        assert_eq!(
            field(expected, key).as_i64(),
            Some(observed as i64),
            "{key}: {event:?}"
        );
    }
    for ms in [
        data.t_start_ms,
        data.t_load_ms,
        data.t_p_eval_ms,
        data.t_eval_ms,
    ] {
        assert!(ms.is_finite() && ms >= 0.);
        assert!((ms * 1000. - (ms * 1000.).round()).abs() < 0.001);
    }
    if no_perf {
        assert_eq!([data.t_p_eval_ms, data.t_eval_ms], [0.; 2]);
    }
}

fn normalize_timing(text: &str) -> String {
    // The reference carries real timings, not deterministic durations. Omit
    // only decimal fields; keep counts, units, exact punctuation and NULs.
    text.split_ascii_whitespace()
        .map(|s| {
            if s.trim_start_matches('(').parse::<f64>().is_ok() && s.contains('.') {
                if s.starts_with('(') {
                    "(<measured>"
                } else {
                    "<measured>"
                }
            } else {
                s
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

#[test]
fn original_context_performance_graph_reuse_queue_and_logging() {
    let _exclusive = LOGGER_TEST.lock().unwrap();
    let source = json::parse(CAPTURE).unwrap();
    let layout = [
        size_of::<LlamaPerfContextData>(),
        align_of::<LlamaPerfContextData>(),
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
    assert_eq!(
        field(&source, "abi")
            .as_array()
            .unwrap()
            .iter()
            .map(|e| e.as_u64().unwrap() as usize)
            .collect::<Vec<_>>(),
        layout
    );
    assert_eq!(
        unsafe { llama_perf_context(ptr::null()) },
        LlamaPerfContextData::default()
    );
    let cases = field(&source, "cases").as_array().unwrap();
    assert_eq!(cases.len(), 4);
    let mut snapshots = 0;
    for case in cases {
        let no_perf = field(case, "no_perf").as_bool().unwrap();
        let flash = field(case, "flash").as_i64().unwrap() as i32;
        let c = create(no_perf, flash);
        let mut logs = LogState::new(13);
        unsafe {
            let mut initial = None;
            let mut userdata = ptr::null_mut();
            llama_log_get(&mut initial, &mut userdata);
            let _restore = RestoreLogger(initial, userdata);
            llama_log_set(Some(logger), (&raw mut logs).cast());
            let mut prior = llama_perf_context(c.0);
            for event in field(case, "events").as_array().unwrap() {
                let op = field(event, "op").as_str().unwrap();
                match op {
                    "decode" => {
                        let n = field(event, "tokens").as_i64().unwrap() as i32;
                        assert_eq!(Some(decode(&c, n) as i64), field(event, "code").as_i64());
                        continue;
                    }
                    "reset-before-first-eval" | "reset-after-eval" | "final-reset" => {
                        llama_perf_context_reset(c.0)
                    }
                    "warmup-true" => llama_set_warmup(c.0, 1),
                    "warmup-false" => {
                        llama_set_warmup(c.0, 0);
                        llama_perf_context_print(c.0);
                    }
                    "warmup-eval" => context::llama_synchronize(c.0),
                    s if s.contains("after-sync") => context::llama_synchronize(c.0),
                    _ => {}
                }
                let data = llama_perf_context(c.0);
                assert_event(event, data, no_perf);
                assert!(data.t_start_ms >= prior.t_start_ms);
                if op != "prompt-after-sync" {
                    assert_eq!(data.t_load_ms, prior.t_load_ms);
                }
                if op.contains("before-sync") {
                    assert_eq!(data.t_p_eval_ms, prior.t_p_eval_ms);
                    assert_eq!(data.t_eval_ms, prior.t_eval_ms);
                }
                if op.contains("reset") {
                    assert_eq!(data.t_p_eval_ms, 0.);
                    assert_eq!(data.t_eval_ms, 0.);
                }
                if !no_perf && op == "prompt-after-sync" {
                    assert!(data.t_p_eval_ms > 0.);
                }
                if !no_perf && op == "warmup-eval" {
                    assert!(data.t_eval_ms > 0.);
                }
                prior = data;
                snapshots += 1;
            }
            assert!(logs.callback_roundtrip);
            let expected = field(case, "logs").as_array().unwrap();
            assert_eq!(logs.calls.len(), expected.len());
            for (i, (a, b)) in logs.calls.iter().zip(expected).enumerate() {
                assert_eq!(field(a, "level"), field(b, "level"));
                let actual = field(a, "bytes").as_str().unwrap();
                let expected = field(b, "bytes").as_str().unwrap();
                if (2..=5).contains(&i) {
                    assert_eq!(normalize_timing(actual), normalize_timing(expected));
                } else {
                    assert_eq!(actual, expected);
                }
            }
        }
    }
    assert_eq!(snapshots, 80);
}

#[test]
fn queued_reset_transfers_and_lifetime_reallocations() {
    let c = create(false, 0);
    unsafe {
        assert_eq!(decode(&c, 1), 0);
        assert_eq!(decode(&c, 1), 0);
        let pending = llama_perf_context(c.0);
        assert_eq!(pending.n_p_eval, 1);
        llama_perf_context_reset(c.0);
        assert_eq!(llama_perf_context(c.0).n_reused, 0);
        assert!(!context::llama_get_logits_ith(c.0, -1).is_null());
        let drained = llama_perf_context(c.0);
        assert_eq!(drained.n_p_eval, 2);
        assert!(drained.t_p_eval_ms > 0.);
        assert_eq!(decode(&c, 4), 0);
        let before = llama_perf_context(c.0);
        assert_eq!(before.n_p_eval, 2);
        assert_eq!(before.n_reallocs_diff, 1);
        let size = state::llama_state_get_size(c.0);
        assert_eq!(llama_perf_context(c.0), before);
        let mut bytes = vec![0; size];
        assert_eq!(
            state::llama_state_get_data(c.0, bytes.as_mut_ptr(), size),
            size
        );
        assert_eq!(llama_perf_context(c.0).n_p_eval, 6);
        llama_perf_context_reset(c.0);
        let after = llama_perf_context(c.0);
        assert_eq!(after.n_p_eval, 1);
        assert_eq!(after.n_reallocs_diff, 1);
        assert_eq!(after.t_load_ms, drained.t_load_ms);
    }
}
