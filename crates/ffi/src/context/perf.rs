//! Synchronization/queue accounting for the synchronous native CPU executor.
//! The model clock is inherited; reading or printing counters never drains work.
use super::{ContextHandle, ContextRuntime};
use crate::*;
use llama_model_runtime::NativeGraphStats;

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct LlamaPerfContextData {
    pub t_start_ms: f64,
    pub t_load_ms: f64,
    pub t_p_eval_ms: f64,
    pub t_eval_ms: f64,
    pub n_p_eval: i32,
    pub n_eval: i32,
    pub n_reused: i32,
    pub n_reallocs_same: i32,
    pub n_reallocs_diff: i32,
}

#[derive(Default)]
pub(crate) struct Performance {
    start: i64,
    load: i64,
    prompt: i64,
    eval: i64,
    n_prompt: i32,
    n_eval: i32,
    no_perf: bool,
    evaluated: bool,
    compute_start: i64,
    pending: i32,
    reset_reuse: u64,
    warmup: bool,
}
impl Performance {
    pub(super) fn new(start: i64, load: i64, no_perf: bool) -> Self {
        Self {
            start,
            load,
            no_perf,
            ..Self::default()
        }
    }
    pub(super) fn queue(&mut self, n: usize, start: i64) {
        if self.pending == 0 {
            self.compute_start = start;
        }
        self.pending = self
            .pending
            .saturating_add(i32::try_from(n).unwrap_or(i32::MAX));
    }
    // The C API synchronizes previously queued work before reclaiming
    // pooled output vectors. A synchronous decoder can commit this boundary
    // after success, but must timestamp it at the start of this batch. Using
    // the current clock here would charge its execution time to both batches.
    pub(super) fn before_output_clear(&mut self, prior_vectors: bool, boundary: i64) {
        if prior_vectors && self.pending != 0 {
            self.finish_pending(boundary);
        }
    }
    pub(crate) fn sync(&mut self) {
        if self.pending != 0 {
            self.finish_pending(monotonic_time_us());
        }
    }
    fn finish_pending(&mut self, now: i64) {
        debug_assert!(self.pending > 0);
        let elapsed = if self.no_perf {
            0
        } else {
            now.saturating_sub(self.compute_start)
        };
        if self.pending == 1 {
            self.eval = self.eval.saturating_add(elapsed);
            self.n_eval = self.n_eval.saturating_add(1);
        } else {
            self.prompt = self.prompt.saturating_add(elapsed);
            self.n_prompt = self.n_prompt.saturating_add(self.pending);
        }
        if !self.evaluated {
            self.load = now.saturating_sub(self.start);
            self.evaluated = true;
        }
        self.pending = 0;
    }
    fn reset(&mut self, stats: NativeGraphStats) {
        self.start = monotonic_time_us();
        self.prompt = 0;
        self.eval = 0;
        self.n_prompt = 0;
        self.n_eval = 0;
        self.reset_reuse = stats.reused;
    }
    fn snapshot(&self, stats: NativeGraphStats) -> LlamaPerfContextData {
        let count = |n: u64| i32::try_from(n).unwrap_or(i32::MAX);
        LlamaPerfContextData {
            t_start_ms: 1e-3 * self.start as f64,
            t_load_ms: 1e-3 * self.load as f64,
            t_p_eval_ms: 1e-3 * self.prompt as f64,
            t_eval_ms: 1e-3 * self.eval as f64,
            n_p_eval: self.n_prompt.max(1),
            n_eval: self.n_eval.max(1),
            n_reused: count(stats.reused.saturating_sub(self.reset_reuse)),
            n_reallocs_same: count(stats.reallocations_same),
            n_reallocs_diff: count(stats.reallocations_different),
        }
    }
}

fn graph_stats(c: &ContextHandle) -> NativeGraphStats {
    match &c.runtime {
        ContextRuntime::Decoder(d) => d.graph_stats(),
        ContextRuntime::Encoder(_) => NativeGraphStats::default(),
    }
}
unsafe fn read(context: *const ContextHandle) -> Result<LlamaPerfContextData> {
    if context.is_null() {
        return Ok(LlamaPerfContextData::default());
    }
    let c = unsafe { reference(context)? };
    Ok(c.perf.snapshot(graph_stats(c)))
}
ffi!(
    llama_perf_context(context: *const ContextHandle) -> LlamaPerfContextData,
    LlamaPerfContextData::default(),
    { unsafe { read(context) } }
);
ffi!(
    llama_perf_context_reset(context: *mut ContextHandle) -> (),
    (),
    {
        let c = unsafe { reference_mut(context)? };
        let stats = graph_stats(c);
        c.perf.reset(stats);
        Ok(())
    }
);
fn emit(level: i32, message: String) -> Result<()> {
    let bytes = CString::new(message).map_err(|_| "invalid performance log bytes")?;
    logging::emit(level, &bytes)
}
ffi!(
    llama_set_warmup(context: *mut ContextHandle, value: u8) -> (),
    (),
    {
        let enabled = boolean(value)?;
        unsafe { reference_mut(context)? }.perf.warmup = enabled;
        emit(1, format!("set_warmup: value = {value}\n"))
    }
);
// The native C runtimes spell the indeterminate result of 0/0 and
// infinity * 0 differently. Format an explicit profile, without changing the
// process locale or transferring format strings across the language boundary.
fn report_rate(value: f64, indeterminate: &str) -> String {
    if value.is_nan() {
        format!("{indeterminate:>8}")
    } else {
        format!("{value:8.2}")
    }
}

fn report_lines(d: LlamaPerfContextData, total: f64, indeterminate: &str) -> [String; 6] {
    let prefix = "llama_perf_context_print:";
    let eval = d.n_eval as f64;
    let prompt = d.n_p_eval as f64;
    let rate = |v| report_rate(v, indeterminate);
    [
        format!("{prefix}        load time = {:10.2} ms\n", d.t_load_ms),
        format!(
            "{prefix} prompt eval time = {:10.2} ms / {:5} tokens ({} ms per token, {} tokens per second)\n",
            d.t_p_eval_ms,
            d.n_p_eval,
            rate(d.t_p_eval_ms / prompt),
            rate(1e3 / d.t_p_eval_ms * prompt)
        ),
        format!(
            "{prefix}        eval time = {:10.2} ms / {:5} runs   ({} ms per token, {} tokens per second)\n",
            d.t_eval_ms,
            d.n_eval,
            rate(d.t_eval_ms / eval),
            rate(1e3 / d.t_eval_ms * eval)
        ),
        format!(
            "{prefix}       total time = {total:10.2} ms / {:5} tokens\n",
            i64::from(d.n_p_eval) + i64::from(d.n_eval)
        ),
        format!("{prefix}    graphs reused = {:10}\n", d.n_reused),
        format!(
            "{prefix}   graph reallocs = {:10}    / {:5}        (same size) / (changed size)\n",
            d.n_reallocs_same, d.n_reallocs_diff
        ),
    ]
}

fn report_indeterminate() -> &'static str {
    if cfg!(all(
        target_arch = "x86_64",
        target_os = "windows",
        target_env = "msvc"
    )) {
        "-nan(ind)"
    } else if cfg!(all(
        target_arch = "x86_64",
        target_os = "linux",
        target_env = "gnu"
    )) {
        "-nan"
    } else {
        "NaN"
    }
}

ffi!(
    llama_perf_context_print(context: *const ContextHandle) -> (),
    (),
    {
        let d = unsafe { read(context)? };
        let total = 1e-3 * monotonic_time_us() as f64 - d.t_start_ms;
        for line in report_lines(d, total, report_indeterminate()) {
            emit(2, line)?;
        }
        Ok(())
    }
);

#[cfg(test)]
mod original;
