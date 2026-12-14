//! Aggregate predictions, accuracy and uncertainty across physical batches.
use super::*;

#[derive(Default)]
pub struct OptResult {
    predictions: Vec<u32>,
    loss: Vec<f32>,
    correct: usize,
    period: usize,
}
impl OptResult {
    pub(super) fn reserve(&mut self, points: usize, s: Schedule) -> Result<()> {
        let period = s.batch / s.microbatch;
        if !self.loss.is_empty() && self.period != period {
            return Err("reset result before changing gradient accumulation".into());
        }
        if points > MAX_FOREIGN_ELEMENTS - self.predictions.len() {
            return Err("reset training result before collecting more output".into());
        }
        self.predictions
            .try_reserve(points)
            .map_err(|_| "prediction allocation")?;
        self.loss
            .try_reserve(points / s.microbatch)
            .map_err(|_| "training loss allocation")?;
        self.period = period;
        Ok(())
    }
    pub(super) fn record(&mut self, report: &Report) {
        self.loss.push(report.loss);
        self.predictions.extend_from_slice(&report.predictions);
        self.correct += report.correct;
    }
    fn mean(&self) -> (f64, f64) {
        if self.loss.is_empty() {
            return (0.0, f64::NAN);
        }
        let n = self.loss.len() as f64;
        let mut sum = 0.0;
        let mut squared = 0.0;
        for &loss in &self.loss {
            let value = loss * self.period as f32;
            sum += f64::from(value);
            squared += f64::from(value * value);
        }
        let mean = sum / n;
        let uncertainty = if n < 2.0 {
            f64::NAN
        } else {
            ((squared / n - mean * mean) / (n - 1.0)).sqrt()
        };
        (mean, uncertainty)
    }
    fn accuracy(&self) -> (f64, f64) {
        let n = self.predictions.len() as f64;
        let p = self.correct as f64 / n;
        (
            p,
            if n < 2.0 {
                f64::NAN
            } else {
                (p * (1.0 - p) / (n - 1.0)).sqrt()
            },
        )
    }
}

ffi!(ggml_opt_result_init()->*mut OptResult,ptr::null_mut(),{
    Ok(Box::into_raw(Box::new(OptResult::default())))
});
ffi!(ggml_opt_result_free(result: *mut OptResult) -> (), (), {
    if !result.is_null() {
        // SAFETY: the caller returns an owning handle exactly once.
        drop(unsafe { Box::from_raw(result) });
    }
    Ok(())
});
ffi!(ggml_opt_result_reset(result: *mut OptResult) -> (), (), {
    let r = unsafe { reference_mut(result)? };
    r.loss.clear();
    r.predictions.clear();
    r.correct = 0;
    r.period = 0;
    Ok(())
});
ffi!(
    ggml_opt_result_ndata(result: *mut OptResult, count: *mut i64) -> (),
    (),
    {
        let r = unsafe { reference(result)? };
        *unsafe { reference_mut(count)? } = r.predictions.len() as i64;
        Ok(())
    }
);
ffi!(
    ggml_opt_result_pred(result: *mut OptResult, pred: *mut i32) -> (),
    (),
    {
        let r = unsafe { reference(result)? };
        if !r.predictions.is_empty() {
            if pred.is_null() || !pred.is_aligned() {
                return Err("null or unaligned training predictions".into());
            }
            // SAFETY: the caller supplies ndata writable I32 elements. Predictions
            // are vocabulary indices within the preflighted model dimensions.
            unsafe {
                ptr::copy_nonoverlapping(r.predictions.as_ptr(), pred.cast(), r.predictions.len())
            };
        }
        Ok(())
    }
);
macro_rules! metric {
    ($name:ident,$method:ident) => {
        ffi!(
            $name(result: *mut OptResult, value: *mut f64, uncertainty: *mut f64) -> (),
            (),
            {
                let (x, u) = unsafe { reference(result)? }.$method();
                *unsafe { reference_mut(value)? } = x;
                if !uncertainty.is_null() {
                    *unsafe { reference_mut(uncertainty)? } = u;
                }
                Ok(())
            }
        );
    };
}
metric!(ggml_opt_result_loss, mean);
metric!(ggml_opt_result_accuracy, accuracy);
