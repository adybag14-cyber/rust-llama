//! Optimization statistics with the source's F32/F64 reduction order.

use crate::Result;

pub struct GgmlResult {
    pub(crate) ndata: i64,
    pub(crate) losses: Vec<f32>,
    pub(crate) predictions: Vec<i32>,
    pub(crate) ncorrect: i64,
    period: i32,
    per_datapoint: bool,
}

impl Default for GgmlResult {
    fn default() -> Self {
        Self {
            ndata: 0,
            losses: Vec::new(),
            predictions: Vec::new(),
            ncorrect: 0,
            period: -1,
            per_datapoint: false,
        }
    }
}

impl GgmlResult {
    pub(crate) fn reset(&mut self) {
        self.ndata = 0;
        self.losses.clear();
        self.predictions.clear();
        self.ncorrect = 0;
    }

    pub(crate) fn append(
        &mut self,
        rows: i64,
        loss: f32,
        predictions: &[i32],
        ncorrect: Option<i64>,
        period: i32,
        per_datapoint: bool,
    ) -> Result<()> {
        if rows <= 0
            || period < 1
            || self.ndata
                != rows
                    .checked_mul(self.losses.len() as i64)
                    .ok_or("result row count overflow")?
        {
            return Err("optimizer results require a fixed positive physical batch size".into());
        }
        if self.ndata != 0 && (self.period != period || self.per_datapoint != per_datapoint) {
            return Err(
                "optimizer result mixes incompatible loss normalization or accumulation periods"
                    .into(),
            );
        }
        if !predictions.is_empty() && predictions.len() != rows as usize {
            return Err("classification prediction count differs from the batch size".into());
        }
        let next_rows = self
            .ndata
            .checked_add(rows)
            .ok_or("optimizer result count overflow")?;
        let next_correct = match (self.ncorrect, ncorrect) {
            (old, Some(next)) if old >= 0 => old
                .checked_add(next)
                .ok_or("optimizer correct count overflow")?,
            _ => -1,
        };
        self.losses
            .try_reserve(1)
            .map_err(|_| "optimizer result allocation failed")?;
        self.predictions
            .try_reserve(predictions.len())
            .map_err(|_| "optimizer prediction allocation failed")?;
        self.ndata = next_rows;
        self.ncorrect = next_correct;
        self.period = period;
        self.per_datapoint = per_datapoint;
        self.losses.push(loss);
        self.predictions.extend_from_slice(predictions);
        Ok(())
    }

    pub(crate) fn loss(&self) -> (f64, f64) {
        if self.losses.is_empty() {
            return (0.0, f64::NAN);
        }
        let mut sum = 0.0f64;
        let mut squared = 0.0f64;
        for &loss in &self.losses {
            let value = if self.per_datapoint {
                loss * self.period as f32
            } else {
                loss
            };
            sum += f64::from(value);
            // Multiplication is deliberately F32 before promotion to F64.
            squared += f64::from(value * value);
        }
        let n = self.losses.len() as f64;
        let mean = sum / n;
        let loss = if self.per_datapoint { mean } else { sum };
        let variance = squared / n - mean * mean;
        let uncertainty = if self.losses.len() < 2 {
            f64::NAN
        } else if self.per_datapoint {
            (variance / (n - 1.0)).sqrt()
        } else {
            (variance * n / (n - 1.0)).sqrt()
        };
        (loss, uncertainty)
    }

    pub(crate) fn accuracy(&self) -> (f64, f64) {
        // Retain the source's arithmetic zero/zero sign for an empty result.
        let accuracy = if self.ncorrect >= 0 {
            self.ncorrect as f64 / self.ndata as f64
        } else {
            f64::NAN
        };
        let uncertainty = if self.ncorrect >= 0 && self.ndata >= 2 {
            (accuracy * (1.0 - accuracy) / (self.ndata - 1) as f64).sqrt()
        } else {
            f64::NAN
        };
        (accuracy, uncertainty)
    }
}
