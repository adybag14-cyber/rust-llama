//! Dynamic dense Llama training. Callbacks see owned storage; a successful
//! logical update immediately publishes an immutable model for saving.
use crate::*;
use llama_model_runtime::Error;
use llama_model_runtime::llama::training::{Optimizer, Parameters, Report, Schedule, Trainer};
use std::{ffi::c_void, sync::Arc};

mod callback;
mod dataset;
mod publication;
mod result;
pub(crate) mod tensor;

pub use callback::OptContext;
pub use dataset::Dataset;
pub(crate) use publication::{Lease, Publication};
pub use result::OptResult;
use tensor::Tensor;

const I32: i32 = 26;
const I64: i32 = 27;

pub type Filter = unsafe extern "C" fn(*const GgmlTensor, *mut c_void) -> bool;
pub type GetParams = unsafe extern "C" fn(*mut c_void) -> Parameters;
pub type Epoch =
    unsafe extern "C" fn(bool, *mut OptContext, *mut Dataset, *mut OptResult, i64, i64, i64);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LlamaOptParams {
    pub n_ctx_train: u32,
    pub param_filter: Option<Filter>,
    pub param_filter_ud: *mut c_void,
    pub get_opt_pars: Option<GetParams>,
    pub get_opt_pars_ud: *mut c_void,
    pub optimizer_type: i32,
}

pub(crate) struct Training {
    pub(crate) trainer: Trainer,
    get: GetParams,
    user: *mut c_void,
    kind: i32,
}

ffi!(
    llama_opt_init(context: *mut ContextHandle, model: *mut ModelHandle, p: LlamaOptParams) -> (),
    (),
    {
        let m = unsafe { reference(model)? }.data.clone();
        let c = unsafe { reference_mut(context)? };
        if !Arc::ptr_eq(&c.model_handle.data, &m) {
            return Err("model and training context differ".into());
        }
        if c.training.is_some() {
            return Err("context already has an optimizer".into());
        }
        let schedule = c.training_schedule()?;
        if p.n_ctx_train != 0 && p.n_ctx_train as usize != schedule.context {
            return Err("training context must match the allocated context".into());
        }
        let filter = p.param_filter.ok_or("missing parameter filter")?;
        let get = p.get_opt_pars.ok_or("missing optimizer callback")?;
        let kind = p.optimizer_type;
        let optimizer = match kind {
            0 => Optimizer::AdamW,
            1 => Optimizer::Sgd,
            _ => return Err("expected AdamW or SGD".into()),
        };
        let trainer = Trainer::new(c.decoder()?.model(), schedule, optimizer, |parameter| {
            let tensor = Tensor::floats(parameter.name, parameter.columns, parameter.values)
                .map_err(Error::InvalidState)?;
            // SAFETY: the caller supplies a synchronous function and userdata.
            // The filter borrows this independent snapshot for this call only.
            let keep = unsafe { filter(tensor.ptr(), p.param_filter_ud) };
            tensor.check().map_err(Error::InvalidState)?;
            Ok(keep)
        })
        .map_err(|e| e.to_string())?;
        c.lease.publish(trainer.model())?;
        c.training = Some(Training {
            trainer,
            get,
            user: p.get_opt_pars_ud,
            kind,
        });
        c.install_training_weights()
    }
);

struct Phase {
    train: bool,
    first: usize,
    end: usize,
    result: *mut OptResult,
    callback: Option<Epoch>,
}

impl Phase {
    unsafe fn run(
        &self,
        training: &mut Training,
        lease: &mut Lease,
        dataset: *mut Dataset,
        tokens: &[u32],
        labels: &[u32],
    ) -> Result<()> {
        let schedule = training.trainer.schedule();
        let n = schedule.context;
        let u = schedule.microbatch;
        let total = (self.end - self.first) * (n / u);
        let start = monotonic_time_us();
        let mut done = 0;
        for row in self.first..self.end {
            let x = &tokens[row * n..(row + 1) * n];
            let y = &labels[row * n..(row + 1) * n];
            let mut offset = 0;
            training
                .trainer
                .sequence(
                    x,
                    y,
                    self.train,
                    || {
                        // SAFETY: the stored callback and user data remain live
                        // for each update until the context is freed.
                        Ok(unsafe { (training.get)(training.user) })
                    },
                    |report, model| {
                        if self.train {
                            lease.publish(model).map_err(Error::InvalidState)?;
                        }
                        if !self.result.is_null() {
                            // SAFETY: the temporary exclusive borrow ends before
                            // read-only metrics are exposed to the epoch callback.
                            unsafe { reference_mut(self.result) }
                                .map_err(Error::InvalidState)?
                                .record(report);
                        }
                        done += 1;
                        if let Some(callback) = self.callback {
                            let mut snapshot = OptContext::new(
                                training.kind,
                                &x[offset..offset + u],
                                &y[offset..offset + u],
                                report,
                            )
                            .map_err(Error::InvalidState)?;
                            // SAFETY: C borrows the snapshot for this call only. No
                            // active context or dataset writes may be reentered.
                            unsafe {
                                callback(
                                    self.train,
                                    &mut snapshot,
                                    dataset,
                                    self.result,
                                    done,
                                    total as i64,
                                    start,
                                )
                            };
                            snapshot.check().map_err(Error::InvalidState)?;
                        }
                        offset += u;
                        Ok(())
                    },
                )
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }
}

ffi!(
    llama_opt_epoch(
        context: *mut ContextHandle,
        dataset: *mut Dataset,
        result_train: *mut OptResult,
        result_eval: *mut OptResult,
        split: i64,
        callback_train: Option<Epoch>,
        callback_eval: Option<Epoch>,
    ) -> (),
    (),
    {
        let c = unsafe { reference_mut(context)? };
        let schedule = c.training_schedule()?;
        let d = unsafe { reference(dataset)? };
        let split = usize::try_from(split).map_err(|_| "negative training split")?;
        if d.width != schedule.context || split > d.count {
            return Err("dataset width or split does not match training context".into());
        }
        if !result_train.is_null() && result_train == result_eval {
            return Err("training and validation results must be separate handles".into());
        }
        let count = d.count;
        let (tokens, labels) = d.tokens()?;
        let vocabulary = c.decoder()?.model().vocabulary();
        if tokens
            .iter()
            .chain(&labels)
            .any(|&t| t as usize >= vocabulary)
        {
            return Err("dataset contains a negative or out-of-vocabulary token or label".into());
        }
        let training = c
            .training
            .as_mut()
            .ok_or("call llama_opt_init before training")?;
        let phases = [
            Phase {
                train: true,
                first: 0,
                end: split,
                result: result_train,
                callback: callback_train,
            },
            Phase {
                train: false,
                first: split,
                end: count,
                result: result_eval,
                callback: callback_eval,
            },
        ];
        for phase in &phases {
            if !phase.result.is_null() {
                unsafe { reference_mut(phase.result)? }
                    .reserve((phase.end - phase.first) * schedule.context, schedule)?;
            }
        }
        let result = phases.iter().try_for_each(|phase| {
            // SAFETY: active handles and callbacks obey the crate-level
            // contract. All inputs were copied before the first callback.
            unsafe { phase.run(training, &mut c.lease, dataset, &tokens, &labels) }
        });
        // Even on failure an earlier complete batch may have published new
        // weights. No cached logits or KV rows may outlive that snapshot.
        c.install_training_weights()?;
        result
    }
);

#[cfg(test)]
mod tests;
