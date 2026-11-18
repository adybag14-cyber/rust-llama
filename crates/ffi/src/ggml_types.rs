//! C layouts from the pinned GGML and Llama optimization headers.
//!
//! Enum fields use their C integer representation so the boundary can reject
//! unknown values without first creating an invalid Rust enum. C boolean inputs
//! use bytes and are validated before entering the implementation.

use crate::GgmlTensor;
use crate::ggml::{GgmlContext, GgmlScheduler};
use crate::ggml_opt::{GgmlDataset, GgmlOptimizer, GgmlResult};
use std::ffi::c_void;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GgmlInitParams {
    pub mem_size: usize,
    pub mem_buffer: *mut c_void,
    pub no_alloc: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GgmlAdamWParams {
    pub alpha: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub wd: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GgmlSgdParams {
    pub alpha: f32,
    pub wd: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GgmlOptOptimizerParams {
    pub adamw: GgmlAdamWParams,
    pub sgd: GgmlSgdParams,
}

pub type GgmlGetOptimizerParams =
    Option<unsafe extern "C" fn(*mut c_void) -> GgmlOptOptimizerParams>;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GgmlOptParams {
    pub backend_sched: *mut GgmlScheduler,
    pub ctx_compute: *mut GgmlContext,
    pub inputs: *mut GgmlTensor,
    pub outputs: *mut GgmlTensor,
    pub loss_type: i32,
    pub build_type: i32,
    pub opt_period: i32,
    pub get_opt_pars: GgmlGetOptimizerParams,
    pub get_opt_pars_ud: *mut c_void,
    pub optimizer: i32,
}

/// Callback tensor handles are borrowed. A callback must complete before the
/// enclosing optimizer can replace its transient compute graph. Read-only
/// optimizer, dataset, result and tensor queries are permitted during this call.
pub type GgmlEpochCallback = Option<
    unsafe extern "C" fn(u8, *mut GgmlOptimizer, *mut GgmlDataset, *mut GgmlResult, i64, i64, i64),
>;

pub type LlamaOptParamFilter = Option<unsafe extern "C" fn(*const GgmlTensor, *mut c_void) -> u8>;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LlamaOptParams {
    pub n_ctx_train: u32,
    pub param_filter: LlamaOptParamFilter,
    pub param_filter_ud: *mut c_void,
    pub get_opt_pars: GgmlGetOptimizerParams,
    pub get_opt_pars_ud: *mut c_void,
    pub optimizer_type: i32,
}

pub(crate) const FLAG_INPUT: i32 = 1;
pub(crate) const FLAG_OUTPUT: i32 = 2;
pub(crate) const FLAG_PARAM: i32 = 4;
pub(crate) const FLAG_LOSS: i32 = 8;
pub(crate) const FLAG_COMPUTE: i32 = 16;
