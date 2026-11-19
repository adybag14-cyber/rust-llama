//! Frozen optimizer graph construction, accumulation cadence and state ownership.
//!
//! The public graph owns metadata; CpuBuffer owns all retained bytes. Numeric
//! updates execute the same checked core operations used by ordinary inference.

use crate::ggml_backend::GgmlScheduler;
use crate::ggml_context::GgmlContext;
use crate::ggml_graph::{GgmlGraph, graph_nbytes};
use crate::ggml_memory::{allocate_context, descriptor, read, write};
use crate::ggml_ops::{name, set_name, simple};
use crate::ggml_result::GgmlResult;
use crate::ggml_storage::CpuBuffer;
use crate::ggml_types::{
    FLAG_INPUT, FLAG_LOSS, FLAG_OUTPUT, FLAG_PARAM, GgmlGetOptimizerParams, GgmlInitParams,
    GgmlOptOptimizerParams, GgmlOptParams,
};
use crate::{GgmlTensor, Result, reference, reference_mut};
use llama_behavior::sampling::Mt19937;
use llama_tensor::{Op, OptimizerLimits};
use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;

pub(crate) const FORWARD: i32 = 10;
pub(crate) const GRADIENT: i32 = 20;
pub(crate) const OPTIMIZE: i32 = 30;

pub struct GgmlOptimizer {
    pub(crate) scheduler: *mut GgmlScheduler,
    pub(crate) rng: Mt19937,
    pub(crate) static_graphs: bool,
    pub(crate) optimizer: i32,
    pub(crate) loss_type: i32,
    pub(crate) inputs: *mut GgmlTensor,
    pub(crate) outputs: *mut GgmlTensor,
    pub(crate) labels: *mut GgmlTensor,
    pub(crate) loss: *mut GgmlTensor,
    pub(crate) pred: *mut GgmlTensor,
    pub(crate) ncorrect: *mut GgmlTensor,
    pub(crate) compute: *mut GgmlContext,
    static_context: Option<Box<GgmlContext>>,
    cpu_context: Option<Box<GgmlContext>>,
    static_buffer: Option<Arc<CpuBuffer>>,
    cpu_buffer: Option<Arc<CpuBuffer>>,
    forward: *mut GgmlGraph,
    backward: *mut GgmlGraph,
    optimize: *mut GgmlGraph,
    allocated: *mut GgmlGraph,
    build_type: i32,
    build_allocation: i32,
    pub(crate) period: i32,
    index: i32,
    iteration: i64,
    loss_per_datapoint: bool,
    pub(crate) get_parameters: GgmlGetOptimizerParams,
    pub(crate) parameter_userdata: *mut c_void,
    step_parameters: *mut GgmlTensor,
    gradient_accumulators: Vec<*mut GgmlTensor>,
    first_moments: Vec<*mut GgmlTensor>,
    second_moments: Vec<*mut GgmlTensor>,
    persistent_states: Vec<Option<(i32, i32, [i64; 4])>>,
    ready: bool,
}

unsafe fn context_for_tensors(count: usize) -> Result<Box<GgmlContext>> {
    let bytes = count
        .checked_mul(368)
        .ok_or("optimizer metadata size overflow")?;
    unsafe {
        GgmlContext::new(GgmlInitParams {
            mem_size: bytes,
            mem_buffer: ptr::null_mut(),
            no_alloc: 1,
        })
    }
}

unsafe fn duplicate_tensor(
    context: *mut GgmlContext,
    source: *const GgmlTensor,
    kind: Option<i32>,
) -> Result<*mut GgmlTensor> {
    let source = unsafe { reference(source)? };
    unsafe {
        reference_mut(context)?.tensor(
            kind.unwrap_or(source.type_),
            source.ne,
            None,
            ptr::null_mut(),
            0,
        )
    }
}

unsafe fn named(
    context: *mut GgmlContext,
    operation: Op,
    sources: &[*mut GgmlTensor],
    label: &str,
) -> Result<*mut GgmlTensor> {
    let pointer = unsafe { simple(reference_mut(context)?, operation, sources, false)? };
    set_name(unsafe { reference_mut(pointer)? }, label.as_bytes());
    Ok(pointer)
}

unsafe fn duplicate_graph(
    context: *mut GgmlContext,
    graph: *const GgmlGraph,
) -> Result<*mut GgmlGraph> {
    let graph = unsafe { reference(graph)? }.duplicate(true)?;
    let bytes = graph_nbytes(graph.capacity, true)?;
    unsafe { reference_mut(context)? }.graph(graph, bytes)
}

fn state_signature(tensor: &GgmlTensor) -> Option<(i32, i32, [i64; 4])> {
    let roles = tensor.flags & (FLAG_PARAM | FLAG_LOSS);
    (roles != 0).then_some((roles, tensor.type_, tensor.ne))
}

impl GgmlOptimizer {
    /// # Safety
    /// Static graph pointers and the scheduler are borrowed, live and exclusive.
    /// They outlive this optimizer. Dynamic initialization permits null pointers.
    pub(crate) unsafe fn new(params: GgmlOptParams) -> Result<Box<Self>> {
        if !(0..=3).contains(&params.loss_type)
            || !matches!(params.build_type, FORWARD | GRADIENT | OPTIMIZE)
            || !(0..=1).contains(&params.optimizer)
            || params.opt_period < 1
        {
            return Err(
                "invalid optimizer loss, build type, optimizer or accumulation period".into(),
            );
        }
        let static_graphs = !params.ctx_compute.is_null();
        if static_graphs != !params.inputs.is_null() || static_graphs != !params.outputs.is_null() {
            return Err("static optimizer requires context, input and output together".into());
        }
        let mut owner = Box::new(Self {
            scheduler: params.backend_sched,
            rng: Mt19937::new(5489),
            static_graphs,
            optimizer: params.optimizer,
            loss_type: params.loss_type,
            inputs: params.inputs,
            outputs: params.outputs,
            labels: ptr::null_mut(),
            loss: ptr::null_mut(),
            pred: ptr::null_mut(),
            ncorrect: ptr::null_mut(),
            compute: params.ctx_compute,
            static_context: None,
            cpu_context: None,
            static_buffer: None,
            cpu_buffer: None,
            forward: ptr::null_mut(),
            backward: ptr::null_mut(),
            optimize: ptr::null_mut(),
            allocated: ptr::null_mut(),
            build_type: params.build_type,
            build_allocation: params.build_type,
            period: params.opt_period,
            index: 0,
            iteration: 1,
            loss_per_datapoint: false,
            get_parameters: params.get_opt_pars,
            parameter_userdata: params.get_opt_pars_ud,
            step_parameters: ptr::null_mut(),
            gradient_accumulators: Vec::new(),
            first_moments: Vec::new(),
            second_moments: Vec::new(),
            persistent_states: Vec::new(),
            ready: false,
        });
        if static_graphs {
            let graph = GgmlGraph::new(2048, true)?;
            owner.forward =
                unsafe { reference_mut(owner.compute)? }.graph(graph, graph_nbytes(2048, true)?)?;
            unsafe {
                reference_mut(owner.forward)?.expand(owner.outputs)?;
                owner.build()?;
            }
        }
        Ok(owner)
    }

    /// # Safety
    /// The replacement compute context/forward graph/tensors remain live until
    /// evaluation and its callbacks finish. No previous allocation is active.
    pub(crate) unsafe fn prepare(
        &mut self,
        context: *mut GgmlContext,
        graph: *mut GgmlGraph,
        inputs: *mut GgmlTensor,
        outputs: *mut GgmlTensor,
    ) -> Result<()> {
        if self.static_graphs || self.ready {
            return Err("dynamic optimizer prepare requires an idle dynamic context".into());
        }
        unsafe {
            reference(context)?;
            reference(graph)?;
            reference(inputs)?;
            reference(outputs)?;
        }
        self.compute = context;
        self.forward = graph;
        self.inputs = inputs;
        self.outputs = outputs;
        self.backward = ptr::null_mut();
        self.optimize = ptr::null_mut();
        self.allocated = ptr::null_mut();
        Ok(())
    }

    unsafe fn build(&mut self) -> Result<()> {
        unsafe {
            reference(self.scheduler)?;
            reference(self.compute)?;
            reference(self.inputs)?;
            reference(self.outputs)?;
        }
        if self.static_graphs && unsafe { reference(self.inputs)? }.data.is_null() {
            return Err("static optimizer inputs must already be allocated".into());
        }
        if self.build_type > self.build_allocation {
            return Err("requested graph stage exceeds optimizer allocation type".into());
        }
        let accumulate = self.build_allocation >= GRADIENT
            && !(self.static_graphs && self.build_allocation == OPTIMIZE && self.period == 1);
        let momenta = self.build_allocation == OPTIMIZE && self.optimizer == 0;
        unsafe { reference_mut(self.inputs)? }.flags |= FLAG_INPUT;
        unsafe { reference_mut(self.outputs)? }.flags |= FLAG_OUTPUT;
        let mut parameter_count = 0usize;
        for &pointer in &unsafe { reference(self.forward)? }.nodes {
            let tensor = unsafe { reference(pointer)? };
            if tensor.flags & FLAG_LOSS != 0 {
                return Err("optimizer does not support additional forward loss terms".into());
            }
            parameter_count += usize::from(tensor.flags & FLAG_PARAM != 0);
        }
        if self.static_context.is_none() {
            let per_parameter = usize::from(accumulate) + 2 * usize::from(momenta);
            let count = 1usize
                .checked_add(
                    per_parameter
                        .checked_mul(parameter_count)
                        .ok_or("optimizer state tensor count overflow")?,
                )
                .and_then(|value| value.checked_add(if self.static_graphs { 9 } else { 0 }))
                .ok_or("optimizer state tensor count overflow")?;
            self.static_context = Some(unsafe { context_for_tensors(count)? });
        }
        self.cpu_buffer = None;
        self.cpu_context = Some(unsafe { context_for_tensors(1)? });
        let state_context = self
            .static_context
            .as_deref_mut()
            .expect("created state context") as *mut GgmlContext;
        let result_context = if self.static_graphs {
            state_context
        } else {
            self.compute
        };
        self.loss_per_datapoint = self.loss_type != 1;
        match self.loss_type {
            0 | 1 => {
                self.loss = unsafe { named(result_context, Op::Sum, &[self.outputs], "loss_sum")? };
                if self.loss_type == 0 {
                    let elements = descriptor(unsafe { reference(self.outputs)? })?
                        .elements()
                        .map_err(|error| error.to_string())?;
                    let denominator = (self.period as usize)
                        .checked_mul(elements)
                        .ok_or("mean loss normalization overflow")?;
                    self.loss = unsafe {
                        named(
                            result_context,
                            Op::Scale {
                                scale: 1.0 / denominator as f32,
                                bias: 0.0,
                            },
                            &[self.loss],
                            "loss_mean",
                        )?
                    };
                }
            }
            2 | 3 => {
                self.labels = unsafe { duplicate_tensor(result_context, self.outputs, None)? };
                let labels = unsafe { reference_mut(self.labels)? };
                labels.flags |= FLAG_INPUT;
                set_name(labels, b"labels");
                if self.loss_type == 2 {
                    self.loss = unsafe {
                        named(
                            result_context,
                            Op::CrossEntropyLoss,
                            &[self.outputs, self.labels],
                            "loss_cross_entropy",
                        )?
                    };
                    if self.period > 1 {
                        self.loss = unsafe {
                            named(
                                result_context,
                                Op::Scale {
                                    scale: 1.0 / self.period as f32,
                                    bias: 0.0,
                                },
                                &[self.loss],
                                "loss_cross_entropy_scaled",
                            )?
                        };
                    }
                } else {
                    self.loss = unsafe {
                        named(
                            result_context,
                            Op::Sub,
                            &[self.outputs, self.labels],
                            "loss_error",
                        )?
                    };
                    self.loss = unsafe {
                        named(
                            result_context,
                            Op::Square,
                            &[self.loss],
                            "loss_squared_error",
                        )?
                    };
                    self.loss = unsafe {
                        named(
                            result_context,
                            Op::Sum,
                            &[self.loss],
                            "loss_sum_squared_error",
                        )?
                    };
                    let elements = descriptor(unsafe { reference(self.outputs)? })?
                        .elements()
                        .map_err(|error| error.to_string())?;
                    let denominator = (self.period as usize)
                        .checked_mul(elements)
                        .ok_or("MSE loss normalization overflow")?;
                    self.loss = unsafe {
                        named(
                            result_context,
                            Op::Scale {
                                scale: 1.0 / denominator as f32,
                                bias: 0.0,
                            },
                            &[self.loss],
                            "loss_mean_squared_error",
                        )?
                    };
                }
            }
            _ => unreachable!("validated loss type"),
        }
        unsafe { reference_mut(self.loss)? }.flags |= FLAG_OUTPUT | FLAG_LOSS;
        unsafe { reference_mut(self.forward)?.expand(self.loss)? };
        if self.loss_type == 2 {
            self.pred = unsafe { named(result_context, Op::ArgMax, &[self.outputs], "pred")? };
            unsafe { reference_mut(self.pred)? }.flags |= FLAG_OUTPUT;
            unsafe { reference_mut(self.forward)?.expand(self.pred)? };
            let label_pred = unsafe {
                simple(
                    reference_mut(result_context)?,
                    Op::ArgMax,
                    &[self.labels],
                    false,
                )?
            };
            self.ncorrect = unsafe {
                named(
                    result_context,
                    Op::CountEqual,
                    &[self.pred, label_pred],
                    "ncorrect",
                )?
            };
            unsafe { reference_mut(self.ncorrect)? }.flags |= FLAG_OUTPUT;
            unsafe { reference_mut(self.forward)?.expand(self.ncorrect)? };
        }
        if self.static_buffer.is_some() && self.build_type == FORWARD {
            return Ok(());
        }
        if self.static_buffer.is_none() && self.build_allocation == FORWARD {
            self.static_buffer = unsafe { allocate_context(reference_mut(state_context)?)? };
            return Ok(());
        }
        let nodes = unsafe { reference(self.forward)? }.nodes.clone();
        if self.gradient_accumulators.is_empty() {
            self.gradient_accumulators
                .resize(nodes.len(), ptr::null_mut());
            for (index, &pointer) in nodes.iter().enumerate() {
                let tensor = unsafe { reference(pointer)? };
                self.persistent_states.push(state_signature(tensor));
                if accumulate && tensor.flags & FLAG_PARAM != 0 || tensor.flags & FLAG_LOSS != 0 {
                    self.gradient_accumulators[index] =
                        unsafe { duplicate_tensor(state_context, pointer, Some(0))? };
                }
            }
            if momenta {
                self.first_moments.resize(nodes.len(), ptr::null_mut());
                self.second_moments.resize(nodes.len(), ptr::null_mut());
                for (index, &pointer) in nodes.iter().enumerate() {
                    if unsafe { reference(pointer)? }.flags & FLAG_PARAM != 0 {
                        self.first_moments[index] =
                            unsafe { duplicate_tensor(state_context, pointer, Some(0))? };
                        self.second_moments[index] =
                            unsafe { duplicate_tensor(state_context, pointer, Some(0))? };
                    }
                }
            }
        } else {
            if nodes.len() != self.gradient_accumulators.len()
                || nodes.len() != self.persistent_states.len()
            {
                return Err(
                    "dynamic optimizer forward node count differs from its retained state".into(),
                );
            }
            for (&pointer, expected) in nodes.iter().zip(&self.persistent_states) {
                // Source state is indexed by forward slot. Masks, sliced KV
                // views and attention intermediates may change dimensions as
                // occupied cache rows grow; they own no persistent state.
                if state_signature(unsafe { reference(pointer)? }) != *expected {
                    return Err(
                        "dynamic optimizer parameter/loss slot differs from its retained state"
                            .into(),
                    );
                }
            }
        }
        self.backward = unsafe { duplicate_graph(self.compute, self.forward)? };
        unsafe {
            reference_mut(self.backward)?.backward(
                reference_mut(self.compute)?,
                Some(&self.gradient_accumulators),
            )?
        };
        if self.static_buffer.is_some() && self.build_type == GRADIENT {
            return Ok(());
        }
        if self.static_buffer.is_none() && self.build_allocation == GRADIENT {
            self.static_buffer = unsafe { allocate_context(reference_mut(state_context)?)? };
            unsafe { reference(self.backward)?.reset()? };
            // The original continues into its OPT assertion here. Report the
            // same unsupported allocation-stage boundary without an export stub.
            return Err("frozen optimizer cannot complete an initial GRAD-only build".into());
        }
        self.optimize = unsafe { duplicate_graph(self.compute, self.backward)? };
        let cpu = self
            .cpu_context
            .as_deref_mut()
            .expect("created CPU metadata context");
        self.step_parameters = unsafe {
            cpu.tensor(
                0,
                [if momenta { 7 } else { 2 }, 1, 1, 1],
                None,
                ptr::null_mut(),
                0,
            )?
        };
        let label = if self.optimizer == 0 { "adamw" } else { "sgd" };
        let parameters = unsafe { reference_mut(self.step_parameters)? };
        parameters.flags |= FLAG_INPUT;
        set_name(parameters, format!("{label}_params").as_bytes());
        for (index, &pointer) in nodes.iter().enumerate().rev() {
            let tensor = unsafe { reference(pointer)? };
            let gradient = unsafe { reference(self.optimize)? }
                .gradients
                .get(&(pointer as usize))
                .copied()
                .unwrap_or(ptr::null_mut());
            if gradient.is_null() || tensor.flags & FLAG_PARAM == 0 {
                continue;
            }
            let tensor_name = name(tensor)?;
            let step = if momenta {
                let m = self.first_moments[index];
                let v = self.second_moments[index];
                set_name(
                    unsafe { reference_mut(m)? },
                    &[b"AdamW m for ".as_slice(), &tensor_name].concat(),
                );
                set_name(
                    unsafe { reference_mut(v)? },
                    &[b"AdamW v for ".as_slice(), &tensor_name].concat(),
                );
                unsafe {
                    simple(
                        reference_mut(self.compute)?,
                        Op::OptStepAdamW {
                            limits: OptimizerLimits::default(),
                        },
                        &[pointer, gradient, m, v, self.step_parameters],
                        true,
                    )?
                }
            } else {
                unsafe {
                    simple(
                        reference_mut(self.compute)?,
                        Op::OptStepSgd {
                            limits: OptimizerLimits::default(),
                        },
                        &[pointer, gradient, self.step_parameters],
                        true,
                    )?
                }
            };
            set_name(
                unsafe { reference_mut(step)? },
                &[label.as_bytes(), b" step for ", &tensor_name].concat(),
            );
            unsafe { reference_mut(self.optimize)?.expand(step)? };
        }
        if self.static_buffer.is_none() {
            self.static_buffer = unsafe { allocate_context(reference_mut(state_context)?)? };
            unsafe { reference(self.optimize)?.reset()? };
        }
        self.cpu_buffer =
            unsafe { allocate_context(self.cpu_context.as_deref_mut().expect("CPU context"))? };
        Ok(())
    }

    /// # Safety
    /// Prepared/static graph and scheduler remain live and exclusive.
    pub(crate) unsafe fn allocate(&mut self, backward: bool) -> Result<()> {
        if self.ready {
            return Err("optimizer allocation is already ready for evaluation".into());
        }
        if self.build_type == OPTIMIZE
            && self.period > 1
            && self.index == 0
            && !self.backward.is_null()
        {
            unsafe { reference(self.backward)?.reset()? };
        }
        self.build_type = if backward {
            if (self.index + 1) % self.period == 0 {
                OPTIMIZE
            } else {
                GRADIENT
            }
        } else {
            FORWARD
        };
        if !self.static_graphs {
            unsafe { self.build()? };
        }
        let graph = match self.build_type {
            FORWARD => self.forward,
            GRADIENT => self.backward,
            OPTIMIZE => self.optimize,
            _ => unreachable!(),
        };
        unsafe {
            reference(graph)?;
        }
        if self.allocated != graph {
            let scheduler = unsafe { reference_mut(self.scheduler)? };
            scheduler.reset();
            // The source clones static graphs. Retain the original temporary
            // descriptor's null data, and evaluate immutable snapshots directly.
            if !self.static_graphs {
                unsafe { scheduler.allocate(graph)? };
            }
            self.allocated = graph;
        }
        self.ready = true;
        Ok(())
    }

    pub(crate) fn pending_parameters(
        &self,
    ) -> Result<Option<(GgmlGetOptimizerParams, *mut c_void)>> {
        if !self.ready {
            return Err("optimizer evaluation requires a ready allocation".into());
        }
        if self.allocated == self.optimize {
            if self.get_parameters.is_none() {
                return Err("optimizer parameter callback is null".into());
            }
            Ok(Some((self.get_parameters, self.parameter_userdata)))
        } else {
            Ok(None)
        }
    }

    /// # Safety
    /// No foreign callback runs while this mutable borrow exists. All tensor
    /// payloads are live/exclusive; params were obtained before borrowing self.
    pub(crate) unsafe fn evaluate(
        &mut self,
        params: Option<GgmlOptOptimizerParams>,
        result: Option<&mut GgmlResult>,
    ) -> Result<()> {
        if !self.ready {
            return Err("optimizer evaluation requires a ready allocation".into());
        }
        let optimizing = self.allocated == self.optimize;
        if optimizing {
            let parameters = params.ok_or("optimizer parameter callback was not evaluated")?;
            let values = if self.optimizer == 0 {
                let p = parameters.adamw;
                if !(p.alpha > 0.0
                    && (0.0..=1.0).contains(&p.beta1)
                    && (0.0..=1.0).contains(&p.beta2)
                    && p.eps >= 0.0
                    && (0.0..=1.0).contains(&p.wd))
                {
                    return Err("invalid AdamW optimizer parameters".into());
                }
                vec![
                    p.alpha,
                    p.beta1,
                    p.beta2,
                    p.eps,
                    p.wd,
                    1.0 / (1.0 - p.beta1.powf(self.iteration as f32)),
                    1.0 / (1.0 - p.beta2.powf(self.iteration as f32)),
                ]
            } else {
                let p = parameters.sgd;
                if !(p.alpha > 0.0 && (0.0..=1.0).contains(&p.wd)) {
                    return Err("invalid SGD optimizer parameters".into());
                }
                vec![p.alpha, p.wd]
            };
            let bytes: Vec<u8> = values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect();
            unsafe { write(reference(self.step_parameters)?, 0, &bytes)? };
        }
        unsafe { reference(self.scheduler)?.compute(self.allocated)? };
        if optimizing {
            self.iteration = self
                .iteration
                .checked_add(1)
                .ok_or("optimizer iteration count overflow")?;
        }
        self.index = (self.index + 1) % self.period;
        if !self.static_graphs {
            self.forward = ptr::null_mut();
            self.backward = ptr::null_mut();
            self.optimize = ptr::null_mut();
            self.allocated = ptr::null_mut();
        }
        self.ready = false;
        if let Some(result) = result {
            let rows = unsafe { reference(self.outputs)? }.ne[1];
            let mut loss = [0u8; 4];
            unsafe { read(reference(self.loss)?, 0, &mut loss)? };
            let predictions = if self.pred.is_null() {
                Vec::new()
            } else {
                unsafe { crate::ggml_memory::snapshot(self.pred)? }
                    .to_i32()
                    .map_err(|error| error.to_string())?
            };
            let ncorrect = if self.ncorrect.is_null() {
                None
            } else {
                let mut bytes = [0; 8];
                unsafe { read(reference(self.ncorrect)?, 0, &mut bytes)? };
                Some(i64::from_le_bytes(bytes))
            };
            result.append(
                rows,
                f32::from_le_bytes(loss),
                &predictions,
                ncorrect,
                self.period,
                self.loss_per_datapoint,
            )?;
        }
        Ok(())
    }

    /// # Safety
    /// Static graph pointers remain live and all state payloads are exclusive.
    pub(crate) unsafe fn reset(&mut self, optimizer: bool) -> Result<()> {
        if self.ready {
            return Err("cannot reset an optimizer during a ready evaluation".into());
        }
        let graph = if optimizer {
            self.optimize
        } else {
            self.backward
        };
        if !graph.is_null() {
            unsafe { reference(graph)?.reset()? };
        }
        if optimizer {
            self.iteration = 1;
        }
        Ok(())
    }

    pub(crate) unsafe fn gradient_accumulator(
        &self,
        tensor: *const GgmlTensor,
    ) -> Result<*mut GgmlTensor> {
        let graph = unsafe { reference(self.optimize)? };
        Ok(graph
            .accumulators
            .get(&(tensor as usize))
            .copied()
            .unwrap_or(ptr::null_mut()))
    }
}

/// Parameter callbacks may query the active optimizer. Never retain a Rust
/// reference or exclusive borrow to it while executing foreign code.
/// # Safety
/// Optimizer/result are live and otherwise exclusive. Callbacks obey the public
/// read-only reentry contract and return without freeing either handle.
pub(crate) unsafe fn evaluate(pointer: *mut GgmlOptimizer, result: *mut GgmlResult) -> Result<()> {
    let pending = unsafe { reference(pointer)? }.pending_parameters()?;
    let parameters = match pending {
        Some((Some(callback), userdata)) => Some(unsafe { callback(userdata) }),
        Some((None, _)) => return Err("null optimizer parameter callback".into()),
        None => None,
    };
    let result = if result.is_null() {
        None
    } else {
        Some(unsafe { reference_mut(result)? })
    };
    unsafe { reference_mut(pointer)?.evaluate(parameters, result) }
}
