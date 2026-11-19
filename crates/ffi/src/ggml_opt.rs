//! Public optimizer/dataset/result APIs and the frozen high-level iteration.

use crate::ggml_backend::GgmlScheduler;
use crate::ggml_context::GgmlContext;
pub use crate::ggml_dataset::GgmlDataset;
use crate::ggml_graph::GgmlGraph;
pub use crate::ggml_optimizer::GgmlOptimizer;
use crate::ggml_optimizer::{OPTIMIZE, evaluate};
pub use crate::ggml_result::GgmlResult;
use crate::ggml_time::{initialize, time_us};
use crate::ggml_types::{
    GgmlAdamWParams, GgmlEpochCallback, GgmlGetOptimizerParams, GgmlOptOptimizerParams,
    GgmlOptParams, GgmlSgdParams,
};
use crate::{GgmlTensor, Result, boolean, ffi, reference, reference_mut};
use std::ffi::{c_char, c_void};
use std::io::Write;
use std::ptr;

pub(crate) fn default_parameters() -> GgmlOptOptimizerParams {
    GgmlOptOptimizerParams {
        adamw: GgmlAdamWParams {
            alpha: 0.001,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            wd: 0.0,
        },
        sgd: GgmlSgdParams {
            alpha: 0.001,
            wd: 0.0,
        },
    }
}

pub(crate) fn default_context(scheduler: *mut GgmlScheduler, loss_type: i32) -> GgmlOptParams {
    GgmlOptParams {
        backend_sched: scheduler,
        ctx_compute: ptr::null_mut(),
        inputs: ptr::null_mut(),
        outputs: ptr::null_mut(),
        loss_type,
        build_type: OPTIMIZE,
        opt_period: 1,
        get_opt_pars: Some(ggml_opt_get_default_optimizer_params),
        get_opt_pars_ud: ptr::null_mut(),
        optimizer: 0,
    }
}

ffi!(
    ggml_opt_get_default_optimizer_params(userdata: *mut c_void) -> GgmlOptOptimizerParams,
    GgmlOptOptimizerParams::default(),
    {
        let _ = userdata;
        Ok(default_parameters())
    }
);
ffi!(
    ggml_opt_get_constant_optimizer_params(userdata: *mut c_void) -> GgmlOptOptimizerParams,
    GgmlOptOptimizerParams::default(),
    { Ok(unsafe { *reference(userdata.cast::<GgmlOptOptimizerParams>())? }) }
);
ffi!(
    ggml_opt_default_params(scheduler: *mut GgmlScheduler, loss_type: i32) -> GgmlOptParams,
    default_context(ptr::null_mut(), loss_type),
    { Ok(default_context(scheduler, loss_type)) }
);
ffi!(
    ggml_opt_init(params: GgmlOptParams) -> *mut GgmlOptimizer,
    ptr::null_mut(),
    { Ok(Box::into_raw(unsafe { GgmlOptimizer::new(params)? })) }
);
ffi!(ggml_opt_free(context: *mut GgmlOptimizer) -> (), (), {
    if !context.is_null() {
        unsafe {
            reference(context)?;
            drop(Box::from_raw(context));
        }
    }
    Ok(())
});
ffi!(
    ggml_opt_reset(context: *mut GgmlOptimizer, optimizer: u8) -> (),
    (),
    { unsafe { reference_mut(context)?.reset(boolean(optimizer)?) } }
);
ffi!(
    ggml_opt_static_graphs(context: *mut GgmlOptimizer) -> bool,
    false,
    { Ok(unsafe { reference(context)? }.static_graphs) }
);
ffi!(
    ggml_opt_context_optimizer_type(context: *mut GgmlOptimizer) -> i32,
    -1,
    { Ok(unsafe { reference(context)? }.optimizer) }
);
ffi!(
    ggml_opt_optimizer_name(optimizer: i32) -> *const c_char,
    c"undefined".as_ptr(),
    {
        Ok(match optimizer {
            0 => c"adamw".as_ptr(),
            1 => c"sgd".as_ptr(),
            _ => c"undefined".as_ptr(),
        })
    }
);

macro_rules! tensor_query {
    ($name:ident, $field:ident) => {
        ffi!(
            $name(context: *mut GgmlOptimizer) -> *mut GgmlTensor,
            ptr::null_mut(),
            { Ok(unsafe { reference(context)? }.$field) }
        );
    };
}
tensor_query!(ggml_opt_inputs, inputs);
tensor_query!(ggml_opt_outputs, outputs);
tensor_query!(ggml_opt_labels, labels);
tensor_query!(ggml_opt_loss, loss);
tensor_query!(ggml_opt_pred, pred);
tensor_query!(ggml_opt_ncorrect, ncorrect);
ffi!(
    ggml_opt_grad_acc(context: *mut GgmlOptimizer, tensor: *const GgmlTensor) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { reference(context)?.gradient_accumulator(tensor) } }
);

ffi!(
    ggml_opt_dataset_init(
        data_type: i32,
        label_type: i32,
        width: i64,
        label_width: i64,
        ndata: i64,
        shard: i64,
    ) -> *mut GgmlDataset,
    ptr::null_mut(),
    {
        Ok(Box::into_raw(GgmlDataset::new(
            data_type,
            label_type,
            width,
            label_width,
            ndata,
            shard,
        )?))
    }
);
ffi!(
    ggml_opt_dataset_free(dataset: *mut GgmlDataset) -> (),
    (),
    {
        if !dataset.is_null() {
            unsafe {
                reference(dataset)?;
                drop(Box::from_raw(dataset));
            }
        }
        Ok(())
    }
);
ffi!(
    ggml_opt_dataset_ndata(dataset: *mut GgmlDataset) -> i64,
    -1,
    { Ok(unsafe { reference(dataset)? }.ndata) }
);
ffi!(
    ggml_opt_dataset_data(dataset: *mut GgmlDataset) -> *mut GgmlTensor,
    ptr::null_mut(),
    { Ok(unsafe { reference(dataset)? }.data) }
);
ffi!(
    ggml_opt_dataset_labels(dataset: *mut GgmlDataset) -> *mut GgmlTensor,
    ptr::null_mut(),
    { Ok(unsafe { reference(dataset)? }.labels) }
);
ffi!(
    ggml_opt_dataset_shuffle(
        context: *mut GgmlOptimizer,
        dataset: *mut GgmlDataset,
        rows: i64,
    ) -> (),
    (),
    { unsafe { reference_mut(dataset)?.shuffle(&mut reference_mut(context)?.rng, rows) } }
);
ffi!(
    ggml_opt_dataset_get_batch(
        dataset: *mut GgmlDataset,
        data: *mut GgmlTensor,
        labels: *mut GgmlTensor,
        index: i64,
    ) -> (),
    (),
    { unsafe { reference(dataset)?.copy_batch(data, labels, index) } }
);

/// Validate all destination ranges before copying either dataset component.
unsafe fn publish_bytes(bytes: &[u8], destination: *mut c_void) -> Result<()> {
    if bytes.is_empty() {
        return Ok(());
    }
    if destination.is_null() || bytes.len() > isize::MAX as usize {
        return Err("invalid host dataset output range".into());
    }
    (destination as usize)
        .checked_add(bytes.len())
        .ok_or("host dataset output address overflow")?;
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), destination.cast(), bytes.len());
    }
    Ok(())
}

ffi!(
    ggml_opt_dataset_get_batch_host(
        dataset: *mut GgmlDataset,
        data: *mut c_void,
        data_bytes: usize,
        labels: *mut c_void,
        index: i64,
    ) -> (),
    (),
    {
        let dataset = unsafe { reference(dataset)? };
        if labels.is_null() != dataset.labels.is_null() {
            return Err("dataset host batch label presence differs".into());
        }
        let (data_copy, label_copy) = unsafe { dataset.batch(data_bytes, index)? };
        for (pointer, length) in [(data, data_copy.len()), (labels, label_copy.len())] {
            if length > 0
                && (pointer.is_null()
                    || length > isize::MAX as usize
                    || (pointer as usize).checked_add(length).is_none())
            {
                return Err("invalid host batch destination".into());
            }
        }
        unsafe {
            publish_bytes(&data_copy, data)?;
            publish_bytes(&label_copy, labels)?;
        }
        Ok(())
    }
);

ffi!(ggml_opt_result_init() -> *mut GgmlResult, ptr::null_mut(), { Ok(Box::into_raw(Box::<GgmlResult>::default())) });
ffi!(ggml_opt_result_free(result: *mut GgmlResult) -> (), (), {
    if !result.is_null() {
        unsafe {
            reference(result)?;
            drop(Box::from_raw(result));
        }
    }
    Ok(())
});
ffi!(ggml_opt_result_reset(result: *mut GgmlResult) -> (), (), {
    unsafe { reference_mut(result)? }.reset();
    Ok(())
});
ffi!(
    ggml_opt_result_ndata(result: *mut GgmlResult, count: *mut i64) -> (),
    (),
    {
        let value = unsafe { reference(result)? }.ndata;
        unsafe {
            *reference_mut(count)? = value;
        }
        Ok(())
    }
);
ffi!(
    ggml_opt_result_loss(result: *mut GgmlResult, loss: *mut f64, uncertainty: *mut f64) -> (),
    (),
    {
        let source = unsafe { reference(result)? };
        if source.losses.is_empty() && uncertainty.is_null() {
            return Err("the frozen empty loss query requires an uncertainty output".into());
        }
        let (value, unc) = source.loss();
        unsafe {
            reference_mut(loss)?;
            if !uncertainty.is_null() {
                reference_mut(uncertainty)?;
            }
            *loss = value;
            if !uncertainty.is_null() {
                *uncertainty = unc;
            }
        }
        Ok(())
    }
);
ffi!(
    ggml_opt_result_accuracy(
        result: *mut GgmlResult,
        accuracy: *mut f64,
        uncertainty: *mut f64,
    ) -> (),
    (),
    {
        let (value, unc) = unsafe { reference(result)? }.accuracy();
        unsafe {
            reference_mut(accuracy)?;
            if !uncertainty.is_null() {
                reference_mut(uncertainty)?;
            }
            *accuracy = value;
            if !uncertainty.is_null() {
                *uncertainty = unc;
            }
        }
        Ok(())
    }
);
ffi!(
    ggml_opt_result_pred(result: *mut GgmlResult, predictions: *mut i32) -> (),
    (),
    {
        let values = &unsafe { reference(result)? }.predictions;
        if !values.is_empty() {
            unsafe {
                reference_mut(predictions)?;
            }
            let bytes = values
                .len()
                .checked_mul(4)
                .ok_or("result prediction size overflow")?;
            if bytes > isize::MAX as usize || (predictions as usize).checked_add(bytes).is_none() {
                return Err("result prediction range overflow".into());
            }
            unsafe {
                ptr::copy_nonoverlapping(values.as_ptr(), predictions, values.len());
            }
        }
        Ok(())
    }
);

ffi!(
    ggml_opt_prepare_alloc(
        context: *mut GgmlOptimizer,
        compute: *mut GgmlContext,
        graph: *mut GgmlGraph,
        inputs: *mut GgmlTensor,
        outputs: *mut GgmlTensor,
    ) -> (),
    (),
    { unsafe { reference_mut(context)?.prepare(compute, graph, inputs, outputs) } }
);
ffi!(
    ggml_opt_alloc(context: *mut GgmlOptimizer, backward: u8) -> (),
    (),
    { unsafe { reference_mut(context)?.allocate(boolean(backward)?) } }
);
ffi!(
    ggml_opt_eval(context: *mut GgmlOptimizer, result: *mut GgmlResult) -> (),
    (),
    { unsafe { evaluate(context, result) } }
);

/// # Safety
/// Handles, graph and payload lifetimes follow the public contract. Callbacks
/// may make read-only queries, but cannot free or mutate active handles.
pub(crate) unsafe fn epoch(
    context: *mut GgmlOptimizer,
    dataset: *mut GgmlDataset,
    result_train: *mut GgmlResult,
    result_eval: *mut GgmlResult,
    split: i64,
    callback_train: GgmlEpochCallback,
    callback_eval: GgmlEpochCallback,
) -> Result<()> {
    let (inputs, labels) = {
        let optimizer = unsafe { reference(context)? };
        if !optimizer.static_graphs {
            return Err("ggml_opt_epoch requires static graphs".into());
        }
        (optimizer.inputs, optimizer.labels)
    };
    let (ndata, physical) = {
        let data = unsafe { reference(reference(dataset)?.data)? };
        let input = unsafe { reference(inputs)? };
        if data.ne[0] != input.ne[0] || input.ne[1] <= 0 || data.ne[1] % input.ne[1] != 0 {
            return Err("epoch dataset and physical batch dimensions differ".into());
        }
        (data.ne[1], input.ne[1])
    };
    let split = if split < 0 { ndata } else { split };
    if split > ndata || split % physical != 0 {
        return Err("epoch split must contain complete batches inside the dataset".into());
    }
    let batches = ndata / physical;
    let boundary = split / physical;
    for (train, begin, end, result, callback) in [
        (true, 0, boundary, result_train, callback_train),
        (false, boundary, batches, result_eval, callback_eval),
    ] {
        let start = time_us()?;
        for index in begin..end {
            unsafe {
                reference_mut(context)?.allocate(train)?;
                reference(dataset)?.copy_batch(inputs, labels, index)?;
                evaluate(context, result)?;
            }
            if let Some(callback) = callback {
                // No Rust references to active foreign handles survive here.
                unsafe {
                    callback(
                        u8::from(train),
                        context,
                        dataset,
                        result,
                        index + 1 - begin,
                        end - begin,
                        start,
                    );
                }
            }
        }
    }
    Ok(())
}

ffi!(
    ggml_opt_epoch(
        context: *mut GgmlOptimizer,
        dataset: *mut GgmlDataset,
        result_train: *mut GgmlResult,
        result_eval: *mut GgmlResult,
        split: i64,
        callback_train: GgmlEpochCallback,
        callback_eval: GgmlEpochCallback,
    ) -> (),
    (),
    {
        unsafe {
            epoch(
                context,
                dataset,
                result_train,
                result_eval,
                split,
                callback_train,
                callback_eval,
            )
        }
    }
);

fn write_stderr(text: &str) -> Result<()> {
    // Windows' original fprintf uses its default text stream mode.
    let text = if cfg!(target_os = "windows") {
        text.replace('\n', "\r\n")
    } else {
        text.to_owned()
    };
    let mut stream = std::io::stderr().lock();
    stream
        .write_all(text.as_bytes())
        .and_then(|()| stream.flush())
        .map_err(|error| error.to_string())
}

fn decimal(value: f64, precision: usize) -> String {
    if value.is_nan() {
        if value.is_sign_negative() {
            if cfg!(target_env = "msvc") {
                "-nan(ind)".into()
            } else {
                "-nan".into()
            }
        } else {
            "nan".into()
        }
    } else {
        format!("{value:.precision$}")
    }
}

fn hms(microseconds: i64) -> (i64, i64, i64) {
    let seconds = microseconds / 1_000_000;
    (seconds / 3600, seconds % 3600 / 60, seconds % 60)
}

unsafe fn progress(
    train: bool,
    context: *mut GgmlOptimizer,
    result: *mut GgmlResult,
    index: i64,
    maximum: i64,
    start: i64,
) -> Result<()> {
    if index < 1 || index > maximum || maximum > i64::MAX / 64 {
        return Err("progress counters are outside the defined range".into());
    }
    let size = unsafe { reference(reference(context)?.inputs)? }.ne[1];
    let data = index
        .checked_mul(size)
        .ok_or("progress data count overflow")?;
    let data_max = maximum
        .checked_mul(size)
        .ok_or("progress maximum count overflow")?;
    let source = unsafe { reference(result)? };
    let (loss, loss_uncertainty) = source.loss();
    let (accuracy, accuracy_uncertainty) = source.accuracy();
    let elapsed = time_us()?
        .checked_sub(start)
        .ok_or("progress elapsed time overflow")?;
    if elapsed < 0 {
        return Err("progress start is after the current monotonic time".into());
    }
    let eta = elapsed
        .checked_mul(maximum - index)
        .ok_or("progress ETA overflow")?
        / index;
    let mut text = String::from(if train { "train: [" } else { "val:   [" });
    const BLOCKS: [char; 8] = ['█', '▉', '▊', '▋', '▌', '▍', '▎', '▏'];
    for column in 0..8 {
        let mut glyph = ' ';
        for (part, candidate) in BLOCKS.iter().enumerate() {
            if maximum * (8 * column + 8 - part as i64) / 8 < 8 * index {
                glyph = *candidate;
                break;
            }
        }
        text.push(glyph);
    }
    let (hours, minutes, seconds) = hms(elapsed);
    let (eta_hours, eta_minutes, eta_seconds) = hms(eta);
    text.push_str(&format!("] data={data:07}/{data_max:07} loss={}±{} acc={}±{}% t={hours:02}:{minutes:02}:{seconds:02} ETA={eta_hours:02}:{eta_minutes:02}:{eta_seconds:02} \r", decimal(loss, 5), decimal(loss_uncertainty, 5), decimal(100.0 * accuracy, 2), decimal(100.0 * accuracy_uncertainty, 2)));
    if index == maximum {
        text.push('\n');
    }
    write_stderr(&text)
}

ffi!(
    ggml_opt_epoch_callback_progress_bar(
        train: u8,
        context: *mut GgmlOptimizer,
        dataset: *mut GgmlDataset,
        result: *mut GgmlResult,
        index: i64,
        maximum: i64,
        start: i64,
    ) -> (),
    (),
    {
        let _ = dataset;
        unsafe { progress(boolean(train)?, context, result, index, maximum, start) }
    }
);

ffi!(
    ggml_opt_fit(
        scheduler: *mut GgmlScheduler,
        compute: *mut GgmlContext,
        inputs: *mut GgmlTensor,
        outputs: *mut GgmlTensor,
        dataset: *mut GgmlDataset,
        loss_type: i32,
        optimizer: i32,
        get_parameters: GgmlGetOptimizerParams,
        epochs: i64,
        logical: i64,
        validation: f32,
        silent: u8,
    ) -> (),
    (),
    {
        initialize()?;
        let start = time_us()?;
        let silent = boolean(silent)?;
        let ndata = unsafe { reference(dataset)? }.ndata;
        let physical = unsafe { reference(inputs)? }.ne[1];
        if logical <= 0
            || physical <= 0
            || ndata % logical != 0
            || logical % physical != 0
            || !(0.0..1.0).contains(&validation)
        {
            return Err(
                "fit requires complete logical/physical batches and a validation fraction in [0,1)"
                    .into(),
            );
        }
        let period = logical / physical;
        let split_batches = (((1.0f32 - validation) * (ndata / logical) as f32) as i64)
            .checked_mul(period)
            .ok_or("fit batch split overflow")?;
        let split = split_batches
            .checked_mul(physical)
            .ok_or("fit data split overflow")?;
        // A raw pointer to this live epoch is passed into foreign callbacks. The
        // allocation remains stable throughout fit and is read only by the callback.
        let mut current_epoch = Box::new(1i64);
        let mut parameters = default_context(scheduler, loss_type);
        parameters.ctx_compute = compute;
        parameters.inputs = inputs;
        parameters.outputs = outputs;
        parameters.opt_period =
            i32::try_from(period).map_err(|_| "fit period exceeds INT32_MAX")?;
        parameters.get_opt_pars = get_parameters;
        parameters.get_opt_pars_ud = ptr::from_mut(current_epoch.as_mut()).cast();
        parameters.optimizer = optimizer;
        let mut context = unsafe { GgmlOptimizer::new(parameters)? };
        let context_pointer = ptr::from_mut(context.as_mut());
        if logical < ndata {
            unsafe {
                reference_mut(dataset)?.shuffle(&mut context.rng, -1)?;
            }
        }
        let mut train_result = Box::<GgmlResult>::default();
        let mut validation_result = Box::<GgmlResult>::default();
        let callback: GgmlEpochCallback = if silent {
            None
        } else {
            Some(ggml_opt_epoch_callback_progress_bar)
        };
        while *current_epoch <= epochs {
            if logical < split {
                unsafe {
                    reference_mut(dataset)?.shuffle(&mut context.rng, split)?;
                }
            }
            train_result.reset();
            validation_result.reset();
            if !silent {
                write_stderr(&format!(
                    "ggml_opt_fit: epoch {:04}/{epochs:04}:\n",
                    *current_epoch
                ))?;
            }
            unsafe {
                epoch(
                    context_pointer,
                    dataset,
                    ptr::from_mut(train_result.as_mut()),
                    ptr::from_mut(validation_result.as_mut()),
                    split,
                    callback,
                    callback,
                )?;
            }
            if !silent {
                write_stderr("\n")?;
            }
            *current_epoch = current_epoch
                .checked_add(1)
                .ok_or("fit epoch counter overflow")?;
        }
        if !silent {
            let elapsed = time_us()?
                .checked_sub(start)
                .ok_or("fit elapsed time overflow")?;
            let (hours, minutes, seconds) = hms(elapsed);
            write_stderr(&format!(
                "ggml_opt_fit: training took {hours:02}:{minutes:02}:{seconds:02}\n"
            ))?;
        }
        Ok(())
    }
);
