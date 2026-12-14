//! The callback receives owned snapshots, not references into mutable Rust
//! state or reused graph scratch. Their lifetime ends on callback return.
use super::*;

pub struct OptContext {
    optimizer: i32,
    inputs: Tensor,
    outputs: Tensor,
    labels: Tensor,
    loss: Tensor,
    pred: Tensor,
    ncorrect: Tensor,
}

impl OptContext {
    pub(super) fn new(
        optimizer: i32,
        inputs: &[u32],
        labels: &[u32],
        report: &Report,
    ) -> Result<Self> {
        let vocab = report.logits.len() / labels.len();
        let mut one_hot = vec![0.0; report.logits.len()];
        for (row, &label) in labels.iter().enumerate() {
            one_hot[row * vocab + label as usize] = 1.0;
        }
        Ok(Self {
            optimizer,
            inputs: Tensor::integers("tokens", inputs)?,
            outputs: Tensor::floats("logits", vocab, &report.logits)?,
            labels: Tensor::floats("labels", vocab, &one_hot)?,
            loss: Tensor::floats("loss", 1, &[report.loss])?,
            pred: Tensor::integers("pred", &report.predictions)?,
            ncorrect: Tensor::count(report.correct as i64)?,
        })
    }
    pub(super) fn check(&self) -> Result<()> {
        for t in [
            &self.inputs,
            &self.outputs,
            &self.labels,
            &self.loss,
            &self.pred,
            &self.ncorrect,
        ] {
            t.check()?;
        }
        Ok(())
    }
}

macro_rules! getter {
    ($name:ident,$field:ident) => {
        ffi!(
            $name(opt: *mut OptContext) -> *mut GgmlTensor,
            ptr::null_mut(),
            { Ok(unsafe { reference(opt)? }.$field.ptr()) }
        );
    };
}
getter!(ggml_opt_inputs, inputs);
getter!(ggml_opt_outputs, outputs);
getter!(ggml_opt_labels, labels);
getter!(ggml_opt_loss, loss);
getter!(ggml_opt_pred, pred);
getter!(ggml_opt_ncorrect, ncorrect);
ffi!(
    ggml_opt_static_graphs(opt: *mut OptContext) -> bool,
    false,
    {
        unsafe { reference(opt)? };
        Ok(false)
    }
);
ffi!(
    ggml_opt_context_optimizer_type(opt: *mut OptContext) -> i32,
    -1,
    { Ok(unsafe { reference(opt)? }.optimizer) }
);
ffi!(
    ggml_opt_optimizer_name(kind: i32) -> *const c_char,
    ptr::null(),
    {
        Ok(match kind {
            0 => c"adamw",
            1 => c"sgd",
            _ => c"undefined",
        }
        .as_ptr())
    }
);
ffi!(
    ggml_opt_get_default_optimizer_params(_data: *mut c_void) -> Parameters,
    Parameters::default(),
    { Ok(Parameters::default()) }
);
ffi!(
    ggml_opt_get_constant_optimizer_params(data: *mut c_void) -> Parameters,
    Parameters::default(),
    { Ok(*unsafe { reference(data.cast::<Parameters>())? }) }
);
