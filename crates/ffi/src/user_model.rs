//! Synchronous, memory-only model initialization using virtual CPU tensors.
use crate::*;
use std::ffi::c_void;

pub(crate) mod callback;
mod layout;
mod metadata;
pub use callback::{GgmlTensor, SetTensorData};
pub use metadata::GgufInitParams;

ffi!(
    llama_model_init_from_user(
        meta: *mut c_void,
        set: Option<SetTensorData>,
        user: *mut c_void,
        params: LlamaModelParams,
    ) -> *mut ModelHandle,
    ptr::null_mut(),
    {
        let started = monotonic_time_us();
        let meta = metadata::get(meta)?;
        let mut p = params;
        // The frozen virtual path neither maps model files nor calls file
        // progress. Do not retain any pointer to a foreign callback.
        p.load_mode = 0;
        p.use_extra_bufts = 0;
        p.progress_callback = None;
        p.progress_callback_user_data = ptr::null_mut();
        let vocab_only = model::validate_params(&p)?;
        if !cfg!(all(target_pointer_width = "64", target_endian = "little")) {
            return Err("virtual GGUF models require little-endian 64-bit layouts".into());
        }
        if meta
            .value("general.architecture")
            .and_then(|v| v.as_c_string())
            != Some(b"llama")
        {
            return Err("virtual model construction currently supports dense Llama only".into());
        }
        let plan = if vocab_only {
            layout::Layout::default()
        } else {
            layout::Layout::llama(&meta)?
        };
        let image = unsafe { plan.materialize(&meta, set, user)? };
        unsafe { model::load_virtual(image, p, vocab_only, started) }
    }
);

#[cfg(all(
    test,
    target_arch = "x86_64",
    any(
        all(target_os = "linux", target_env = "gnu"),
        all(target_os = "windows", target_env = "msvc")
    )
))]
mod tests;
