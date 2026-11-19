//! Partial, native Rust implementation of the frozen llama.cpp public C ABI.
//!
//! This crate never links a llama/ggml library. See COVERAGE.md for exported and
//! unavailable operations and the accepted execution configuration.
//!
//! # Foreign pointer contract
//! All non-null pointers must reference live, correctly aligned allocations of
//! the documented size. Writable outputs must be exclusive for the call and must
//! not overlap inputs. Strings marked NUL-terminated must contain a terminator.
//! Handles must originate from this library; owning handles are freed exactly
//! once, and borrowed model/vocabulary/output pointers must not be freed.
//! For `ggml_backend_tensor_set_2d`, `ggml_backend_tensor_get_2d`,
//! `ggml_backend_tensor_set_2d_async`, `ggml_backend_tensor_get_2d_async`,
//! `ggml_backend_tensor_set_n`, `ggml_backend_tensor_get_n` and
//! `ggml_backend_tensor_copy_n` only, source-defined ordered payload dependencies
//! may cross rows/entries. Each individual nonzero memcpy read/write pair must
//! remain disjoint. Descriptor and request-array storage must never overlap
//! written payloads.
//! `ggml_unravel_index` copies its dimensions before writing optional coordinates
//! in i0, i1, i2, i3 order. These coordinate outputs may overlap each other or
//! the input descriptor; every non-null output supplies a writable i64 slot.
//! `ggml_acc_inplace`, `ggml_set_inplace`, and `ggml_soft_max_inplace` retain
//! their source payload. ACC/SET graph execution preserves ordered scalar
//! reads when the contribution aliases that payload; descriptor storage
//! must remain separate from payload writes. All payload owners stay live
//! and exclusively available through graph execution.
//! During graph execution, PAD, PAD_REFLECT_1D, ROLL and TRI scalar payload
//! sequences may alias and retain their frozen single-worker read/write order.
//! Each individual nonzero PAD memcpy read/write pair must remain disjoint.
//! Descriptors must never overlap written payloads.
//! TOP_K_MASK graph execution also preserves the frozen single-worker fill,
//! index/score reads and payload copies across aliases. Each nonzero memcpy
//! source/destination pair must remain disjoint. ARGSORT and TOP_K input/output
//! overlap is checked and rejected; admitted sort keys exclude NaNs and use
//! the qualified GNU/Linux or MSVC ordering profile.
//! LEAKY_RELU and parameterized XIELU also preserve their frozen single-worker
//! scalar read/write order across overlapping payloads; descriptors stay separate.
//! WIN_PART, WIN_UNPART and GET_REL_POS graph execution also permit payload
//! aliases and retain the frozen scalar copy order across flat arrays.
//! All other APIs retain the no-overlap contract above.
//! A `GgmlTallocr` value borrows its buffer; its copies do not retain ownership.
//! Context operations require exclusive access (including getters while decoding).
//! Callbacks must not unwind, free/reenter their active handle, or retain transient
//! pointers. The library catches Rust panics, but cannot validate arbitrary foreign
//! allocations or recover from allocator aborts and access violations.
#![deny(unsafe_op_in_unsafe_fn)]

pub mod abi;
mod adapter;
mod batch;
mod batch_ext;
mod chat;
mod context;
mod context_perf;
mod enum_names;
mod file_pointer;
mod ggml;
mod ggml_activation;
mod ggml_alias_constructors;
mod ggml_attention_aux;
mod ggml_backend;
mod ggml_backend_execution;
mod ggml_backward_constructors;
mod ggml_clamp;
mod ggml_context;
mod ggml_context_views;
mod ggml_conv_composites;
mod ggml_conv_constructors;
mod ggml_convenience;
mod ggml_conversions;
#[cfg(test)]
mod ggml_conversions_tests;
mod ggml_dataset;
mod ggml_flash_constructors;
mod ggml_gallocr;
mod ggml_geometry;
#[cfg(test)]
mod ggml_geometry_tests;
mod ggml_graph;
mod ggml_graph_control;
mod ggml_hyperconnection;
mod ggml_indexing;
mod ggml_inplace_constructors;
mod ggml_layout;
mod ggml_memory;
mod ggml_metadata;
mod ggml_moe;
mod ggml_names;
mod ggml_ops;
mod ggml_opt;
mod ggml_optimizer;
mod ggml_parameterized_activation;
mod ggml_pointwise;
#[cfg(test)]
mod ggml_pointwise_tests;
mod ggml_quantize;
mod ggml_recurrent_constructors;
mod ggml_result;
mod ggml_scalar;
#[cfg(test)]
mod ggml_scalar_source_tests;
mod ggml_sequence;
#[cfg(test)]
mod ggml_shape_tests;
mod ggml_spatial;
mod ggml_storage;
mod ggml_tensor;
mod ggml_time;
mod ggml_training_constructors;
mod ggml_typed_aux;
mod ggml_types;
mod ggml_value_constructors;
mod ggml_window;
pub use ggml::{GgmlBackend, GgmlBufferType, GgmlContext, GgmlGraph, GgmlScheduler};
pub use ggml_backend::GgmlTallocr;
pub use ggml_gallocr::GgmlGallocr;
pub use ggml_opt::{GgmlDataset, GgmlOptimizer, GgmlResult};
pub use ggml_tensor::GgmlTensor;
pub use ggml_types::{
    GgmlAdamWParams, GgmlEpochCallback, GgmlGetOptimizerParams, GgmlInitParams,
    GgmlOptOptimizerParams, GgmlOptParams, GgmlSgdParams, LlamaOptParamFilter, LlamaOptParams,
};
mod gguf;
mod gguf_io;
pub use gguf::{GgufContext, GgufInitParams, GgufReaderCallback};
mod llama_opt;
mod llama_training_bindings;
mod llama_training_graph;
mod logging;
mod memory;
mod model;
mod user_model;
pub use user_model::ModelSetTensorData;
mod model_save;
mod numa;
pub use numa::GgmlNumaStrategy;
mod quantization;
pub use quantization::{
    LlamaModelImatrixData, LlamaModelKvOverride, LlamaModelKvOverrideValue,
    LlamaModelQuantizeParams, LlamaModelTensorOverride,
};
mod model_metadata;
mod native_metadata_policy;
mod sampler;
mod sampler_grammar;
mod sampler_vocab;
mod split_path;
mod state;
mod threadpool;
pub use threadpool::{GgmlThreadpoolParams, ThreadPoolHandle};
mod vocab;
pub use abi::*;
pub use adapter::AdapterHandle;
pub use context::ContextHandle;
pub use model::{ModelHandle, VocabHandle};

use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char};
use std::mem::{align_of, size_of};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::slice;

type Result<T> = std::result::Result<T, String>;
const MAX_FOREIGN_ELEMENTS: usize = 16 * 1024 * 1024;
thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}
fn set_error(message: &str) {
    LAST_ERROR.with(|slot| {
        // Replacing interior NULs keeps diagnostics valid C strings.
        *slot.borrow_mut() = CString::new(message.replace('\0', "\\0")).unwrap_or_default();
    });
}
fn boundary<T>(fallback: T, action: impl FnOnce() -> Result<T>) -> T {
    match catch_unwind(AssertUnwindSafe(action)) {
        Ok(Ok(value)) => value,
        Ok(Err(message)) => {
            set_error(&message);
            fallback
        }
        Err(_) => {
            set_error("Rust panic caught at llama C ABI boundary");
            fallback
        }
    }
}

/// Every exported pointer-taking function uses the crate-level foreign contract.
macro_rules! ffi {
    ($name:ident($($arg:ident: $ty:ty),* $(,)?) -> $ret:ty, $fallback:expr, $body:block) => {
        #[doc = "# Safety\nThe foreign pointer and concurrency contract in the crate documentation applies."]
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name($($arg:$ty),*) -> $ret {
            crate::boundary($fallback, || $body)
        }
    };
}
pub(crate) use ffi;

unsafe fn reference<'a, T>(value: *const T) -> Result<&'a T> {
    if value.is_null() || !(value as usize).is_multiple_of(align_of::<T>()) {
        return Err("null or misaligned foreign pointer".into());
    }
    // SAFETY: remaining validity and lifetime requirements belong to the caller.
    Ok(unsafe { &*value })
}
unsafe fn reference_mut<'a, T>(value: *mut T) -> Result<&'a mut T> {
    if value.is_null() || !(value as usize).is_multiple_of(align_of::<T>()) {
        return Err("null or misaligned foreign pointer".into());
    }
    // SAFETY: caller grants exclusive access to this live object for the call.
    Ok(unsafe { &mut *value })
}
fn count(value: i32) -> Result<usize> {
    let n = usize::try_from(value).map_err(|_| "negative foreign element count")?;
    if n > MAX_FOREIGN_ELEMENTS {
        return Err("foreign element count exceeds safety limit".into());
    }
    Ok(n)
}
fn boolean(value: u8) -> Result<bool> {
    match value {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err("C bool must be 0 or 1".into()),
    }
}
unsafe fn input_slice<'a, T>(value: *const T, n: usize) -> Result<&'a [T]> {
    if n == 0 {
        return Ok(&[]);
    }
    if n > MAX_FOREIGN_ELEMENTS || n > isize::MAX as usize / size_of::<T>().max(1) {
        return Err("foreign slice exceeds supported limit".into());
    }
    // SAFETY: validates alignment/non-null; caller supplies the whole allocation.
    unsafe {
        reference(value)?;
    }
    Ok(unsafe { slice::from_raw_parts(value, n) })
}
unsafe fn c_string<'a>(value: *const c_char) -> Result<&'a str> {
    if value.is_null() {
        return Err("null C string".into());
    }
    // SAFETY: caller promises a live NUL-terminated string.
    unsafe { CStr::from_ptr(value) }
        .to_str()
        .map_err(|_| "C string is not UTF-8".into())
}
unsafe fn copy_buffer<T: Copy>(values: &[T], target: *mut T, capacity: i32) -> Result<i32> {
    let cap = count(capacity)?;
    let required = i32::try_from(values.len()).map_err(|_| "result exceeds INT32_MAX")?;
    if values.len() > cap {
        return Ok(-required);
    }
    if !values.is_empty() {
        // SAFETY: caller provides exclusive capacity elements, disjoint from values.
        unsafe {
            reference_mut(target)?;
            ptr::copy_nonoverlapping(values.as_ptr(), target, values.len());
        }
    }
    Ok(required)
}
unsafe fn copy_string(value: &str, target: *mut c_char, capacity: usize) -> Result<i32> {
    if capacity > 0 {
        unsafe {
            reference_mut(target)?;
        }
        let n = value.len().min(capacity - 1);
        unsafe {
            ptr::copy_nonoverlapping(value.as_ptr(), target.cast(), n);
            *target.add(n) = 0;
        }
    }
    i32::try_from(value.len()).map_err(|_| "string length exceeds INT32_MAX".into())
}

ffi!(llama_rust_last_error() -> *const c_char, ptr::null(), {
    Ok(LAST_ERROR.with(|slot| slot.borrow().as_ptr()))
});
ffi!(llama_rust_clear_error() -> (), (), { set_error(""); Ok(()) });
ffi!(llama_rust_abi_layout(index: usize) -> usize, usize::MAX, {
    Ok(abi::layout(index))
});
ffi!(llama_version() -> *const c_char, ptr::null(), {
    Ok(c"rust-llama 0.1.0; partial frozen llama.cpp C ABI".as_ptr())
});
ffi!(llama_backend_init() -> (), (), { Ok(()) });
ffi!(llama_backend_free() -> (), (), { Ok(()) });
// Frozen src/llama-context.cpp ignores both arguments. This predicate has no
// tensor ownership or training-runtime dependency, and accepts null arguments.
ffi!(
    llama_opt_param_filter_all(
        tensor: *const std::ffi::c_void,
        userdata: *mut std::ffi::c_void,
    ) -> bool,
    true,
    {
        let _ = (tensor, userdata);
        Ok(true)
    }
);
ffi!(llama_model_default_params() -> LlamaModelParams, LlamaModelParams::default(), {
    Ok(LlamaModelParams::default())
});
ffi!(llama_context_default_params() -> LlamaContextParams, LlamaContextParams::default(), {
    Ok(LlamaContextParams::default())
});
fn monotonic_time_us() -> i64 {
    use std::sync::OnceLock;
    use std::time::Instant;
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    EPOCH
        .get_or_init(Instant::now)
        .elapsed()
        .as_micros()
        .min(i64::MAX as u128) as i64
}
ffi!(llama_time_us() -> i64, 0, { Ok(monotonic_time_us()) });
ffi!(llama_max_devices() -> usize, 0, { Ok(16) });
ffi!(llama_max_parallel_sequences() -> usize, 0, { Ok(256) });
ffi!(llama_max_tensor_buft_overrides() -> usize, 0, { Ok(4096) });
ffi!(llama_supports_mmap() -> bool, false, { Ok(false) });
ffi!(llama_supports_mlock() -> bool, false, { Ok(false) });
ffi!(llama_supports_gpu_offload() -> bool, false, { Ok(false) });
ffi!(llama_supports_rpc() -> bool, false, { Ok(false) });

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn panic_is_contained_and_diagnostic_is_thread_local() {
        assert_eq!(
            boundary(-7, || -> Result<i32> { panic!("contained test") }),
            -7
        );
        let message = unsafe { CStr::from_ptr(llama_rust_last_error()) }
            .to_str()
            .unwrap();
        assert!(message.contains("panic caught"));
        std::thread::spawn(|| {
            assert_eq!(
                unsafe { CStr::from_ptr(llama_rust_last_error()) }.to_bytes(),
                b""
            );
            set_error("worker only");
        })
        .join()
        .unwrap();
        assert!(
            unsafe { CStr::from_ptr(llama_rust_last_error()) }
                .to_str()
                .unwrap()
                .contains("panic caught")
        );
    }
    #[test]
    fn count_only_and_truncated_buffers_follow_c_conventions() {
        unsafe {
            assert_eq!(copy_buffer(&[1i32, 2, 3], ptr::null_mut(), 0).unwrap(), -3);
            let mut out = [0; 2];
            assert_eq!(copy_buffer(&[4i32, 5, 6], out.as_mut_ptr(), 2).unwrap(), -3);
            assert_eq!(out, [0, 0]);
            let mut chars = [99i8; 3];
            assert_eq!(copy_string("abcd", chars.as_mut_ptr(), 3).unwrap(), 4);
            assert_eq!(chars, [97, 98, 0]);
            assert!(copy_buffer::<u8>(&[], ptr::null_mut(), -1).is_err());
        }
    }
}

#[cfg(test)]
mod sampler_reference_tests;

#[cfg(test)]
mod context_reference_tests;

#[cfg(test)]
mod model_shard_tests;

#[cfg(test)]
mod f16_context_reference_tests;

#[cfg(all(
    test,
    target_arch = "x86_64",
    any(
        all(target_os = "windows", target_env = "msvc"),
        all(target_os = "linux", target_env = "gnu")
    )
))]
mod native_microbatch_reference_tests;

#[cfg(all(
    test,
    target_arch = "x86_64",
    any(
        all(target_os = "windows", target_env = "msvc"),
        all(target_os = "linux", target_env = "gnu")
    )
))]
mod model_metadata_reference_tests;

#[cfg(all(
    test,
    target_arch = "x86_64",
    any(
        all(target_os = "windows", target_env = "msvc"),
        all(target_os = "linux", target_env = "gnu")
    )
))]
mod sampler_perf_reference_tests;

#[cfg(all(
    test,
    target_arch = "x86_64",
    any(
        all(target_os = "windows", target_env = "msvc"),
        all(target_os = "linux", target_env = "gnu")
    )
))]
mod threadpool_reference_tests;

#[cfg(all(
    test,
    target_arch = "x86_64",
    any(
        all(target_os = "windows", target_env = "msvc"),
        all(target_os = "linux", target_env = "gnu")
    )
))]
mod gemma_context_reference_tests;

#[cfg(all(
    test,
    target_arch = "x86_64",
    any(
        all(target_os = "windows", target_env = "msvc"),
        all(target_os = "linux", target_env = "gnu")
    )
))]
mod qwen_context_reference_tests;

#[cfg(all(
    test,
    target_arch = "x86_64",
    any(
        all(target_os = "windows", target_env = "msvc"),
        all(target_os = "linux", target_env = "gnu")
    )
))]
mod mpt_context_reference_tests;
