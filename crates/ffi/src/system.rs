//! Small capability and training-filter queries from the frozen public ABI.
//! None of these queries enables a foreign backend.
use crate::*;
use std::ffi::c_void;
use std::sync::OnceLock;

// The C CPU backend reports compiled target features, not every feature
// available in the host's CPUID. A portable scalar build therefore has a
// shorter list, possibly empty. Never advertise C-only dispatch libraries.
fn compiled_cpu_features() -> CString {
    let mut text = String::from("CPU : ");
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let features = [
        ("SSE3", cfg!(target_feature = "sse3")),
        ("SSSE3", cfg!(target_feature = "ssse3")),
        ("AVX", cfg!(target_feature = "avx")),
        ("AVX_VNNI", cfg!(target_feature = "avxvnni")),
        ("AVX2", cfg!(target_feature = "avx2")),
        ("F16C", cfg!(target_feature = "f16c")),
        ("FMA", cfg!(target_feature = "fma")),
        ("BMI2", cfg!(target_feature = "bmi2")),
        ("AVX512", cfg!(target_feature = "avx512f")),
        ("AVX512_VBMI", cfg!(target_feature = "avx512vbmi")),
        ("AVX512_VNNI", cfg!(target_feature = "avx512vnni")),
        ("AVX512_BF16", cfg!(target_feature = "avx512bf16")),
    ];
    #[cfg(target_arch = "aarch64")]
    let features = [
        ("NEON", cfg!(target_feature = "neon")),
        ("FP16_VA", cfg!(target_feature = "fp16")),
        ("MATMUL_INT8", cfg!(target_feature = "i8mm")),
        ("SVE", cfg!(target_feature = "sve")),
        ("DOTPROD", cfg!(target_feature = "dotprod")),
    ];
    #[cfg(target_arch = "wasm32")]
    let features = [("WASM_SIMD", cfg!(target_feature = "simd128"))];
    #[cfg(not(any(
        target_arch = "x86",
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "wasm32"
    )))]
    let features: [(&str, bool); 0] = [];
    for (name, enabled) in features {
        if enabled {
            text.push_str(name);
            text.push_str(" = 1 | ");
        }
    }
    CString::new(text).expect("only static CPU feature names")
}

ffi!(llama_print_system_info()->*const c_char,ptr::null(),{
    static INFO:OnceLock<CString>=OnceLock::new();
    Ok(INFO.get_or_init(compiled_cpu_features).as_ptr())
});

// This is the native all-parameters predicate, not an optimizer. Both arguments
// are intentionally opaque and optional, including when called as a callback.
ffi!(
    llama_opt_param_filter_all(_tensor: *const c_void, _userdata: *mut c_void) -> bool,
    false,
    { Ok(true) }
);

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cpu_report_is_stable_and_only_lists_compiled_features() {
        unsafe {
            let p = llama_print_system_info();
            assert!(!p.is_null());
            let report = CStr::from_ptr(p).to_str().unwrap();
            assert_eq!(p, llama_print_system_info());
            assert!(report.starts_with("CPU : "));
            assert!(!report.contains("REPACK") && !report.contains("LLAMAFILE"));
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            assert_eq!(
                report.contains("AVX2 = 1 | "),
                cfg!(target_feature = "avx2")
            );
        }
    }
    #[test]
    fn accept_all_callback_does_not_require_tensor_ownership() {
        let predicate: unsafe extern "C" fn(*const c_void, *mut c_void) -> bool =
            llama_opt_param_filter_all;
        let mut word = 42_u32;
        let sentinel = ptr::from_mut(&mut word).cast();
        for a in [ptr::null_mut(), sentinel] {
            for b in [ptr::null_mut(), sentinel] {
                assert!(unsafe { predicate(a, b) });
            }
        }
        assert_eq!(word, 42);
    }
}
