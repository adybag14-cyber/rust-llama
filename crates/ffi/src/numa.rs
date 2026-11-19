//! Source NUMA API: the llama facade skips Disabled; ggml discovers it.
use crate::*;
use llama_quant::threadpool::numa;
pub use llama_quant::threadpool::numa::Strategy as GgmlNumaStrategy;

fn initialize(strategy: i32, skip_disabled: bool) -> Result<()> {
    let strategy = GgmlNumaStrategy::try_from(strategy).map_err(str::to_owned)?;
    if !skip_disabled || strategy != GgmlNumaStrategy::Disabled {
        numa::initialize(strategy, |message| {
            let _ = logging::emit(3, message);
        });
    }
    Ok(())
}
ffi!(llama_numa_init(strategy: i32) -> (), (), {
    initialize(strategy, true)
});
ffi!(ggml_numa_init(strategy: i32) -> (), (), {
    initialize(strategy, false)
});
ffi!(ggml_is_numa() -> bool, false, {
    Ok(numa::is_numa())
});

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn defined_numa_discriminants_and_invalid_input() {
        for value in 0..=4 {
            assert_eq!(GgmlNumaStrategy::try_from(value).unwrap() as i32, value);
        }
        for value in [-1, 5, i32::MIN, i32::MAX] {
            unsafe {
                llama_rust_clear_error();
                llama_numa_init(value);
                assert_eq!(
                    CStr::from_ptr(llama_rust_last_error()).to_bytes(),
                    b"invalid NUMA strategy"
                );
            }
        }
        unsafe {
            llama_rust_clear_error();
            llama_numa_init(0);
            assert!(
                CStr::from_ptr(llama_rust_last_error())
                    .to_bytes()
                    .is_empty()
            );
        }
    }
}
