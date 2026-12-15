//! Original platform clock domains for GGML callback timestamps.

use crate::{Result, ffi};

#[cfg(target_os = "windows")]
mod platform {
    use super::Result;
    use std::sync::OnceLock;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn QueryPerformanceFrequency(value: *mut i64) -> i32;
        fn QueryPerformanceCounter(value: *mut i64) -> i32;
    }

    fn epoch() -> Result<(i64, i64)> {
        static EPOCH: OnceLock<Result<(i64, i64)>> = OnceLock::new();
        EPOCH
            .get_or_init(|| {
                let mut frequency = 0;
                let mut start = 0;
                // SAFETY: these Windows APIs write one LARGE_INTEGER each.
                if unsafe { QueryPerformanceFrequency(&mut frequency) } == 0
                    || unsafe { QueryPerformanceCounter(&mut start) } == 0
                    || frequency <= 0
                {
                    return Err("Windows performance clock initialization failed".into());
                }
                Ok((frequency, start))
            })
            .clone()
    }

    pub(super) fn initialize() -> Result<()> {
        epoch().map(|_| ())
    }
    pub(super) fn time(units: i64) -> Result<i64> {
        let (frequency, start) = epoch()?;
        let mut value = 0;
        // SAFETY: the writable counter is a live, correctly aligned i64.
        if unsafe { QueryPerformanceCounter(&mut value) } == 0 {
            return Err("Windows performance counter failed".into());
        }
        let ticks = value
            .checked_sub(start)
            .ok_or("performance clock overflow")?;
        // The source deliberately converts through double before truncation.
        Ok(((ticks as f64 / frequency as f64) * units as f64) as i64)
    }
}

#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
mod platform {
    use super::Result;
    #[repr(C)]
    struct TimeSpec {
        seconds: i64,
        nanoseconds: i64,
    }
    unsafe extern "C" {
        fn clock_gettime(clock: i32, value: *mut TimeSpec) -> i32;
    }
    pub(super) fn initialize() -> Result<()> {
        Ok(())
    }
    pub(super) fn time(units: i64) -> Result<i64> {
        let mut value = TimeSpec {
            seconds: 0,
            nanoseconds: 0,
        };
        // SAFETY: CLOCK_MONOTONIC is 1 in the supported Linux ABI; the native
        // timespec has two signed 64-bit words and writes only this object.
        if unsafe { clock_gettime(1, &mut value) } != 0 {
            return Err("Linux monotonic clock failed".into());
        }
        value
            .seconds
            .checked_mul(units)
            .and_then(|seconds| seconds.checked_add(value.nanoseconds / (1_000_000_000 / units)))
            .ok_or_else(|| "monotonic clock overflow".into())
    }
}

#[cfg(not(any(
    target_os = "windows",
    all(target_os = "linux", target_pointer_width = "64")
)))]
mod platform {
    use super::Result;
    pub(super) fn initialize() -> Result<()> {
        Err("GGML clock is supported on Windows and 64-bit Linux".into())
    }
    pub(super) fn time(_units: i64) -> Result<i64> {
        initialize().map(|()| 0)
    }
}

pub(crate) fn initialize() -> Result<()> {
    platform::initialize()
}
pub(crate) fn time_us() -> Result<i64> {
    platform::time(1_000_000)
}
ffi!(ggml_time_init() -> (), (), { initialize() });
ffi!(ggml_time_us() -> i64, 0, { time_us() });
ffi!(ggml_time_ms() -> i64, 0, { platform::time(1_000) });

#[cfg(all(
    test,
    any(
        target_os = "windows",
        all(target_os = "linux", target_pointer_width = "64")
    )
))]
mod tests {
    use super::*;
    #[test]
    fn initialized_clocks_share_a_monotonic_domain() {
        // SAFETY: scalar clock functions require no foreign input.
        unsafe {
            crate::llama_rust_clear_error();
            ggml_time_init();
            let before = ggml_time_us();
            ggml_time_init();
            let ms = ggml_time_ms();
            let after = ggml_time_us();
            assert_eq!(*crate::llama_rust_last_error(), 0);
            assert!(before >= 0 && before / 1000 <= ms && ms <= after / 1000 && before <= after);
        }
    }
}
