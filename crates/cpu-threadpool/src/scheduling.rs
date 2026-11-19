//! OS calls are confined to the current thread; no process policy, privilege,
//! unrelated thread, or affinity restoration is changed by this module.
use crate::{Error, MAX_THREADS, Result};
use std::ffi::CStr;
#[cfg(any(windows, all(target_os = "linux", target_env = "gnu")))]
use std::fmt;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(i32)]
pub enum Priority {
    Low = -1,
    #[default]
    Normal = 0,
    Medium = 1,
    High = 2,
    Realtime = 3,
}
impl TryFrom<i32> for Priority {
    type Error = Error;
    fn try_from(value: i32) -> Result<Self> {
        match value {
            -1 => Ok(Self::Low),
            0 => Ok(Self::Normal),
            1 => Ok(Self::Medium),
            2 => Ok(Self::High),
            3 => Ok(Self::Realtime),
            _ => Err(Error::InvalidParameters),
        }
    }
}

/// Native scheduling requests. A selected mask is applied even if the OS may
/// reject it; such failures are warnings, as in the frozen scheduler. Strict
/// placement cycles selected CPUs for workers 1..N-1, then caller worker zero.
#[derive(Clone, Copy, Debug)]
pub struct Scheduling {
    mask: [bool; MAX_THREADS],
    priority: Priority,
    strict: bool,
    debug_log: fn(&CStr),
}
impl Default for Scheduling {
    fn default() -> Self {
        Self::new([false; MAX_THREADS], Priority::Normal, false)
    }
}
impl Scheduling {
    pub const fn new(mask: [bool; MAX_THREADS], priority: Priority, strict: bool) -> Self {
        Self {
            mask,
            priority,
            strict,
            debug_log: default_debug,
        }
    }

    /// The frozen Windows power-throttling failure uses the GGML debug logger;
    /// affinity and priority warnings always go directly to standard error.
    /// A Rust logger panic is contained so worker startup cannot strand jobs.
    pub fn with_debug_logger(mut self, logger: fn(&CStr)) -> Self {
        self.debug_log = logger;
        self
    }

    pub(crate) fn validate_target(&self) -> Result<()> {
        if !cfg!(any(windows, all(target_os = "linux", target_env = "gnu")))
            && (self.priority != Priority::Normal || self.mask.iter().any(|&cpu| cpu))
        {
            return Err(Error::UnsupportedScheduling);
        }
        Ok(())
    }

    pub(crate) fn next(&self, cursor: &mut usize) -> WorkerSchedule {
        let mut mask = self.mask;
        if self.strict {
            mask.fill(false);
            for step in 0..MAX_THREADS {
                let index = (*cursor + step) % MAX_THREADS;
                if self.mask[index] {
                    mask[index] = true;
                    *cursor = index + 1;
                    break;
                }
            }
        }
        WorkerSchedule {
            mask,
            priority: self.priority,
            debug_log: self.debug_log,
        }
    }
}

fn default_debug(message: &CStr) {
    stderr_bytes(message.to_bytes(), true);
}

// Preserve C callers' stderr redirection, buffering and Windows text/binary
// mode. A complete warning is one fwrite, so its fragments cannot interleave.
fn stderr_bytes(bytes: &[u8], flush: bool) {
    #[cfg(any(
        all(target_os = "windows", target_env = "msvc"),
        all(target_os = "linux", target_env = "gnu")
    ))]
    {
        use std::ffi::c_void;
        unsafe extern "C" {
            fn fwrite(
                bytes: *const c_void,
                size: usize,
                count: usize,
                stream: *mut c_void,
            ) -> usize;
            fn fflush(stream: *mut c_void) -> i32;
        }
        #[cfg(target_os = "linux")]
        unsafe extern "C" {
            static mut stderr: *mut c_void;
        }
        #[cfg(target_os = "windows")]
        unsafe extern "C" {
            fn __acrt_iob_func(index: u32) -> *mut c_void;
        }
        // SAFETY: the system runtime owns stderr (or MSVC stream index two).
        // bytes is a live immutable byte slice for this synchronous write;
        // fwrite takes its own stream lock. No ownership crosses the call.
        unsafe {
            #[cfg(target_os = "linux")]
            let stream = stderr;
            #[cfg(target_os = "windows")]
            let stream = __acrt_iob_func(2);
            fwrite(bytes.as_ptr().cast(), 1, bytes.len(), stream);
            if flush {
                fflush(stream);
            }
        }
    }
    #[cfg(not(any(
        all(target_os = "windows", target_env = "msvc"),
        all(target_os = "linux", target_env = "gnu")
    )))]
    {
        use std::io::Write;
        let mut stderr = std::io::stderr().lock();
        let _ = stderr.write_all(bytes);
        if flush {
            let _ = stderr.flush();
        }
    }
}

#[cfg(any(windows, all(target_os = "linux", target_env = "gnu")))]
struct Message {
    bytes: [u8; 128],
    len: usize,
}
#[cfg(any(windows, all(target_os = "linux", target_env = "gnu")))]
impl Message {
    const fn new() -> Self {
        Self {
            bytes: [0; 128],
            len: 0,
        }
    }
    fn bytes(&self) -> &[u8] {
        &self.bytes[..self.len]
    }
}
#[cfg(any(windows, all(target_os = "linux", target_env = "gnu")))]
impl fmt::Write for Message {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        let end = self.len.checked_add(text.len()).ok_or(fmt::Error)?;
        if end >= self.bytes.len() {
            return Err(fmt::Error);
        }
        self.bytes[self.len..end].copy_from_slice(text.as_bytes());
        self.len = end;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
#[cfg_attr(
    not(any(windows, all(target_os = "linux", target_env = "gnu"))),
    allow(dead_code)
)]
pub(crate) struct WorkerSchedule {
    mask: [bool; MAX_THREADS],
    priority: Priority,
    #[cfg_attr(not(windows), allow(dead_code))]
    debug_log: fn(&CStr),
}
impl Default for WorkerSchedule {
    fn default() -> Self {
        Scheduling::default().next(&mut 0)
    }
}
impl WorkerSchedule {
    pub(crate) fn apply(&self) {
        #[cfg(any(windows, all(target_os = "linux", target_env = "gnu")))]
        {
            platform::priority(self);
            if self.mask.iter().any(|&cpu| cpu) {
                platform::affinity(&self.mask);
            }
        }
    }
}

#[cfg(windows)]
mod platform {
    use super::*;
    use std::ffi::c_void;
    use std::fmt::Write as _;

    #[repr(C)]
    struct PowerThrottling {
        version: u32,
        control_mask: u32,
        state_mask: u32,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> *mut c_void;
        fn GetLastError() -> u32;
        fn SetThreadAffinityMask(thread: *mut c_void, mask: usize) -> usize;
        fn SetThreadPriority(thread: *mut c_void, priority: i32) -> i32;
        fn SetThreadInformation(
            thread: *mut c_void,
            class: i32,
            information: *const c_void,
            size: u32,
        ) -> i32;
    }

    pub(super) fn affinity(mask: &[bool; MAX_THREADS]) {
        let mut bits = 0u64;
        for (index, &selected) in mask[..64].iter().enumerate() {
            bits |= u64::from(selected) << index;
        }
        if mask[64..].iter().any(|&selected| selected) {
            stderr_bytes(
                b"warn: setting thread-affinity for > 64 CPUs isn't supported on windows!\n",
                false,
            );
        }
        // SAFETY: GetCurrentThread returns a live pseudo handle owned by the OS.
        // The source intentionally narrows its first-64 CPU mask to DWORD_PTR;
        // invalid/empty results are rejected by Windows, without another warning.
        unsafe {
            SetThreadAffinityMask(GetCurrentThread(), bits as usize);
        }
    }

    pub(super) fn priority(schedule: &WorkerSchedule) {
        // SAFETY: all calls operate only on this live thread. The power state
        // has the documented three-DWORD layout and stays live through the call.
        let thread = unsafe { GetCurrentThread() };
        if schedule.priority != Priority::Low {
            let state = PowerThrottling {
                version: 1,
                control_mask: 1,
                state_mask: 0,
            };
            let ok = unsafe {
                SetThreadInformation(
                    thread,
                    3, // ThreadPowerThrottling
                    (&raw const state).cast(),
                    std::mem::size_of::<PowerThrottling>() as u32,
                )
            };
            if ok == 0 {
                let error = unsafe { GetLastError() } as i32;
                let mut message = Message::new();
                if writeln!(
                    message,
                    "failed to disable thread power throttling {} : ({error})",
                    schedule.priority as i32,
                )
                .is_ok()
                    && let Ok(text) = CStr::from_bytes_with_nul(&message.bytes[..=message.len])
                {
                    crate::contain_panic(|| (schedule.debug_log)(text));
                }
                // Frozen Windows skips priority when the power request fails.
                return;
            }
        }
        let priority = match schedule.priority {
            Priority::Normal => return, // Preserve the inherited priority.
            Priority::Low => -1,
            Priority::Medium => 1,
            Priority::High => 2,
            Priority::Realtime => 15,
        };
        if unsafe { SetThreadPriority(thread, priority) } == 0 {
            let error = unsafe { GetLastError() } as i32;
            let mut message = Message::new();
            if writeln!(
                message,
                "warn: failed to set thread priority {} : ({error})",
                schedule.priority as i32,
            )
            .is_ok()
            {
                stderr_bytes(message.bytes(), false);
            }
        }
    }
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
mod platform {
    use super::*;
    use std::ffi::{c_char, c_int, c_ulong, c_void};
    use std::fmt::Write as _;

    // glibc's cpu_set_t contains 1024 bits in native unsigned-long words;
    // ggml admits only its first 512 CPU IDs. pthread_t is unsigned long.
    #[repr(C)]
    struct CpuSet([c_ulong; 1024 / c_ulong::BITS as usize]);
    #[repr(C)]
    struct SchedParam {
        priority: c_int,
    }
    #[link(name = "pthread")]
    unsafe extern "C" {
        fn pthread_self() -> c_ulong;
        fn pthread_setaffinity_np(thread: c_ulong, size: usize, set: *const c_void) -> c_int;
        fn pthread_setschedparam(thread: c_ulong, policy: c_int, param: *const SchedParam)
        -> c_int;
        fn strerror(error: c_int) -> *const c_char;
    }

    fn warning(prefix: std::fmt::Arguments<'_>, error: i32) {
        let mut head = Message::new();
        let mut tail = Message::new();
        if head.write_fmt(prefix).is_err() || writeln!(tail, " ({error})").is_err() {
            return;
        }
        // SAFETY: glibc strerror provides a live NUL-terminated error string;
        // we consume it on this thread without another strerror call.
        let message = unsafe { CStr::from_ptr(strerror(error)) }.to_bytes();
        let Some(length) = head
            .len
            .checked_add(message.len())
            .and_then(|n| n.checked_add(tail.len))
        else {
            return;
        };
        let mut bytes = Vec::new();
        if bytes.try_reserve_exact(length).is_err() {
            return;
        }
        bytes.extend_from_slice(head.bytes());
        bytes.extend_from_slice(message);
        bytes.extend_from_slice(tail.bytes());
        stderr_bytes(&bytes, false);
    }
    pub(super) fn affinity(mask: &[bool; MAX_THREADS]) {
        let mut set = CpuSet([0; 1024 / c_ulong::BITS as usize]);
        for (index, &selected) in mask.iter().enumerate() {
            if selected {
                set.0[index / c_ulong::BITS as usize] |= 1 << (index % c_ulong::BITS as usize);
            }
        }
        // SAFETY: pthread_self names this live thread; set owns the complete,
        // initialized glibc cpu_set_t and is borrowed for this synchronous call.
        let error = unsafe {
            pthread_setaffinity_np(
                pthread_self(),
                std::mem::size_of::<CpuSet>(),
                (&raw const set).cast(),
            )
        };
        if error != 0 {
            // The source prints the bool-mask address, not the packed bits.
            warning(
                format_args!("warn: failed to set affinity mask {:p} : ", mask.as_ptr()),
                error,
            );
        }
    }
    pub(super) fn priority(schedule: &WorkerSchedule) {
        let (policy, priority) = match schedule.priority {
            Priority::Normal => return,  // Preserve inherited policy/priority.
            Priority::Low => (3, 0),     // SCHED_BATCH
            Priority::Medium => (1, 40), // SCHED_FIFO
            Priority::High => (1, 80),
            Priority::Realtime => (1, 90),
        };
        let param = SchedParam { priority };
        // SAFETY: only this live thread is targeted; param has glibc's complete
        // sched_param layout and stays alive for the synchronous call.
        let error = unsafe { pthread_setschedparam(pthread_self(), policy, &param) };
        if error != 0 {
            warning(
                format_args!(
                    "warn: failed to set thread priority {} : ",
                    schedule.priority as i32,
                ),
                error,
            );
        }
    }
}
