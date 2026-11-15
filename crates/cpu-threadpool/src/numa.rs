//! Frozen ggml NUMA discovery and graph affinity for GNU/Linux.
//!
//! Initialization is process-global and bounded to eight contiguous nodes and
//! 512 contiguous CPU IDs. Windows and other non-GNU/Linux targets have the
//! frozen source's no-NUMA behavior. This module never changes memory policy,
//! kernel NUMA balancing, another process, or another thread's affinity.
use std::cell::Cell;
use std::marker::PhantomData;
use std::sync::Mutex;

pub const MAX_NODES: usize = 8;
pub const MAX_CPUS: usize = 512;
const MASK_BITS: usize = 1024;
const WORD_BITS: usize = usize::BITS as usize;
const MASK_WORDS: usize = MASK_BITS / WORD_BITS;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(i32)]
pub enum Strategy {
    #[default]
    Disabled = 0,
    Distribute = 1,
    Isolate = 2,
    Numactl = 3,
    Mirror = 4,
}
impl TryFrom<i32> for Strategy {
    type Error = &'static str;
    fn try_from(value: i32) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Disabled),
            1 => Ok(Self::Distribute),
            2 => Ok(Self::Isolate),
            3 => Ok(Self::Numactl),
            4 => Ok(Self::Mirror),
            _ => Err("invalid NUMA strategy"),
        }
    }
}

/// These are discovery results, not a claim of a multi-node hardware test.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Info {
    pub strategy: Strategy,
    pub nodes: usize,
    pub cpus: usize,
    pub current_node: usize,
}
impl Info {
    pub const fn is_numa(self) -> bool {
        self.nodes > 1
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Init {
    Initialized,
    AlreadyInitialized,
    Unavailable,
}

/// Fixed, naturally aligned glibc cpu_set_t storage. Linux NUMA binding passes
/// the same rounded CPU_ALLOC_SIZE as the source, so at most its first 512 bits
/// are consumed. Initial numactl affinity retains all 1024 bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
#[cfg_attr(
    not(any(all(target_os = "linux", target_env = "gnu"), test)),
    allow(dead_code)
)]
struct CpuMask([usize; MASK_WORDS]);
#[cfg_attr(
    not(any(all(target_os = "linux", target_env = "gnu"), test)),
    allow(dead_code)
)]
impl CpuMask {
    const EMPTY: Self = Self([0; MASK_WORDS]);
    fn insert(&mut self, cpu: usize) {
        if cpu < MASK_BITS {
            self.0[cpu / WORD_BITS] |= 1usize << (cpu % WORD_BITS);
        }
    }
    #[cfg(test)]
    fn contains(&self, cpu: usize) -> bool {
        cpu < MASK_BITS && self.0[cpu / WORD_BITS] & (1usize << (cpu % WORD_BITS)) != 0
    }
}

#[derive(Clone, Debug)]
#[cfg_attr(
    not(any(all(target_os = "linux", target_env = "gnu"), test)),
    allow(dead_code)
)]
struct State {
    strategy: Strategy,
    nodes: [CpuMask; MAX_NODES],
    node_count: usize,
    cpu_count: usize,
    current_node: usize,
    initial_affinity: CpuMask,
}
#[cfg_attr(
    not(any(all(target_os = "linux", target_env = "gnu"), test)),
    allow(dead_code)
)]
impl State {
    const EMPTY: Self = Self {
        strategy: Strategy::Disabled,
        nodes: [CpuMask::EMPTY; MAX_NODES],
        node_count: 0,
        cpu_count: 0,
        current_node: 0,
        initial_affinity: CpuMask::EMPTY,
    };
    fn info(&self) -> Info {
        Info {
            strategy: self.strategy,
            nodes: self.node_count,
            cpus: self.cpu_count,
            current_node: self.current_node,
        }
    }
    fn binding(&self, worker: usize) -> Option<CpuMask> {
        if self.node_count <= 1 {
            return None;
        }
        match self.strategy {
            Strategy::Distribute => Some(self.nodes[worker % self.node_count]),
            Strategy::Isolate => self.nodes.get(self.current_node).copied(),
            Strategy::Numactl => Some(self.initial_affinity),
            Strategy::Disabled | Strategy::Mirror => None,
        }
    }
    fn cleared(&self) -> Option<CpuMask> {
        if self.node_count <= 1 {
            return None;
        }
        let mut mask = CpuMask::EMPTY;
        for cpu in 0..self.cpu_count {
            mask.insert(cpu);
        }
        Some(mask)
    }
    fn set_size(&self) -> usize {
        self.cpu_count.div_ceil(WORD_BITS) * std::mem::size_of::<usize>()
    }
}
static STATE: Mutex<State> = Mutex::new(State::EMPTY);
fn state() -> std::sync::MutexGuard<'static, State> {
    STATE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[cfg(any(all(target_os = "linux", target_env = "gnu"), test))]
trait Probe {
    fn affinity(&mut self) -> CpuMask;
    fn node_exists(&mut self, node: usize) -> bool;
    fn cpu_exists(&mut self, cpu: usize) -> bool;
    fn current_node(&mut self) -> Option<usize>;
    fn belongs(&mut self, node: usize, cpu: usize) -> bool;
    fn balancing_enabled(&mut self) -> bool;
}

#[cfg(any(all(target_os = "linux", target_env = "gnu"), test))]
fn discover(state: &mut State, strategy: Strategy, probe: &mut impl Probe) -> (Init, bool) {
    if state.node_count != 0 {
        return (Init::AlreadyInitialized, false);
    }
    state.strategy = strategy;
    state.initial_affinity = probe.affinity();
    while state.node_count < MAX_NODES && probe.node_exists(state.node_count) {
        state.node_count += 1;
    }
    // The original retains the count after a failed getcpu, even on retry.
    while state.cpu_count < MAX_CPUS && probe.cpu_exists(state.cpu_count) {
        state.cpu_count += 1;
    }
    let node = probe.current_node();
    if let Some(node) = node {
        state.current_node = node;
    }
    if state.node_count == 0 || state.cpu_count == 0 || node.is_none() {
        state.node_count = 0;
        return (Init::Unavailable, false);
    }
    if state.current_node >= state.node_count {
        // The original would index outside its node table during ISOLATE.
        // A changing/capped/sparse topology must never create a Rust OOB access.
        state.node_count = 0;
        return (Init::Unavailable, false);
    }
    for node in 0..state.node_count {
        state.nodes[node] = CpuMask::EMPTY;
        for cpu in 0..state.cpu_count {
            if probe.belongs(node, cpu) {
                state.nodes[node].insert(cpu);
            }
        }
    }
    let warning = state.node_count > 1 && probe.balancing_enabled();
    (Init::Initialized, warning)
}

/// Initialize the CPU backend NUMA state (the ggml-level operation).
///
/// As in the frozen source this also discovers topology for Disabled. The llama
/// facade skips Disabled before calling this operation. Repeated successful
/// discovery, including a one-node result, retains the original strategy/mask.
/// The logger handles the frozen balancing warning; no state lock is held while
/// it runs. Initialization must precede model execution.
pub fn initialize(strategy: Strategy, warn: impl FnOnce(&std::ffi::CStr)) -> Init {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        let (outcome, balancing) = discover(&mut state(), strategy, &mut platform::System);
        if outcome == Init::AlreadyInitialized {
            stderr_bytes(b"ggml_numa_init: NUMA already initialized\n");
        }
        if balancing {
            warn(c"/proc/sys/kernel/numa_balancing is enabled, this has been observed to impair performance\n");
        }
        outcome
    }
    #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
    {
        let _ = (strategy, warn);
        Init::Unavailable
    }
}

pub fn info() -> Info {
    state().info()
}

pub fn is_numa() -> bool {
    state().node_count > 1
}

/// Pin only the current worker. Background persistent workers retain their
/// affinity after a graph, as in ggml. Failed OS requests warn and computation
/// continues. The OS remains responsible for intersecting cpusets/cgroups.
pub fn bind_current_worker(worker: usize) {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        let binding = {
            let state = state();
            state.binding(worker).map(|mask| (mask, state.set_size()))
        };
        if let Some((mask, size)) = binding {
            platform::bind(&mask, size);
        }
    }
    #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
    let _ = worker;
}

fn clear_current_thread() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        let binding = {
            let state = state();
            state.cleared().map(|mask| (mask, state.set_size()))
        };
        if let Some((mask, size)) = binding {
            platform::bind(&mask, size);
        }
    }
}

thread_local! {
    static GRAPH_DEPTH: Cell<usize> = const { Cell::new(0) };
}

/// Caller-thread graph scope. Nested kernel dispatch keeps the caller pinned
/// until its containing graph completes; cancellation, error and panic unwind
/// all clear the outermost caller's affinity to the source's enumerated CPUs.
/// This guard cannot be moved to another thread.
#[must_use]
pub struct GraphScope {
    active: bool,
    _same_thread: PhantomData<*mut ()>,
}
impl GraphScope {
    pub fn enter() -> Self {
        Self::after_caller_scheduling(false)
    }

    /// A paused pool's kickoff may replace the affinity of an enclosing graph.
    /// Reapply NUMA after that scheduling change; ordinary nested dispatch does
    /// not need another OS call or another failure diagnostic.
    pub(crate) fn after_caller_scheduling(caller_scheduled: bool) -> Self {
        let active = is_numa();
        if active {
            let outermost = GRAPH_DEPTH.with(|depth| {
                let previous = depth.get();
                depth.set(previous.saturating_add(1));
                previous == 0
            });
            if outermost || caller_scheduled {
                bind_current_worker(0);
            }
        }
        Self {
            active,
            _same_thread: PhantomData,
        }
    }
}
impl Drop for GraphScope {
    fn drop(&mut self) {
        if self.active {
            let outermost = GRAPH_DEPTH.with(|depth| {
                let remaining = depth.get().saturating_sub(1);
                depth.set(remaining);
                remaining == 0
            });
            if outermost {
                clear_current_thread();
            }
        }
    }
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn stderr_bytes(bytes: &[u8]) {
    use std::ffi::c_void;
    unsafe extern "C" {
        fn fwrite(bytes: *const c_void, size: usize, count: usize, stream: *mut c_void) -> usize;
        static mut stderr: *mut c_void;
    }
    // SAFETY: glibc owns the live stderr FILE. The immutable input remains
    // borrowed for the synchronous write. fwrite locks its stream.
    unsafe {
        fwrite(bytes.as_ptr().cast(), 1, bytes.len(), stderr);
    }
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
mod platform {
    use super::*;
    use std::ffi::{CStr, c_char, c_int, c_ulong, c_void};
    use std::io::Read;

    #[link(name = "pthread")]
    unsafe extern "C" {
        fn pthread_self() -> c_ulong;
        fn pthread_getaffinity_np(thread: c_ulong, size: usize, set: *mut CpuMask) -> c_int;
        fn pthread_setaffinity_np(thread: c_ulong, size: usize, set: *const c_void) -> c_int;
        fn strerror(error: c_int) -> *const c_char;
    }

    // Use the Linux getcpu system call on the native x86-64 target to preserve
    // old-glibc compatibility. Other GNU/Linux targets use glibc's getcpu ABI
    // (available on glibc >= 2.29); these targets need their own native evidence.
    #[cfg(target_arch = "x86_64")]
    unsafe extern "C" {
        fn syscall(number: std::ffi::c_long, ...) -> std::ffi::c_long;
    }
    #[cfg(not(target_arch = "x86_64"))]
    unsafe extern "C" {
        fn getcpu(cpu: *mut u32, node: *mut u32) -> c_int;
    }

    pub(super) struct System;
    impl Probe for System {
        fn affinity(&mut self) -> CpuMask {
            let mut mask = CpuMask::EMPTY;
            // SAFETY: initialized, aligned glibc cpu_set_t storage is writable
            // for its complete size; the handle is this live thread.
            unsafe {
                pthread_getaffinity_np(pthread_self(), std::mem::size_of::<CpuMask>(), &mut mask);
            }
            mask
        }
        fn node_exists(&mut self, node: usize) -> bool {
            std::fs::metadata(format!("/sys/devices/system/node/node{node}")).is_ok()
        }
        fn cpu_exists(&mut self, cpu: usize) -> bool {
            std::fs::metadata(format!("/sys/devices/system/cpu/cpu{cpu}")).is_ok()
        }
        fn current_node(&mut self) -> Option<usize> {
            let mut cpu = 0u32;
            let mut node = 0u32;
            // SAFETY: Linux writes two live u32 output objects. The optional
            // getcpu cache pointer is null and is unused by current kernels.
            #[cfg(target_arch = "x86_64")]
            let result =
                unsafe { syscall(309, &raw mut cpu, &raw mut node, std::ptr::null_mut::<u8>()) };
            #[cfg(not(target_arch = "x86_64"))]
            let result = unsafe { getcpu(&mut cpu, &mut node) };
            (result == 0).then_some(node as usize)
        }
        fn belongs(&mut self, node: usize, cpu: usize) -> bool {
            std::fs::metadata(format!("/sys/devices/system/node/node{node}/cpu{cpu}")).is_ok()
        }
        fn balancing_enabled(&mut self) -> bool {
            let Ok(mut file) = std::fs::File::open("/proc/sys/kernel/numa_balancing") else {
                return false;
            };
            let mut bytes = [0u8; 41];
            let mut length = 0;
            while length < bytes.len() {
                match file.read(&mut bytes[length..length + 1]) {
                    Ok(1) => {
                        length += 1;
                        if bytes[length - 1] == b'\n' {
                            break;
                        }
                    }
                    _ => break,
                }
            }
            length != 0 && &bytes[..length] != b"0\n"
        }
    }

    #[cfg(test)]
    thread_local! {
        static BIND_CALLS: Cell<usize> = const { Cell::new(0) };
    }
    #[cfg(test)]
    pub(super) fn bind_calls() -> usize {
        BIND_CALLS.with(Cell::get)
    }

    pub(super) fn bind(mask: &CpuMask, size: usize) {
        #[cfg(test)]
        BIND_CALLS.with(|count| count.set(count.get() + 1));
        // SAFETY: the current pthread is live; size is rounded as CPU_ALLOC_SIZE
        // and bounded by 512 bits, within the initialized mask's 1024 bits.
        let error = unsafe {
            pthread_setaffinity_np(pthread_self(), size, std::ptr::from_ref(mask).cast())
        };
        if error != 0 {
            // SAFETY: glibc strerror returns a valid NUL-terminated error string.
            // The resulting bytes are consumed before another strerror call.
            let detail = unsafe { CStr::from_ptr(strerror(error)) }.to_bytes();
            let mut message = Vec::new();
            let prefix = b"warning: pthread_setaffinity_np() failed: ";
            if message
                .try_reserve_exact(prefix.len() + detail.len() + 1)
                .is_ok()
            {
                message.extend_from_slice(prefix);
                message.extend_from_slice(detail);
                message.push(b'\n');
                stderr_bytes(&message);
            }
        }
    }
}

#[cfg(test)]
mod tests;
