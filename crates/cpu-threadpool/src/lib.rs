//! Owned persistent CPU workers for synchronous borrowed Rust computations.
//!
//! Worker zero runs on the submitting thread, as in frozen ggml-cpu. Other
//! workers are reused; dispatch serializes callers and joins every partition
//! before borrowed inputs may leave scope. Native Windows and GNU/Linux
//! scheduling preserves the frozen CPU mask, priority and resume timing.
#![deny(unsafe_op_in_unsafe_fn)]

pub mod numa;
mod scheduling;
use scheduling::WorkerSchedule;
pub use scheduling::{Priority, Scheduling};

use std::cell::Cell;
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};

pub const MAX_THREADS: usize = 512;
pub const WORKER_STACK_BYTES: usize = 512 * 1024;

#[derive(Debug)]
pub enum Error {
    InvalidParameters,
    UnsupportedScheduling,
    Allocation,
    Spawn(std::io::Error),
    WorkerPanic,
    Reentrant,
    GenerationExhausted,
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameters => f.write_str("invalid CPU threadpool parameters"),
            Self::UnsupportedScheduling => {
                f.write_str("CPU affinity and priority are unsupported on this target")
            }
            Self::Allocation => f.write_str("CPU threadpool allocation failed"),
            Self::Spawn(e) => write!(f, "CPU worker creation failed: {e}"),
            Self::WorkerPanic => f.write_str("CPU threadpool worker panicked"),
            Self::Reentrant => f.write_str("nested dispatch from a CPU threadpool callback"),
            Self::GenerationExhausted => f.write_str("CPU threadpool dispatch counter exhausted"),
        }
    }
}
impl std::error::Error for Error {}
type Result<T> = std::result::Result<T, Error>;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
}
struct Active(bool);
impl Active {
    fn enter() -> Self {
        Self(ACTIVE.with(|active| active.replace(true)))
    }
    fn is_active() -> bool {
        ACTIVE.with(Cell::get)
    }
}
impl Drop for Active {
    fn drop(&mut self) {
        ACTIVE.with(|active| active.set(self.0));
    }
}

// The pointer is deliberately erased only here. `for_each` keeps the closure
// live and immovable until all published workers acknowledge completion. The
// dispatcher mutex excludes another publication; no callback runs under a
// mutex needed by that acknowledgement. F: Sync permits shared references on
// other threads. Neither callback pointer nor data escapes this module.
#[derive(Clone, Copy, Debug)]
struct Job {
    data: usize,
    call: unsafe fn(usize, usize),
    active: usize,
}
#[derive(Debug, Default)]
struct State {
    job: Option<Job>,
    pending: usize,
    panicked: bool,
    wake_epoch: u64,
}
#[derive(Debug)]
struct Shared {
    state: Mutex<State>,
    wake: Condvar,
    complete: Condvar,
    generation: AtomicU64,
    stopped: AtomicBool,
    paused: AtomicBool,
    poll: u32,
}

/// Persistent workers with bounded 512-KiB requested stacks. `threads()`
/// includes the caller. Simultaneous submissions serialize; nested dispatch
/// from any pool callback is rejected to avoid cross-pool dependency deadlocks.
#[derive(Debug)]
pub struct ThreadPool {
    shared: Arc<Shared>,
    dispatch: Mutex<()>,
    workers: Vec<JoinHandle<()>>,
    threads: usize,
    caller_schedule: WorkerSchedule,
}
impl ThreadPool {
    pub fn new(threads: usize, poll: u32, paused: bool) -> Result<Self> {
        Self::new_with_scheduling(threads, poll, paused, Scheduling::default())
    }

    /// Construct a pool with the frozen native CPU scheduling policy.
    /// OS scheduling failures warn but do not prevent construction. An
    /// unpaused pool immediately applies worker-zero settings to this caller;
    /// a paused pool defers those settings until its first paused dispatch.
    pub fn new_with_scheduling(
        threads: usize,
        poll: u32,
        paused: bool,
        scheduling: Scheduling,
    ) -> Result<Self> {
        if !(1..=MAX_THREADS).contains(&threads) || poll > 100 {
            return Err(Error::InvalidParameters);
        }
        scheduling.validate_target()?;
        let mut cursor = 0;
        let mut workers = Vec::new();
        workers
            .try_reserve_exact(threads - 1)
            .map_err(|_| Error::Allocation)?;
        let mut pool = Self {
            shared: Arc::new(Shared {
                state: Mutex::new(State::default()),
                wake: Condvar::new(),
                complete: Condvar::new(),
                generation: AtomicU64::new(0),
                stopped: AtomicBool::new(false),
                paused: AtomicBool::new(paused),
                poll,
            }),
            dispatch: Mutex::new(()),
            workers,
            threads,
            caller_schedule: WorkerSchedule::default(),
        };
        for index in 1..threads {
            let shared = pool.shared.clone();
            let schedule = scheduling.next(&mut cursor);
            // On a failed spawn, Drop stops and joins every earlier worker.
            pool.workers.push(
                thread::Builder::new()
                    .name(format!("llama-cpu-{index}"))
                    .stack_size(WORKER_STACK_BYTES)
                    .spawn(move || worker(shared, index, schedule))
                    .map_err(Error::Spawn)?,
            );
        }
        // The source assigns background workers first, then caller zero.
        pool.caller_schedule = scheduling.next(&mut cursor);
        if !paused {
            pool.caller_schedule.apply();
        }
        Ok(pool)
    }
    pub const fn threads(&self) -> usize {
        self.threads
    }
    pub fn pause(&self) {
        let mut state = lock(&self.shared.state);
        if !self.shared.paused.swap(true, Ordering::AcqRel) {
            state.wake_epoch = state.wake_epoch.wrapping_add(1);
            self.shared.wake.notify_all();
        }
    }
    pub fn resume(&self) {
        let mut state = lock(&self.shared.state);
        if self.shared.paused.swap(false, Ordering::AcqRel) {
            state.wake_epoch = state.wake_epoch.wrapping_add(1);
            self.shared.wake.notify_all();
        }
    }
    pub fn is_paused(&self) -> bool {
        self.shared.paused.load(Ordering::Acquire)
    }
    pub fn requested_stack_bytes(&self) -> usize {
        (self.threads - 1) * WORKER_STACK_BYTES
    }

    /// Run each index once and retain all borrowed data through completion.
    /// A worker panic is contained; subsequent dispatches remain usable.
    pub fn for_each(&self, threads: usize, function: impl Fn(usize) + Sync) -> Result<()> {
        if threads == 0 || threads > self.threads {
            return Err(Error::InvalidParameters);
        }
        if Active::is_active() {
            return Err(Error::Reentrant);
        }
        let _dispatch = lock(&self.dispatch);
        let generation = self
            .shared
            .generation
            .load(Ordering::Acquire)
            .checked_add(1)
            .ok_or(Error::GenerationExhausted)?;
        unsafe fn invoke<F: Fn(usize) + Sync>(data: usize, index: usize) {
            // SAFETY: `for_each` publishes a live shared F and waits for every
            // invocation before dropping F; only the originating type is used.
            unsafe { (&*(data as *const F))(index) };
        }
        fn make_job<F: Fn(usize) + Sync>(function: &F, active: usize) -> Job {
            Job {
                data: function as *const F as usize,
                call: invoke::<F>,
                active,
            }
        }
        let job = make_job(&function, threads);
        let caller_scheduled = {
            let mut state = lock(&self.shared.state);
            state.pending = threads - 1;
            state.panicked = false;
            state.job = Some(job);
            let caller_scheduled = self.shared.paused.load(Ordering::Acquire);
            if caller_scheduled {
                self.caller_schedule.apply();
            }
            self.shared.paused.store(false, Ordering::Release);
            self.shared.generation.store(generation, Ordering::Release);
            self.shared.wake.notify_all();
            caller_scheduled
        };
        let _numa = numa::GraphScope::after_caller_scheduling(caller_scheduled);
        let main_failed = run(job, 0);
        let mut state = lock(&self.shared.state);
        while state.pending != 0 {
            state = self
                .shared
                .complete
                .wait(state)
                .unwrap_or_else(|e| e.into_inner());
        }
        // No active worker can still access the borrowed callback after this
        // acknowledgement. Idle workers only see an absent or later job.
        state.job = None;
        if main_failed || state.panicked {
            Err(Error::WorkerPanic)
        } else {
            Ok(())
        }
    }

    pub fn map<T: Send, R: Send>(
        &self,
        inputs: Vec<T>,
        function: impl Fn(T) -> R + Sync,
    ) -> Result<Vec<R>> {
        if inputs.is_empty() || inputs.len() > self.threads {
            return Err(Error::InvalidParameters);
        }
        let mut cells = Vec::new();
        cells
            .try_reserve_exact(inputs.len())
            .map_err(|_| Error::Allocation)?;
        for input in inputs {
            cells.push(Mutex::new((Some(input), None)));
        }
        let mut results = Vec::new();
        results
            .try_reserve_exact(cells.len())
            .map_err(|_| Error::Allocation)?;
        self.for_each(cells.len(), |index| {
            let input = lock(&cells[index])
                .0
                .take()
                .expect("one invocation per partition");
            let result = function(input);
            lock(&cells[index]).1 = Some(result);
        })?;
        for cell in cells {
            results.push(lock(&cell).1.take().ok_or(Error::WorkerPanic)?);
        }
        Ok(results)
    }
}

fn run(job: Job, index: usize) -> bool {
    // The submitting thread is already pinned by its GraphScope.
    if index != 0 {
        numa::bind_current_worker(index);
    }
    let _active = Active::enter();
    contain_panic(|| {
        // SAFETY: workers invoke only the currently published job; the submitter
        // waits for their completion acknowledgement before dropping the data.
        unsafe {
            (job.call)(job.data, index);
        }
    })
}

fn contain_panic(function: impl FnOnce()) -> bool {
    let outcome = catch_unwind(AssertUnwindSafe(function));
    match outcome {
        Ok(()) => false,
        Err(payload) => {
            // A panic payload can itself have a panicking destructor. Contain
            // that too so every dispatched worker can acknowledge completion.
            if let Err(nested) = catch_unwind(AssertUnwindSafe(|| drop(payload))) {
                std::mem::forget(nested);
            }
            true
        }
    }
}

fn worker(shared: Arc<Shared>, index: usize, schedule: WorkerSchedule) {
    // Background settings apply even when construction starts paused.
    schedule.apply();
    let mut seen = 0;
    let mut seen_wake = 0;
    'work: loop {
        // The frozen hybrid-polling scale. Pause/stop bypass spin immediately.
        for _ in 0..(1024u64 * 128 * u64::from(shared.poll)) {
            if shared.generation.load(Ordering::Acquire) != seen
                || shared.paused.load(Ordering::Acquire)
                || shared.stopped.load(Ordering::Acquire)
            {
                break;
            }
            std::hint::spin_loop();
        }
        let mut state = lock(&shared.state);
        while shared.generation.load(Ordering::Acquire) == seen
            && !shared.stopped.load(Ordering::Acquire)
        {
            if state.wake_epoch != seen_wake {
                seen_wake = state.wake_epoch;
                drop(state);
                continue 'work;
            }
            state = shared.wake.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        seen_wake = state.wake_epoch;
        if shared.stopped.load(Ordering::Acquire) {
            return;
        }
        seen = shared.generation.load(Ordering::Acquire);
        let Some(job) = state.job.filter(|job| index < job.active) else {
            continue;
        };
        drop(state);
        let panicked = run(job, index);
        let mut state = lock(&shared.state);
        state.panicked |= panicked;
        state.pending -= 1;
        if state.pending == 0 {
            shared.complete.notify_one();
        }
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        {
            let _state = lock(&self.shared.state);
            self.shared.stopped.store(true, Ordering::Release);
            self.shared.wake.notify_all();
        }
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

/// Context ownership of generation and batch pools. A missing batch pool aliases
/// generation. Selection pauses the previously selected pool when switching,
/// including transitions back to generation or detached execution.
#[derive(Clone, Debug, Default)]
pub struct AttachedPools {
    generation: Option<Arc<ThreadPool>>,
    batch: Option<Arc<ThreadPool>>,
    active: Arc<Mutex<Option<Arc<ThreadPool>>>>,
}
impl AttachedPools {
    pub fn new(generation: Option<Arc<ThreadPool>>, batch: Option<Arc<ThreadPool>>) -> Self {
        Self {
            batch: batch.or_else(|| generation.clone()),
            generation,
            active: Arc::default(),
        }
    }
    /// Attachment changes preserve the backend's current pool until the next
    /// execution selects its replacement, matching the source setter timing.
    pub fn replace(&mut self, mut replacement: Self) {
        replacement.active = self.active.clone();
        *self = replacement;
    }
    pub fn for_batch(&self, tokens: usize) -> Option<&ThreadPool> {
        let selected = if tokens > 1 {
            &self.batch
        } else {
            &self.generation
        };
        let mut active = lock(&self.active);
        if let Some(previous) = active.as_ref()
            && !selected
                .as_ref()
                .is_some_and(|next| Arc::ptr_eq(previous, next))
        {
            previous.pause();
        }
        *active = selected.clone();
        selected.as_deref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;
    use std::sync::atomic::AtomicUsize;
    #[test]
    fn workers_reuse_identity_borrow_inputs_and_preserve_order() {
        let pool = ThreadPool::new(4, 0, true).unwrap();
        let expected = [19, 23, 41, 7];
        let first = pool
            .map(expected.to_vec(), |v| (thread::current().id(), v * 2))
            .unwrap();
        let second = pool
            .map(expected.to_vec(), |v| (thread::current().id(), v * 2))
            .unwrap();
        assert_eq!(first, second);
        assert_eq!(first[0].0, thread::current().id());
        for i in 0..first.len() {
            for j in 0..i {
                assert_ne!(first[i].0, first[j].0);
            }
        }
        assert!(!pool.is_paused());
        pool.pause();
        assert!(pool.is_paused());
        pool.resume();
        assert!(!pool.is_paused());
        for n in [1, 4, 2, 3, 4, 1, 4] {
            assert_eq!(
                pool.map((0..n).collect(), |i| expected[i]).unwrap(),
                expected[..n]
            );
        }
    }
    #[test]
    fn panic_joins_all_borrowers_and_pool_recovers() {
        let pool = ThreadPool::new(4, 0, false).unwrap();
        let completed = AtomicUsize::new(0);
        let barrier = Barrier::new(4);
        let result = pool.for_each(4, |i| {
            barrier.wait();
            if i == 2 {
                panic!("injected worker failure");
            }
            completed.fetch_add(1, Ordering::SeqCst);
        });
        assert!(matches!(result, Err(Error::WorkerPanic)));
        assert_eq!(completed.load(Ordering::SeqCst), 3);
        assert!(matches!(
            pool.for_each(4, |i| {
                if i == 0 {
                    panic!("main failure");
                }
            }),
            Err(Error::WorkerPanic)
        ));
        assert_eq!(pool.map(vec![1, 2, 3, 4], |v| v + 1).unwrap(), [2, 3, 4, 5]);
    }
    #[test]
    fn simultaneous_callers_serialize_and_recursion_is_rejected() {
        let pool = ThreadPool::new(3, 0, false).unwrap();
        thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for _ in 0..10 {
                        pool.for_each(3, |_| {
                            assert!(matches!(pool.for_each(1, |_| {}), Err(Error::Reentrant)));
                        })
                        .unwrap();
                    }
                });
            }
        });
    }
    #[test]
    fn attachment_aliases_batch_and_pauses_distinct_generation_pool() {
        let generation = Arc::new(ThreadPool::new(2, 0, false).unwrap());
        let batch = Arc::new(ThreadPool::new(4, 0, false).unwrap());
        let alias = AttachedPools::new(Some(generation.clone()), None);
        assert_eq!(alias.for_batch(4).unwrap().threads(), 2);
        assert!(!generation.is_paused());
        let mut separate = AttachedPools::new(Some(generation.clone()), Some(batch.clone()));
        separate.for_batch(1).unwrap().for_each(2, |_| {}).unwrap();
        separate.for_batch(2).unwrap().for_each(4, |_| {}).unwrap();
        assert!(generation.is_paused());
        separate.for_batch(1).unwrap().for_each(2, |_| {}).unwrap();
        assert!(!generation.is_paused());
        assert!(batch.is_paused());
        separate.replace(AttachedPools::default());
        assert!(!generation.is_paused());
        assert!(separate.for_batch(1).is_none());
        assert!(generation.is_paused());
        assert!(ThreadPool::new(0, 0, false).is_err());
        assert!(ThreadPool::new(513, 0, false).is_err());
        assert!(ThreadPool::new(1, 101, false).is_err());
    }
    #[test]
    fn panicking_payload_destructor_does_not_strand_borrowed_workers() {
        struct Payload(Arc<AtomicUsize>);
        impl Drop for Payload {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
                panic!("injected panic payload destructor");
            }
        }
        let pool = ThreadPool::new(3, 0, false).unwrap();
        let drops = Arc::new(AtomicUsize::new(0));
        let outcome = pool.for_each(3, |index| {
            if index == 1 {
                std::panic::panic_any(Payload(drops.clone()));
            }
        });
        assert!(matches!(outcome, Err(Error::WorkerPanic)));
        assert_eq!(drops.load(Ordering::SeqCst), 1);
        assert_eq!(pool.map(vec![3, 4, 5], |n| n * 2).unwrap(), [6, 8, 10]);
    }
}
