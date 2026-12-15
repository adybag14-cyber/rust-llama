//! Explicit CPU pool for native flash graphs. The caller is worker zero.
//! Background workers own their commands; borrowed model/cache pointers
//! never cross a 'static thread boundary. Scoped execution remains available
//! when no pool is attached and needs no snapshot.
use super::{
    Arithmetic, Error, Inputs, KvRows, MAX_WORKERS, Params, Plan, Result, Storage, View4,
    WORKER_STACK_BYTES, WorkerBuffers, WorkerResult, add, mul, reserved,
};
use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc::{self, Receiver, SyncSender, TryRecvError},
    },
    thread::{self, JoinHandle},
};

fn span(v: View4<'_>) -> Result<usize> {
    let mut size = v.width();
    for (&n, &stride) in v.shape.iter().zip(&v.strides) {
        size = add(size, mul(n - 1, stride)?)?;
    }
    Ok(size)
}

/// Include padding between rows, but never copy an entire allocation simply
/// because a small view references it. Separate views are counted separately.
pub(super) fn snapshot_bytes(plan: &Plan<'_>) -> Result<usize> {
    let Inputs {
        q,
        k,
        v,
        mask,
        sinks,
    } = plan.inputs;
    let mut bytes = size_of::<Snapshot>();
    for view in [Some(q), Some(k), Some(v), mask, sinks]
        .into_iter()
        .flatten()
    {
        bytes = add(bytes, span(view)?)?;
    }
    if let Some(rows) = plan.kv_rows {
        bytes = add(bytes, mul(rows.len(), 4)?)?;
    }
    Ok(bytes)
}

struct View {
    data: Vec<u8>,
    dtype: crate::DType,
    shape: [usize; 4],
    strides: [usize; 4],
}

impl View {
    fn copy(v: View4<'_>) -> Result<Self> {
        let len = span(v)?;
        let start = v.offset;
        let end = add(start, len)?;
        let mut data = reserved(len)?;
        match v.storage {
            Storage::Bytes(values) => data.extend_from_slice(&values[start..end]),
            Storage::F32(values) => {
                for x in &values[start / 4..end / 4] {
                    data.extend_from_slice(&x.to_le_bytes());
                }
            }
            Storage::F16(values) => {
                for x in &values[start / 2..end / 2] {
                    data.extend_from_slice(&x.to_le_bytes());
                }
            }
        }
        Ok(Self {
            data,
            dtype: v.dtype,
            shape: v.shape,
            strides: v.strides,
        })
    }

    fn get(&self) -> Result<View4<'_>> {
        View4::from_bytes(self.dtype, &self.data, self.shape, self.strides, 0)
    }
}

struct Snapshot {
    q: View,
    k: View,
    v: View,
    mask: Option<View>,
    sinks: Option<View>,
    rows: Option<(Vec<i32>, [usize; 2])>,
    params: Params,
    arithmetic: Arithmetic,
}

impl Snapshot {
    fn copy(plan: &Plan<'_>) -> Result<Self> {
        let rows = if let Some(map) = plan.kv_rows {
            let dims = map.shape();
            let mut indices = reserved(map.len())?;
            for batch in 0..dims[1] {
                for col in 0..dims[0] {
                    indices.push(map.value(col, batch));
                }
            }
            Some((indices, dims))
        } else {
            None
        };
        Ok(Self {
            q: View::copy(plan.inputs.q)?,
            k: View::copy(plan.inputs.k)?,
            v: View::copy(plan.inputs.v)?,
            mask: plan.inputs.mask.map(View::copy).transpose()?,
            sinks: plan.inputs.sinks.map(View::copy).transpose()?,
            rows,
            params: plan.params,
            arithmetic: plan.arithmetic,
        })
    }

    fn plan(&self) -> Result<Plan<'_>> {
        let inputs = Inputs {
            q: self.q.get()?,
            k: self.k.get()?,
            v: self.v.get()?,
            mask: self.mask.as_ref().map(View::get).transpose()?,
            sinks: self.sinks.as_ref().map(View::get).transpose()?,
        };
        let rows = self
            .rows
            .as_ref()
            .map(|(data, shape)| KvRows::from_i32(data, *shape, 0))
            .transpose()?;
        Plan::new_impl(inputs, rows, self.params, self.arithmetic)
    }
}

struct Job {
    snapshot: Arc<Snapshot>,
    selected: Option<usize>,
    buffers: WorkerBuffers,
    reply: SyncSender<Result<WorkerResult>>,
    #[cfg(test)]
    panic: bool,
}

fn worker(rx: Receiver<Job>, paused: Arc<AtomicBool>, poll: u32) {
    loop {
        // A bounded spin before parking, never an unbounded busy wait.
        let mut next = None;
        for _ in 0..poll {
            if paused.load(Ordering::Acquire) {
                break;
            }
            match rx.try_recv() {
                Ok(job) => {
                    next = Some(job);
                    break;
                }
                Err(TryRecvError::Empty) => std::hint::spin_loop(),
                Err(TryRecvError::Disconnected) => return,
            }
        }
        let Some(job) = next.or_else(|| rx.recv().ok()) else {
            return;
        };
        let res = catch_unwind(AssertUnwindSafe(|| {
            #[cfg(test)]
            assert!(!job.panic, "injected attached worker failure");
            Ok(job.snapshot.plan()?.run_worker(job.buffers, job.selected))
        }))
        .unwrap_or(Err(Error::WorkerPanic));
        // Release all copied inputs before signaling completion.
        drop(job.snapshot);
        let _ = job.reply.send(res);
    }
}

#[derive(Debug)]
struct Worker {
    queue: Option<SyncSender<Job>>,
    handle: Option<JoinHandle<()>>,
}

impl Drop for Worker {
    fn drop(&mut self) {
        // Also covers partial construction when a later spawn fails.
        drop(self.queue.take());
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// A reusable one-command-per-worker CPU pool. Concurrent callers sharing
/// this object serialize dispatch. Capacity includes the calling thread.
#[derive(Debug)]
pub struct ThreadPool {
    workers: Vec<Worker>,
    gate: Mutex<()>,
    paused: Arc<AtomicBool>,
    completed: AtomicU64,
}

impl ThreadPool {
    pub fn new(threads: usize, poll: u32, paused: bool) -> Result<Self> {
        if !(1..=MAX_WORKERS).contains(&threads) || poll > 100 {
            return Err(Error::Invalid("invalid thread count or polling level"));
        }
        let mut workers = reserved(threads - 1)?;
        let paused = Arc::new(AtomicBool::new(paused));
        for id in 1..threads {
            let (queue, rx) = mpsc::sync_channel(1);
            let flag = Arc::clone(&paused);
            let handle = thread::Builder::new()
                .stack_size(WORKER_STACK_BYTES)
                .name(format!("llama-cpu-{id}"))
                .spawn(move || worker(rx, flag, poll))
                .map_err(Error::ThreadSpawn)?;
            workers.push(Worker {
                queue: Some(queue),
                handle: Some(handle),
            });
        }
        Ok(Self {
            workers,
            gate: Mutex::new(()),
            paused,
            completed: AtomicU64::new(0),
        })
    }

    pub fn capacity(&self) -> usize {
        1 + self.workers.len()
    }

    /// Stop polling while idle. Dispatch wakes a paused pool, like the
    /// source kickoff. Neither command interrupts active work.
    pub fn pause(&self) {
        self.paused.store(true, Ordering::Release);
    }

    pub fn resume(&self) {
        self.paused.store(false, Ordering::Release);
    }

    pub fn is_paused(&self) -> bool {
        self.paused.load(Ordering::Acquire)
    }

    pub fn completed_graphs(&self) -> u64 {
        self.completed.load(Ordering::Relaxed)
    }

    pub(super) fn dispatch(
        &self,
        plan: &Plan<'_>,
        prepared: Vec<WorkerBuffers>,
        selected: Option<usize>,
        results: &mut Vec<WorkerResult>,
        _faults: super::Faults,
    ) -> Result<()> {
        let _guard = self.gate.lock().map_err(|_| Error::WorkerPanic)?;
        let mut pending = prepared.into_iter();
        let caller = pending.next().ok_or(Error::Invalid("empty pool command"))?;
        self.resume();
        if pending.len() == 0 {
            results.push(plan.run_worker(caller, selected));
        } else {
            let count = pending.len();
            let snapshot = Arc::new(Snapshot::copy(plan)?);
            let (reply, rx) = mpsc::sync_channel(count);
            let mut failure = None;
            for (thread, buffers) in self.workers.iter().zip(pending) {
                if thread
                    .queue
                    .as_ref()
                    .ok_or(Error::WorkerPanic)?
                    .send(Job {
                        snapshot: Arc::clone(&snapshot),
                        selected,
                        #[cfg(test)]
                        panic: _faults.panic_at == Some(buffers.worker),
                        buffers,
                        reply: reply.clone(),
                    })
                    .is_err()
                {
                    failure = Some(Error::WorkerPanic);
                    break;
                }
            }
            drop(reply);
            drop(snapshot);
            // Drain every result, including after a background panic, so no
            // invocation overlaps a later one on the same pool.
            results.push(plan.run_worker(caller, selected));
            for result in rx {
                match result {
                    Ok(out) => results.push(out),
                    Err(e) => failure = Some(e),
                }
            }
            if let Some(err) = failure {
                return Err(err);
            }
            if results.len() != count + 1 {
                return Err(Error::WorkerPanic);
            }
            // Split-KV sums must follow partition order, not completion order.
            results.sort_unstable_by_key(|r| r.worker);
        }
        self.completed.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

/// Native contexts choose the pool by **actual** microbatch size, not by
/// the size of a batch passed to decode before it was split.
#[derive(Clone, Debug, Default)]
pub struct ThreadPools {
    generation: Option<Arc<ThreadPool>>,
    batch: Option<Arc<ThreadPool>>,
}

impl ThreadPools {
    pub fn new(generation: Option<Arc<ThreadPool>>, batch: Option<Arc<ThreadPool>>) -> Self {
        Self { generation, batch }
    }

    pub fn for_tokens(&self, n: usize) -> Option<&ThreadPool> {
        if n > 1 {
            self.batch.as_deref().or(self.generation.as_deref())
        } else {
            self.generation.as_deref()
        }
    }
}

#[test]
fn pooled_flash_preserves_arithmetic_through_repartition_and_snapshot() {
    let view = |x| View4::from_f32(x, [1, 2, 1, 1], [4, 4, 8, 8], 0).unwrap();
    let inputs = Inputs {
        q: view(&[1.0, -1.0]),
        k: view(&[0.25, -0.25]),
        v: view(&[2.0, 1.0]),
        mask: None,
        sinks: None,
    };
    let params = Params {
        workers: 4,
        logit_softcap: 1.0,
        ..Params::default()
    };
    let pool = ThreadPool::new(2, 0, false).unwrap();
    let base = Plan::new(inputs, params).unwrap();
    for plan in [base, base.with_frozen_softcap()] {
        let plan = plan.with_accumulation(super::Accumulation::Upstream4a32c88f);
        let smaller = plan.for_pool(&pool).unwrap();
        assert_eq!(smaller.params.workers, 2);
        assert_eq!(smaller.arithmetic, plan.arithmetic);
        let snapshot = Snapshot::copy(&smaller).unwrap();
        assert_eq!(snapshot.plan().unwrap().arithmetic, plan.arithmetic);
    }
}
