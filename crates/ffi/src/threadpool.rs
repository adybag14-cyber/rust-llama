//! Opaque C CPU pool handles. Only pool identities issued by this library
//! are accepted. No C++ pool or foreign thread state is ever dereferenced.
use crate::context::ContextRuntime;
use crate::*;
use llama_quant::flash_attention::{ThreadPool, ThreadPools};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};

/// Layout from ggml/include/ggml.h, including all 512 C bool mask entries.
/// The C bool fields are bytes so malformed inputs can be rejected safely.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct GgmlThreadpoolParams {
    pub cpumask: [u8; 512],
    pub n_threads: i32,
    pub prio: i32,
    pub poll: u32,
    pub strict_cpu: u8,
    pub paused: u8,
}

impl GgmlThreadpoolParams {
    const fn defaults(n_threads: i32) -> Self {
        Self {
            cpumask: [0; 512],
            n_threads,
            prio: 0,
            poll: 50,
            strict_cpu: 0,
            paused: 0,
        }
    }

    fn matches(&self, other: &Self) -> bool {
        // "paused" is a state, not part of the frozen equivalence relation.
        self.n_threads == other.n_threads
            && self.prio == other.prio
            && self.poll == other.poll
            && self.strict_cpu == other.strict_cpu
            && self.cpumask == other.cpumask
    }

    fn build(&self) -> Result<ThreadPool> {
        if self.prio != 0 || boolean(self.strict_cpu)? || self.cpumask.iter().any(|&v| v != 0) {
            return Err("custom CPU placement and scheduler priorities are unsupported".into());
        }
        let n = usize::try_from(self.n_threads).map_err(|_| "negative pool capacity")?;
        ThreadPool::new(n, self.poll, boolean(self.paused)?).map_err(|e| e.to_string())
    }
}

ffi!(
    ggml_threadpool_params_default(n: i32) -> GgmlThreadpoolParams,
    GgmlThreadpoolParams::defaults(0),
    { Ok(GgmlThreadpoolParams::defaults(n)) }
);
ffi!(
    ggml_threadpool_params_init(p: *mut GgmlThreadpoolParams, n: i32) -> (),
    (),
    {
        // The C caller may provide uninitialized storage.
        if p.is_null() || !(p as usize).is_multiple_of(align_of::<GgmlThreadpoolParams>()) {
            return Err("null or misaligned threadpool parameters".into());
        }
        unsafe { p.write(GgmlThreadpoolParams::defaults(n)) };
        Ok(())
    }
);
ffi!(
    ggml_threadpool_params_match(
        a: *const GgmlThreadpoolParams,
        b: *const GgmlThreadpoolParams,
    ) -> u8,
    0,
    {
        let a = unsafe { reference(a)? };
        let b = unsafe { reference(b)? };
        Ok(u8::from(a.matches(b)))
    }
);

// The registry owns the public handle. Contexts retain their own reference
// until detach or context destruction. Joining workers never holds this lock.
static POOLS: Mutex<BTreeMap<usize, Arc<ThreadPool>>> = Mutex::new(BTreeMap::new());
fn lookup(p: *mut c_void) -> Result<Arc<ThreadPool>> {
    POOLS
        .lock()
        .map_err(|_| "threadpool registry unavailable")?
        .get(&(p as usize))
        .cloned()
        .ok_or_else(|| "unknown Rust CPU threadpool handle".to_owned())
}
#[cfg(test)]
pub(crate) fn completed_graphs(p: *mut c_void) -> u64 {
    lookup(p).unwrap().completed_graphs()
}
fn optional_pool(p: *mut c_void) -> Result<Option<Arc<ThreadPool>>> {
    if p.is_null() {
        Ok(None)
    } else {
        lookup(p).map(Some)
    }
}

ffi!(
    ggml_threadpool_new(p: *mut GgmlThreadpoolParams) -> *mut c_void,
    ptr::null_mut(),
    {
        let pool = Arc::new(unsafe { reference(p)? }.build()?);
        let handle = Arc::as_ptr(&pool).cast_mut().cast();
        POOLS
            .lock()
            .map_err(|_| "threadpool registry unavailable")?
            .insert(handle as usize, pool);
        Ok(handle)
    }
);
ffi!(ggml_threadpool_free(p: *mut c_void) -> (), (), {
    if !p.is_null() {
        let pool = POOLS
            .lock()
            .map_err(|_| "threadpool registry unavailable")?
            .remove(&(p as usize))
            .ok_or("unknown Rust CPU threadpool handle")?;
        drop(pool);
    }
    Ok(())
});
ffi!(ggml_threadpool_get_n_threads(p: *mut c_void) -> i32, 0, {
    Ok(lookup(p)?.capacity() as i32)
});
ffi!(ggml_threadpool_pause(p: *mut c_void) -> (), (), {
    lookup(p)?.pause();
    Ok(())
});
ffi!(ggml_threadpool_resume(p: *mut c_void) -> (), (), {
    lookup(p)?.resume();
    Ok(())
});

fn set_pools(context: &mut ContextHandle, pools: ThreadPools) {
    match &mut context.runtime {
        ContextRuntime::Decoder(decoder) => decoder.set_threadpools(pools),
        ContextRuntime::Encoder(encoder) => encoder.pools = pools,
    }
}

ffi!(
    llama_attach_threadpool(
        ctx: *mut ContextHandle,
        generation: *mut c_void,
        batch: *mut c_void,
    ) -> (),
    (),
    {
        // Validate both handles before replacing either binding.
        let pools = ThreadPools::new(optional_pool(generation)?, optional_pool(batch)?);
        set_pools(unsafe { reference_mut(ctx)? }, pools);
        Ok(())
    }
);
ffi!(
    llama_detach_threadpool(ctx: *mut ContextHandle) -> (),
    (),
    {
        set_pools(unsafe { reference_mut(ctx)? }, ThreadPools::default());
        Ok(())
    }
);

// The frozen CPU backend only probes Linux sysfs. Keep discovery distinct
// from affinity binding: on a multi-node machine a nondefault request is
// explicitly reported as unsupported instead of pretending placement succeeded.
static NODES: OnceLock<usize> = OnceLock::new();
#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn detect_nodes() -> usize {
    use std::path::Path;
    if !Path::new("/sys/devices/system/cpu/cpu0").is_dir() {
        return 0;
    }
    (0..8)
        .take_while(|n| Path::new(&format!("/sys/devices/system/node/node{n}")).is_dir())
        .count()
}
#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
fn detect_nodes() -> usize {
    0
}

fn initialize_numa(strategy: i32, nodes: impl FnOnce() -> usize) -> Result<()> {
    if !(0..=4).contains(&strategy) {
        return Err("invalid GGML NUMA strategy".into());
    }
    if nodes() > 1 && strategy != 0 {
        return Err("multiple NUMA nodes detected; affinity placement is not implemented".into());
    }
    Ok(())
}
ffi!(ggml_numa_init(strategy: i32) -> (), (), {
    initialize_numa(strategy, || *NODES.get_or_init(detect_nodes))
});
ffi!(ggml_is_numa() -> u8, 0, {
    Ok(u8::from(NODES.get().copied().unwrap_or_default() > 1))
});
ffi!(llama_numa_init(strategy: i32) -> (), (), {
    if strategy == 0 {
        return Ok(());
    }
    initialize_numa(strategy, || *NODES.get_or_init(detect_nodes))
});

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{MaybeUninit, offset_of};

    #[test]
    fn pool_layout_and_parameter_match_follow_the_frozen_header() {
        type P = GgmlThreadpoolParams;
        assert_eq!(size_of::<P>(), 528);
        assert_eq!(align_of::<P>(), 4);
        assert_eq!(offset_of!(P, n_threads), 512);
        assert_eq!(offset_of!(P, prio), 516);
        assert_eq!(offset_of!(P, poll), 520);
        assert_eq!(offset_of!(P, strict_cpu), 524);
        assert_eq!(offset_of!(P, paused), 525);
        unsafe {
            let a = ggml_threadpool_params_default(3);
            let mut raw = MaybeUninit::<P>::uninit();
            ggml_threadpool_params_init(raw.as_mut_ptr(), 3);
            let mut b = raw.assume_init();
            assert_eq!(a.cpumask, [0; 512]);
            assert_eq!(
                (a.n_threads, a.prio, a.poll, a.strict_cpu, a.paused),
                (3, 0, 50, 0, 0)
            );
            assert_eq!(ggml_threadpool_params_match(&a, &b), 1);
            b.paused = 1;
            assert_eq!(ggml_threadpool_params_match(&a, &b), 1);
            b.cpumask[511] = 1;
            assert_eq!(ggml_threadpool_params_match(&a, &b), 0);
            assert!(ggml_threadpool_new(&mut b).is_null());
            b = a;
            b.prio = 2;
            assert!(ggml_threadpool_new(&mut b).is_null());
            b = a;
            b.paused = 2;
            assert!(ggml_threadpool_new(&mut b).is_null());
        }
    }

    #[test]
    fn capacity_pause_resume_and_pool_lifetimes() {
        unsafe {
            let mut p = ggml_threadpool_params_default(2);
            p.paused = 1;
            let h = ggml_threadpool_new(&mut p);
            assert!(!h.is_null());
            let retained = lookup(h).unwrap();
            assert_eq!(ggml_threadpool_get_n_threads(h), 2);
            assert_eq!(completed_graphs(h), 0);
            assert!(retained.is_paused());
            ggml_threadpool_resume(h);
            assert!(!retained.is_paused());
            ggml_threadpool_pause(h);
            assert!(retained.is_paused());
            ggml_threadpool_free(h);
            assert_eq!(retained.capacity(), 2);
            assert!(lookup(h).is_err());
            ggml_threadpool_free(ptr::null_mut());
        }
    }

    #[test]
    fn numa_policy_never_advertises_untested_multi_node_affinity() {
        for strategy in 0..=4 {
            assert!(initialize_numa(strategy, || 1).is_ok());
        }
        assert!(initialize_numa(1, || 2).is_err());
        assert!(initialize_numa(0, || 2).is_ok());
        assert!(initialize_numa(5, || unreachable!()).is_err());
        assert!(initialize_numa(-1, || unreachable!()).is_err());
    }

    #[test]
    fn ffi_attachment_is_atomic_and_lives_with_the_decoder() {
        use crate::batch::llama_batch_get_one;
        use crate::context::{llama_decode, llama_free, llama_init_from_model};
        use crate::model::{llama_model_free, llama_model_load_from_file};
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/ffi/native-context-model.gguf");
        let path = CString::new(path.to_str().unwrap()).unwrap();
        unsafe {
            let model = llama_model_load_from_file(
                path.as_ptr(),
                LlamaModelParams {
                    n_gpu_layers: 0,
                    load_mode: 0,
                    ..Default::default()
                },
            );
            assert!(!model.is_null());
            let ctx = llama_init_from_model(
                model,
                LlamaContextParams {
                    n_ctx: 512,
                    n_batch: 512,
                    n_ubatch: 512,
                    n_threads: 2,
                    n_threads_batch: 3,
                    flash_attn_type: 1,
                    pooling_type: 0,
                    type_k: 1,
                    type_v: 1,
                    ..Default::default()
                },
            );
            assert!(!ctx.is_null());
            llama_model_free(model);
            let generation = ggml_threadpool_new(&mut GgmlThreadpoolParams::defaults(2));
            let batch = ggml_threadpool_new(&mut GgmlThreadpoolParams::defaults(3));
            let g = lookup(generation).unwrap();
            let b = lookup(batch).unwrap();
            llama_attach_threadpool(ctx, generation, batch);
            // Replacing both bindings must fail if one is unknown. The foreign
            // address is a key only: never dereference it.
            let mut unrelated = 0u64;
            llama_rust_clear_error();
            llama_attach_threadpool(ctx, ptr::null_mut(), ptr::from_mut(&mut unrelated).cast());
            assert!(
                CStr::from_ptr(llama_rust_last_error())
                    .to_bytes()
                    .starts_with(b"unknown")
            );
            llama_rust_clear_error();
            ggml_threadpool_free(generation);
            ggml_threadpool_free(batch);
            let mut ids = [1i32, 4, 5];
            assert_eq!(
                llama_decode(ctx, llama_batch_get_one(ids.as_mut_ptr(), 3)),
                0
            );
            assert_eq!(g.completed_graphs(), 0);
            let layers = b.completed_graphs();
            assert!(layers > 0);
            assert_eq!(
                llama_decode(ctx, llama_batch_get_one(ids.as_mut_ptr(), 1)),
                0
            );
            assert_eq!(
                (g.completed_graphs(), b.completed_graphs()),
                (layers, layers)
            );
            llama_detach_threadpool(ctx);
            assert_eq!(Arc::strong_count(&g), 1);
            assert_eq!(Arc::strong_count(&b), 1);
            assert_eq!(
                llama_decode(ctx, llama_batch_get_one(ids.as_mut_ptr(), 3)),
                0
            );
            assert_eq!(
                (g.completed_graphs(), b.completed_graphs()),
                (layers, layers)
            );
            llama_free(ctx);
        }
    }
}
