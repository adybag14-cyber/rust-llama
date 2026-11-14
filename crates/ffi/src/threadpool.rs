//! Frozen GGML CPU threadpool helpers and llama context attachment.
use crate::*;
use llama_quant::threadpool::{AttachedPools, ThreadPool};
use std::sync::Arc;

/// Frozen ggml.h layout. Bytes represent C bools so malformed foreign input
/// cannot create an invalid Rust bool before it has been checked.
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
    fn defaults(n_threads: i32) -> Self {
        Self {
            cpumask: [0; 512],
            n_threads,
            prio: 0,
            poll: 50,
            strict_cpu: 0,
            paused: 0,
        }
    }
}
pub struct ThreadPoolHandle {
    pool: Arc<ThreadPool>,
}

ffi!(
    ggml_threadpool_params_default(n_threads: i32) -> GgmlThreadpoolParams,
    GgmlThreadpoolParams::defaults(n_threads),
    {
        // This helper stores even an invalid count, as the original does;
        // construction is the boundary that validates runnable limits.
        Ok(GgmlThreadpoolParams::defaults(n_threads))
    }
);
ffi!(
    ggml_threadpool_params_init(params: *mut GgmlThreadpoolParams, n_threads: i32) -> (),
    (),
    {
        *unsafe { reference_mut(params)? } = GgmlThreadpoolParams::defaults(n_threads);
        Ok(())
    }
);
ffi!(
    ggml_threadpool_params_match(
        left: *const GgmlThreadpoolParams,
        right: *const GgmlThreadpoolParams,
    ) -> bool,
    false,
    {
        let left = unsafe { reference(left)? };
        let right = unsafe { reference(right)? };
        // paused is intentionally excluded from the source compatibility predicate.
        Ok(left.n_threads == right.n_threads
            && left.prio == right.prio
            && left.poll == right.poll
            && left.strict_cpu == right.strict_cpu
            && left.cpumask == right.cpumask)
    }
);
ffi!(
    ggml_threadpool_new(params: *mut GgmlThreadpoolParams) -> *mut ThreadPoolHandle,
    ptr::null_mut(),
    {
        let params = unsafe { reference(params)? };
        let paused = boolean(params.paused)?;
        let strict = boolean(params.strict_cpu)?;
        for &entry in &params.cpumask {
            boolean(entry)?;
        }
        if params.prio != 0 || strict || params.cpumask.iter().any(|&cpu| cpu != 0) {
            return Err("CPU threadpool affinity and custom priority are not implemented".into());
        }
        let threads =
            usize::try_from(params.n_threads).map_err(|_| "negative CPU threadpool size")?;
        let pool = ThreadPool::new(threads, params.poll, paused).map_err(|e| e.to_string())?;
        Ok(Box::into_raw(Box::new(ThreadPoolHandle {
            pool: Arc::new(pool),
        })))
    }
);
ffi!(
    ggml_threadpool_free(pool: *mut ThreadPoolHandle) -> (),
    (),
    {
        if !pool.is_null() {
            unsafe {
                reference(pool)?;
                drop(Box::from_raw(pool));
            }
        }
        Ok(())
    }
);
ffi!(
    ggml_threadpool_pause(pool: *mut ThreadPoolHandle) -> (),
    (),
    {
        unsafe { reference(pool)? }.pool.pause();
        Ok(())
    }
);
ffi!(
    ggml_threadpool_resume(pool: *mut ThreadPoolHandle) -> (),
    (),
    {
        unsafe { reference(pool)? }.pool.resume();
        Ok(())
    }
);

unsafe fn retained(pool: *mut ThreadPoolHandle) -> Result<Option<Arc<ThreadPool>>> {
    if pool.is_null() {
        Ok(None)
    } else {
        Ok(Some(unsafe { reference(pool)? }.pool.clone()))
    }
}
fn attach(context: &mut ContextHandle, pools: AttachedPools) {
    match &mut context.runtime {
        context::ContextRuntime::Decoder(runtime) => runtime.set_threadpools(pools),
        context::ContextRuntime::Encoder(runtime) => runtime.threadpools.replace(pools),
    }
}
ffi!(
    llama_attach_threadpool(
        context: *mut ContextHandle,
        generation: *mut ThreadPoolHandle,
        batch: *mut ThreadPoolHandle,
    ) -> (),
    (),
    {
        let pools = AttachedPools::new(unsafe { retained(generation)? }, unsafe {
            retained(batch)?
        });
        attach(unsafe { reference_mut(context)? }, pools);
        Ok(())
    }
);
ffi!(
    llama_detach_threadpool(context: *mut ContextHandle) -> (),
    (),
    {
        attach(unsafe { reference_mut(context)? }, AttachedPools::default());
        Ok(())
    }
);

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};
    #[test]
    fn frozen_parameter_helpers_ignore_paused_and_reject_unsupported_construction() {
        assert_eq!(size_of::<GgmlThreadpoolParams>(), 528);
        assert_eq!(offset_of!(GgmlThreadpoolParams, n_threads), 512);
        assert_eq!(offset_of!(GgmlThreadpoolParams, paused), 525);
        unsafe {
            let mut first = ggml_threadpool_params_default(2);
            let mut second = first;
            second.paused = 1;
            assert!(ggml_threadpool_params_match(&first, &second));
            second.cpumask[511] = 1;
            assert!(!ggml_threadpool_params_match(&first, &second));
            assert!(ggml_threadpool_new(&mut second).is_null());
            ggml_threadpool_params_init(&mut second, -1);
            assert_eq!(second.n_threads, -1);
            assert!(ggml_threadpool_new(&mut second).is_null());
            first.poll = 0;
            let pool = ggml_threadpool_new(&mut first);
            assert!(!pool.is_null());
            assert_eq!((*pool).pool.threads(), 2);
            ggml_threadpool_pause(pool);
            assert!((*pool).pool.is_paused());
            ggml_threadpool_resume(pool);
            assert!(!(*pool).pool.is_paused());
            let retained = (*pool).pool.clone();
            ggml_threadpool_free(pool);
            assert_eq!(retained.map(vec![3, 7], |value| value + 2).unwrap(), [5, 9]);
        }
    }
}
