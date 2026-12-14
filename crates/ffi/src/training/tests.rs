//! Parse independent captures from both original dynamic libraries. The
//! repository fixture exercises every projection bias and grouped K/V.
use super::*;
use crate::{
    batch::llama_batch_get_one,
    context::*,
    model::*,
    model_save::llama_model_save_to_file,
    user_model::callback::{
        ggml_backend_tensor_get, ggml_backend_tensor_set, ggml_get_name, ggml_nbytes,
        ggml_nelements,
    },
};
use callback::*;
use dataset::*;
use llama_conformance::digest::{Sha256, hex, sha256};
use result::*;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../fixtures/ffi/native-context-model.gguf"
);
const SMALL: &str = include_str!("../../../../fixtures/ffi/training/tiny.tsv");
const STORIES: &str = include_str!("../../../../fixtures/ffi/training/stories.tsv");

struct Run {
    model: *mut ModelHandle,
    context: *mut ContextHandle,
    dataset: *mut Dataset,
    train: *mut OptResult,
    eval: *mut OptResult,
}
impl Drop for Run {
    fn drop(&mut self) {
        unsafe {
            ggml_opt_result_free(self.train);
            ggml_opt_result_free(self.eval);
            ggml_opt_dataset_free(self.dataset);
            llama_free(self.context);
            llama_model_free(self.model);
        }
    }
}

fn error() -> String {
    unsafe { CStr::from_ptr(llama_rust_last_error()) }
        .to_string_lossy()
        .into_owned()
}
fn clean() {
    assert_eq!(error(), "");
}
fn rejected() {
    assert_ne!(error(), "");
    unsafe {
        llama_rust_clear_error();
    }
}
fn load(path: &Path) -> *mut ModelHandle {
    let path = CString::new(path.to_str().unwrap()).unwrap();
    let ptr = unsafe {
        llama_model_load_from_file(
            path.as_ptr(),
            LlamaModelParams {
                n_gpu_layers: 0,
                load_mode: 0,
                use_extra_bufts: 0,
                ..Default::default()
            },
        )
    };
    assert!(!ptr.is_null(), "{}", error());
    ptr
}
fn decoder(model: *mut ModelHandle, batch: u32, microbatch: u32) -> *mut ContextHandle {
    unsafe {
        llama_init_from_model(
            model,
            LlamaContextParams {
                n_ctx: 256,
                n_batch: batch,
                n_ubatch: microbatch,
                n_threads: 1,
                n_threads_batch: 1,
                type_k: 0,
                type_v: 0,
                flash_attn_type: 0,
                embeddings: 0,
                pooling_type: 0,
                no_perf: 1,
                op_offload: 0,
                offload_kqv: 0,
                kv_unified: 0,
                ..llama_context_default_params()
            },
        )
    }
}
fn token(i: usize) -> u32 {
    (i * 31 % 512) as u32
}
impl Run {
    fn new(path: &Path, batch: u32, microbatch: u32) -> Self {
        unsafe {
            llama_rust_clear_error();
        }
        let model = load(path);
        let context = decoder(model, batch, microbatch);
        assert!(!context.is_null(), "{}", error());
        unsafe {
            let dataset = ggml_opt_dataset_init(I32, I32, 256, 256, 3, 1);
            assert!(!dataset.is_null());
            assert_eq!(ggml_opt_dataset_ndata(dataset), 3);
            let inputs = ggml_opt_dataset_data(dataset);
            let labels = ggml_opt_dataset_labels(dataset);
            for (t, offset) in [(inputs, 0), (labels, 1)] {
                assert_eq!(ggml_nbytes(t), 3072);
                let data: Vec<u32> = (0..768).map(|i| token(i + offset)).collect();
                ggml_backend_tensor_set(t, data.as_ptr().cast(), 0, 3072);
            }
            let mut x = [0u32; 256];
            let mut y = [0u32; 256];
            ggml_opt_dataset_get_batch_host(
                dataset,
                x.as_mut_ptr().cast(),
                1024,
                y.as_mut_ptr().cast(),
                1,
            );
            assert_eq!(x, std::array::from_fn(|i| token(i + 256)));
            assert_eq!(y, std::array::from_fn(|i| token(i + 257)));
            clean();
            Self {
                model,
                context,
                dataset,
                train: ggml_opt_result_init(),
                eval: ggml_opt_result_init(),
            }
        }
    }
    fn init(&self, kind: i32) {
        let params = LlamaOptParams {
            n_ctx_train: 0,
            param_filter: Some(choose),
            param_filter_ud: ptr::null_mut(),
            get_opt_pars: Some(parameters),
            get_opt_pars_ud: ptr::null_mut(),
            optimizer_type: kind,
        };
        unsafe {
            llama_opt_init(self.context, self.model, params);
        }
    }
    fn epoch(&self, split: i64) {
        unsafe {
            ggml_opt_result_reset(self.train);
            ggml_opt_result_reset(self.eval);
            llama_opt_epoch(
                self.context,
                self.dataset,
                self.train,
                self.eval,
                split,
                Some(report),
                Some(report),
            );
        }
    }
}

#[derive(Default)]
struct Trace {
    choice: String,
    filters: usize,
    hp: i32,
    split: usize,
    failed: bool,
    hash: Sha256,
    events: usize,
    words: usize,
}
thread_local! {static TRACE:RefCell<Trace>=RefCell::new(Trace::default());}

// Test assertions in a foreign callback must not unwind through extern C.
fn callback<T: Default>(action: impl FnOnce(&mut Trace) -> T) -> T {
    match catch_unwind(AssertUnwindSafe(|| TRACE.with_borrow_mut(action))) {
        Ok(value) => value,
        Err(_) => {
            TRACE.with_borrow_mut(|t| t.failed = true);
            T::default()
        }
    }
}
unsafe extern "C" fn choose(t: *const GgmlTensor, _: *mut c_void) -> bool {
    callback(|trace| {
        let name = unsafe { CStr::from_ptr(ggml_get_name(t)) }
            .to_str()
            .unwrap();
        let size = unsafe { ggml_nbytes(t) };
        assert_eq!(size, unsafe { ggml_nelements(t) } as usize * 4);
        assert_eq!(unsafe { (*t).dtype }, 0);
        trace.filters += 1;
        match trace.choice.as_str() {
            "all" => true,
            "both" => matches!(name, "output.weight" | "output_norm.weight"),
            "head" => name == "output.weight",
            "norm" => name == "output_norm.weight",
            other => name == other,
        }
    })
}
unsafe extern "C" fn parameters(_: *mut c_void) -> Parameters {
    callback(|trace| {
        trace.hp += 1;
        let mut p = Parameters {
            adamw_alpha: 0.0005,
            adamw_decay: 0.01,
            sgd_alpha: 0.003,
            sgd_decay: 0.015,
            ..unsafe { ggml_opt_get_default_optimizer_params(ptr::null_mut()) }
        };
        unsafe { ggml_opt_get_constant_optimizer_params(ptr::from_mut(&mut p).cast()) }
    })
}
fn bytes(t: *mut GgmlTensor) -> Vec<u8> {
    assert!(!t.is_null());
    unsafe {
        let size = ggml_nbytes(t);
        let mut data = vec![0; size];
        ggml_backend_tensor_get(t, data.as_mut_ptr().cast(), 0, size);
        data
    }
}
unsafe extern "C" fn report(
    train: bool,
    opt: *mut OptContext,
    dataset: *mut Dataset,
    result: *mut OptResult,
    batch: i64,
    count: i64,
    _: i64,
) {
    callback(|trace| unsafe {
        assert!(!ggml_opt_static_graphs(opt));
        assert_eq!(ggml_opt_dataset_ndata(dataset), 3);
        let logits = ggml_opt_outputs(opt);
        let rows = (*logits).ne[1] as usize;
        assert!((1..=count).contains(&batch));
        assert_eq!((*logits).ne, [512, rows as i64, 1, 1]);
        let mut rc = 0;
        ggml_opt_result_ndata(result, &mut rc);
        assert_eq!(rc, batch * rows as i64);
        let kind = ggml_opt_context_optimizer_type(opt);
        let mut values = [0_f64; 4];
        let [loss, unc, acc, acc_unc] = &mut values;
        ggml_opt_result_loss(result, loss, unc);
        ggml_opt_result_accuracy(result, acc, acc_unc);
        let mut pred = vec![0; rc as usize];
        ggml_opt_result_pred(result, pred.as_mut_ptr());
        for num in [
            train as i32,
            kind,
            batch as i32,
            count as i32,
            rows as i32,
            trace.hp,
            rc as i32,
        ] {
            trace.hash.update(&num.to_le_bytes());
        }
        for tensor in [
            ggml_opt_loss(opt),
            ggml_opt_ncorrect(opt),
            ggml_opt_pred(opt),
            logits,
        ] {
            trace.hash.update(&bytes(tensor));
        }
        for x in values {
            let x = if x.is_nan() { f64::NAN } else { x };
            trace.hash.update(&x.to_le_bytes());
        }
        for p in pred {
            trace.hash.update(&p.to_le_bytes());
        }
        // Original dynamic graph scratch can alias inputs and labels after
        // compute. The Rust ABI guarantees stable read-only snapshots.
        let inputs = bytes(ggml_opt_inputs(opt));
        let labels = bytes(ggml_opt_labels(opt));
        let base = if train { 0 } else { trace.split * 256 } + (batch as usize - 1) * rows;
        for i in 0..rows {
            let target = token(base + i + 1) as usize;
            let y = (i * 512 + target) * 4;
            assert_eq!(inputs[i * 4..i * 4 + 4], token(base + i).to_le_bytes());
            assert_eq!(labels[y..y + 4], 1.0f32.to_le_bytes());
            let zero = (i * 512 + (target + 1) % 512) * 4;
            assert_eq!(labels[zero..zero + 4], [0; 4]);
        }
        trace.events += 1;
        trace.words += rows * 512;
    })
}
struct Output(PathBuf);
impl Output {
    fn new() -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let path = std::env::temp_dir().join(format!(
            "llama-training-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path.join("model.gguf"))
    }
}
impl Drop for Output {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
        let _ = fs::remove_dir(self.0.parent().unwrap());
    }
}
fn one(context: *mut ContextHandle) -> Vec<f32> {
    unsafe {
        let mut token = 31;
        assert_eq!(llama_decode(context, llama_batch_get_one(&mut token, 1)), 0);
        let p = llama_get_logits_ith(context, 0);
        assert!(!p.is_null(), "{}", error());
        slice::from_raw_parts(p, 512).to_vec()
    }
}
fn run(path: &Path, table: &str, expected_cases: usize, filters: usize) {
    let profile = if cfg!(all(
        target_os = "windows",
        target_env = "msvc",
        target_arch = "x86_64"
    )) {
        "msvc"
    } else if cfg!(all(
        target_os = "linux",
        target_env = "gnu",
        target_arch = "x86_64"
    )) {
        "gnu"
    } else {
        return;
    };
    let mut cases = 0;
    for line in table.lines().skip(1) {
        let cols: Vec<_> = line.split('\t').collect();
        if cols[0] != profile {
            continue;
        }
        assert_eq!(cols.len(), 13);
        let arg = |n: usize| cols[n].parse::<usize>().unwrap();
        let mut r = Run::new(path, arg(5) as u32, arg(6) as u32);
        let split = arg(7);
        TRACE.set(Trace {
            choice: cols[2].into(),
            split,
            ..Trace::default()
        });
        r.init(arg(3) as i32);
        clean();
        assert_eq!(unsafe { llama_model_n_ctx_train(r.model) }, 256);
        assert_eq!(unsafe { llama_n_ctx_train(r.model) }, 256);
        assert_eq!(TRACE.with_borrow(|t| t.filters), filters);
        for _ in 0..arg(4) {
            r.epoch(split as i64);
            clean();
        }
        let t = TRACE.take();
        assert!(!t.failed, "{}", cols[1]);
        assert_eq!((t.events, t.words), (arg(8), arg(9)));
        assert_eq!(hex(&t.hash.finish()), cols[10], "callback data {}", cols[1]);
        let output = Output::new();
        let model = unsafe { &*r.model };
        model.save_gguf_as(&output.0, SaveDialect::Frozen).unwrap();
        assert_eq!(
            sha256(&fs::read(&output.0).unwrap()),
            cols[11],
            "frozen {}",
            cols[1]
        );
        fs::remove_file(&output.0).unwrap();
        let p = CString::new(output.0.to_str().unwrap()).unwrap();
        unsafe {
            llama_model_save_to_file(r.model, p.as_ptr());
        }
        clean();
        assert_eq!(
            sha256(&fs::read(&output.0).unwrap()),
            cols[12],
            "pinned {}",
            cols[1]
        );
        if cols[1] == "alladam" {
            let logits = one(r.context);
            unsafe {
                llama_free(r.context);
            }
            r.context = decoder(r.model, 256, 256);
            assert!(!r.context.is_null(), "{}", error());
            assert_eq!(one(r.context), logits);
            let reloaded = Run::new(&output.0, 256, 256);
            assert_eq!(one(reloaded.context), logits);
            clean();
        }
        cases += 1;
    }
    assert_eq!(cases, expected_cases);
}

#[test]
fn both_original_abis_match_all_callbacks_and_saved_models() {
    assert_eq!(
        sha256(&fs::read(FIXTURE).unwrap()),
        "dc7452afc12432d33ae6f3f17f04d9554ddccbfc3962be06a4be20ac06002d18"
    );
    run(Path::new(FIXTURE), SMALL, 14, 34);
}

#[test]
#[ignore = "requires the separately distributed stories260K.gguf"]
fn pretrained_training_callbacks_and_saved_models() {
    let path = PathBuf::from(std::env::var_os("LLAMA_RUST_TRAIN_REFERENCE").unwrap());
    assert_eq!(
        sha256(&fs::read(&path).unwrap()),
        "270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d"
    );
    run(&path, STORIES, 12, 47);
}

#[test]
fn invalid_inputs_and_competing_contexts_leave_weights_unchanged() {
    TRACE.set(Trace {
        choice: "head".into(),
        ..Trace::default()
    });
    let r = Run::new(Path::new(FIXTURE), 256, 256);
    let initial = unsafe { llama_model_n_ctx_train(r.model) };
    let fingerprint = || unsafe { &*r.model }.data.runtime().unwrap().fingerprint();
    let first = fingerprint();
    let other = decoder(r.model, 256, 256);
    assert!(!other.is_null());
    r.init(1);
    rejected();
    assert_eq!(unsafe { llama_model_n_ctx_train(r.model) }, initial);
    assert_eq!(fingerprint(), first);
    unsafe { llama_free(other) };
    r.init(2);
    rejected();
    r.init(1);
    clean();
    r.init(1);
    rejected();
    assert!(decoder(r.model, 256, 256).is_null());
    rejected();
    let init = fingerprint();
    r.epoch(-1);
    rejected();
    r.epoch(4);
    rejected();
    unsafe {
        let bad = -1_i32;
        ggml_backend_tensor_set(
            ggml_opt_dataset_labels(r.dataset),
            ptr::from_ref(&bad).cast(),
            3068,
            4,
        );
    }
    r.epoch(2);
    rejected();
    assert_eq!(fingerprint(), init);
    assert_eq!(TRACE.with_borrow(|t| t.hp), 0);
    let mut n = -1;
    unsafe { ggml_opt_result_ndata(r.train, &mut n) };
    assert_eq!(n, 0);
}

#[test]
fn dataset_bounds_readonly_spans_and_layout() {
    unsafe {
        llama_rust_clear_error();
        for (n, m, count, shard) in [
            (2, 1, 3, 1),
            (2, 2, 0, 1),
            (2, 2, i64::MAX, 1),
            (2, 2, 4, 2),
            (0, 0, 4, 1),
            (8193, 8193, 1, 1),
        ] {
            assert!(ggml_opt_dataset_init(I32, I32, n, m, count, shard).is_null());
            rejected();
        }
        assert_eq!(size_of::<Parameters>(), 28);
        if cfg!(target_pointer_width = "64") {
            assert_eq!(size_of::<LlamaOptParams>(), 48);
            assert_eq!(std::mem::offset_of!(LlamaOptParams, get_opt_pars), 24);
            assert_eq!(std::mem::offset_of!(LlamaOptParams, optimizer_type), 40);
        }
        let data = ggml_opt_dataset_init(I32, I32, 4, 4, 1, 1);
        let t = ggml_opt_dataset_data(data);
        let mut words = [99_u32; 4];
        ggml_backend_tensor_get(t, words.as_mut_ptr().cast(), 1, 16);
        rejected();
        assert_eq!(words, [99; 4]);
        ggml_opt_dataset_free(data);
        let read_only = Tensor::count(4).unwrap();
        ggml_backend_tensor_set(read_only.ptr(), words.as_ptr().cast(), 0, 4);
        rejected();
        assert!(read_only.check().is_err());
        assert_eq!(bytes(read_only.ptr()), 4_i64.to_le_bytes());
        let tensor = Tensor::count(8).unwrap();
        (*tensor.ptr()).ne[0] = i64::MAX;
        assert_eq!(ggml_nbytes(tensor.ptr()), 8);
        assert!(tensor.check().is_err());
        assert_eq!(
            CStr::from_ptr(ggml_opt_optimizer_name(1)).to_bytes(),
            b"sgd"
        );
        assert_eq!(
            CStr::from_ptr(ggml_opt_optimizer_name(0)).to_bytes(),
            b"adamw"
        );
    }
}
