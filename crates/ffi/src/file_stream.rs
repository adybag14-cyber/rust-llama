//! Frozen FILE* entry points. Use an owned duplicate of the same open file,
//! never a guessed /proc path, whole-file copy, or temporary model on disk.
use crate::*;
use llama_gguf::{GgufSet, ShardLimits};
use std::ffi::c_void;
use std::fs::File;

unsafe extern "C" {
    #[cfg_attr(windows, link_name = "_fileno")]
    fn fileno(stream: *mut c_void) -> i32;
    #[cfg_attr(windows, link_name = "_ftelli64")]
    fn ftello(stream: *mut c_void) -> i64;
    #[cfg_attr(windows, link_name = "_fseeki64")]
    fn fseeko(stream: *mut c_void, offset: i64, origin: i32) -> i32;
    #[cfg(windows)]
    fn _get_osfhandle(fd: i32) -> isize;
}

/// SAFETY: the caller retains sole use of the binary stream and descriptor
/// until the duplicate has finished all reads.
unsafe fn duplicate(stream: *mut c_void) -> Result<File> {
    let fd = unsafe { fileno(stream) };
    if fd < 0 {
        return Err("FILE* has no regular file descriptor".into());
    }
    #[cfg(windows)]
    let duplicate = {
        use std::os::windows::io::{BorrowedHandle, RawHandle};
        let handle = unsafe { _get_osfhandle(fd) };
        if matches!(handle, -2..=0) {
            return Err("FILE* has no live OS handle".into());
        }
        // SAFETY: the stream owns this handle, which is never closed by Rust.
        unsafe { BorrowedHandle::borrow_raw(handle as RawHandle) }.try_clone_to_owned()
    };
    #[cfg(unix)]
    let duplicate = {
        use std::os::fd::BorrowedFd;
        // SAFETY: fileno returned a live descriptor owned by the caller.
        unsafe { BorrowedFd::borrow_raw(fd) }.try_clone_to_owned()
    };
    let file =
        File::from(duplicate.map_err(|e| format!("cannot duplicate FILE* descriptor: {e}"))?);
    if !file.metadata().map_err(|e| e.to_string())?.is_file() {
        return Err("FILE* must refer to a regular binary file".into());
    }
    Ok(file)
}

/// A duplicated descriptor shares its physical cursor with the original.
/// The current logical FILE* position can differ because of read-ahead.
/// Discard read-ahead before Rust reads and return control to the CRT on
/// every exit, including malformed payloads and cancelled model loads.
struct Cursor {
    stream: *mut c_void,
    offset: i64,
}
impl Drop for Cursor {
    fn drop(&mut self) {
        // SAFETY: the call's foreign contract outlives this stack guard.
        // The header makes no final-position guarantee; restore best-effort.
        unsafe { fseeko(self.stream, self.offset, 0) };
    }
}
unsafe fn open_stream(stream: *mut c_void, limits: ShardLimits) -> Result<(Cursor, GgufSet)> {
    if stream.is_null() {
        return Err("null FILE*".into());
    }
    let file = unsafe { duplicate(stream)? };
    let offset = unsafe { ftello(stream) };
    let start = u64::try_from(offset).map_err(|_| "cannot tell FILE* position")?;
    let guard = Cursor { stream, offset };
    if unsafe { fseeko(stream, 0, 2) } != 0 {
        return Err("cannot seek FILE*".into());
    }
    let set = GgufSet::from_file_at(file, start, limits).map_err(|e| e.to_string())?;
    Ok((guard, set))
}

ffi!(
    llama_model_load_from_file_ptr(stream: *mut c_void, p: LlamaModelParams) -> *mut ModelHandle,
    ptr::null_mut(),
    {
        let start = monotonic_time_us();
        let vocab_only = model::validate_params(&p)?;
        if stream.is_null() {
            return Err("null model FILE*".into());
        }
        unsafe { model::progress(&p, 0.)? };
        let (_cursor, files) = unsafe { open_stream(stream, ShardLimits::default())? };
        crate::file_stream_layout::check_auto(p.load_mode, &files)?;
        unsafe { model::load_set(files, p, vocab_only, start) }
    }
);
ffi!(
    llama_adapter_lora_init_from_file_ptr(
        model: *mut ModelHandle,
        stream: *mut c_void,
    ) -> *mut AdapterHandle,
    ptr::null_mut(),
    {
        let data = unsafe { reference(model)? }.data.clone();
        let (_cursor, files) = unsafe { open_stream(stream, adapter::limits())? };
        adapter::from_set(data, files)
    }
);

#[cfg(all(test, target_arch = "x86_64"))]
#[path = "file_stream/reference_tests.rs"]
mod reference_tests;

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use llama_conformance::digest::sha256;
    use std::fs;
    use std::io::Write;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};

    unsafe extern "C" {
        #[cfg(unix)]
        fn fopen(path: *const c_char, mode: *const c_char) -> *mut c_void;
        #[cfg(windows)]
        fn _wfopen(path: *const u16, mode: *const u16) -> *mut c_void;
        fn fclose(stream: *mut c_void) -> i32;
        fn fgetc(stream: *mut c_void) -> i32;
    }

    struct Stream {
        path: PathBuf,
        p: *mut c_void,
    }
    impl Stream {
        fn make(name: &str, offset: usize) -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let path = std::env::temp_dir().join(format!(
                "rust-llama-file-{}-{}.bin",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            let source = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../fixtures/ffi/adapters/inputs")
                .join(name);
            let mut storage = File::create_new(&path).unwrap();
            storage.write_all(&vec![b'x'; offset]).unwrap();
            storage.write_all(&fs::read(source).unwrap()).unwrap();
            storage.write_all(b"tail").unwrap();
            drop(storage);
            #[cfg(unix)]
            let p = unsafe {
                fopen(
                    CString::new(path.as_os_str().as_encoded_bytes())
                        .unwrap()
                        .as_ptr(),
                    c"rb".as_ptr(),
                )
            };
            #[cfg(windows)]
            let p = {
                use std::os::windows::ffi::OsStrExt;
                let wide: Vec<_> = path.as_os_str().encode_wide().chain([0]).collect();
                unsafe { _wfopen(wide.as_ptr(), [b'r' as u16, b'b' as u16, 0].as_ptr()) }
            };
            assert!(!p.is_null());
            if offset > 0 {
                unsafe {
                    assert_eq!(fseeko(p, offset as i64 - 1, 0), 0);
                    assert_eq!(fgetc(p), b'x' as i32); // leave buffered read-ahead
                }
            }
            Self { path, p }
        }
        fn check(&self, offset: usize) {
            unsafe {
                assert_eq!(ftello(self.p), offset as i64);
                assert_eq!(fgetc(self.p), b'G' as i32);
                assert_eq!(fseeko(self.p, offset as i64, 0), 0);
            }
        }
    }
    impl Drop for Stream {
        fn drop(&mut self) {
            unsafe { fclose(self.p) };
            fs::remove_file(&self.path).unwrap();
        }
    }
    // Four 512-word final logit rows captured from the original frozen
    // MSVC / GNU libraries. The same digest is required for every offset.
    #[cfg(target_env = "msvc")]
    const EXPECTED: [&str; 4] = [
        "467dcb846118060f038bb9014ad66a4db9c94da6071b105d9c5fbefe7875d054",
        "ec78176dfb69e66d6af921016f655240089f11a923c082610c688c603347ccab",
        "7ca57be3c25771d4b2011cf193e4bcd062bd9bb0ec085b43cbf7eae9a394c397",
        "3cfec7bcc31f9a93058abb8a684ad41ecb7e5a9ccb8fb379b1d048802cf16eb1",
    ];
    #[cfg(target_env = "gnu")]
    const EXPECTED: [&str; 4] = [
        "0b63240ab4bec62750fc2eabaff5299db17f3fd60cb8814bde7f72922e9ca992",
        "27f20504204335941b86229a45928bc17e102d0c07c158bc8e58ac3f11a50f28",
        "986b09815b7af37d547e6e1bfb8546254f6c544d04a0e04de6917dea4375b56a",
        "8d46478405721e4cdcbafea5520e42660bd36cdab239bcc841d675c471f9fb40",
    ];

    fn params() -> LlamaModelParams {
        LlamaModelParams {
            n_gpu_layers: 0,
            load_mode: 0,
            use_extra_bufts: 0,
            ..LlamaModelParams::default()
        }
    }

    #[test]
    fn frozen_streams_allow_buffered_offsets_and_close_before_inference() {
        let names = [
            "multi-0-1.5.gguf",
            "embedding-1.gguf",
            "multi-30-None.gguf",
            "metadata.gguf",
            "bad-arch.gguf",
        ];
        for offset in [0, 1, 13, 32, 65] {
            unsafe {
                let f = Stream::make("model-four.gguf", offset);
                let m = llama_model_load_from_file_ptr(f.p, params());
                assert!(!m.is_null());
                f.check(offset);
                drop(f);
                assert_eq!(
                    vocab::llama_vocab_n_tokens(model::llama_model_get_vocab(m)),
                    512
                );
                assert!(llama_adapter_lora_init_from_file_ptr(m, ptr::null_mut()).is_null());
                for (i, name) in names.iter().enumerate() {
                    let a = Stream::make(name, offset);
                    let mut adapter = llama_adapter_lora_init_from_file_ptr(m, a.p);
                    a.check(offset);
                    drop(a);
                    if i == 4 {
                        assert!(adapter.is_null());
                        continue;
                    }
                    assert!(!adapter.is_null());
                    assert_eq!(adapter::llama_adapter_meta_count(adapter), [4, 4, 3, 19][i]);
                    let cp = LlamaContextParams {
                        n_ctx: 64,
                        n_batch: 8,
                        n_ubatch: 8,
                        n_threads: 1,
                        n_threads_batch: 1,
                        type_k: 0,
                        type_v: 0,
                        flash_attn_type: 0,
                        offload_kqv: 0,
                        op_offload: 0,
                        ..LlamaContextParams::default()
                    };
                    let c = context::llama_init_from_model(m, cp);
                    assert!(!c.is_null());
                    let mut scale = 0.7f32;
                    assert_eq!(
                        adapter::llama_set_adapters_lora(c, &raw mut adapter, 1, &raw mut scale),
                        0
                    );
                    let mut ids = [1, 2, 3, 4];
                    let batch = batch::llama_batch_get_one(ids.as_mut_ptr(), 4);
                    assert_eq!(context::llama_decode(c, batch), 0);
                    let logits = context::llama_get_logits_ith(c, -1);
                    assert!(!logits.is_null());
                    let words = slice::from_raw_parts(logits, 512)
                        .iter()
                        .flat_map(|x| x.to_le_bytes())
                        .collect::<Vec<_>>();
                    assert_eq!(sha256(&words), EXPECTED[i]);
                    context::llama_free(c);
                    adapter::llama_adapter_lora_free(adapter);
                }
                model::llama_model_free(m);
                let f = Stream::make("model-four.gguf", offset);
                let mp = LlamaModelParams {
                    vocab_only: 1,
                    ..params()
                };
                let m = llama_model_load_from_file_ptr(f.p, mp);
                assert!(!m.is_null());
                f.check(offset);
                assert_eq!(
                    vocab::llama_vocab_n_tokens(model::llama_model_get_vocab(m)),
                    512
                );
                model::llama_model_free(m);
                if offset > 0 {
                    assert_eq!(fseeko(f.p, 0, 0), 0);
                    assert!(llama_model_load_from_file_ptr(f.p, params()).is_null());
                    assert_eq!(fgetc(f.p), b'x' as i32);
                }
            }
        }
    }
    #[test]
    fn null_and_progress_cancellation_retain_caller_ownership() {
        unsafe extern "C" fn cancel_at_end(p: f32, _: *mut c_void) -> bool {
            p < 1.
        }
        unsafe {
            assert!(llama_model_load_from_file_ptr(ptr::null_mut(), params()).is_null());
            let stream = Stream::make("model-four.gguf", 13);
            let p = LlamaModelParams {
                progress_callback: Some(cancel_at_end),
                ..params()
            };
            assert!(llama_model_load_from_file_ptr(stream.p, p).is_null());
            stream.check(13);
            let model = llama_model_load_from_file_ptr(stream.p, params());
            assert!(!model.is_null());
            stream.check(13);
            model::llama_model_free(model);
        }
    }
}
