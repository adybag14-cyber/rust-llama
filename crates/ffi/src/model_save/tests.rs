//! Complete-file replays of independently captured MSVC and GNU saver output.
use super::*;
use crate::{batch::*, context::*, model::*, *};
use llama_behavior::json::{self, Value};
use llama_conformance::digest::sha256;
use std::ffi::{CString, c_void};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

mod qwen;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}
fn fixture() -> PathBuf {
    root().join("fixtures/ffi/model-save")
}
fn field<'a>(v: &'a Value, key: &str) -> &'a Value {
    v.get(key).unwrap()
}
fn text(v: &Value) -> &str {
    v.as_str().unwrap()
}
fn clear() {
    unsafe { llama_rust_clear_error() }
}
fn error() -> String {
    unsafe { CStr::from_ptr(llama_rust_last_error()) }
        .to_string_lossy()
        .into_owned()
}
fn okay() {
    assert_eq!(error(), "");
}
fn path_c(path: &Path) -> CString {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        CString::new(path.as_os_str().as_bytes()).unwrap()
    }
    #[cfg(not(unix))]
    {
        CString::new(path.to_str().unwrap()).unwrap()
    }
}
struct Temporary(PathBuf);
impl Temporary {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "rust-llama-save-{}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Temporary {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
struct ModelOwner(*mut ModelHandle);
impl Drop for ModelOwner {
    fn drop(&mut self) {
        unsafe { llama_model_free(self.0) }
    }
}
fn params() -> LlamaModelParams {
    LlamaModelParams {
        n_gpu_layers: 0,
        load_mode: 0,
        ..LlamaModelParams::default()
    }
}
fn load(path: &Path) -> ModelOwner {
    clear();
    let value = unsafe { llama_model_load_from_file(path_c(path).as_ptr(), params()) };
    assert!(!value.is_null(), "load {}: {}", path.display(), error());
    okay();
    ModelOwner(value)
}
fn save(model: &ModelOwner, path: &Path) {
    clear();
    unsafe {
        llama_model_save_to_file(model.0, path_c(path).as_ptr());
    }
    okay();
}
fn equal_bytes(actual: &[u8], expected: &[u8], name: &str) {
    assert!(
        actual == expected,
        "{name}: {} actual / {} reference bytes; first difference {:?}",
        actual.len(),
        expected.len(),
        actual.iter().zip(expected).position(|(a, b)| a != b)
    );
}
fn reference(name: &str) -> Vec<u8> {
    fs::read(fixture().join("expected").join(format!("{name}.gguf"))).unwrap()
}

#[test]
fn original_complete_files_and_second_save_replay_from_owned_models() {
    let document = json::parse(include_str!(
        "../../../../fixtures/ffi/model-save/manifest.json"
    ))
    .unwrap();
    let temp = Temporary::new();
    let mut cases = 0;
    for entry in field(&document, "cases").as_array().unwrap() {
        let name = text(field(entry, "id"));
        let input = fs::read(root().join(text(field(entry, "input")))).unwrap();
        assert_eq!(sha256(&input), text(field(entry, "input_sha256")));
        let expected = fs::read(fixture().join(text(field(entry, "expected")))).unwrap();
        assert_eq!(sha256(&expected), text(field(entry, "expected_sha256")));
        let source = temp.0.join("input.gguf");
        fs::write(&source, input).unwrap();
        let model = load(&source);
        // The loaded object, including packed encodings and discarded optional
        // RoPE vectors, must be sufficient after its source pathname disappears.
        fs::remove_file(&source).unwrap();
        let output = temp.0.join("saved.gguf");
        save(&model, &output);
        equal_bytes(&fs::read(&output).unwrap(), &expected, name);
        clear();
        let reloaded = unsafe { llama_model_load_from_file(path_c(&output).as_ptr(), params()) };
        assert_eq!(
            !reloaded.is_null(),
            field(entry, "reload_loaded").as_bool().unwrap(),
            "{name}: {}",
            error()
        );
        if !reloaded.is_null() {
            let owner = ModelOwner(reloaded);
            let again = temp.0.join("again.gguf");
            save(&owner, &again);
            let expected = fs::read(fixture().join(text(field(entry, "again")))).unwrap();
            assert_eq!(sha256(&expected), text(field(entry, "again_sha256")));
            equal_bytes(
                &fs::read(&again).unwrap(),
                &expected,
                &format!("{name} second save"),
            );
        } else {
            assert!(!error().is_empty());
        }
        cases += 1;
    }
    assert_eq!(cases, 22, "independent corpus must not silently change");
}

fn logits(model: &ModelOwner) -> Vec<f32> {
    clear();
    let context_params = LlamaContextParams {
        n_ctx: 32,
        n_batch: 8,
        n_ubatch: 8,
        n_seq_max: 1,
        n_threads: 1,
        n_threads_batch: 1,
        type_k: 0,
        type_v: 0,
        ..LlamaContextParams::default()
    };
    let context = unsafe { llama_init_from_model(model.0, context_params) };
    assert!(!context.is_null(), "{}", error());
    let mut tokens = [1, 10, 20];
    let batch = unsafe { llama_batch_get_one(tokens.as_mut_ptr(), tokens.len() as i32) };
    assert_eq!(unsafe { llama_decode(context, batch) }, 0, "{}", error());
    let values = unsafe { llama_get_logits_ith(context, -1) };
    assert!(!values.is_null(), "{}", error());
    let values = unsafe { std::slice::from_raw_parts(values, 512) }.to_vec();
    unsafe {
        llama_free(context);
    }
    okay();
    values
}
#[test]
fn same_file_overwrite_keeps_live_weights_and_roundtrip_logits() {
    let temp = Temporary::new();
    let source = temp.0.join("same.gguf");
    fs::copy(
        root().join("fixtures/ffi/native-context-model.gguf"),
        &source,
    )
    .unwrap();
    let model = load(&source);
    let before = logits(&model);
    save(&model, &source);
    equal_bytes(
        &fs::read(&source).unwrap(),
        &reference("llama-biased"),
        "same file",
    );
    assert_eq!(before, logits(&model));
    let loaded = load(&source);
    assert_eq!(before, logits(&loaded));
    let alias = temp.0.join("hardlink.gguf");
    fs::hard_link(&source, &alias).unwrap();
    save(&model, &alias);
    equal_bytes(
        &fs::read(&alias).unwrap(),
        &reference("llama-biased"),
        "source alias",
    );
    assert_eq!(before, logits(&model));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&alias, fs::Permissions::from_mode(0o600)).unwrap();
        save(&model, &alias);
        assert_eq!(
            fs::metadata(&alias).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }
}

#[cfg(any(target_os = "windows", target_os = "linux"))]
#[test]
fn file_pointer_and_explicit_shards_save_without_live_sources() {
    #[cfg_attr(target_os = "windows", link(name = "ucrt"))]
    unsafe extern "C" {
        fn fopen(path: *const c_char, mode: *const c_char) -> *mut c_void;
        fn fclose(file: *mut c_void) -> i32;
    }
    let temp = Temporary::new();
    let source = temp.0.join("file.gguf");
    fs::copy(fixture().join("inputs/llama-rope.gguf"), &source).unwrap();
    let stream = unsafe { fopen(path_c(&source).as_ptr(), c"rb".as_ptr()) };
    assert!(!stream.is_null());
    clear();
    let model = unsafe { llama_model_load_from_file_ptr(stream, params()) };
    assert!(!model.is_null(), "{}", error());
    okay();
    assert_eq!(unsafe { fclose(stream) }, 0);
    fs::remove_file(&source).unwrap();
    let owner = ModelOwner(model);
    let output = temp.0.join("file-saved.gguf");
    save(&owner, &output);
    equal_bytes(
        &fs::read(output).unwrap(),
        &reference("llama-rope"),
        "closed FILE",
    );

    use llama_gguf::{
        ShardLimits,
        split::{self, SplitLimit, SplitOptions},
    };
    let original = root().join("fixtures/ffi/native-context-model.gguf");
    let prefix = temp.0.join("parts");
    let result = split::split(
        &original,
        &prefix,
        SplitOptions {
            limit: SplitLimit::Tensors(5),
            ..SplitOptions::default()
        },
        &ShardLimits::default(),
        &mut std::io::sink(),
        &mut std::io::sink(),
    )
    .unwrap();
    let paths: Vec<_> = (0..result.shards)
        .map(|i| split::split_path(&prefix, i, result.shards).unwrap())
        .collect();
    let strings: Vec<_> = paths.iter().map(|p| path_c(p)).collect();
    let pointers: Vec<_> = strings.iter().map(|s| s.as_ptr()).collect();
    clear();
    let model =
        unsafe { llama_model_load_from_splits(pointers.as_ptr(), pointers.len(), params()) };
    assert!(!model.is_null(), "{}", error());
    okay();
    for path in paths {
        fs::remove_file(path).unwrap();
    }
    let owner = ModelOwner(model);
    let output = temp.0.join("split-saved.gguf");
    save(&owner, &output);
    equal_bytes(
        &fs::read(output).unwrap(),
        &reference("llama-biased"),
        "removed splits",
    );
}
#[test]
fn checked_failures_preserve_destination_and_remove_staging_files() {
    let temp = Temporary::new();
    let model = load(&root().join("fixtures/ffi/native-context-model.gguf"));
    let missing = temp.0.join("absent/target.gguf");
    clear();
    unsafe {
        llama_model_save_to_file(model.0, path_c(&missing).as_ptr());
    }
    assert!(error().contains("staging"));
    assert!(!missing.exists());
    let directory = temp.0.join("directory");
    fs::create_dir(&directory).unwrap();
    fs::write(directory.join("sentinel"), b"unchanged").unwrap();
    clear();
    unsafe {
        llama_model_save_to_file(model.0, path_c(&directory).as_ptr());
    }
    assert!(error().contains("regular file"));
    assert_eq!(fs::read(directory.join("sentinel")).unwrap(), b"unchanged");
    let target = temp.0.join("sentinel.gguf");
    fs::write(&target, b"preserve").unwrap();
    clear();
    unsafe {
        llama_model_save_to_file(ptr::null(), path_c(&target).as_ptr());
    }
    assert!(error().contains("null"));
    assert_eq!(fs::read(&target).unwrap(), b"preserve");
    clear();
    unsafe {
        llama_model_save_to_file(model.0, ptr::null());
    }
    assert!(error().contains("null"));
    let mut p = params();
    p.vocab_only = 1;
    let path = root().join("fixtures/ffi/native-context-model.gguf");
    clear();
    let vocab = ModelOwner(unsafe { llama_model_load_from_file(path_c(&path).as_ptr(), p) });
    assert!(!vocab.0.is_null());
    okay();
    unsafe {
        llama_model_save_to_file(vocab.0, path_c(&target).as_ptr());
    }
    assert!(error().contains("vocabulary-only"));
    assert_eq!(fs::read(&target).unwrap(), b"preserve");
    assert!(fs::read_dir(&temp.0).unwrap().all(|e| {
        !e.unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with(".llama-save-")
    }));
}
#[test]
fn original_filter_all_truth_table_ignores_arguments() {
    let expected = json::parse(include_str!(
        "../../../../fixtures/ffi/model-save/opt-filter.json"
    ))
    .unwrap();
    let tensor = [0x12345678u64; 32];
    let mut userdata = 9u32;
    let mut actual = Vec::new();
    for t in [ptr::null(), tensor.as_ptr().cast::<c_void>()] {
        for u in [
            ptr::null_mut(),
            (&mut userdata as *mut u32).cast::<c_void>(),
        ] {
            actual.push(unsafe { llama_opt_param_filter_all(t, u) });
        }
    }
    assert_eq!(
        actual,
        field(&expected, "filter_all")
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_bool().unwrap())
            .collect::<Vec<_>>()
    );
    assert_eq!(userdata, 9);
    assert_eq!(tensor, [0x12345678u64; 32]);
}

#[test]
fn retained_encoding_budget_precedes_payload_reads() {
    use llama_gguf::{GgufSet, RawTensorDescriptor, write_tool_header};
    let original = GgufSet::open(root().join("fixtures/ffi/native-context-model.gguf")).unwrap();
    let metadata: Vec<_> = original
        .raw_metadata_order()
        .map(|key| (key, &original.raw_metadata()[key]))
        .collect();
    let temp = Temporary::new();
    let path = temp.0.join("oversized.gguf");
    let mut file = File::create(&path).unwrap();
    let descriptor = RawTensorDescriptor {
        name: b"rope_freqs.weight",
        dimensions: &[8_388_609],
        dtype: DType::F32,
    };
    let layout =
        write_tool_header(&mut file, &metadata, &[descriptor], &Limits::default()).unwrap();
    file.set_len(layout.file_bytes).unwrap();
    let mut source = GgufSet::open(&path).unwrap();
    let tokenizer = llama_tokenizer::Tokenizer::from_metadata(source.metadata()).unwrap();
    // After validating the descriptor, remove the payload. A premature tensor
    // read would report EOF; the retention bound must reject it first.
    file.set_len(layout.data_offset).unwrap();
    let failure = SaveState::capture(&mut source, &tokenizer, "llama", false)
        .err()
        .unwrap();
    assert!(failure.contains("32 MiB"), "{failure}");
}

#[test]
fn original_charsmap_abort_is_a_checked_error_without_destination_changes() {
    let temp = Temporary::new();
    let model = load(&fixture().join("inputs/llama-ugm-charsmap.gguf"));
    let target = temp.0.join("sentinel.gguf");
    fs::write(&target, b"unchanged").unwrap();
    clear();
    unsafe {
        llama_model_save_to_file(model.0, path_c(&target).as_ptr());
    }
    assert!(error().contains("nonempty UGM charsmap"));
    assert_eq!(fs::read(&target).unwrap(), b"unchanged");
    assert_eq!(fs::read_dir(&temp.0).unwrap().count(), 1);
}
