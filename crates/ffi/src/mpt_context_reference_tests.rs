//! Independent frozen-header MPT native C replay on the measured host profile.
//! Shared dense checks compare every reported state/session and numerical word.
use crate::{context::*, model::*, *};
use llama_behavior::json::{self, Value};
use llama_conformance::digest::hash_reader;
use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

#[cfg(target_env = "msvc")]
const PROFILE: &str = "msvc";
#[cfg(target_env = "gnu")]
const PROFILE: &str = "gnu";
const REFERENCE_SHA256: &str = "f64e709a723172fab41fc5f9ae5d0fc593653617dde796ff72dbfb84159035e5";
const COUNT_FIELDS: &[&str] = &[
    "cases",
    "decode_steps",
    "logit_words",
    "embedding_words",
    "binary_files",
    "binary_bytes",
    "state_bytes",
    "state_files",
    "snapshot_files",
    "session_files",
];

fn field<'a>(value: &'a Value, name: &str) -> &'a Value {
    value.get(name).unwrap_or_else(|| panic!("missing {name}"))
}
fn array(value: &Value) -> &[Value] {
    value.as_array().unwrap()
}
fn number(value: &Value, name: &str) -> usize {
    field(value, name).as_u64().unwrap().try_into().unwrap()
}
fn integer(value: &Value, name: &str) -> i64 {
    field(value, name).as_i64().unwrap()
}
fn text<'a>(value: &'a Value, name: &str) -> &'a str {
    field(value, name).as_str().unwrap()
}
fn flag(value: &Value, name: &str) -> bool {
    field(value, name).as_bool().unwrap()
}
fn hash(bytes: &[u8]) -> String {
    hash_reader(std::io::Cursor::new(bytes)).unwrap().1
}
fn identity(bytes: &[u8], expected: &Value) {
    assert_eq!(bytes.len(), number(expected, "bytes"));
    assert_eq!(hash(bytes), text(expected, "sha256"));
}
fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}
fn clean() {
    unsafe { llama_rust_clear_error() };
}
fn error() -> String {
    unsafe { CStr::from_ptr(llama_rust_last_error()) }
        .to_string_lossy()
        .into_owned()
}
fn cpath(path: &Path) -> CString {
    CString::new(path.to_str().unwrap()).unwrap()
}
fn model_params() -> LlamaModelParams {
    LlamaModelParams {
        n_gpu_layers: 0,
        load_mode: 0,
        use_extra_bufts: 0,
        ..LlamaModelParams::default()
    }
}
struct Loaded(*mut ModelHandle);
impl Loaded {
    fn new(path: &Path) -> Self {
        let path = cpath(path);
        clean();
        let model = unsafe { llama_model_load_from_file(path.as_ptr(), model_params()) };
        assert!(!model.is_null(), "{}", error());
        assert!(error().is_empty());
        Self(model)
    }
}
impl Drop for Loaded {
    fn drop(&mut self) {
        unsafe { llama_model_free(self.0) };
    }
}
struct Directory(PathBuf);
impl Directory {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "rust-llama-mpt-native-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn write_model(directory: &Path, model: &Value, input: &[u8]) -> PathBuf {
    let files = array(field(model, "files"));
    assert_eq!(files.len(), 1);
    let file = &files[0];
    let relative = Path::new(text(file, "file"));
    assert!(
        relative
            .components()
            .all(|part| matches!(part, Component::Normal(_)))
    );
    assert_eq!(text(model, "file"), text(file, "file"));
    let source = field(file, "source");
    assert_eq!(
        text(source, "path"),
        "fixtures/inference/mpt/tiny-inputs.bin"
    );
    let offset = number(source, "offset");
    let bytes = &input[offset..offset.checked_add(number(source, "bytes")).unwrap()];
    identity(bytes, source);
    identity(bytes, field(file, "identity"));
    std::fs::create_dir_all(directory).unwrap();
    let output = directory.join(relative);
    std::fs::write(&output, bytes).unwrap();
    output
}

struct Corpus {
    document: Value,
    data: Vec<u8>,
    directory: Directory,
    paths: Vec<PathBuf>,
}
impl Corpus {
    fn new() -> Self {
        let base = root().join("fixtures/ffi/mpt-context");
        let raw = std::fs::read(base.join("reference.json")).unwrap();
        assert_eq!(hash(&raw), REFERENCE_SHA256);
        let document = json::parse(std::str::from_utf8(&raw).unwrap()).unwrap();
        let descriptor = field(field(&document, "data"), PROFILE);
        let data = std::fs::read(base.join(text(descriptor, "path"))).unwrap();
        identity(&data, descriptor);
        let input = std::fs::read(root().join("fixtures/inference/mpt/tiny-inputs.bin")).unwrap();
        identity(&input, field(field(&document, "contract"), "source_pool"));
        let directory = Directory::new();
        let paths = array(field(&document, "models"))
            .iter()
            .enumerate()
            .map(|(index, model)| {
                write_model(&directory.0.join(format!("model-{index}")), model, &input)
            })
            .collect::<Vec<_>>();
        assert_eq!(paths.len(), 63);
        assert_eq!(array(field(&document, "cases")).len(), 190);
        assert_eq!(
            array(field(field(&document, "profiles"), PROFILE)).len(),
            190
        );
        Self {
            document,
            data,
            directory,
            paths,
        }
    }

    fn replay(&self, group: &str) -> usize {
        let cases = array(field(&self.document, "cases"));
        let original = array(field(field(&self.document, "profiles"), PROFILE));
        let mut counts = BTreeMap::<&str, usize>::new();
        for (index, (case, expected)) in cases.iter().zip(original).enumerate() {
            assert_eq!(number(expected, "case"), index);
            if text(case, "scope") != "replay" || text(case, "group") != group {
                continue;
            }
            assert!(flag(expected, "complete_request_observed"));
            assert_eq!(number(field(expected, "counts"), "nonfinite_words"), 0);
            assert!(!flag(case, "trace"));
            eprintln!("original MPT native {PROFILE}: {}", text(case, "name"));
            let observed = crate::gemma_context_reference_tests::replay_dense_reference(
                &self.paths[number(case, "model")],
                case,
                expected,
                &self.data,
            );
            for (name, value) in observed {
                *counts.entry(name).or_default() += value;
            }
        }
        let expected = field(
            field(field(field(&self.document, "counts"), PROFILE), "groups"),
            group,
        );
        for &name in COUNT_FIELDS {
            assert_eq!(counts[name], number(expected, name), "{group}: {name}");
        }
        counts["cases"]
    }
}

#[test]
fn original_mpt_native_c_batches_positions_layers_norms_and_biases() {
    assert_eq!(Corpus::new().replay("baseline"), 48);
}

#[test]
fn original_mpt_native_c_flash_storage_physical_padding_and_sequences() {
    assert_eq!(Corpus::new().replay("physical-modes"), 97);
}

#[test]
fn original_mpt_native_c_cancellation_and_invalid_tokens() {
    assert_eq!(Corpus::new().replay("checked-decode"), 9);
}

#[test]
fn mpt_native_c_preserves_original_failures_and_checked_model_boundaries() {
    let corpus = Corpus::new();
    let cases = array(field(&corpus.document, "cases"));
    let original = array(field(field(&corpus.document, "profiles"), PROFILE));
    let mut checked = 0;
    let mut outcomes = BTreeMap::<&str, usize>::new();
    for (case, expected) in cases.iter().zip(original) {
        if text(case, "scope") != "checked-model" {
            continue;
        }
        *outcomes.entry(text(expected, "outcome")).or_default() += 1;
        let name = cpath(&corpus.paths[number(case, "model")]);
        clean();
        let model = unsafe { llama_model_load_from_file(name.as_ptr(), model_params()) };
        assert!(model.is_null(), "{}", text(case, "name"));
        assert!(!error().is_empty(), "{}", text(case, "name"));
        if text(case, "name") == "boundary-zero-activation-scales" {
            assert_eq!(number(field(expected, "counts"), "nonfinite_words"), 512);
            assert!(error().contains("activation scale cannot be zero"));
        }
        if text(expected, "outcome") == "source-process-failed" {
            // Preserve uncertain native process failure separately from a
            // reported source assertion; the Rust loader remains checked.
            assert!(!flag(expected, "complete_request_observed"));
            assert!(error().contains("requires F32 storage"));
        }
        clean();
        checked += 1;
    }
    assert_eq!(checked, 15);
    assert_eq!(
        outcomes,
        BTreeMap::from([
            ("executed", 3),
            ("model-rejected", 5),
            ("source-assertion", 4),
            ("source-process-failed", 3),
        ])
    );
}

fn requested_parameters(request: &Value) -> LlamaContextParams {
    let p = field(request, "params");
    LlamaContextParams {
        n_ctx: number(p, "n_ctx").try_into().unwrap(),
        n_batch: number(p, "n_batch").try_into().unwrap(),
        n_ubatch: number(p, "n_ubatch").try_into().unwrap(),
        n_seq_max: number(p, "n_seq_max").try_into().unwrap(),
        n_threads: integer(p, "threads").try_into().unwrap(),
        n_threads_batch: integer(p, "threads_batch").try_into().unwrap(),
        type_k: integer(p, "type_k").try_into().unwrap(),
        type_v: integer(p, "type_v").try_into().unwrap(),
        flash_attn_type: integer(p, "flash").try_into().unwrap(),
        kv_unified: u8::from(flag(p, "unified")),
        embeddings: u8::from(flag(p, "embeddings")),
        offload_kqv: 0,
        op_offload: 0,
        no_perf: 1,
        ..LlamaContextParams::default()
    }
}

#[test]
fn mpt_native_c_checks_qk_reservations_workers_and_evaluation_callbacks() {
    static CALLBACKS: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn callback(
        _: *mut std::ffi::c_void,
        _: bool,
        _: *mut std::ffi::c_void,
    ) -> bool {
        CALLBACKS.fetch_add(1, Ordering::Relaxed);
        true
    }
    let corpus = Corpus::new();
    let cases = array(field(&corpus.document, "cases"));
    let original = array(field(field(&corpus.document, "profiles"), PROFILE));
    let mut counts = BTreeMap::<&str, usize>::new();
    for (case, expected) in cases.iter().zip(original) {
        if text(case, "scope") != "checked-context" {
            continue;
        }
        let model = Loaded::new(&corpus.paths[number(case, "model")]);
        let mut params = requested_parameters(field(case, "request"));
        let group = text(case, "group");
        if group == "qk-reservation" {
            assert_eq!(text(expected, "outcome"), "source-assertion");
            assert!(!flag(expected, "complete_request_observed"));
        } else {
            assert!(flag(expected, "complete_request_observed"));
            assert!(flag(field(expected, "report"), "created"));
        }
        if flag(case, "trace") {
            params.cb_eval = callback as *const () as *mut std::ffi::c_void;
        }
        clean();
        let context = unsafe { llama_init_from_model(model.0, params) };
        assert!(context.is_null(), "{}", text(case, "name"));
        assert!(
            error().contains(text(case, "required_error")),
            "{}: {}",
            text(case, "name"),
            error()
        );
        clean();
        *counts.entry(group).or_default() += 1;
    }
    assert_eq!(
        counts,
        BTreeMap::from([
            ("qk-reservation", 18),
            ("nonflash-workers", 1),
            ("evaluation-callback", 2),
        ])
    );
    assert_eq!(CALLBACKS.load(Ordering::Relaxed), 0);
}

#[test]
fn mpt_native_c_retains_checked_model_save_boundary() {
    let corpus = Corpus::new();
    let index = array(field(&corpus.document, "models"))
        .iter()
        .position(|model| text(model, "name") == "f32-tied")
        .unwrap();
    let model = Loaded::new(&corpus.paths[index]);
    let destination = corpus.directory.0.join("unsupported-save-mpt.gguf");
    let sentinel = b"existing caller-owned destination";
    std::fs::write(&destination, sentinel).unwrap();
    let name = cpath(&destination);
    clean();
    unsafe { crate::model_save::llama_model_save_to_file(model.0, name.as_ptr()) };
    assert!(
        error().contains("model saver currently supports"),
        "{}",
        error()
    );
    assert_eq!(std::fs::read(&destination).unwrap(), sentinel);
    clean();
}
