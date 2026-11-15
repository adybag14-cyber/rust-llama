//! Frozen-header Qwen2/Qwen3 C replay with independent original outputs.
//! The operation checker is shared with the existing Gemma physical-cache corpus.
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
fn text<'a>(value: &'a Value, name: &str) -> &'a str {
    field(value, name).as_str().unwrap()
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
            "rust-llama-qwen-native-{}-{}",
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
fn write_model(directory: &Path, model: &Value, pools: &mut BTreeMap<String, Vec<u8>>) -> PathBuf {
    for file in array(field(model, "files")) {
        let relative = Path::new(text(file, "file"));
        assert!(
            relative
                .components()
                .all(|part| matches!(part, Component::Normal(_)))
        );
        let output = directory.join(relative);
        std::fs::create_dir_all(output.parent().unwrap()).unwrap();
        let source = field(file, "source");
        let name = text(source, "path");
        let pool = pools
            .entry(name.into())
            .or_insert_with(|| std::fs::read(root().join(name)).unwrap());
        let offset = source
            .get("offset")
            .map_or(0, |value| value.as_u64().unwrap() as usize);
        let bytes = &pool[offset..offset.checked_add(number(source, "bytes")).unwrap()];
        identity(bytes, source);
        std::fs::write(&output, bytes).unwrap();
    }
    directory.join(text(model, "file"))
}
struct Corpus {
    document: Value,
    data: Vec<u8>,
    directory: Directory,
    paths: Vec<PathBuf>,
}
impl Corpus {
    fn new() -> Self {
        let base = root().join("fixtures/ffi/qwen-context");
        let raw = std::fs::read(base.join("reference.json")).unwrap();
        assert_eq!(
            hash(&raw),
            "b4be49342f63cf844dd89cc5f3f5a4d3aae7e23cf8f0d7706bfb34a23829ed75"
        );
        let document = json::parse(std::str::from_utf8(&raw).unwrap()).unwrap();
        let data = std::fs::read(base.join("data.bin")).unwrap();
        identity(&data, field(&document, "data"));
        let directory = Directory::new();
        let mut pools = BTreeMap::new();
        let paths = array(field(&document, "models"))
            .iter()
            .enumerate()
            .map(|(index, model)| {
                write_model(
                    &directory.0.join(format!("model-{index}")),
                    model,
                    &mut pools,
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(paths.len(), 76);
        assert_eq!(array(field(&document, "cases")).len(), 122);
        Self {
            document,
            data,
            directory,
            paths,
        }
    }
    fn replay(&self, architecture: &str, scope: &str, corpus: &str) -> usize {
        let cases = array(field(&self.document, "cases"));
        let expected = array(field(field(&self.document, "profiles"), PROFILE));
        assert_eq!(cases.len(), expected.len());
        let mut counts = BTreeMap::<&str, usize>::new();
        for (index, (case, expected)) in cases.iter().zip(expected).enumerate() {
            assert_eq!(number(expected, "case"), index);
            if text(case, "architecture") != architecture
                || text(case, "scope") != scope
                || text(case, "corpus") != corpus
            {
                continue;
            }
            eprintln!("original Qwen native {PROFILE}: {}", text(case, "name"));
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
        let group = format!("{architecture}/{scope}/{corpus}");
        let expected = field(field(field(&self.document, "counts"), PROFILE), &group);
        for &name in COUNT_FIELDS {
            assert_eq!(counts[name], number(expected, name), "{group}: {name}");
        }
        counts["cases"]
    }
}

#[test]
fn original_qwen2_native_c_batches_geometry_shifts_states_and_sessions() {
    assert_eq!(Corpus::new().replay("qwen2", "supported", "ordinary"), 40);
}

#[test]
fn original_qwen3_native_c_batches_geometry_shifts_states_and_sessions() {
    assert_eq!(Corpus::new().replay("qwen3", "supported", "ordinary"), 56);
}

#[test]
fn original_qwen_native_c_checked_input_and_cancellation() {
    let corpus = Corpus::new();
    for architecture in ["qwen2", "qwen3"] {
        assert_eq!(
            corpus.replay(architecture, "checked-cancellation", "ordinary"),
            2
        );
        assert_eq!(
            corpus.replay(architecture, "checked-invalid-token", "ordinary"),
            1
        );
    }
}

#[test]
fn original_qwen2_active_vector_storage_and_inactive_fused_biases() {
    let corpus = Corpus::new();
    assert_eq!(corpus.replay("qwen2", "supported", "vectors"), 4);
    let cases = array(field(&corpus.document, "cases"));
    let expected = array(field(field(&corpus.document, "profiles"), PROFILE));
    let mut checked = 0;
    for (case, expected) in cases.iter().zip(expected) {
        if text(case, "scope") != "unsupported-active-vector-storage" {
            continue;
        }
        let original_code = field(field(expected, "source_process"), "exit_code")
            .as_i64()
            .unwrap();
        assert_eq!(
            original_code,
            if PROFILE == "msvc" { 3_221_226_505 } else { -6 }
        );
        let path = &corpus.paths[number(case, "model")];
        let name = cpath(path);
        clean();
        let model = unsafe { llama_model_load_from_file(name.as_ptr(), model_params()) };
        assert!(model.is_null());
        assert!(
            error().contains(text(case, "required_error")),
            "{}",
            error()
        );
        // The descriptor guard runs before any weight allocation budget is used.
        let result = llama_inference::Model::load_with_options(
            path,
            &llama_inference::LoadOptions {
                context_length: 64,
                max_decoded_weight_bytes: 1,
            },
        );
        assert!(
            matches!(result, Err(llama_inference::Error::Unsupported(ref message)) if message.contains("Qwen2 active norm/bias tensor")),
            "{result:?}"
        );
        clean();
        checked += 1;
    }
    assert_eq!(checked, 10);
}

#[test]
fn qwen_native_c_preserves_unsupported_workers_parameters_and_model_save() {
    let corpus = Corpus::new();
    let cases = array(field(&corpus.document, "cases"));
    let expected = array(field(field(&corpus.document, "profiles"), PROFILE));
    let mut checked = 0;
    for (case, expected) in cases.iter().zip(expected) {
        if text(case, "scope") != "unsupported-nonflash-multiple-workers" {
            continue;
        }
        crate::gemma_context_reference_tests::reject_dense_reference(
            &corpus.paths[number(case, "model")],
            case,
            expected,
        );
        checked += 1;
    }
    assert_eq!(checked, 2);
    for architecture in ["qwen2", "qwen3"] {
        let model_index = array(field(&corpus.document, "models"))
            .iter()
            .position(|model| text(model, "architecture") == architecture)
            .unwrap();
        let model = Loaded::new(&corpus.paths[model_index]);
        let params = || LlamaContextParams {
            n_ctx: 512,
            n_batch: 64,
            n_ubatch: 8,
            n_seq_max: 4,
            n_threads: 1,
            n_threads_batch: 1,
            flash_attn_type: 0,
            ..LlamaContextParams::default()
        };
        // A caller can repeat the admitted model's exact frequency base.
        let mut matching = params();
        matching.rope_freq_base = unsafe { &*model.0 }.data.rope_base;
        clean();
        let context = unsafe { llama_init_from_model(model.0, matching) };
        assert!(!context.is_null(), "{}", error());
        unsafe { llama_free(context) };
        for setting in [
            "rope_base",
            "rope_scale",
            "scaling_type",
            "pooling",
            "attention",
        ] {
            let mut unsupported = params();
            match setting {
                "rope_base" => unsupported.rope_freq_base = matching.rope_freq_base * 2.0,
                "rope_scale" => unsupported.rope_freq_scale = 2.0,
                "scaling_type" => unsupported.rope_scaling_type = 1,
                "pooling" => unsupported.pooling_type = 1,
                "attention" => unsupported.attention_type = 1,
                _ => unreachable!(),
            }
            clean();
            let context = unsafe { llama_init_from_model(model.0, unsupported) };
            assert!(context.is_null(), "{architecture}: {setting}");
            assert!(!error().is_empty(), "{architecture}: {setting}");
        }
        let destination = corpus
            .directory
            .0
            .join(format!("unsupported-save-{architecture}.gguf"));
        let name = cpath(&destination);
        clean();
        unsafe { crate::model_save::llama_model_save_to_file(model.0, name.as_ptr()) };
        assert!(
            error().contains("model saver currently supports"),
            "{}",
            error()
        );
        assert!(!destination.exists());
        clean();
    }
}

#[test]
fn qwen3_native_c_rejects_unimplemented_and_malformed_model_geometry() {
    let corpus = Corpus::new();
    let negatives = array(field(
        field(&corpus.document, "qwen3_negative_models"),
        "models",
    ));
    assert_eq!(negatives.len(), 11);
    let mut pools = BTreeMap::new();
    for (index, model) in negatives.iter().enumerate() {
        let path = write_model(
            &corpus.directory.0.join(format!("negative-{index}")),
            model,
            &mut pools,
        );
        let name = cpath(&path);
        clean();
        let loaded = unsafe { llama_model_load_from_file(name.as_ptr(), model_params()) };
        assert!(loaded.is_null(), "{}", text(model, "name"));
        assert!(!error().is_empty(), "{}", text(model, "name"));
        clean();
    }
}

#[test]
fn original_qwen_native_c_nondefault_rope_and_pooling_metadata_boundary() {
    let corpus = Corpus::new();
    for architecture in ["qwen2", "qwen3"] {
        assert_eq!(corpus.replay(architecture, "supported", "metadata"), 1);
    }
    let cases = array(field(&corpus.document, "cases"));
    let expected = array(field(field(&corpus.document, "profiles"), PROFILE));
    let mut checked = 0;
    for (case, expected) in cases.iter().zip(expected) {
        if text(case, "scope") != "unsupported-pooling-metadata" {
            continue;
        }
        assert_eq!(
            field(field(expected, "report"), "created").as_bool(),
            Some(true)
        );
        let path = &corpus.paths[number(case, "model")];
        let name = cpath(path);
        clean();
        let model = unsafe { llama_model_load_from_file(name.as_ptr(), model_params()) };
        assert!(model.is_null());
        assert!(
            error().contains(text(case, "required_error")),
            "{}",
            error()
        );
        let result = llama_inference::Model::load_with_options(
            path,
            &llama_inference::LoadOptions {
                context_length: 64,
                max_decoded_weight_bytes: 1,
            },
        );
        assert!(
            matches!(result, Err(llama_inference::Error::Unsupported(ref message)) if message.contains("Qwen2 pooled embedding or reranker execution")),
            "{result:?}"
        );
        clean();
        checked += 1;
    }
    assert_eq!(checked, 2);
}
