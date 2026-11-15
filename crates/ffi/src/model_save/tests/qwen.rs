//! Every admitted Qwen native model is saved and reloaded against independent
//! complete original files. Original first and second saves stay distinct.
use super::*;
use llama_gguf::RawValue;
use std::path::Component;

fn base() -> PathBuf {
    root().join("fixtures/ffi/qwen-model-save")
}
fn array(value: &Value) -> &[Value] {
    value.as_array().unwrap()
}
fn number(value: &Value, key: &str) -> usize {
    usize::try_from(field(value, key).as_u64().unwrap()).unwrap()
}
fn checked(bytes: &[u8], expected: &Value) {
    assert_eq!(bytes.len(), number(expected, "bytes"));
    assert_eq!(sha256(bytes), text(field(expected, "sha256")));
}
fn section<'a>(bytes: &'a [u8], expected: &Value) -> &'a [u8] {
    let offset = expected
        .get("offset")
        .map_or(0, |v| usize::try_from(v.as_u64().unwrap()).unwrap());
    let end = offset.checked_add(number(expected, "bytes")).unwrap();
    let result = &bytes[offset..end];
    checked(result, expected);
    result
}
fn safe(directory: &Path, name: &str) -> PathBuf {
    let path = Path::new(name);
    assert!(
        path.components()
            .all(|part| matches!(part, Component::Normal(_)))
    );
    directory.join(path)
}
struct Corpus {
    document: Value,
    expected: Vec<u8>,
    controls: Vec<u8>,
    pools: BTreeMap<String, Vec<u8>>,
    directory: Temporary,
}
impl Corpus {
    fn new() -> Self {
        let document =
            json::parse(&fs::read_to_string(base().join("reference.json")).unwrap()).unwrap();
        let expected = fs::read(base().join("expected.bin")).unwrap();
        let controls = fs::read(base().join("control-inputs.bin")).unwrap();
        checked(&expected, field(&document, "data"));
        checked(&controls, field(&document, "control_inputs"));
        let cases = array(field(&document, "cases"));
        assert_eq!(cases.len(), 68);
        let indices = cases
            .iter()
            .filter_map(|case| case.get("model_index").and_then(Value::as_u64))
            .collect::<Vec<_>>();
        assert_eq!(
            indices,
            (0..59).chain([69, 70, 71, 74, 75]).collect::<Vec<_>>()
        );
        assert_eq!(
            cases
                .iter()
                .filter(|case| case.get("control_input").is_some())
                .count(),
            4
        );
        Self {
            document,
            expected,
            controls,
            pools: BTreeMap::new(),
            directory: Temporary::new(),
        }
    }
    fn cases(&self) -> &[Value] {
        array(field(&self.document, "cases"))
    }
    fn stage(&mut self, index: usize) -> (PathBuf, Vec<PathBuf>) {
        let case = self.cases()[index].clone();
        let directory = self.directory.0.join(format!("input-{index}"));
        fs::create_dir(&directory).unwrap();
        if let Some(control) = case.get("control_input") {
            let path = directory.join("control.gguf");
            fs::write(&path, section(&self.controls, control)).unwrap();
            return (path.clone(), vec![path]);
        }
        let model = field(&case, "input_model");
        let mut paths = Vec::new();
        for file in array(field(model, "files")) {
            let source = field(file, "source");
            let name = text(field(source, "path"));
            let pool = self
                .pools
                .entry(name.into())
                .or_insert_with(|| fs::read(safe(&root(), name)).unwrap());
            let bytes = section(pool, source);
            checked(bytes, field(file, "identity"));
            let path = safe(&directory, text(field(file, "file")));
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(&path, bytes).unwrap();
            paths.push(path);
        }
        (safe(&directory, text(field(model, "file"))), paths)
    }
    fn expected(&self, index: usize, part: &str) -> &[u8] {
        section(&self.expected, field(&self.cases()[index], part))
    }
    fn case_for(&self, architecture: &str) -> usize {
        self.cases()
            .iter()
            .position(|case| text(field(case, "architecture")) == architecture)
            .unwrap()
    }
}

#[test]
fn original_qwen_complete_first_and_second_saves_from_owned_models() {
    let mut corpus = Corpus::new();
    let mut first_bytes = 0;
    let mut second_bytes = 0;
    for index in 0..corpus.cases().len() {
        let (source, inputs) = corpus.stage(index);
        let model = load(&source);
        for input in inputs {
            fs::remove_file(input).unwrap();
        }
        let case = &corpus.cases()[index];
        let name = text(field(case, "id"));
        let output = corpus.directory.0.join(format!("first-{index}.gguf"));
        save(&model, &output);
        let first = fs::read(&output).unwrap();
        equal_bytes(&first, corpus.expected(index, "first"), name);
        let metadata = GgufSet::open(&output).unwrap();
        let key = format!("{}.pooling_type", text(field(case, "architecture")));
        assert_eq!(
            metadata.raw_metadata_native(key.as_bytes()),
            Some(&RawValue::U32(number(case, "pooling_type") as u32))
        );
        drop(metadata);
        let reloaded = load(&output);
        fs::remove_file(&output).unwrap();
        let again = corpus.directory.0.join(format!("second-{index}.gguf"));
        save(&reloaded, &again);
        let second = fs::read(&again).unwrap();
        equal_bytes(
            &second,
            corpus.expected(index, "second"),
            &format!("{name} second save"),
        );
        first_bytes += first.len();
        second_bytes += second.len();
    }
    let counts = field(&corpus.document, "counts");
    assert_eq!(first_bytes, number(counts, "first_bytes"));
    assert_eq!(second_bytes, number(counts, "second_bytes"));
    eprintln!(
        "Qwen canonical saving: 68 first saves, 68 reloads, 68 second saves; {first_bytes} first bytes and {second_bytes} second bytes match independent MSVC/GNU originals"
    );
}

fn qwen_logits(model: &ModelOwner, vocabulary: usize) -> Vec<u32> {
    clear();
    let params = LlamaContextParams {
        n_ctx: 32,
        n_batch: 4,
        n_ubatch: 1,
        n_seq_max: 1,
        n_threads: 1,
        n_threads_batch: 1,
        type_k: 0,
        type_v: 0,
        ..LlamaContextParams::default()
    };
    let context = unsafe { llama_init_from_model(model.0, params) };
    assert!(!context.is_null(), "{}", error());
    let mut tokens = [1, 2, 3];
    let batch = unsafe { llama_batch_get_one(tokens.as_mut_ptr(), tokens.len() as i32) };
    assert_eq!(unsafe { llama_decode(context, batch) }, 0, "{}", error());
    let values = unsafe { llama_get_logits_ith(context, -1) };
    assert!(!values.is_null(), "{}", error());
    let result = unsafe { std::slice::from_raw_parts(values, vocabulary) }
        .iter()
        .map(|v| v.to_bits())
        .collect();
    unsafe {
        llama_free(context);
    }
    okay();
    result
}

#[test]
fn qwen_save_replacement_preserves_live_and_reloaded_logits() {
    let mut corpus = Corpus::new();
    for architecture in ["qwen2", "qwen3"] {
        let index = corpus.case_for(architecture);
        let (source, _) = corpus.stage(index);
        let model = load(&source);
        let vocabulary = number(&corpus.cases()[index], "vocabulary");
        let before = qwen_logits(&model, vocabulary);
        save(&model, &source);
        equal_bytes(
            &fs::read(&source).unwrap(),
            corpus.expected(index, "first"),
            architecture,
        );
        assert_eq!(qwen_logits(&model, vocabulary), before);
        assert_eq!(qwen_logits(&load(&source), vocabulary), before);
        let alias = corpus
            .directory
            .0
            .join(format!("{architecture}-alias.gguf"));
        fs::hard_link(&source, &alias).unwrap();
        save(&model, &alias);
        equal_bytes(
            &fs::read(&alias).unwrap(),
            corpus.expected(index, "first"),
            architecture,
        );
        assert_eq!(qwen_logits(&model, vocabulary), before);
    }
}

#[cfg(any(target_os = "windows", target_os = "linux"))]
#[test]
fn qwen_closed_file_pointer_and_removed_explicit_shards_save_owned_bytes() {
    #[cfg_attr(target_os = "windows", link(name = "ucrt"))]
    unsafe extern "C" {
        fn fopen(path: *const c_char, mode: *const c_char) -> *mut c_void;
        fn fclose(file: *mut c_void) -> i32;
    }
    let mut corpus = Corpus::new();
    for architecture in ["qwen2", "qwen3"] {
        let index = corpus.case_for(architecture);
        let (source, inputs) = corpus.stage(index);
        assert_eq!(inputs.len(), 1);
        let stream = unsafe { fopen(path_c(&source).as_ptr(), c"rb".as_ptr()) };
        assert!(!stream.is_null());
        clear();
        let loaded = unsafe { llama_model_load_from_file_ptr(stream, params()) };
        assert!(!loaded.is_null(), "{}", error());
        okay();
        assert_eq!(unsafe { fclose(stream) }, 0);
        fs::remove_file(&source).unwrap();
        let model = ModelOwner(loaded);
        let output = corpus.directory.0.join(format!("{architecture}-file.gguf"));
        save(&model, &output);
        equal_bytes(
            &fs::read(output).unwrap(),
            corpus.expected(index, "first"),
            architecture,
        );
    }
    let indices = corpus
        .cases()
        .iter()
        .enumerate()
        .filter_map(|(index, case)| {
            case.get("input_model")
                .filter(|model| array(field(model, "files")).len() > 1)
                .map(|_| index)
        })
        .collect::<Vec<_>>();
    assert!(!indices.is_empty());
    for index in indices {
        let (_, inputs) = corpus.stage(index);
        let strings = inputs.iter().map(|path| path_c(path)).collect::<Vec<_>>();
        let pointers = strings.iter().map(|path| path.as_ptr()).collect::<Vec<_>>();
        clear();
        let loaded =
            unsafe { llama_model_load_from_splits(pointers.as_ptr(), pointers.len(), params()) };
        assert!(!loaded.is_null(), "{}", error());
        okay();
        for input in inputs {
            fs::remove_file(input).unwrap();
        }
        let model = ModelOwner(loaded);
        let output = corpus.directory.0.join(format!("split-{index}.gguf"));
        save(&model, &output);
        equal_bytes(
            &fs::read(output).unwrap(),
            corpus.expected(index, "first"),
            "removed explicit Qwen shards",
        );
    }
}

fn rewrite_pooling(input: &Path, output: &Path, architecture: &str, value: RawValue) {
    let mut source = GgufSet::open(input).unwrap();
    let key = format!("{architecture}.pooling_type").into_bytes();
    let metadata = source
        .raw_metadata_order()
        .map(|name| {
            (
                name.to_vec(),
                if name == key.as_slice() {
                    value.clone()
                } else {
                    source.raw_metadata()[name].clone()
                },
            )
        })
        .collect::<Vec<_>>();
    assert!(metadata.iter().any(|(name, _)| name == &key));
    let metadata = metadata
        .iter()
        .map(|(key, value)| (key.as_slice(), value))
        .collect::<Vec<_>>();
    let tensors = source.tensors().to_vec();
    let descriptors = tensors
        .iter()
        .map(|tensor| RawTensorDescriptor {
            name: tensor.name.as_bytes(),
            dimensions: &tensor.dimensions,
            dtype: tensor.dtype,
        })
        .collect::<Vec<_>>();
    let mut file = File::create(output).unwrap();
    write_tool_header(&mut file, &metadata, &descriptors, &Limits::default()).unwrap();
    for tensor in tensors {
        let bytes = source.read_tensor(&tensor.name).unwrap();
        file.write_all(&bytes).unwrap();
        file.write_all(&[0u8; 32][..(32 - bytes.len() % 32) % 32])
            .unwrap();
    }
}

#[test]
fn qwen_pooling_sentinel_keeps_typed_and_actual_pooling_rejections() {
    let corpus = Corpus::new();
    for architecture in ["qwen2", "qwen3"] {
        let index = corpus.case_for(architecture);
        let source = corpus
            .directory
            .0
            .join(format!("{architecture}-canonical.gguf"));
        fs::write(&source, corpus.expected(index, "first")).unwrap();
        for (index, value) in [
            RawValue::I32(-1),
            RawValue::U64(u32::MAX as u64),
            RawValue::F32(0.0),
            RawValue::Bool(false),
            RawValue::String(b"none".to_vec()),
            RawValue::U32(1),
            RawValue::U32(2),
            RawValue::U32(3),
            RawValue::U32(4),
            RawValue::U32(u32::MAX - 1),
        ]
        .into_iter()
        .enumerate()
        {
            let typed = matches!(value, RawValue::U32(_));
            let output = corpus
                .directory
                .0
                .join(format!("{architecture}-rejected-{index}.gguf"));
            rewrite_pooling(&source, &output, architecture, value);
            let result = llama_inference::Model::load_with_options(
                &output,
                &llama_inference::LoadOptions {
                    context_length: 32,
                    max_decoded_weight_bytes: 1,
                },
            );
            if typed {
                assert!(
                    matches!(result, Err(llama_inference::Error::Unsupported(ref message)) if message.contains("pooled embedding or reranker")),
                    "{result:?}"
                );
            } else {
                assert!(
                    matches!(result, Err(llama_inference::Error::Invalid(ref message)) if message.contains("must have GGUF UINT32 type")),
                    "{result:?}"
                );
            }
        }
    }
}

#[test]
fn qwen_checked_save_failure_preserves_destination_and_staging_cleanup() {
    let mut corpus = Corpus::new();
    for architecture in ["qwen2", "qwen3"] {
        let index = corpus.case_for(architecture);
        let (source, _) = corpus.stage(index);
        let model = load(&source);
        let destination = corpus.directory.0.join(format!("{architecture}-directory"));
        fs::create_dir(&destination).unwrap();
        fs::write(destination.join("sentinel"), b"unchanged").unwrap();
        clear();
        unsafe {
            llama_model_save_to_file(model.0, path_c(&destination).as_ptr());
        }
        assert!(error().contains("regular file"));
        assert_eq!(
            fs::read(destination.join("sentinel")).unwrap(),
            b"unchanged"
        );
        let missing = corpus
            .directory
            .0
            .join(format!("{architecture}-absent/target.gguf"));
        clear();
        unsafe {
            llama_model_save_to_file(model.0, path_c(&missing).as_ptr());
        }
        assert!(error().contains("staging"));
        assert!(!missing.exists());
        assert!(fs::read_dir(&corpus.directory.0).unwrap().all(|entry| {
            !entry
                .unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(".llama-save-")
        }));
        clear();
    }
}
