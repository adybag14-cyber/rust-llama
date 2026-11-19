//! Frozen-header Gemma1 C replay. Native original MSVC/GNU expectations cover
//! physical cache layouts, split-half key shifts, separate Q width and complete
//! state/session continuation. Gemma2 ISWA remains outside native C admission.
use crate::{batch::*, context::*, memory::*, model::*, state::*, vocab::*, *};
use llama_behavior::json::{self, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

const INPUTS: &[u8] = include_bytes!("../../../fixtures/inference/gemma/tiny-inputs.bin");
const DATA: &[u8] = include_bytes!("../../../fixtures/ffi/gemma-context/data.bin");
#[cfg(target_env = "msvc")]
const PROFILE: &str = "msvc";
#[cfg(target_env = "gnu")]
const PROFILE: &str = "gnu";

fn field<'a>(value: &'a Value, name: &str) -> &'a Value {
    value.get(name).unwrap_or_else(|| panic!("missing {name}"))
}
fn array(value: &Value) -> &[Value] {
    value.as_array().unwrap()
}
fn integer(value: &Value) -> i64 {
    value.as_i64().unwrap()
}
fn number(value: &Value, name: &str) -> i64 {
    integer(field(value, name))
}
fn text<'a>(value: &'a Value, name: &str) -> &'a str {
    field(value, name).as_str().unwrap()
}
fn flag(value: &Value, name: &str) -> bool {
    field(value, name).as_bool().unwrap()
}
fn number_or(value: &Value, name: &str, default: i64) -> i64 {
    value.get(name).map_or(default, integer)
}
fn flag_or(value: &Value, name: &str, default: bool) -> bool {
    value
        .get(name)
        .map_or(default, |entry| entry.as_bool().unwrap())
}
fn packed<'a>(value: &Value, data: &'a [u8]) -> &'a [u8] {
    let offset = usize::try_from(number(value, "offset")).unwrap();
    let bytes = usize::try_from(number(value, "bytes")).unwrap();
    &data[offset..offset.checked_add(bytes).unwrap()]
}
fn model_bytes(value: &Value) -> &'static [u8] {
    let input = field(value, "input");
    let offset = number(input, "offset") as usize;
    let bytes = number(input, "bytes") as usize;
    &INPUTS[offset..offset.checked_add(bytes).unwrap()]
}
fn document() -> Value {
    json::parse(include_str!(
        "../../../fixtures/ffi/gemma-context/reference.json"
    ))
    .unwrap()
}
fn state_bytes(context: &ContextOwner) -> Vec<u8> {
    clean();
    let size = unsafe { llama_state_get_size(context.0) };
    let mut bytes = vec![0; size];
    assert_eq!(
        unsafe { llama_state_get_data(context.0, bytes.as_mut_ptr(), size) },
        size
    );
    okay();
    bytes
}
fn matrix_bytes(model: &ModelOwner) -> usize {
    let runtime = unsafe { &*model.0 }
        .data
        .model
        .as_ref()
        .unwrap()
        .runtime_model()
        .unwrap();
    let llama_model_runtime::Model::Gemma(gemma) = runtime.as_ref() else {
        panic!("Gemma model")
    };
    let retained = |matrix: &llama_model_runtime::Matrix| {
        assert_eq!(
            matrix.has_decoded_values(),
            matrix.packed_bytes().is_none(),
            "native execution must keep packed matrix caches unmaterialized"
        );
        matrix.owned_bytes().unwrap()
    };
    let mut bytes = retained(&gemma.weights().token_embedding);
    for layer in 0..gemma.layer_count() {
        for name in [
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_qkv.weight",
            "attn_output.weight",
            "ffn_gate.weight",
            "ffn_up.weight",
            "ffn_down.weight",
        ] {
            if let Some(weight) = gemma.weight(&format!("blk.{layer}.{name}")) {
                bytes += retained(weight);
            }
        }
    }
    bytes
}
fn clean() {
    unsafe {
        llama_rust_clear_error();
    }
}
fn okay() {
    let message = unsafe { CStr::from_ptr(llama_rust_last_error()) };
    assert!(
        message.to_bytes().is_empty(),
        "{}",
        message.to_string_lossy()
    );
}
fn cpath(path: &Path) -> CString {
    CString::new(path.to_str().unwrap()).unwrap()
}

struct Directory(PathBuf);
impl Directory {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "rust-llama-gemma-native-{}-{}",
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
struct ModelOwner(*mut ModelHandle);
impl ModelOwner {
    fn load(path: &Path) -> Self {
        let path = cpath(path);
        let params = LlamaModelParams {
            n_gpu_layers: 0,
            load_mode: 0,
            use_extra_bufts: 0,
            ..LlamaModelParams::default()
        };
        clean();
        let model = unsafe { llama_model_load_from_file(path.as_ptr(), params) };
        okay();
        assert!(!model.is_null());
        Self(model)
    }
}
impl Drop for ModelOwner {
    fn drop(&mut self) {
        unsafe {
            llama_model_free(self.0);
        }
    }
}
struct ContextOwner(*mut ContextHandle);
impl Drop for ContextOwner {
    fn drop(&mut self) {
        unsafe {
            llama_free(self.0);
        }
    }
}

fn check_parameters(params: &LlamaContextParams, expected: &Value) {
    for (key, value) in [
        ("n_ctx", i64::from(params.n_ctx)),
        ("n_batch", i64::from(params.n_batch)),
        ("n_ubatch", i64::from(params.n_ubatch)),
        ("n_seq_max", i64::from(params.n_seq_max)),
        ("threads", i64::from(params.n_threads)),
        ("threads_batch", i64::from(params.n_threads_batch)),
        ("type_k", i64::from(params.type_k)),
        ("type_v", i64::from(params.type_v)),
        ("flash", i64::from(params.flash_attn_type)),
    ] {
        assert_eq!(value, number(expected, key), "parameter {key}");
    }
    assert_eq!(params.kv_unified != 0, flag(expected, "unified"));
    assert_eq!(params.embeddings != 0, flag(expected, "embeddings"));
}
fn parameters(request: &Value, report: &Value) -> LlamaContextParams {
    let mut params = unsafe { llama_context_default_params() };
    check_parameters(&params, field(report, "default_parameters"));
    if !flag_or(request, "literal_defaults", false) {
        let settings = field(request, "params");
        params.n_ctx = number_or(settings, "n_ctx", 1024).try_into().unwrap();
        params.n_batch = number_or(settings, "n_batch", 512).try_into().unwrap();
        params.n_ubatch = number_or(settings, "n_ubatch", 128).try_into().unwrap();
        params.n_seq_max = number_or(settings, "n_seq_max", 4).try_into().unwrap();
        params.n_threads = number_or(settings, "threads", 1).try_into().unwrap();
        params.n_threads_batch = number_or(settings, "threads_batch", 1).try_into().unwrap();
        params.type_k = number_or(settings, "type_k", 1).try_into().unwrap();
        params.type_v = number_or(settings, "type_v", 1).try_into().unwrap();
        params.flash_attn_type = number_or(settings, "flash", 1).try_into().unwrap();
        params.kv_unified = u8::from(flag_or(settings, "unified", true));
        params.embeddings = u8::from(flag_or(settings, "embeddings", false));
        params.offload_kqv = 0;
        params.op_offload = 0;
        params.no_perf = 1;
    }
    check_parameters(&params, field(report, "requested_parameters"));
    params
}

#[derive(Default, Debug)]
struct Counts {
    cases: usize,
    decode_steps: usize,
    logit_words: usize,
    embedding_words: usize,
    binary_files: usize,
    binary_bytes: usize,
    state_bytes: usize,
    state_files: usize,
    snapshot_files: usize,
    session_files: usize,
}
impl Counts {
    fn check(&self, expected: &Value) {
        for (key, actual) in [
            ("cases", self.cases),
            ("decode_steps", self.decode_steps),
            ("logit_words", self.logit_words),
            ("embedding_words", self.embedding_words),
            ("binary_files", self.binary_files),
            ("binary_bytes", self.binary_bytes),
            ("state_bytes", self.state_bytes),
            ("state_files", self.state_files),
            ("snapshot_files", self.snapshot_files),
            ("session_files", self.session_files),
        ] {
            assert_eq!(actual, number(expected, key) as usize, "{key}");
        }
    }
}

fn check_words(pointer: *const f32, expected: &[u8]) {
    assert!(expected.len().is_multiple_of(4));
    if expected.is_empty() {
        return;
    }
    assert!(!pointer.is_null());
    let actual = unsafe { slice::from_raw_parts(pointer, expected.len() / 4) };
    for (index, (actual, word)) in actual.iter().zip(expected.as_chunks::<4>().0).enumerate() {
        assert_eq!(
            actual.to_bits(),
            u32::from_le_bytes(*word),
            "native word {index}"
        );
    }
}

#[allow(clippy::too_many_arguments)] // Explicit immutable fixture and observed counters.
fn decode(
    context: &ContextOwner,
    input: &Value,
    expected: &Value,
    files: &BTreeMap<&str, &[u8]>,
    vocabulary: usize,
    width: usize,
    embeddings: bool,
    counts: &mut Counts,
) {
    let entries = array(field(input, "tokens"));
    let mut output_indices = Vec::new();
    clean();
    unsafe {
        let explicit = input.get("inputs").and_then(Value::as_str) == Some("embeddings");
        let mut batch = llama_batch_init(
            entries.len() as i32,
            if explicit { width as i32 } else { 0 },
            16,
        );
        okay();
        assert!(if explicit {
            !batch.embd.is_null()
        } else {
            !batch.token.is_null()
        });
        batch.n_tokens = entries.len() as i32;
        for (index, token) in entries.iter().enumerate() {
            let seq = array(field(token, "seq"));
            if explicit {
                let values = array(field(token, "embedding"));
                assert_eq!(values.len(), width);
                for (channel, value) in values.iter().enumerate() {
                    *batch.embd.add(index * width + channel) = value.as_f64().unwrap() as f32;
                }
            } else {
                *batch.token.add(index) = number(token, "id") as i32;
            }
            *batch.pos.add(index) = number(token, "pos") as i32;
            *batch.n_seq_id.add(index) = seq.len() as i32;
            for (part, value) in seq.iter().enumerate() {
                *(*batch.seq_id.add(index)).add(part) = integer(value) as i32;
            }
            let requested = flag_or(token, "output", true);
            *batch.logits.add(index) = i8::from(requested);
            if requested || embeddings {
                output_indices.push(index);
            }
        }
        struct Abort {
            calls: usize,
            threshold: usize,
        }
        unsafe extern "C" fn abort(opaque: *mut std::ffi::c_void) -> bool {
            // SAFETY: this test installs the callback only for the live local Abort.
            let state = unsafe { &mut *opaque.cast::<Abort>() };
            state.calls += 1;
            state.calls >= state.threshold
        }
        let mut cancellation = Abort {
            calls: 0,
            threshold: number_or(input, "abort_after", 1) as usize,
        };
        if input.get("abort_after").is_some() {
            llama_set_abort_callback(
                context.0,
                Some(abort),
                (&mut cancellation as *mut Abort).cast(),
            );
        }
        let code = llama_decode(context.0, batch);
        llama_set_abort_callback(context.0, None, ptr::null_mut());
        llama_batch_free(batch);
        if input.get("abort_after").is_some() {
            assert_eq!(cancellation.calls, number(expected, "abort_calls") as usize);
        }
        assert_eq!(code, number(expected, "code") as i32);
        if code == 0 {
            okay();
        }
        assert_eq!(
            output_indices,
            array(field(expected, "output_indices"))
                .iter()
                .map(|value| integer(value) as usize)
                .collect::<Vec<_>>()
        );
        counts.decode_steps += 1;
        if code != 0 {
            assert!(
                !CStr::from_ptr(llama_rust_last_error())
                    .to_bytes()
                    .is_empty()
            );
            clean();
            if let Some(available) = expected.get("retained_logits_available") {
                let retained = llama_get_logits_ith(context.0, -1);
                assert_eq!(!retained.is_null(), available.as_bool().unwrap());
                if !retained.is_null() {
                    let bytes = files[text(expected, "retained_logits_file")];
                    assert_eq!(
                        bytes.len() / 4,
                        number(expected, "retained_logit_words") as usize
                    );
                    check_words(retained, bytes);
                    counts.logit_words += bytes.len() / 4;
                    counts.binary_files += 1;
                    counts.binary_bytes += bytes.len();
                }
                clean();
            }
            return;
        }
        let logits = files[text(expected, "logits_file")];
        assert_eq!(logits.len(), output_indices.len() * vocabulary * 4);
        assert_eq!(logits.len() / 4, number(expected, "logit_words") as usize);
        for (row, &index) in output_indices.iter().enumerate() {
            let expected_row = &logits[row * vocabulary * 4..(row + 1) * vocabulary * 4];
            check_words(llama_get_logits_ith(context.0, index as i32), expected_row);
            // Negative indices alias the native output order after sequence-oriented
            // microbatch execution; the positive original rows are the oracle bytes.
            check_words(
                llama_get_logits_ith(context.0, row as i32 - output_indices.len() as i32),
                expected_row,
            );
        }
        counts.logit_words += logits.len() / 4;
        counts.binary_files += 1;
        counts.binary_bytes += logits.len();
        if embeddings {
            let values = files[text(expected, "embedding_file")];
            assert_eq!(values.len(), output_indices.len() * width * 4);
            assert_eq!(
                values.len() / 4,
                number(expected, "embedding_words") as usize
            );
            for (row, &index) in output_indices.iter().enumerate() {
                let expected_row = &values[row * width * 4..(row + 1) * width * 4];
                check_words(
                    llama_get_embeddings_ith(context.0, index as i32),
                    expected_row,
                );
                check_words(
                    llama_get_embeddings_ith(context.0, row as i32 - output_indices.len() as i32),
                    expected_row,
                );
            }
            counts.embedding_words += values.len() / 4;
            counts.binary_files += 1;
            counts.binary_bytes += values.len();
        }
        okay();
    }
}

fn replay(model: &ModelOwner, case: &Value, expected: &Value, counts: &mut Counts, data: &[u8]) {
    let input = field(case, "request");
    let report = field(expected, "report");
    let mut params = parameters(input, report);
    let files: BTreeMap<_, _> = array(field(expected, "files"))
        .iter()
        .map(|file| (text(file, "name"), packed(file, data)))
        .collect();
    assert_eq!(files.len(), array(field(expected, "files")).len());
    clean();
    let context = ContextOwner(unsafe { llama_init_from_model(model.0, params) });
    assert_eq!(!context.0.is_null(), flag(report, "created"));
    counts.cases += 1;
    if context.0.is_null() {
        return;
    }
    okay();
    let vocabulary = number(report, "vocabulary") as usize;
    let width = number(report, "embedding") as usize;
    unsafe {
        assert_eq!(
            llama_vocab_n_tokens(llama_model_get_vocab(model.0)) as usize,
            vocabulary
        );
        assert_eq!(llama_model_n_embd(model.0) as usize, width);
        let actual = field(report, "actual");
        for (key, value) in [
            ("n_ctx", i64::from(llama_n_ctx(context.0))),
            ("n_ctx_seq", i64::from(llama_n_ctx_seq(context.0))),
            ("n_batch", i64::from(llama_n_batch(context.0))),
            ("n_ubatch", i64::from(llama_n_ubatch(context.0))),
            ("threads", i64::from(llama_n_threads(context.0))),
            ("threads_batch", i64::from(llama_n_threads_batch(context.0))),
        ] {
            assert_eq!(value, number(actual, key), "getter {key}");
        }
    }
    let metadata = field(report, "model");
    unsafe {
        for (key, value) in [
            ("rope_type", i64::from(llama_model_rope_type(model.0))),
            ("n_swa", i64::from(llama_model_n_swa(model.0))),
            ("layers", i64::from(llama_model_n_layer(model.0))),
            ("heads", i64::from(llama_model_n_head(model.0))),
            ("kv_heads", i64::from(llama_model_n_head_kv(model.0))),
            ("size", llama_model_size(model.0) as i64),
            ("parameters", llama_model_n_params(model.0) as i64),
        ] {
            assert_eq!(value, number(metadata, key), "model getter {key}");
        }
        let mut description = [0i8; 256];
        let n = llama_model_desc(model.0, description.as_mut_ptr(), description.len());
        assert_eq!(n as usize, text(metadata, "description").len());
        assert_eq!(
            CStr::from_ptr(description.as_ptr()).to_str().unwrap(),
            text(metadata, "description")
        );
    }
    let directory = Directory::new();
    let mut snapshots = BTreeMap::<&str, Vec<u8>>::new();
    let mut sessions = BTreeMap::<&str, PathBuf>::new();
    let steps = array(field(input, "steps"));
    let outcomes = array(field(report, "steps"));
    assert_eq!(steps.len(), outcomes.len());
    for (step_index, (step, result)) in steps.iter().zip(outcomes).enumerate() {
        let operation = text(step, "op");
        assert_eq!(operation, text(result, "op"));
        let before_error = if operation == "decode" && number(result, "code") != 0 {
            Some(state_bytes(&context))
        } else {
            None
        };
        clean();
        unsafe {
            let memory = llama_get_memory(context.0);
            let begin = number_or(step, "begin", -1) as i32;
            let end = number_or(step, "end", -1) as i32;
            match operation {
                "decode" => decode(
                    &context,
                    step,
                    result,
                    &files,
                    vocabulary,
                    width,
                    params.embeddings != 0,
                    counts,
                ),
                "threads" => {
                    llama_set_n_threads(
                        context.0,
                        number(step, "generation") as i32,
                        number(step, "batch") as i32,
                    );
                    assert_eq!(
                        llama_n_threads(context.0),
                        number(result, "generation") as i32
                    );
                    assert_eq!(
                        llama_n_threads_batch(context.0),
                        number(result, "batch") as i32
                    );
                }
                "embeddings" => {
                    params.embeddings = u8::from(flag(step, "enabled"));
                    llama_set_embeddings(context.0, params.embeddings);
                }
                "remove" => assert_eq!(
                    llama_memory_seq_rm(memory, number(step, "seq") as i32, begin, end),
                    flag(result, "result")
                ),
                "copy" => llama_memory_seq_cp(
                    memory,
                    number(step, "source") as i32,
                    number(step, "destination") as i32,
                    begin,
                    end,
                ),
                "shift" => llama_memory_seq_add(
                    memory,
                    number(step, "seq") as i32,
                    begin,
                    end,
                    number(step, "delta") as i32,
                ),
                "clear" => llama_memory_clear(memory, u8::from(flag_or(step, "data", false))),
                "keep" => llama_memory_seq_keep(memory, number(step, "seq") as i32),
                "divide" => llama_memory_seq_div(
                    memory,
                    number(step, "seq") as i32,
                    begin,
                    end,
                    number(step, "divisor") as i32,
                ),
                "save" => {
                    let sequence = step.get("seq").map(|value| integer(value) as i32);
                    let flags = number_or(step, "flags", 0) as u32;
                    let legacy = flag_or(step, "legacy", false);
                    let size = match sequence {
                        Some(sequence) => llama_state_seq_get_size_ext(context.0, sequence, flags),
                        None if legacy => llama_get_state_size(context.0),
                        None => llama_state_get_size(context.0),
                    };
                    let mut saved = vec![0xa5; size + 16];
                    let written = match sequence {
                        Some(sequence) => llama_state_seq_get_data_ext(
                            context.0,
                            saved.as_mut_ptr(),
                            size,
                            sequence,
                            flags,
                        ),
                        None if legacy => llama_copy_state_data(context.0, saved.as_mut_ptr()),
                        None => llama_state_get_data(context.0, saved.as_mut_ptr(), size),
                    };
                    okay();
                    assert_eq!(written, size);
                    assert_eq!(written, number(result, "written") as usize);
                    assert!(saved[size..].iter().all(|&value| value == 0xa5));
                    saved.truncate(size);
                    assert_eq!(
                        saved,
                        files[text(result, "snapshot_file")],
                        "snapshot step {step_index}"
                    );
                    counts.snapshot_files += 1;
                    counts.binary_files += 1;
                    counts.binary_bytes += size;
                    snapshots.insert(text(step, "label"), saved);
                }
                "restore" => {
                    let saved = &snapshots[text(step, "label")];
                    let consumed = if let Some(sequence) = step.get("seq") {
                        llama_state_seq_set_data_ext(
                            context.0,
                            saved.as_ptr(),
                            saved.len(),
                            integer(sequence) as i32,
                            number_or(step, "flags", 0) as u32,
                        )
                    } else if flag_or(step, "legacy", false) {
                        llama_set_state_data(context.0, saved.as_ptr())
                    } else {
                        llama_state_set_data(context.0, saved.as_ptr(), saved.len())
                    };
                    assert_eq!(
                        consumed,
                        number(result, "consumed") as usize,
                        "restore step {step_index}"
                    );
                }
                "save_session" => {
                    let path = directory.0.join(text(result, "session_file"));
                    let filename = cpath(&path);
                    let tokens: Vec<_> = array(field(step, "tokens"))
                        .iter()
                        .map(|value| integer(value) as i32)
                        .collect();
                    if let Some(sequence) = step.get("seq") {
                        assert_eq!(
                            llama_state_seq_save_file(
                                context.0,
                                filename.as_ptr(),
                                integer(sequence) as i32,
                                tokens.as_ptr(),
                                tokens.len()
                            ),
                            number(result, "result") as usize
                        );
                    } else {
                        let result_ok = if flag_or(step, "legacy", false) {
                            llama_save_session_file(
                                context.0,
                                filename.as_ptr(),
                                tokens.as_ptr(),
                                tokens.len(),
                            )
                        } else {
                            llama_state_save_file(
                                context.0,
                                filename.as_ptr(),
                                tokens.as_ptr(),
                                tokens.len(),
                            )
                        };
                        assert_eq!(result_ok, flag(result, "result"));
                    }
                    okay();
                    let bytes = std::fs::read(&path).unwrap();
                    assert_eq!(bytes.len(), number(result, "session_bytes") as usize);
                    assert_eq!(
                        bytes,
                        files[text(result, "session_file")],
                        "session step {step_index}"
                    );
                    counts.session_files += 1;
                    counts.binary_files += 1;
                    counts.binary_bytes += bytes.len();
                    sessions.insert(text(step, "label"), path);
                }
                "restore_session" => {
                    let filename = cpath(&sessions[text(step, "label")]);
                    let mut tokens = vec![-777; number_or(step, "capacity", 32) as usize];
                    let mut count = 0;
                    if let Some(sequence) = step.get("seq") {
                        assert_eq!(
                            llama_state_seq_load_file(
                                context.0,
                                filename.as_ptr(),
                                integer(sequence) as i32,
                                tokens.as_mut_ptr(),
                                tokens.len(),
                                &mut count
                            ),
                            number(result, "result") as usize
                        );
                    } else {
                        let result_ok = if flag_or(step, "legacy", false) {
                            llama_load_session_file(
                                context.0,
                                filename.as_ptr(),
                                tokens.as_mut_ptr(),
                                tokens.len(),
                                &mut count,
                            )
                        } else {
                            llama_state_load_file(
                                context.0,
                                filename.as_ptr(),
                                tokens.as_mut_ptr(),
                                tokens.len(),
                                &mut count,
                            )
                        };
                        assert_eq!(result_ok, flag(result, "result"));
                    }
                    okay();
                    assert_eq!(count, number(result, "token_count") as usize);
                    assert!(tokens[count..].iter().all(|&token| token == -777));
                    tokens.truncate(count);
                    assert_eq!(
                        tokens,
                        array(field(result, "tokens"))
                            .iter()
                            .map(|value| integer(value) as i32)
                            .collect::<Vec<_>>()
                    );
                }
                other => panic!("unknown original operation {other}"),
            }
            okay();
            let expected_positions = array(field(result, "positions"));
            assert_eq!(expected_positions.len(), params.n_seq_max as usize);
            for (sequence, expected_position) in expected_positions.iter().enumerate() {
                let position = array(expected_position);
                assert_eq!(
                    llama_memory_seq_pos_min(memory, sequence as i32),
                    integer(&position[0]) as i32
                );
                assert_eq!(
                    llama_memory_seq_pos_max(memory, sequence as i32),
                    integer(&position[1]) as i32
                );
            }
            let expected_state = files[text(result, "state_file")];
            assert_eq!(expected_state.len(), number(result, "state_bytes") as usize);
            let length = llama_state_get_size(context.0);
            assert_eq!(length, expected_state.len());
            let mut state = vec![0xa5; length + 16];
            assert_eq!(
                llama_state_get_data(context.0, state.as_mut_ptr(), length),
                length
            );
            okay();
            assert!(state[length..].iter().all(|&byte| byte == 0xa5));
            if let Some(before) = before_error {
                // Error/cancellation admission is checked separately from the
                // supported native corpus. Preserve Rust's atomic rollback;
                // the unchanged original capture records its observed boundary.
                assert_eq!(
                    &state[..length],
                    before,
                    "atomic error at step {step_index}"
                );
            }
            assert_eq!(
                &state[..length],
                expected_state,
                "native state after step {step_index}"
            );
            counts.binary_files += 1;
            counts.binary_bytes += length;
            counts.state_files += 1;
            counts.state_bytes += length;
        }
    }
}

fn loaded_models(document: &Value, directory: &Directory) -> Vec<ModelOwner> {
    array(field(document, "models"))
        .iter()
        .enumerate()
        .map(|(index, model)| {
            let path = directory.0.join(format!("model-{index}.gguf"));
            std::fs::write(&path, model_bytes(model)).unwrap();
            ModelOwner::load(&path)
        })
        .collect()
}

#[test]
fn original_gemma_native_context_batches_shifts_states_and_sessions() {
    let document = document();
    let directory = Directory::new();
    let models = loaded_models(&document, &directory);
    assert_eq!(models.len(), 18);
    let initial: Vec<_> = models.iter().map(matrix_bytes).collect();
    let cases = array(field(&document, "cases"));
    let expected = array(field(field(&document, "profiles"), PROFILE));
    assert_eq!(cases.len(), 75);
    assert_eq!(cases.len(), expected.len());
    let mut counts = Counts::default();
    for (index, (case, expected)) in cases.iter().zip(expected).enumerate() {
        assert_eq!(number(expected, "case") as usize, index);
        if text(case, "scope") != "supported" {
            continue;
        }
        eprintln!("original Gemma native {PROFILE}: {}", text(case, "name"));
        replay(
            &models[number(case, "model") as usize],
            case,
            expected,
            &mut counts,
            DATA,
        );
    }
    counts.check(
        &json::parse(
            r#"{
        "cases":52,"decode_steps":524,"logit_words":458240,"embedding_words":14060,
        "binary_files":2784,"binary_bytes":21871944,"state_bytes":17327064,
        "state_files":1768,"snapshot_files":250,"session_files":123
    }"#,
        )
        .unwrap(),
    );
    assert_eq!(
        models.iter().map(matrix_bytes).collect::<Vec<_>>(),
        initial,
        "native context execution must not materialize packed matrix caches"
    );
}

#[test]
fn original_gemma_native_context_checked_input_and_cancellation() {
    let document = document();
    let directory = Directory::new();
    let models = loaded_models(&document, &directory);
    let cases = array(field(&document, "cases"));
    let expected = array(field(field(&document, "profiles"), PROFILE));
    let mut counts = Counts::default();
    for (case, expected) in cases.iter().zip(expected) {
        if !text(case, "scope").starts_with("checked-") {
            continue;
        }
        eprintln!(
            "Gemma native checked boundary {PROFILE}: {}",
            text(case, "name")
        );
        replay(
            &models[number(case, "model") as usize],
            case,
            expected,
            &mut counts,
            DATA,
        );
    }
    assert_eq!(counts.cases, 3);
    assert_eq!(counts.decode_steps, 9);
    assert_eq!(counts.logit_words, 4096);
}

#[test]
fn gemma_native_context_rejects_gemma2_iswa_and_model_save() {
    let document = document();
    let directory = Directory::new();
    let path = directory.0.join("gemma2.gguf");
    std::fs::write(
        &path,
        model_bytes(field(&document, "gemma2_negative_model")),
    )
    .unwrap();
    let filename = cpath(&path);
    clean();
    let rejected = unsafe {
        llama_model_load_from_file(
            filename.as_ptr(),
            LlamaModelParams {
                n_gpu_layers: 0,
                load_mode: 0,
                use_extra_bufts: 0,
                ..LlamaModelParams::default()
            },
        )
    };
    assert!(rejected.is_null());
    let message = unsafe { CStr::from_ptr(llama_rust_last_error()) }.to_string_lossy();
    assert!(
        message.contains("unsupported C ABI model architecture: gemma2"),
        "{message}"
    );
    clean();
    let loaded = llama_inference::Model::load_compact_gemma(
        &path,
        &llama_inference::LoadOptions {
            context_length: 64,
            ..llama_inference::LoadOptions::default()
        },
        16 * 1024 * 1024,
    )
    .unwrap();
    let result = llama_model_runtime::NativeContext::new(
        loaded.runtime_model().unwrap(),
        llama_model_runtime::NativeContextOptions {
            context_tokens: 512,
            maximum_sequences: 4,
            microbatch_tokens: 8,
            maximum_batch_tokens: 64,
            unified: true,
        },
    );
    assert!(
        matches!(result, Err(llama_model_runtime::Error::Unsupported(ref message)) if message.contains("ISWA"))
    );
    let path = directory.0.join("gemma.gguf");
    std::fs::write(&path, model_bytes(&array(field(&document, "models"))[0])).unwrap();
    let model = ModelOwner::load(&path);
    let output = directory.0.join("unsupported-save.gguf");
    let output_name = cpath(&output);
    unsafe { crate::model_save::llama_model_save_to_file(model.0, output_name.as_ptr()) };
    let message = unsafe { CStr::from_ptr(llama_rust_last_error()) }.to_string_lossy();
    assert!(
        message.contains("model saver currently supports"),
        "{message}"
    );
    assert!(!output.exists());
    clean();
}

#[test]
fn original_gemma_native_context_keeps_nonflash_multiworker_explicitly_unsupported() {
    let document = document();
    let directory = Directory::new();
    let models = loaded_models(&document, &directory);
    let cases = array(field(&document, "cases"));
    let expected = array(field(field(&document, "profiles"), PROFILE));
    let mut checked = 0;
    for (case, expected) in cases.iter().zip(expected) {
        if text(case, "scope") != "unsupported-nonflash-multiple-workers" {
            continue;
        }
        let report = field(expected, "report");
        assert!(
            flag(report, "created"),
            "original accepts this wider domain"
        );
        let params = parameters(field(case, "request"), report);
        clean();
        let context =
            unsafe { llama_init_from_model(models[number(case, "model") as usize].0, params) };
        assert!(context.is_null());
        let message = unsafe { CStr::from_ptr(llama_rust_last_error()) }.to_string_lossy();
        assert!(message.contains(text(case, "required_error")), "{message}");
        clean();
        checked += 1;
    }
    assert_eq!(checked, 20);
}

#[test]
#[ignore = "requires pinned public Gemma-2B Q4_K_M via LLAMA_TEST_GEMMA_MODEL"]
fn pretrained_gemma_2b_native_c_state_and_batch_replay() {
    use llama_conformance::digest::hash_reader;
    use std::fs::File;
    use std::time::Instant;

    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/ffi/gemma-context");
    let reference_bytes = std::fs::read(fixture.join("pretrained-reference.json")).unwrap();
    let (_, reference_hash) = hash_reader(std::io::Cursor::new(&reference_bytes)).unwrap();
    assert_eq!(
        reference_hash,
        "48602884c4c5de76f003d66d45c4652e86f39b4754b037b9b2f5092afc648983"
    );
    let record = json::parse(std::str::from_utf8(&reference_bytes).unwrap()).unwrap();
    let data = std::fs::read(fixture.join("pretrained-data.bin")).unwrap();
    let (_, data_hash) = hash_reader(std::io::Cursor::new(&data)).unwrap();
    assert_eq!(
        data_hash,
        "b9ccec0320f2483bb61ce68481d3a0637535e103e837b5359f63eecb508f842b"
    );
    assert_eq!(data.len(), number(field(&record, "data"), "bytes") as usize);

    let path = PathBuf::from(
        std::env::var_os("LLAMA_TEST_GEMMA_MODEL").expect("set LLAMA_TEST_GEMMA_MODEL"),
    );
    let hashing = Instant::now();
    let (bytes, hash) = hash_reader(File::open(&path).unwrap()).unwrap();
    assert_eq!(bytes, 1_630_263_104);
    assert_eq!(
        hash,
        "d0303d2fb2399cba8a60ed5adf60e65c8380b4131eee3916e2f99e8db762baf8"
    );
    eprintln!(
        "gemma-c-pretrained-input: sha256={hash} bytes={bytes} hash_seconds={:.3}",
        hashing.elapsed().as_secs_f64()
    );
    let loading = Instant::now();
    let model = ModelOwner::load(&path);
    let retained = matrix_bytes(&model);
    assert_eq!(retained, 1_623_920_640);
    assert!(retained <= 2 * 1024 * 1024 * 1024);
    let logical = unsafe { &*model.0 }
        .data
        .model
        .as_ref()
        .unwrap()
        .decoded_weight_bytes();
    assert_eq!(logical, 10_024_689_664);
    eprintln!(
        "gemma-c-pretrained-load: load_seconds={:.3} retained_matrix_bytes={retained} logical_decoded_weight_bytes={logical}",
        loading.elapsed().as_secs_f64()
    );

    let mut counts = Counts::default();
    replay(
        &model,
        field(&record, "case"),
        field(field(&record, "profiles"), PROFILE),
        &mut counts,
        &data,
    );
    counts.check(field(field(&record, "counts"), PROFILE));
    assert_eq!(counts.logit_words, 3_328_000);
    assert_eq!(counts.embedding_words, 8_192);
    assert_eq!(counts.state_files, 26);
    assert_eq!(matrix_bytes(&model), retained);
    eprintln!(
        "gemma-c-pretrained-match: profile={PROFILE} {counts:?}; exact F32 words and complete native bytes"
    );
}

/// Reuse the unchanged frozen-header state/session checker for dense families.
/// Each caller supplies independently captured bytes and a verified input path.
pub(super) fn replay_dense_reference(
    path: &Path,
    case: &Value,
    expected: &Value,
    data: &[u8],
) -> BTreeMap<&'static str, usize> {
    let model = ModelOwner::load(path);
    let mut counts = Counts::default();
    replay(&model, case, expected, &mut counts, data);
    BTreeMap::from([
        ("cases", counts.cases),
        ("decode_steps", counts.decode_steps),
        ("logit_words", counts.logit_words),
        ("embedding_words", counts.embedding_words),
        ("binary_files", counts.binary_files),
        ("binary_bytes", counts.binary_bytes),
        ("state_bytes", counts.state_bytes),
        ("state_files", counts.state_files),
        ("snapshot_files", counts.snapshot_files),
        ("session_files", counts.session_files),
    ])
}

pub(super) fn reject_dense_reference(path: &Path, case: &Value, expected: &Value) {
    let report = field(expected, "report");
    assert!(flag(report, "created"), "original accepts the wider domain");
    let model = ModelOwner::load(path);
    let params = parameters(field(case, "request"), report);
    clean();
    let context = unsafe { llama_init_from_model(model.0, params) };
    assert!(context.is_null());
    let message = unsafe { CStr::from_ptr(llama_rust_last_error()) }.to_string_lossy();
    assert!(message.contains(text(case, "required_error")), "{message}");
    clean();
}
