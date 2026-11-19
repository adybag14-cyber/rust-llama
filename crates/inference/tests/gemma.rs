//! Independent frozen Gemma graph and tokenizer captures.
//! All expected model and numeric bytes were captured through original C/C++
//! before this Rust comparison; provenance retains both compiler profiles.
#[path = "support/native_profile.rs"]
mod native_profile;
use llama_behavior::json::{self, Value};
use llama_conformance::digest::sha256;
use llama_gguf::GgufSet;
use llama_inference::{Error, FinishReason, GenerationOptions, LoadOptions, Model};
use llama_model_runtime::{BatchToken, Context, ContextOptions};
use native_profile::source_profile;
use std::{
    fs,
    path::{Component, Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

fn field<'a>(value: &'a Value, key: &str) -> &'a Value {
    value
        .get(key)
        .unwrap_or_else(|| panic!("missing fixture field {key}"))
}
fn array(value: &Value) -> &[Value] {
    value.as_array().expect("fixture array")
}
fn number(value: &Value) -> usize {
    usize::try_from(value.as_u64().expect("fixture integer")).unwrap()
}
fn string(value: &Value) -> &str {
    value.as_str().expect("fixture string")
}
fn boolean(value: &Value) -> bool {
    value.as_bool().expect("fixture boolean")
}
fn ids(value: &Value) -> Vec<i32> {
    array(value)
        .iter()
        .map(|v| i32::try_from(v.as_i64().unwrap()).unwrap())
        .collect()
}
fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/inference/gemma")
        .join(name)
}
fn pinned(name: &str, digest: &str) -> Vec<u8> {
    let bytes = fs::read(fixture(name)).unwrap();
    assert_eq!(sha256(&bytes), digest, "{name}");
    bytes
}
fn document(name: &str, digest: &str) -> Value {
    json::parse(std::str::from_utf8(&pinned(name, digest)).unwrap()).unwrap()
}
fn decode_hex(text: &str) -> Vec<u8> {
    assert!(text.len().is_multiple_of(2));
    text.as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
        .collect()
}
fn values(reference: &Value) -> Vec<u8> {
    let data = field(reference, "float_data");
    let bytes = pinned(string(field(data, "path")), string(field(data, "sha256")));
    assert_eq!(bytes.len(), number(field(data, "bytes")));
    bytes
}

struct Corpus {
    root: PathBuf,
    document: Value,
}
impl Corpus {
    fn new() -> Self {
        Self::from_fixture(
            "tiny-models.json",
            "1c5b5d649056b9b37bcf7238bb03bf30bd648eb9550a199f49a3f80691edec0a",
            "tiny-inputs.bin",
            "ad4a1d46813d425c8bf6675f155739e9ee1cb7367b75ce8ad9a4b553b2587b40",
        )
    }
    fn from_fixture(
        document_name: &str,
        document_hash: &str,
        input_name: &str,
        input_hash: &str,
    ) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let document = document(document_name, document_hash);
        let data = pinned(input_name, input_hash);
        let root = std::env::temp_dir().join(format!(
            "rust-llama-gemma-{}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        for record in array(field(&document, "files")) {
            let relative = Path::new(string(field(record, "path")));
            assert!(
                relative
                    .components()
                    .all(|c| matches!(c, Component::Normal(_)))
            );
            let start = number(field(record, "offset"));
            let end = start.checked_add(number(field(record, "bytes"))).unwrap();
            let bytes = &data[start..end];
            assert_eq!(sha256(bytes), string(field(record, "sha256")));
            let path = root.join(relative);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, bytes).unwrap();
        }
        Self { root, document }
    }
    fn cases(&self) -> &[Value] {
        array(field(&self.document, "cases"))
    }
    fn case(&self, name: &str) -> &Value {
        self.cases()
            .iter()
            .find(|c| string(field(c, "name")) == name)
            .unwrap()
    }
    fn paths(&self, case: &Value) -> Vec<PathBuf> {
        array(field(case, "paths"))
            .iter()
            .map(|p| self.root.join(string(p)))
            .collect()
    }
    fn load(&self, case: &Value) -> llama_inference::Result<Model> {
        let paths = self.paths(case);
        let options = LoadOptions {
            context_length: case.get("n_ctx").map_or(64, number),
            ..LoadOptions::default()
        };
        if boolean(field(case, "explicit")) {
            Model::load_from_splits_with_options(&paths, &options)
        } else {
            Model::load_with_options(&paths[0], &options)
        }
    }
}
impl Drop for Corpus {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

#[derive(Default)]
struct Metrics {
    floats: usize,
    bitwise: usize,
    greedy: usize,
    rows: usize,
    maximum: f64,
    fraction: f64,
}
fn compare_row(row: &[f32], data: &[u8], offset: usize, label: &str, metrics: &mut Metrics) {
    let raw = &data[offset..offset.checked_add(row.len() * 4).unwrap()];
    for (index, (&actual, expected)) in row.iter().zip(raw.as_chunks::<4>().0).enumerate() {
        let expected = f32::from_le_bytes(*expected);
        let difference = (f64::from(actual) - f64::from(expected)).abs();
        let budget = 2e-4 + 2e-5 * f64::from(expected).abs();
        assert!(
            actual.is_finite() && expected.is_finite() && difference <= budget,
            "{label} col={index}: actual={actual:.9e} expected={expected:.9e} difference={difference:.9e} budget={budget:.9e}"
        );
        if cfg!(all(
            target_arch = "x86_64",
            any(
                all(target_os = "windows", target_env = "msvc"),
                all(target_os = "linux", target_env = "gnu")
            )
        )) {
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "{label} col={index}: measured native profile must match exactly"
            );
        }
        metrics.floats += 1;
        metrics.bitwise += usize::from(actual.to_bits() == expected.to_bits());
        metrics.maximum = metrics.maximum.max(difference);
        metrics.fraction = metrics.fraction.max(difference / budget);
    }
    metrics.rows += 1;
}
fn check_model(model: &Model, reference: &Value, data: &[u8], label: &str, metrics: &mut Metrics) {
    assert!(model.supports_generation());
    assert!(!model.supports_embeddings());
    assert_eq!(
        model.runtime_model().unwrap().architecture().name,
        if label.starts_with("gemma2-") {
            "gemma2"
        } else {
            "gemma"
        }
    );
    assert_eq!(model.vocabulary_size(), number(field(reference, "n_vocab")));
    for case in array(field(reference, "cases")) {
        let tokens = ids(field(case, "tokens"));
        let prompt = string(field(case, "prompt"));
        assert_eq!(
            model
                .tokenizer()
                .tokenize(
                    prompt,
                    boolean(field(case, "add_special")),
                    boolean(field(case, "parse_special"))
                )
                .unwrap(),
            tokens,
            "{label}"
        );
        for (index, &id) in tokens.iter().enumerate() {
            for (special, name) in [(false, "pieces_hex"), (true, "pieces_special_hex")] {
                assert_eq!(
                    model.tokenizer().token_piece(id, special).unwrap(),
                    decode_hex(string(&array(field(case, name))[index])),
                    "{label} token {id}"
                );
            }
        }
        assert_eq!(
            model
                .tokenizer()
                .detokenize_bytes(
                    &tokens,
                    boolean(field(reference, "detokenize_remove_special")),
                    boolean(field(reference, "detokenize_unparse_special"))
                )
                .unwrap(),
            decode_hex(string(field(case, "detokenized_hex"))),
            "{label}"
        );
        let greedy = ids(field(case, "greedy_tokens"));
        assert!(!greedy.is_empty());
        let mut sequence = tokens.clone();
        sequence.extend_from_slice(&greedy[..greedy.len() - 1]);
        let mut context = Context::new(
            model.runtime_model().unwrap().clone(),
            ContextOptions::default(),
        )
        .unwrap();
        let outputs = context
            .decode_batch(
                &sequence
                    .iter()
                    .enumerate()
                    .map(|(position, &token)| {
                        BatchToken::token(0, position, u32::try_from(token).unwrap())
                    })
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let actual: Vec<_> = outputs
            .iter()
            .map(|output| output.logits.as_ref().unwrap())
            .collect();
        let embedding_rows = array(field(case, "prompt_embedding_rows"));
        assert_eq!(embedding_rows.len(), tokens.len());
        for (output, offset) in outputs.iter().zip(embedding_rows) {
            compare_row(
                output.embedding.as_ref().unwrap(),
                data,
                number(offset),
                &format!("{label} prompt embedding"),
                metrics,
            );
        }
        let prompt_rows = array(field(case, "prompt_rows"));
        let greedy_rows = array(field(case, "greedy_rows"));
        assert_eq!(prompt_rows.len(), tokens.len());
        assert_eq!(greedy_rows.len(), greedy.len());
        assert_eq!(number(prompt_rows.last().unwrap()), number(&greedy_rows[0]));
        let expected_rows = prompt_rows.iter().chain(greedy_rows.iter().skip(1));
        assert_eq!(actual.len(), prompt_rows.len() + greedy_rows.len() - 1);
        for (row, offset) in actual.iter().zip(expected_rows) {
            compare_row(row, data, number(offset), label, metrics);
        }
        for (step, &expected) in greedy.iter().enumerate() {
            let row = &actual[tokens.len() - 1 + step];
            let mut best = 0;
            for i in 1..row.len() {
                if row[i] > row[best] {
                    best = i;
                }
            }
            assert_eq!(best as i32, expected, "{label} greedy {step}");
            assert_eq!(
                model.tokenizer().token_piece(expected, false).unwrap(),
                decode_hex(string(&array(field(case, "greedy_pieces_hex"))[step]))
            );
            metrics.greedy += 1;
        }
        let generated = decode_hex(string(field(case, "generated_hex")));
        // Raw byte comparisons above remain exact for any piece; this string API
        // deliberately uses its documented replacement semantics for invalid UTF-8.
        let mut emitted = String::new();
        let stats = model
            .generate(
                prompt,
                &GenerationOptions {
                    max_tokens: number(field(reference, "max_tokens")),
                    ..GenerationOptions::default()
                },
                &|| false,
                &mut |piece| {
                    emitted.push_str(piece);
                    true
                },
            )
            .unwrap();
        assert_eq!(
            emitted,
            String::from_utf8_lossy(&generated),
            "{label} emitted"
        );
        assert_eq!(stats.prompt_tokens, tokens.len());
        assert_eq!(stats.completion_tokens, greedy.len());
        assert_eq!(
            stats.finish_reason,
            if boolean(field(case, "finished_eog")) {
                FinishReason::Eos
            } else {
                FinishReason::Length
            }
        );
    }
    for case in array(field(reference, "embedding_cases")) {
        let mut context = Context::new(
            model.runtime_model().unwrap().clone(),
            ContextOptions::default(),
        )
        .unwrap();
        let inputs: Vec<_> = array(field(case, "input"))
            .iter()
            .enumerate()
            .map(|(position, row)| BatchToken {
                sequence: 0,
                position,
                input: llama_model_runtime::Input::Embedding(
                    array(row)
                        .iter()
                        .map(|v| v.as_f64().unwrap() as f32)
                        .collect(),
                ),
                output: llama_model_runtime::OutputSelection::Both,
            })
            .collect();
        let actual = context.decode_batch(&inputs).unwrap();
        let logit_rows = array(field(case, "logit_rows"));
        let embedding_rows = array(field(case, "embedding_rows"));
        assert_eq!(actual.len(), logit_rows.len());
        assert_eq!(actual.len(), embedding_rows.len());
        for ((output, logits), embedding) in actual.iter().zip(logit_rows).zip(embedding_rows) {
            compare_row(
                output.logits.as_ref().unwrap(),
                data,
                number(logits),
                &format!("{label} explicit embedding logits"),
                metrics,
            );
            compare_row(
                output.embedding.as_ref().unwrap(),
                data,
                number(embedding),
                &format!("{label} explicit embedding output"),
                metrics,
            );
        }
    }
}
fn print_metrics(label: &str, metrics: &Metrics) {
    eprintln!(
        "gemma-native: {label} host={} rows={} floats={} bitwise_equal={} greedy_ids={} maximum_absolute={:.9e} maximum_budget_fraction={:.9e}",
        source_profile("msvc", "gnu"),
        metrics.rows,
        metrics.floats,
        metrics.bitwise,
        metrics.greedy,
        metrics.maximum,
        metrics.fraction
    );
}

#[test]
fn original_gemma_graphs_swa_softcaps_storage_gqa_biases_and_embeddings() {
    let corpus = Corpus::new();
    let reference = document(
        source_profile("tiny-msvc-reference.json", "tiny-gnu-reference.json"),
        source_profile(
            "7bd964b8e482bb5500328674df77912e501750e79e6c2d821a9fccae462a435a",
            "2104f5986d7222377cc8cb2c580cbf0b623928aa6e633eda1b61cdacab39a56f",
        ),
    );
    let values = values(&reference);
    assert_eq!(corpus.cases().len(), 79);
    let mut counts = [0usize; 3];
    let mut metrics = Metrics::default();
    for case in corpus.cases() {
        let name = string(field(case, "name"));
        let native = array(field(&reference, "cases"))
            .iter()
            .find(|c| string(field(c, "name")) == name)
            .unwrap();
        let result = corpus.load(case);
        match string(field(case, "rust_scope")) {
            "supported" => {
                assert_eq!(field(native, "exit_code").as_i64(), Some(0));
                check_model(
                    &result.unwrap_or_else(|e| panic!("{name}: {e}")),
                    field(native, "reference"),
                    &values,
                    name,
                    &mut metrics,
                );
                counts[0] += 1;
            }
            "unsupported" => {
                assert!(
                    matches!(result, Err(Error::Unsupported(_))),
                    "{name}: {result:?}"
                );
                counts[1] += 1;
            }
            "invalid" => {
                assert!(
                    matches!(result, Err(Error::Invalid(_))),
                    "{name}: {result:?}"
                );
                assert_ne!(field(native, "exit_code").as_i64(), Some(0));
                counts[2] += 1;
            }
            other => panic!("unexpected scope {other}"),
        }
    }
    assert_eq!(counts, [57, 13, 9]);
    print_metrics(
        "57 executable tiny variants / 22 checked boundaries",
        &metrics,
    );
}

#[test]
fn gemma_weight_budget_context_and_token_boundaries() {
    let corpus = Corpus::new();
    for architecture in ["gemma", "gemma2"] {
        let path = corpus
            .paths(corpus.case(&format!("{architecture}-f32")))
            .remove(0);
        let set = GgufSet::open(&path).unwrap();
        let decoded = usize::try_from(set.tensor_elements()).unwrap() * 4;
        assert!(matches!(Model::load_from_gguf(set,&LoadOptions{
        max_decoded_weight_bytes:decoded-1,context_length:64,
    }),Err(Error::Invalid(message)) if message.contains("decoded model requires")));
        let options = LoadOptions {
            max_decoded_weight_bytes: decoded,
            context_length: 2,
        };
        let model = Model::load_with_options(&path, &options).unwrap();
        assert_eq!(model.context_length(), 2);
        assert_eq!(model.decoded_weight_bytes(), decoded);
        assert!(matches!(
            model.logits_for_tokens(&[1, 2, 3]),
            Err(Error::Invalid(_))
        ));
        for id in [-1, 512] {
            assert!(matches!(
                model.logits_for_tokens(&[id]),
                Err(Error::Invalid(_))
            ));
        }
        assert!(matches!(
            model.embed("hello", None, &|| false),
            Err(Error::Unsupported(_))
        ));
        let whole = Model::load_with_options(
            &path,
            &LoadOptions {
                context_length: 1024,
                ..options
            },
        )
        .unwrap();
        assert_eq!(whole.context_length(), 128);
        assert_eq!(
            model.logits_for_tokens(&[1, 2]).unwrap(),
            whole.logits_for_tokens(&[1, 2]).unwrap()
        );
    }
}

#[test]
fn gemma_context_checkpoint_cancellation_and_embedding_input() {
    let corpus = Corpus::new();
    for architecture in ["gemma", "gemma2"] {
        let model = corpus
            .load(corpus.case(&format!("{architecture}-grouped-query")))
            .unwrap();
        let runtime = model.runtime_model().unwrap();
        let native = llama_model_runtime::NativeContext::new(
            runtime.clone(),
            llama_model_runtime::NativeContextOptions {
                context_tokens: 64,
                maximum_sequences: 1,
                microbatch_tokens: 1,
                maximum_batch_tokens: 64,
                unified: true,
            },
        );
        if architecture == "gemma" {
            drop(native.expect("Gemma1 now supports the native physical cache"));
        } else {
            assert!(matches!(
                native,
                Err(llama_model_runtime::Error::Unsupported(message)) if message.contains("ISWA")
            ));
        }
        let mut context = Context::new(
            runtime.clone(),
            ContextOptions {
                microbatch_tokens: 1,
                ..Default::default()
            },
        )
        .unwrap();
        let first = context
            .decode_batch(&[BatchToken::token(0, 0, 1), BatchToken::token(0, 1, 2)])
            .unwrap();
        let state = context.save_state().unwrap();
        let reserved = context.reserved_state_bytes();
        let checkpoint = context.checkpoint().unwrap();
        context.fork_sequence(0, 8).unwrap();
        let fork = context
            .decode_batch(&[BatchToken::token(0, 2, 3), BatchToken::token(8, 2, 3)])
            .unwrap();
        assert_eq!(fork[0].logits, fork[1].logits);
        context.truncate_sequence(0, 1).unwrap();
        assert_eq!(
            context.decode_batch(&[BatchToken::token(0, 1, 2)]).unwrap()[0].logits,
            first[1].logits
        );
        context.restore_checkpoint(&checkpoint).unwrap();
        assert_eq!(context.save_state().unwrap(), state);
        drop(checkpoint);
        let mut cancelled = 0;
        for stop in 1..64 {
            let mut ctx = Context::new(runtime.clone(), ContextOptions::default()).unwrap();
            ctx.restore_state(&state).unwrap();
            let mut seen = 0;
            let result = ctx.decode_batch_with_cancel(
                &[BatchToken::token(0, 2, 3), BatchToken::token(7, 0, 4)],
                || {
                    seen += 1;
                    seen == stop
                },
            );
            match result {
                Err(llama_model_runtime::Error::Cancelled) => {
                    cancelled += 1;
                    assert_eq!(ctx.save_state().unwrap(), state);
                    assert_eq!(ctx.reserved_state_bytes(), reserved);
                }
                Ok(_) => break,
                other => panic!("{other:?}"),
            }
        }
        assert!(cancelled >= 8);
        let token_embedding = match runtime.as_ref() {
            llama_model_runtime::Model::Gemma(native) => &native.weights().token_embedding,
            _ => panic!("unexpected runtime"),
        };
        let inputs: [u32; 3] = [1, 2, 3];
        let mut tokens = Context::new(runtime.clone(), ContextOptions::default()).unwrap();
        let expected = tokens
            .decode_batch(
                &inputs
                    .iter()
                    .enumerate()
                    .map(|(p, &t)| BatchToken::token(0, p, t))
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let mut embeddings = Context::new(runtime.clone(), ContextOptions::default()).unwrap();
        let actual = embeddings
            .decode_batch(
                &inputs
                    .iter()
                    .enumerate()
                    .map(|(position, &t)| BatchToken {
                        sequence: 0,
                        position,
                        input: llama_model_runtime::Input::Embedding(
                            token_embedding.row(t as usize).unwrap().to_vec(),
                        ),
                        output: llama_model_runtime::OutputSelection::Logits,
                    })
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        for (actual, expected) in actual.iter().zip(expected) {
            assert_eq!(actual.logits, expected.logits);
        }
    }
}

#[test]
fn gemma_config_identity_and_failures_do_not_mutate_context() {
    use llama_model_runtime::{GemmaModel, Model as Runtime};
    use std::sync::Arc;
    let corpus = Corpus::new();
    for architecture in ["gemma", "gemma2"] {
        let model = corpus
            .load(corpus.case(&format!("{architecture}-grouped-query")))
            .unwrap();
        let runtime = model.runtime_model().unwrap();
        let Runtime::Gemma(native) = runtime.as_ref() else {
            unreachable!()
        };
        let mut context = Context::new(runtime.clone(), ContextOptions::default()).unwrap();
        context.decode_batch(&[BatchToken::token(0, 0, 1)]).unwrap();
        let saved = context.save_state().unwrap();
        let mut config = native.config().clone();
        if let Some(g2) = &mut config.second_generation {
            g2.sliding_window = 3;
            g2.attention_soft_cap = 7.0;
        } else {
            config.rope_base = 123.0;
        }
        let changed = Runtime::Gemma(GemmaModel::new(config, native.weights().clone()).unwrap());
        assert_ne!(changed.fingerprint(), runtime.fingerprint());
        let mut changed = Context::new(Arc::new(changed), ContextOptions::default()).unwrap();
        assert!(matches!(
            changed.restore_state(&saved),
            Err(llama_model_runtime::Error::InvalidState(_))
        ));
        let mut weights = native.weights().clone();
        weights.layers[0].attention_norm.fill(f32::MAX);
        let broken = Runtime::Gemma(GemmaModel::new(native.config().clone(), weights).unwrap());
        let mut broken = Context::new(Arc::new(broken), ContextOptions::default()).unwrap();
        let before = broken.save_state().unwrap();
        let reserved = broken.reserved_state_bytes();
        assert!(matches!(
            broken.decode_batch(&[BatchToken::token(0, 0, 1), BatchToken::token(9, 0, 2)]),
            Err(llama_model_runtime::Error::NonFinite(_))
        ));
        assert_eq!(broken.save_state().unwrap(), before);
        assert_eq!(broken.reserved_state_bytes(), reserved);
    }
}

#[test]
fn gemma_swa_and_physical_padding_after_position_256_match_original() {
    let corpus = Corpus::from_fixture(
        "padding-models.json",
        "6e7c6c3afbc793f1f650077e6e9400a664c0e3b05f996461a291876f5871e728",
        "padding-inputs.bin",
        "c43087ab5a4d71383d13ff14d1027ea7c8d0f380cd786196f94b88d267673942",
    );
    let reference = document(
        source_profile("padding-msvc-reference.json", "padding-gnu-reference.json"),
        source_profile(
            "35828ef8dcbe86112be5773f8dade83ea900a0656fdbef640d7b7c8506174fe9",
            "e5263ed4e47548171fd293afe12990636db42f0573b70beb138bd02b5e238782",
        ),
    );
    let data = values(&reference);
    assert_eq!(corpus.cases().len(), 3);
    let mut metrics = Metrics::default();
    for case in corpus.cases() {
        let name = string(field(case, "name"));
        let native = array(field(&reference, "cases"))
            .iter()
            .find(|c| string(field(c, "name")) == name)
            .unwrap();
        check_model(
            &corpus.load(case).unwrap(),
            field(native, "reference"),
            &data,
            name,
            &mut metrics,
        );
    }
    print_metrics("positions through 259, sliding windows 3 and 257", &metrics);
}

fn runtime_gemma_matrices(
    native: &llama_model_runtime::GemmaModel,
) -> Vec<&llama_model_runtime::Matrix> {
    use llama_model_runtime::GemmaQkv;
    let weights = native.weights();
    let mut matrices = vec![&weights.token_embedding];
    for layer in &weights.layers {
        match &layer.qkv {
            GemmaQkv::Separate {
                query, key, value, ..
            } => matrices.extend([query, key, value]),
            GemmaQkv::Fused { projection, .. } => matrices.push(projection),
        }
        matrices.extend([&layer.attention_output, &layer.gate, &layer.up, &layer.down]);
    }
    matrices
}

#[test]
fn gemma_compact_weights_preserve_frozen_outputs_fingerprints_and_cross_storage_state() {
    let corpus = Corpus::new();
    let reference = document(
        source_profile("tiny-msvc-reference.json", "tiny-gnu-reference.json"),
        source_profile(
            "7bd964b8e482bb5500328674df77912e501750e79e6c2d821a9fccae462a435a",
            "2104f5986d7222377cc8cb2c580cbf0b623928aa6e633eda1b61cdacab39a56f",
        ),
    );
    let data = values(&reference);
    let mut metrics = Metrics::default();
    let mut accepted = 0;
    for case in corpus.cases() {
        if string(field(case, "rust_scope")) != "supported" {
            continue;
        }
        let name = string(field(case, "name"));
        let native = array(field(&reference, "cases"))
            .iter()
            .find(|c| string(field(c, "name")) == name)
            .unwrap();
        let paths = corpus.paths(case);
        let files = if boolean(field(case, "explicit")) {
            GgufSet::open_splits(&paths).unwrap()
        } else {
            GgufSet::open(&paths[0]).unwrap()
        };
        let compact = Model::load_compact_gemma_from_gguf(
            files,
            &LoadOptions {
                context_length: 64,
                ..Default::default()
            },
            64 * 1024 * 1024,
        )
        .unwrap();
        let eager = corpus.load(case).unwrap();
        let compact_runtime = compact.runtime_model().unwrap();
        let eager_runtime = eager.runtime_model().unwrap();
        assert_eq!(
            compact_runtime.fingerprint(),
            eager_runtime.fingerprint(),
            "{name}"
        );
        let llama_model_runtime::Model::Gemma(compact_native) = compact_runtime.as_ref() else {
            unreachable!()
        };
        let llama_model_runtime::Model::Gemma(eager_native) = eager_runtime.as_ref() else {
            unreachable!()
        };
        let compact_weights = runtime_gemma_matrices(compact_native);
        let eager_weights = runtime_gemma_matrices(eager_native);
        assert_eq!(compact_weights.len(), eager_weights.len());
        let before: usize = compact_weights
            .iter()
            .map(|m| m.owned_bytes().unwrap())
            .sum();
        let eager_bytes: usize = eager_weights.iter().map(|m| m.owned_bytes().unwrap()).sum();
        assert!(before <= eager_bytes, "{name}");
        for (compact, eager) in compact_weights.iter().zip(eager_weights) {
            assert_eq!(*compact, eager, "{name}");
            assert_eq!(
                compact.has_decoded_values(),
                compact.packed_bytes().is_none(),
                "{name}"
            );
        }
        let mut eager_context =
            Context::new(eager_runtime.clone(), ContextOptions::default()).unwrap();
        eager_context
            .decode_batch(&[BatchToken::token(0, 0, 1), BatchToken::token(0, 1, 2)])
            .unwrap();
        let state = eager_context.save_state().unwrap();
        let mut compact_context =
            Context::new(compact_runtime.clone(), ContextOptions::default()).unwrap();
        compact_context.restore_state(&state).unwrap();
        assert_eq!(
            compact_context
                .decode_batch(&[BatchToken::token(0, 2, 3)])
                .unwrap(),
            eager_context
                .decode_batch(&[BatchToken::token(0, 2, 3)])
                .unwrap(),
            "{name}",
        );
        check_model(
            &compact,
            field(native, "reference"),
            &data,
            name,
            &mut metrics,
        );
        assert_eq!(
            compact_weights
                .iter()
                .map(|m| m.owned_bytes().unwrap())
                .sum::<usize>(),
            before,
            "{name}"
        );
        assert!(
            compact_weights
                .iter()
                .all(|m| m.has_decoded_values() == m.packed_bytes().is_none()),
            "{name}"
        );
        accepted += 1;
    }
    assert_eq!(accepted, 57);
    print_metrics(
        "57 compact variants, native rows and eager state identity",
        &metrics,
    );
}

#[test]
fn gemma_compact_initial_and_decoded_weight_limits_are_independent() {
    let corpus = Corpus::new();
    for name in ["gemma-q4-k", "gemma2-q4-k"] {
        let path = corpus.paths(corpus.case(name)).remove(0);
        let files = GgufSet::open(&path).unwrap();
        let packed: usize = files
            .tensors()
            .iter()
            .map(|t| usize::try_from(t.byte_len).unwrap())
            .sum();
        let decoded = usize::try_from(files.tensor_elements()).unwrap() * 4;
        assert!(decoded > packed * 4);
        let options = LoadOptions {
            max_decoded_weight_bytes: decoded,
            context_length: 64,
        };
        assert!(matches!(
            Model::load_compact_gemma(&path, &options, packed - 1),
            Err(Error::Invalid(message)) if message.contains("compact model requires")
        ));
        assert!(matches!(
            Model::load_compact_gemma(&path, &LoadOptions { max_decoded_weight_bytes: decoded - 1, ..options.clone() }, packed),
            Err(Error::Invalid(message)) if message.contains("decoded model requires")
        ));
        assert!(matches!(
            Model::load_compact_gemma(&path, &options, 0),
            Err(Error::Invalid(_))
        ));
        let model = Model::load_compact_gemma(&path, &options, packed).unwrap();
        assert_eq!(model.decoded_weight_bytes(), decoded);
        assert_eq!(model.context_length(), 64);
        assert_eq!(
            model.logits_for_tokens(&[1, 2, 3]).unwrap(),
            corpus
                .load(corpus.case(name))
                .unwrap()
                .logits_for_tokens(&[1, 2, 3])
                .unwrap()
        );
    }
    let llama =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/ffi/native-context-model.gguf");
    assert!(matches!(
        Model::load_compact_gemma(llama, &LoadOptions::default(), 64 * 1024 * 1024),
        Err(Error::Unsupported(message)) if message.contains("requires Gemma")
    ));
}

fn check_pretrained_gemma(family: &str, variable: &str) {
    let path = std::env::var_os(variable).unwrap_or_else(|| panic!("set {variable}"));
    let (reference_path, reference_hash) = match family {
        "gemma" => (
            source_profile(
                "pretrained-gemma-msvc-reference.json",
                "pretrained-gemma-gnu-reference.json",
            ),
            source_profile(
                "327da4afdb390f9e82e0ac8fa36262ae778ba4bc2834c47a2f654e316d692f46",
                "e748fb9ebc6e2ac986b9fb5f66cebc62a32a11ee587a6643d11e898c71e8b480",
            ),
        ),
        "gemma2" => (
            source_profile(
                "pretrained-gemma2-msvc-reference.json",
                "pretrained-gemma2-gnu-reference.json",
            ),
            source_profile(
                "e4080bc13a5910660625505ecba79538816d84ed2720a1cff102c391f06ebf5f",
                "b96f36a51403a493865fe21257465561adeafc54b8778848926f989ec76a283e",
            ),
        ),
        _ => panic!("unknown pretrained family"),
    };
    let record = document(reference_path, reference_hash);
    let hash_start = std::time::Instant::now();
    let (bytes, hash) =
        llama_conformance::digest::hash_reader(fs::File::open(&path).unwrap()).unwrap();
    assert_eq!(bytes, field(&record, "model_bytes").as_u64().unwrap());
    assert_eq!(hash, string(field(&record, "model_sha256")));
    let name = string(field(&record, "name"));
    eprintln!(
        "gemma-pretrained-input: {name} sha256={hash} bytes={bytes} hash_seconds={:.3}",
        hash_start.elapsed().as_secs_f64()
    );
    let native = field(&record, "reference");
    let context_length = number(field(native, "n_ctx"));
    let initial_budget = number(field(&record, "initial_weight_budget"));
    assert!(matches!(
        Model::load_compact_gemma(
            &path,
            &LoadOptions { context_length, ..Default::default() },
            initial_budget,
        ),
        Err(Error::Invalid(message)) if message.contains("decoded model requires")
    ));
    let load_start = std::time::Instant::now();
    let model = Model::load_compact_gemma(
        &path,
        &LoadOptions {
            max_decoded_weight_bytes: number(field(&record, "decoded_weight_budget")),
            context_length,
        },
        initial_budget,
    )
    .unwrap();
    let runtime = model.runtime_model().unwrap();
    let llama_model_runtime::Model::Gemma(gemma) = runtime.as_ref() else {
        unreachable!()
    };
    let matrices = runtime_gemma_matrices(gemma);
    let initial_bytes: usize = matrices.iter().map(|m| m.owned_bytes().unwrap()).sum();
    assert!(initial_bytes <= initial_budget);
    assert!(
        matrices
            .iter()
            .all(|m| m.has_decoded_values() == m.packed_bytes().is_none())
    );
    eprintln!(
        "gemma-pretrained-load: {name} load_seconds={:.3} retained_matrix_bytes={initial_bytes} logical_decoded_weight_bytes={} initial_weight_budget={initial_budget}",
        load_start.elapsed().as_secs_f64(),
        model.decoded_weight_bytes()
    );
    let mut metrics = Metrics::default();
    check_model(&model, native, &values(&record), name, &mut metrics);
    assert_eq!(
        metrics.greedy,
        number(field(field(&record, "metrics"), "greedy_ids"))
    );
    assert_eq!(
        metrics.floats,
        number(field(field(&record, "metrics"), "floats"))
    );
    assert_eq!(
        metrics.rows,
        number(field(field(&record, "metrics"), "rows"))
    );
    assert_eq!(
        matrices
            .iter()
            .map(|m| m.owned_bytes().unwrap())
            .sum::<usize>(),
        initial_bytes
    );
    assert!(
        matrices
            .iter()
            .all(|m| m.has_decoded_values() == m.packed_bytes().is_none())
    );
    print_metrics(name, &metrics);
}

#[test]
#[ignore = "requires pinned public Gemma-2B Q4_K_M via LLAMA_TEST_GEMMA_MODEL"]
fn pretrained_gemma_2b_q4_k_m_matches_original_native_profile() {
    check_pretrained_gemma("gemma", "LLAMA_TEST_GEMMA_MODEL");
}

#[test]
#[ignore = "requires pinned public Gemma2-2B-it Q4_K_M via LLAMA_TEST_GEMMA2_MODEL"]
fn pretrained_gemma2_2b_it_q4_k_m_matches_original_native_profile() {
    check_pretrained_gemma("gemma2", "LLAMA_TEST_GEMMA2_MODEL");
}
