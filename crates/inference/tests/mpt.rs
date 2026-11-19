//! Independent frozen MPT graph and tokenizer captures.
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
    fs::{self, File},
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
        .join("../../fixtures/inference/mpt")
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
            "95d4195bdf7f128c93f3353333bf05ddab7c75453eb2683117e7320b19a83143",
            "tiny-inputs.bin",
            "914e6b7dd862c71ceefca0217bc687704edd0e248a6fe4a18017f91b9eb42a5c",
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
            "rust-llama-mpt-{}-{}-{}",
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
            context_length: 64,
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
    assert_eq!(model.runtime_model().unwrap().architecture().name, "mpt");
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
        "mpt-native: {label} host={} rows={} floats={} bitwise_equal={} greedy_ids={} maximum_absolute={:.9e} maximum_budget_fraction={:.9e}",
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
fn original_mpt_alibi_clamp_positions_qk_norm_scales_storage_and_embeddings() {
    let corpus = Corpus::new();
    let reference = document(
        source_profile("tiny-msvc-reference.json", "tiny-gnu-reference.json"),
        source_profile(
            "5f71ef05e7599e90f605b5c7cb85880f0fabc1c983378197d9e5c50002890a2d",
            "8e3688e81d877c049d953e8f74546e148bdbf6e2020b1d1e9f7042b714cfc421",
        ),
    );
    let values = values(&reference);
    assert_eq!(corpus.cases().len(), 63);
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
    assert_eq!(counts, [48, 6, 9]);
    print_metrics(
        "48 executable MPT variants / 15 checked boundaries",
        &metrics,
    );
}

#[test]
fn mpt_weight_budget_context_and_token_boundaries() {
    let corpus = Corpus::new();
    let path = corpus.paths(corpus.case("f32-tied")).remove(0);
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

#[test]
fn mpt_typed_metadata_and_unsupported_domains_are_explicit() {
    use llama_gguf::{Gguf, TensorData, Value as Metadata, write};
    let corpus = Corpus::new();
    let path = corpus.paths(corpus.case("f32-tied")).remove(0);
    let mut g = Gguf::open(path).unwrap();
    let desc = g.tensors.clone();
    let payload: Vec<_> = desc
        .iter()
        .map(|d| g.read_tensor(&d.name).unwrap())
        .collect();
    let tensors: Vec<_> = desc
        .iter()
        .zip(&payload)
        .map(|(d, data)| TensorData {
            name: &d.name,
            dimensions: &d.dimensions,
            dtype: d.dtype,
            data,
        })
        .collect();
    let mut count = 0;
    let mut check = |key: &str, value: Option<Metadata>, unsupported: bool| {
        let mut metadata = g.metadata.clone();
        if let Some(value) = value {
            metadata.insert(key.into(), value);
        } else {
            assert!(metadata.remove(key).is_some());
        }
        count += 1;
        let path = corpus.root.join(format!("modified-{count}.gguf"));
        write(File::create(&path).unwrap(), &metadata, &tensors).unwrap();
        let result = Model::load(path);
        if unsupported {
            assert!(
                matches!(result, Err(Error::Unsupported(_))),
                "{key}: {result:?}"
            );
        } else {
            assert!(
                matches!(result, Err(Error::Invalid(_))),
                "{key}: {result:?}"
            );
        }
    };
    for key in [
        "mpt.block_count",
        "mpt.context_length",
        "mpt.embedding_length",
        "mpt.feed_forward_length",
        "mpt.attention.head_count",
    ] {
        check(key, None, false);
        for value in [
            Metadata::U32(0),
            Metadata::U8(4),
            Metadata::U16(4),
            Metadata::U64(4),
            Metadata::I32(4),
        ] {
            check(key, Some(value), false);
        }
    }
    check("mpt.attention.layer_norm_epsilon", None, false);
    for value in [
        Metadata::F32(0.0),
        Metadata::F32(f32::NAN),
        Metadata::F64(1e-5),
    ] {
        check("mpt.attention.layer_norm_epsilon", Some(value), false);
    }
    check("mpt.block_count", Some(Metadata::U32(513)), false);
    check("mpt.attention.head_count_kv", Some(Metadata::U32(3)), false);
    check("mpt.attention.causal", Some(Metadata::U32(1)), false);
    check("mpt.embedding_length_out", Some(Metadata::U64(64)), false);
    check("mpt.expert_group_count", Some(Metadata::U8(0)), false);

    for key in [
        "mpt.attention.head_count",
        "mpt.attention.head_count_kv",
        "mpt.feed_forward_length",
    ] {
        check(
            key,
            Some(Metadata::Array {
                element_type: 4,
                values: vec![Metadata::U32(4); 2],
            }),
            true,
        );
    }
    for (key, value) in [
        ("mpt.attention.causal", Metadata::Bool(false)),
        ("mpt.attention.key_length", Metadata::U32(8)),
        ("mpt.attention.value_length", Metadata::U32(8)),
        ("mpt.attention.sliding_window", Metadata::U32(8)),
        ("mpt.expert_group_count", Metadata::U32(1)),
        ("mpt.embedding_length_out", Metadata::U32(32)),
        ("mpt.pooling_type", Metadata::U32(1)),
        ("mpt.nextn_predict_layers", Metadata::U32(1)),
        ("general.type", Metadata::String("adapter".into())),
        ("prism.hadamard.version", Metadata::U32(1)),
    ] {
        check(key, Some(value), true);
    }
    // Source n_embd_out() uses the positive override, otherwise embedding width.
    // Strict MPT returns width-sized rows; the two equivalent declarations remain valid.
    for output_width in [0, 64] {
        let mut metadata = g.metadata.clone();
        metadata.insert(
            "mpt.embedding_length_out".into(),
            Metadata::U32(output_width),
        );
        let path = corpus
            .root
            .join(format!("output-width-{output_width}.gguf"));
        write(File::create(&path).unwrap(), &metadata, &tensors).unwrap();
        let model = Model::load(path).unwrap();
        assert_eq!(model.embedding_dimensions(), 64);
        assert!(model.supports_generation());
    }
}

#[test]
fn mpt_context_checkpoint_cancellation_and_embedding_input() {
    let corpus = Corpus::new();
    for name in ["gqa", "position-and-alibi", "combined"] {
        let model = corpus.load(corpus.case(name)).unwrap();
        let runtime = model.runtime_model().unwrap();
        // Native MPT admission is independently replayed by the frozen C corpus.
        llama_model_runtime::NativeContext::new(
            runtime.clone(),
            llama_model_runtime::NativeContextOptions {
                context_tokens: 64,
                maximum_sequences: 1,
                microbatch_tokens: 1,
                maximum_batch_tokens: 64,
                unified: true,
            },
        )
        .expect("native MPT context must admit the source-valid fixture");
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
        for index in [0, state.len() / 2, state.len() - 1] {
            let mut corrupt = state.clone();
            corrupt[index] ^= 0x80;
            assert!(context.restore_state(&corrupt).is_err(), "{name}");
            assert_eq!(context.save_state().unwrap(), state, "{name}");
            assert_eq!(context.reserved_state_bytes(), reserved, "{name}");
        }
        for invalid in [
            BatchToken::token(0, 2, 512),
            BatchToken::token(0, 4, 1),
            BatchToken::token(-1, 0, 1),
            BatchToken {
                sequence: 0,
                position: 2,
                input: llama_model_runtime::Input::Embedding(vec![0.0; runtime.width() - 1]),
                output: llama_model_runtime::OutputSelection::Both,
            },
            BatchToken {
                sequence: 0,
                position: 2,
                input: llama_model_runtime::Input::Embedding(vec![f32::NAN; runtime.width()]),
                output: llama_model_runtime::OutputSelection::Both,
            },
        ] {
            assert!(
                context
                    .decode_batch(&[BatchToken::token(7, 0, 4), invalid])
                    .is_err(),
                "{name}"
            );
            assert_eq!(context.save_state().unwrap(), state, "{name}");
            assert_eq!(context.reserved_state_bytes(), reserved, "{name}");
        }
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
        let llama_model_runtime::Model::Mpt(native) = runtime.as_ref() else {
            panic!("MPT runtime");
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
                            native
                                .weights()
                                .token_embedding
                                .row(t as usize)
                                .unwrap()
                                .to_vec(),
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
fn mpt_state_identity_and_allocation_limits_are_enforced() {
    use llama_model_runtime::{Error as RuntimeError, Model as RuntimeModel, MptModel};
    use std::sync::Arc;
    let corpus = Corpus::new();
    let runtime = corpus
        .load(corpus.case("combined"))
        .unwrap()
        .runtime_model()
        .unwrap();
    let RuntimeModel::Mpt(native) = runtime.as_ref() else {
        panic!("MPT");
    };
    let mut context = Context::new(runtime.clone(), ContextOptions::default()).unwrap();
    context
        .decode_batch(&[BatchToken::token(0, 0, 1), BatchToken::token(0, 1, 2)])
        .unwrap();
    let state = context.save_state().unwrap();
    let checkpoint = context.checkpoint().unwrap();
    let mut changed = Vec::new();
    for field in 0..4 {
        let mut config = native.config().clone();
        match field {
            0 => config.norm_epsilon *= 2.0,
            1 => config.max_alibi_bias *= 2.0,
            2 => config.clamp_qkv *= 2.0,
            3 => config.max_context -= 1,
            _ => unreachable!(),
        }
        changed.push(MptModel::new(config, native.weights().clone()).unwrap());
    }
    let mut weights = native.weights().clone();
    weights.layers[0].activation_scales.as_mut().unwrap()[0] += 0.25;
    changed.push(MptModel::new(native.config().clone(), weights).unwrap());
    let mut weights = native.weights().clone();
    weights.output_norm[0] += 0.25;
    changed.push(MptModel::new(native.config().clone(), weights).unwrap());
    for changed in changed {
        assert_ne!(changed.fingerprint(), native.fingerprint());
        let mut other = Context::new(
            Arc::new(RuntimeModel::Mpt(changed)),
            ContextOptions::default(),
        )
        .unwrap();
        let empty = other.save_state().unwrap();
        assert!(matches!(
            other.restore_state(&state),
            Err(RuntimeError::InvalidState(_))
        ));
        assert!(matches!(
            other.restore_checkpoint(&checkpoint),
            Err(RuntimeError::InvalidState(_))
        ));
        assert_eq!(other.save_state().unwrap(), empty);
    }
    let mut bounded = Context::new(
        runtime.clone(),
        ContextOptions {
            max_state_bytes: 128,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(matches!(
        bounded.decode_batch(&[BatchToken::token(0, 0, 1)]),
        Err(RuntimeError::InvalidState(message)) if message.contains("state budget")
    ));
    assert_eq!(bounded.sequence_count(), 0);
    assert_eq!(bounded.reserved_state_bytes(), 0);
    let mut one = Context::new(
        runtime,
        ContextOptions {
            maximum_sequences: 1,
            maximum_batch_tokens: 2,
            microbatch_tokens: 1,
            ..Default::default()
        },
    )
    .unwrap();
    one.decode_batch(&[BatchToken::token(0, 0, 1)]).unwrap();
    let before = one.save_state().unwrap();
    assert!(matches!(
        one.fork_sequence(0, 1),
        Err(RuntimeError::SequenceLimit { maximum: 1 })
    ));
    assert!(matches!(
        one.decode_batch(&[BatchToken::token(0, 1, 2), BatchToken::token(1, 0, 3)]),
        Err(RuntimeError::SequenceLimit { maximum: 1 })
    ));
    assert_eq!(one.save_state().unwrap(), before);
    assert!(
        one.decode_batch(&[
            BatchToken::token(0, 1, 2),
            BatchToken::token(0, 2, 3),
            BatchToken::token(0, 3, 4)
        ])
        .is_err()
    );
    assert_eq!(one.save_state().unwrap(), before);
    assert!(one.remove_sequence(0));
    assert_eq!(one.reserved_state_bytes(), 0);
}

// The full checkpoint stays outside git. These ignored replays verify its exact
// content hash before loading, then compare independently captured full rows.
fn check_pretrained_state(model: &Model, reference: &Value, data: &[u8], metrics: &mut Metrics) {
    let runtime = model.runtime_model().unwrap();
    let llama_model_runtime::Model::Mpt(native) = runtime.as_ref() else {
        panic!("MPT runtime");
    };
    let case = array(field(reference, "cases"))
        .iter()
        .find(|case| ids(field(case, "greedy_tokens")).len() >= 2)
        .expect("original nontrivial continuation");
    let tokens = ids(field(case, "tokens"));
    let inputs: Vec<_> = tokens
        .iter()
        .enumerate()
        .map(|(position, &token)| BatchToken {
            sequence: 0,
            position,
            input: llama_model_runtime::Input::Embedding(
                native
                    .weights()
                    .token_embedding
                    .row_owned(token as usize)
                    .unwrap(),
            ),
            output: llama_model_runtime::OutputSelection::Both,
        })
        .collect();
    let mut context = Context::new(runtime, ContextOptions::default()).unwrap();
    let outputs = context.decode_batch(&inputs).unwrap();
    for (index, output) in outputs.iter().enumerate() {
        compare_row(
            output.logits.as_ref().unwrap(),
            data,
            number(&array(field(case, "prompt_rows"))[index]),
            "pretrained direct embedding logits",
            metrics,
        );
        compare_row(
            output.embedding.as_ref().unwrap(),
            data,
            number(&array(field(case, "prompt_embedding_rows"))[index]),
            "pretrained direct embedding output",
            metrics,
        );
    }
    let state = context.save_state().unwrap();
    let checkpoint = context.checkpoint().unwrap();
    let next = u32::try_from(ids(field(case, "greedy_tokens"))[0]).unwrap();
    let offset = number(&array(field(case, "greedy_rows"))[1]);
    let continuation = context
        .decode_batch(&[BatchToken::token(0, tokens.len(), next)])
        .unwrap();
    compare_row(
        continuation[0].logits.as_ref().unwrap(),
        data,
        offset,
        "pretrained continuation",
        metrics,
    );
    context.truncate_sequence(0, 0).unwrap();
    assert_eq!(context.decode_batch(&inputs).unwrap(), outputs);
    context.restore_state(&state).unwrap();
    context.fork_sequence(0, 7).unwrap();
    let branches = context
        .decode_batch(&[
            BatchToken::token(0, tokens.len(), next),
            BatchToken::token(7, tokens.len(), next),
        ])
        .unwrap();
    for branch in branches {
        compare_row(
            branch.logits.as_ref().unwrap(),
            data,
            offset,
            "pretrained state fork",
            metrics,
        );
    }
    context.restore_checkpoint(&checkpoint).unwrap();
    assert_eq!(context.save_state().unwrap(), state);
    assert_eq!(context.next_position(0), Some(tokens.len()));
    assert_eq!(context.next_position(7), None);
}
fn check_pretrained(env: &str, name: &str) {
    let path = std::env::var_os(env).unwrap_or_else(|| panic!("set {env}"));
    let reference = document(
        source_profile(
            "pretrained-msvc-reference.json",
            "pretrained-gnu-reference.json",
        ),
        source_profile(
            "a5e236e07667549235d13d879f63dab60d1624edb79d6c1bc9151db5a4b79f6b",
            "fe19e5d03488f7710c0898c098d4a11dd021907825961b2c37da576072b44906",
        ),
    );
    let case = array(field(&reference, "cases"))
        .iter()
        .find(|case| string(field(case, "name")) == name)
        .unwrap();
    assert_eq!(field(case, "exit_code").as_i64(), Some(0));
    let native = field(case, "reference");
    let (bytes, hash) = llama_conformance::digest::hash_reader(File::open(&path).unwrap()).unwrap();
    assert_eq!(
        bytes,
        field(field(case, "model"), "bytes").as_u64().unwrap()
    );
    assert_eq!(hash, string(field(field(case, "model"), "sha256")));
    let model = Model::load_with_options(
        path,
        &LoadOptions {
            max_decoded_weight_bytes: number(field(&reference, "decoded_weight_budget")),
            context_length: number(field(native, "n_ctx")),
        },
    )
    .unwrap();
    let data = values(&reference);
    let mut metrics = Metrics::default();
    check_model(&model, native, &data, name, &mut metrics);
    let expected_greedy: usize = array(field(native, "cases"))
        .iter()
        .map(|case| array(field(case, "greedy_tokens")).len())
        .sum();
    assert_eq!(metrics.greedy, expected_greedy);
    check_pretrained_state(&model, native, &data, &mut metrics);
    print_metrics(name, &metrics);
}
#[test]
#[ignore = "requires pinned Apache-2.0 TitulM MPT-1B F16 via LLAMA_TEST_MPT_F16_MODEL"]
fn pretrained_titulm_mpt_1b_f16_matches_original_native_profile() {
    check_pretrained("LLAMA_TEST_MPT_F16_MODEL", "titulm-mpt-1b-f16");
}
#[test]
#[ignore = "requires pinned Apache-2.0 TitulM MPT-1B Q8_0 via LLAMA_TEST_MPT_Q8_0_MODEL"]
fn pretrained_titulm_mpt_1b_q8_0_matches_original_native_profile() {
    check_pretrained("LLAMA_TEST_MPT_Q8_0_MODEL", "titulm-mpt-1b-q8_0");
}
