//! Native Tokenizers/Transformers captures made before BERT implementation.
use crate::Limits;
use crate::hf_backend::Backend;
use crate::hf_wordpiece::BertNormalization;
use crate::util::{JsonBudget, integer, object, text};
use llama_checkpoint::Value as Json;

fn field<'a>(value: &'a Json, key: &str) -> &'a Json {
    object(value).unwrap().get(key).unwrap()
}
fn array(value: &Json) -> &[Json] {
    value.as_array().unwrap()
}
fn parse(raw: &[u8]) -> Json {
    JsonBudget::new(llama_checkpoint::Limits::default())
        .parse(raw)
        .unwrap()
}
fn ids(value: &Json) -> Vec<u32> {
    array(value)
        .iter()
        .map(|v| integer(v).unwrap() as u32)
        .collect()
}
fn flag(value: &Json) -> bool {
    let Json::Bool(value) = value else {
        panic!("Boolean capture expected")
    };
    *value
}

#[test]
fn native_bert_unicode_scalars_and_contexts() {
    let root = parse(include_bytes!(
        "../tests/fixtures/bert-conversion/unicode.json"
    ));
    let expected_flags = include_bytes!("../tests/fixtures/bert-conversion/unicode-flags.bin");
    assert_eq!(expected_flags.len(), 0x110000);
    assert_eq!(
        llama_conformance::digest::sha256(expected_flags),
        text(field(&root, "flags_sha256")).unwrap()
    );
    for (cp, &expected) in expected_flags.iter().enumerate() {
        if let Some(ch) = char::from_u32(cp as u32) {
            assert_eq!(crate::hf_wordpiece::flags(ch), expected, "U+{cp:06X}");
        }
    }
    for (name, normalization) in [
        (
            "clean",
            BertNormalization {
                clean: true,
                cjk: false,
                strip: Some(false),
                lower: false,
            },
        ),
        (
            "cjk",
            BertNormalization {
                clean: false,
                cjk: true,
                strip: Some(false),
                lower: false,
            },
        ),
        (
            "strip",
            BertNormalization {
                clean: false,
                cjk: false,
                strip: Some(true),
                lower: false,
            },
        ),
        (
            "lower",
            BertNormalization {
                clean: false,
                cjk: false,
                strip: Some(false),
                lower: true,
            },
        ),
        (
            "both",
            BertNormalization {
                clean: false,
                cjk: false,
                strip: Some(true),
                lower: true,
            },
        ),
    ] {
        let mut stream = Vec::new();
        let mut work = Limits::default().max_tokenizer_operations;
        let mut scalars = 0;
        for cp in 0u32..0x110000 {
            let Some(ch) = char::from_u32(cp) else {
                continue;
            };
            let mut encoded = [0; 4];
            let actual = normalization
                .normalize(ch.encode_utf8(&mut encoded), 1024, &mut work)
                .unwrap();
            stream.extend_from_slice(&cp.to_le_bytes());
            stream.extend_from_slice(&(actual.len() as u32).to_le_bytes());
            stream.extend_from_slice(actual.as_bytes());
            scalars += 1;
        }
        assert_eq!(scalars, 1_112_064);
        assert_eq!(
            llama_conformance::digest::sha256(&stream),
            text(field(field(&root, "digests"), name)).unwrap(),
            "{name}: every native Unicode scalar"
        );
    }
    let contexts = array(field(&root, "contexts"));
    assert_eq!(contexts.len(), 410);
    let composed = array(field(&root, "composed"));
    assert_eq!(composed.len(), 24);
    for case in composed {
        let normalization = BertNormalization {
            clean: flag(field(case, "clean")),
            cjk: flag(field(case, "cjk")),
            strip: match field(case, "strip") {
                Json::Null => None,
                value => Some(flag(value)),
            },
            lower: flag(field(case, "lower")),
        };
        let outputs = array(field(case, "outputs"));
        assert_eq!(outputs.len(), contexts.len());
        let mut work = Limits::default().max_tokenizer_operations;
        for (input, expected) in contexts.iter().zip(outputs) {
            let input = text(input).unwrap();
            assert_eq!(
                normalization.normalize(input, 1 << 20, &mut work).unwrap(),
                text(expected).unwrap(),
                "{normalization:?}: {input:?}"
            );
        }
    }
}

#[test]
fn native_wordpiece_backend() {
    let root = parse(include_bytes!(
        "../tests/fixtures/bert-conversion/wordpiece.json"
    ));
    let mut totals = [0u64; 3];
    for case in array(field(&root, "groups")) {
        let name = text(field(case, "name")).unwrap();
        let result = Backend::from_bert_json(field(case, "tokenizer"), &Limits::default());
        if text(field(case, "status")).unwrap() == "rejected" {
            assert!(result.is_err(), "{name}: native constructor rejected");
            totals[1] += 1;
            continue;
        }
        let mut backend = result.unwrap_or_else(|e| panic!("{name}: {e}"));
        for request in array(field(case, "requests")) {
            let input = text(field(request, "text")).unwrap();
            let special = flag(field(request, "special"));
            let actual = backend.encode_with_special(input, special);
            if text(field(request, "status")).unwrap() == "rejected" {
                assert!(actual.is_err(), "{name}: {input:?}: native encode rejected");
                continue;
            }
            let actual = actual.unwrap_or_else(|e| panic!("{name}: {input:?}: {e}"));
            assert_eq!(
                actual,
                ids(field(request, "ids")),
                "{name}: {input:?}, special={special}"
            );
            assert_eq!(
                backend.decode(&actual).unwrap(),
                text(field(request, "decoded")).unwrap(),
                "{name}: {input:?}"
            );
            totals[2] += 1;
        }
        for request in array(field(case, "decodes")) {
            let input = ids(field(request, "ids"));
            assert_eq!(
                backend.decode(&input).unwrap(),
                text(field(request, "decoded")).unwrap(),
                "{name}: {input:?}"
            );
        }
        totals[0] += 1;
    }
    let expected = ids(field(&root, "backend_totals"));
    assert_eq!(totals.map(|v| v as u32).as_slice(), expected);
    eprintln!("WordPiece backend: {totals:?}");
}

#[test]
fn native_bert_fast_class() {
    let root = parse(include_bytes!(
        "../tests/fixtures/bert-conversion/wordpiece.json"
    ));
    let mut totals = [0u64; 3];
    for case in array(field(&root, "classes")) {
        let name = text(field(case, "name")).unwrap();
        let mut budget = JsonBudget::new(llama_checkpoint::Limits::default());
        let config = crate::config::Config::new(
            field(case, "model").clone(),
            "pinned-bert-model",
            &mut budget,
            &Limits::default(),
        )
        .unwrap();
        let sidecar = field(case, "config");
        let files = crate::vocab::Files {
            tokenizer: Some(field(case, "tokenizer").clone()),
            config: if matches!(sidecar, Json::Null) {
                None
            } else {
                Some(sidecar.clone())
            },
            added: None,
        };
        let special_map = field(case, "special_map");
        let special_map = if matches!(special_map, Json::Null) {
            None
        } else {
            Some(special_map)
        };
        let result = crate::hf_bpe::prepare(
            &files,
            special_map,
            &Limits::default(),
            crate::codec::SourceProfile::current(),
            Some(&config),
        );
        if text(field(case, "status")).unwrap() == "rejected" {
            assert!(result.is_err(), "{name}: native class rejected");
            totals[1] += 1;
            continue;
        }
        let (mut backend, specials) = result.unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(
            backend.base_size,
            integer(field(case, "vocab_size")).unwrap() as usize,
            "{name}"
        );
        assert_eq!(
            backend.by_id.len(),
            integer(field(case, "length")).unwrap() as usize,
            "{name}"
        );
        let expected_specials: Vec<_> = array(field(case, "all_special_tokens"))
            .iter()
            .map(|v| text(v).unwrap())
            .collect();
        assert_eq!(specials, expected_specials, "{name}");
        for request in array(field(case, "requests")) {
            let input = text(field(request, "text")).unwrap();
            let special = flag(field(request, "special"));
            let actual = backend.encode_with_special(input, special);
            if text(field(request, "status")).unwrap() == "rejected" {
                assert!(actual.is_err(), "{name}: {input:?}: native encode rejected");
                continue;
            }
            let actual = actual.unwrap_or_else(|e| panic!("{name}: {input:?}: {e}"));
            assert_eq!(
                actual,
                ids(field(request, "ids")),
                "{name}: {input:?}, special={special}"
            );
            assert_eq!(
                backend.decode(&actual).unwrap(),
                text(field(request, "decoded")).unwrap(),
                "{name}: {input:?}"
            );
            totals[2] += 1;
        }
        totals[0] += 1;
    }
    let expected = ids(field(&root, "class_totals"));
    assert_eq!(totals.map(|v| v as u32).as_slice(), expected);
    eprintln!("BertTokenizerFast class: {totals:?}");
}

#[test]
fn bert_wordpiece_limits_fail_before_unbounded_work() {
    let normalization = BertNormalization {
        clean: true,
        cjk: true,
        strip: None,
        lower: true,
    };
    let mut work = 100;
    assert!(matches!(
        normalization.normalize("中", 4, &mut work),
        Err(crate::Error::Limit(_))
    ));
    let mut work = 0;
    assert!(matches!(
        normalization.normalize("a", 4, &mut work),
        Err(crate::Error::Limit(_))
    ));
    let root = parse(include_bytes!(
        "../tests/fixtures/bert-conversion/wordpiece.json"
    ));
    let tokenizer = field(&array(field(&root, "groups"))[0], "tokenizer");
    let limits = Limits {
        max_tokenizer_operations: 0,
        ..Limits::default()
    };
    let mut backend = Backend::from_bert_json(tokenizer, &limits).unwrap();
    assert!(matches!(backend.encode("abc"), Err(crate::Error::Limit(_))));
}
