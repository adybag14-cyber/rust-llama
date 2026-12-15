//! Synthetic external CPU caller using the public logits API as the decoder.
//! No backend library, independent tokenization or model downloads involved.
use llama_inference::{DecoderSession, Error, FinishReason, GenerationOptions, Model};
use std::path::Path;

fn tiny() -> Model {
    Model::load(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/inference/tiny-qwen2-separate.gguf"),
    )
    .unwrap()
}

#[derive(Debug, Clone, Copy)]
enum Defect {
    None,
    Cancel,
    NoAdvance,
    ExtraAdvance,
    Empty,
    Short,
    Long,
    NotFinite,
    Infinite,
}

struct Caller<'a> {
    model: &'a Model,
    context: usize,
    vocabulary: usize,
    prefix: Vec<i32>,
    chunks: Vec<usize>,
    defect: Defect,
    fault_at: usize,
}
impl<'a> Caller<'a> {
    fn new(model: &'a Model) -> Self {
        Self {
            model,
            context: model.context_length(),
            vocabulary: model.vocabulary_size(),
            prefix: vec![],
            chunks: vec![],
            defect: Defect::None,
            fault_at: 1,
        }
    }
}
impl DecoderSession for Caller<'_> {
    fn context_length(&self) -> usize {
        self.context
    }
    fn vocabulary_size(&self) -> usize {
        self.vocabulary
    }
    fn next_position(&self) -> usize {
        self.prefix.len()
    }
    fn evaluate(&mut self, ids: &[i32], cancel: &dyn Fn() -> bool) -> Result<Vec<f32>, Error> {
        assert!(!ids.is_empty());
        self.chunks.push(ids.len());
        let bad = if self.chunks.len() == self.fault_at {
            self.defect
        } else {
            Defect::None
        };
        if cancel() || matches!(bad, Defect::Cancel) {
            return Err(Error::Cancelled);
        }
        self.prefix.extend_from_slice(ids);
        let mut logits = self.model.logits_for_tokens(&self.prefix)?.pop().unwrap();
        match bad {
            Defect::NoAdvance => self.prefix.truncate(self.prefix.len() - ids.len()),
            Defect::ExtraAdvance => self.prefix.push(0),
            Defect::Empty => logits.clear(),
            Defect::Short => {
                logits.pop();
            }
            Defect::Long => logits.push(0.),
            Defect::NotFinite => logits[0] = f32::NAN,
            Defect::Infinite => logits[1] = f32::NEG_INFINITY,
            Defect::None | Defect::Cancel => {}
        }
        Ok(logits)
    }
}

#[test]
fn decoder_session_replays_chunk_boundaries_sampling_stop_and_eos() {
    let m = tiny();
    for (prompt, temp, stops) in [
        ("", 0., vec![]),
        ("", 0., vec!["\n\n".to_owned()]),
        ("a cat", 0., vec![]),
        ("hello", 0.7, vec![]),
    ] {
        let opts = GenerationOptions {
            temperature: temp,
            max_tokens: 4,
            seed: 89,
            stop: stops,
        };
        let mut original = Vec::new();
        let normal = m
            .generate(prompt, &opts, &|| false, &mut |s| {
                original.push(s.to_owned());
                true
            })
            .unwrap();
        let mut events = Vec::new();
        let mut decoder = Caller::new(&m);
        decoder.context += 1; // a larger compatible capacity is allowed
        let via = m
            .generate_with_session(
                prompt,
                &opts,
                &|| false,
                &mut |s| {
                    events.push(s.to_owned());
                    true
                },
                &mut decoder,
            )
            .unwrap();
        assert_eq!(events, original);
        assert_eq!(via, normal);
        assert_eq!(decoder.chunks[0], normal.prompt_tokens);
        assert_eq!(decoder.chunks.len(), normal.completion_tokens);
        assert!(decoder.chunks[1..].iter().all(|&n| n == 1));
        assert_eq!(
            decoder.prefix[..normal.prompt_tokens],
            m.tokenize(prompt, true).unwrap()
        );
        if !opts.stop.is_empty() {
            assert_eq!(via.finish_reason, FinishReason::StopSequence);
            assert_eq!(via.completion_tokens, 2);
            assert!(events.concat().is_empty());
        }
        let previous = decoder.prefix.clone();
        assert!(matches!(
            m.generate_with_session(
                prompt,
                &opts,
                &|| false,
                &mut |_| panic!("no reuse"),
                &mut decoder
            ),
            Err(Error::Invalid(_))
        ));
        assert_eq!(previous, decoder.prefix);
    }
}
#[test]
fn decoder_session_rejects_incompatible_dimensions_without_prefill() {
    let m = tiny();
    for i in 0..3 {
        let mut decoder = Caller::new(&m);
        match i {
            0 => decoder.context -= 1,
            1 => decoder.vocabulary -= 1,
            _ => decoder.vocabulary += 1,
        }
        let mut start = |cancel| {
            m.generate_with_session(
                "",
                &GenerationOptions::default(),
                &|| cancel,
                &mut |_| panic!("no output"),
                &mut decoder,
            )
        };
        assert!(matches!(start(true), Err(Error::Cancelled)));
        assert!(matches!(start(false), Err(Error::Invalid(_))));
        assert!(decoder.chunks.is_empty());
    }
    let mut decoder = Caller::new(&m);
    let stats = m
        .generate_with_session(
            "hello",
            &GenerationOptions {
                max_tokens: 0,
                ..Default::default()
            },
            &|| false,
            &mut |_| panic!("zero limit"),
            &mut decoder,
        )
        .unwrap();
    assert_eq!((stats.prompt_tokens, stats.completion_tokens), (4, 0));
    assert!(decoder.chunks.is_empty());
}
#[test]
fn decoder_session_checks_every_prefix_and_vocabulary_before_output() {
    let m = tiny();
    let opts = GenerationOptions {
        max_tokens: 3,
        ..Default::default()
    };
    for bad in [
        Defect::Cancel,
        Defect::NoAdvance,
        Defect::ExtraAdvance,
        Defect::Empty,
        Defect::Short,
        Defect::Long,
        Defect::NotFinite,
        Defect::Infinite,
    ] {
        for n in 1..=2 {
            let mut d = Caller::new(&m);
            d.defect = bad;
            d.fault_at = n;
            let mut result = String::new();
            let failure = m.generate_with_session(
                "",
                &opts,
                &|| false,
                &mut |s| {
                    result.push_str(s);
                    true
                },
                &mut d,
            );
            match bad {
                Defect::Cancel => assert!(matches!(failure, Err(Error::Cancelled))),
                _ => assert!(matches!(failure, Err(Error::Internal(_)))),
            }
            assert_eq!(d.chunks.len(), n);
            assert_eq!(result, "\n".repeat(n - 1));
        }
    }
}
