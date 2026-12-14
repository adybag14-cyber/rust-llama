//! One-token, batched, cancellation and state checks shared by hybrid CPU models.
use super::tiny;
#[path = "ssm_profile.rs"]
pub(super) mod ssm_profile;
use llama_conformance::digest::sha256;
use llama_inference::Model;
use llama_model_runtime::{Context, ContextOptions};
pub fn context(m: &Model) -> Context {
    Context::new(
        m.runtime_model().unwrap(),
        ContextOptions {
            maximum_sequences: 2,
            ..Default::default()
        },
    )
    .unwrap()
}

pub fn check_reference(case: &str, gguf: &tiny::Tiny, references: &str) {
    let m = gguf.model();
    let mut c = context(&m);
    let batch = tiny::batch();
    let rows = c.decode_batch(&batch).unwrap();
    let mut one = context(&m);
    for (token, row) in batch.iter().zip(&rows) {
        let mut token_row = one.decode_batch(std::slice::from_ref(token)).unwrap();
        assert_eq!(token_row.len(), 1);
        assert_eq!(token_row[0].batch_index, 0);
        token_row[0].batch_index = row.batch_index;
        assert_eq!(&token_row[0], row);
    }
    assert_eq!(c.save_state().unwrap(), one.save_state().unwrap());
    check_rows(case, gguf, references, &rows);
}

pub fn check_rows(
    case: &str,
    gguf: &tiny::Tiny,
    references: &str,
    rows: &[llama_model_runtime::TokenOutput],
) {
    let provider = ssm_profile::host();
    let host = provider.unwrap_or("gnu");
    let key = format!("{case}\t{host}\t");
    let mut reference = references
        .lines()
        .filter_map(|line| line.strip_prefix(&key));
    let (model_sha, hex) = reference.next().unwrap().split_once('\t').unwrap();
    assert!(reference.next().is_none());
    assert_eq!(model_sha, sha256(&gguf.bytes()));
    let actual = rows
        .iter()
        .flat_map(|r| r.logits.as_ref().unwrap())
        .chain(rows.iter().flat_map(|r| r.embedding.as_ref().unwrap()));
    let expected: Vec<_> = hex
        .split_ascii_whitespace()
        .map(|w| u32::from_str_radix(w, 16).unwrap())
        .collect();
    let actual = actual.copied().collect::<Vec<_>>();
    assert_eq!(actual.len(), expected.len());
    for (idx, (&got, &want)) in actual.iter().zip(&expected).enumerate() {
        let error = (got - f32::from_bits(want)).abs();
        assert!(
            got.is_finite()
                && if provider.is_some() {
                    got.to_bits() == want
                } else {
                    error <= 3e-5
                },
            "{key} index {idx}: {got} vs {} (delta {error})",
            f32::from_bits(want)
        );
    }
}

pub fn check_rollback(m: &Model) -> Vec<u8> {
    let mut c = context(m);
    let batch = tiny::batch();
    c.decode_batch(&batch[..4]).unwrap();
    let before = c.save_state().unwrap();
    let checkpoint = c.checkpoint().unwrap();
    c.truncate_sequence(0, 4).unwrap();
    assert!(c.truncate_sequence(0, 3).is_err());
    assert_eq!(c.save_state().unwrap(), before);
    for threshold in 0..60 {
        let mut calls = 0;
        let result = c.decode_batch_with_cancel(&batch[4..], || {
            calls += 1;
            calls > threshold
        });
        match result {
            Err(llama_model_runtime::Error::Cancelled) => {
                assert_eq!(before, c.save_state().unwrap())
            }
            Ok(_) => c.restore_checkpoint(&checkpoint).unwrap(),
            Err(e) => panic!("{e}"),
        }
    }
    c.fork_sequence(0, 1).unwrap();
    let original = c.decode_batch(&batch[4..]).unwrap();
    let fork = batch[4..]
        .iter()
        .cloned()
        .map(|mut t| {
            t.sequence = 1;
            t
        })
        .collect::<Vec<_>>();
    let replay = c.decode_batch(&fork).unwrap();
    for (a, b) in original.iter().zip(replay) {
        assert_eq!(a.logits, b.logits);
        assert_eq!(a.embedding, b.embedding);
    }
    c.restore_state(&before).unwrap();
    assert_eq!(original, c.decode_batch(&batch[4..]).unwrap());
    for cut in [1, 7, 32, before.len() / 2, before.len() - 1] {
        let last = c.save_state().unwrap();
        assert!(c.restore_state(&before[..cut]).is_err());
        assert_eq!(last, c.save_state().unwrap());
    }
    before
}
