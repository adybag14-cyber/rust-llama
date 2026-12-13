//! Local attention must leave transactional KV state reusable.
use super::tiny::{IDS, Tiny, batch};
use llama_gguf::Value;
use llama_model_runtime::{BatchToken, Context, ContextOptions};

pub fn check(case: &str, make: fn(&str) -> Tiny) {
    let model = make(case).model().runtime_model().unwrap();
    let mut ctx = Context::new(model.clone(), ContextOptions::default()).unwrap();
    let source = batch();
    ctx.decode_batch(&source[..4]).unwrap();
    let saved = ctx.save_state().unwrap();
    let before = ctx.reserved_state_bytes();
    let mut count = 0;
    let cancelled = ctx.decode_batch_with_cancel(&source[4..], || {
        count += 1;
        count == 6
    });
    assert!(matches!(
        cancelled,
        Err(llama_model_runtime::Error::Cancelled)
    ));
    assert_eq!(saved, ctx.save_state().unwrap());
    assert_eq!(before, ctx.reserved_state_bytes());
    let output = ctx.decode_batch(&source[4..]).unwrap();
    let end = ctx.save_state().unwrap();
    ctx.truncate_sequence(0, 4).unwrap();
    assert_eq!(ctx.decode_batch(&source[4..]).unwrap(), output);
    assert_eq!(ctx.save_state().unwrap(), end);
    let mut restored = Context::new(model, ContextOptions::default()).unwrap();
    restored.restore_state(&saved).unwrap();
    restored.fork_sequence(0, 1).unwrap();
    assert_eq!(restored.decode_batch(&source[4..]).unwrap(), output);
    let next = restored
        .decode_batch(&[BatchToken::token(1, 4, IDS[4])])
        .unwrap();
    assert_eq!(next[0].logits, output[0].logits);
    assert_eq!(restored.next_position(0), Some(8));
    assert_eq!(restored.next_position(1), Some(5));
    let mut changed = make(case);
    let prefix = case.split('-').next().unwrap();
    changed
        .metadata
        .insert(format!("{prefix}.attention.sliding_window"), Value::U32(1));
    let mut other = Context::new(
        changed.model().runtime_model().unwrap(),
        ContextOptions::default(),
    )
    .unwrap();
    assert!(other.restore_state(&saved).is_err());
    assert_eq!(other.sequence_count(), 0);
}
