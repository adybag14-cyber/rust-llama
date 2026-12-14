//! Shared fixed-ID and raw-prompt decoder probe.
use super::Result;
use llama_inference::Model;
use llama_model_runtime::{BatchToken, Context, ContextOptions};

pub(super) fn capture(
    m: &Model,
    expected: [i32; 5],
    width: usize,
    ids: &[i32],
    fixed: [i32; 5],
) -> Result<Vec<u8>> {
    let prompt = m.tokenize("def fibonacci(n):", true)?;
    assert_eq!(prompt, ids);
    let mut bytes = Vec::new();
    for (mut ids, want, embeddings) in [
        (vec![1, 4, 5, 11, 3, 7, 4, 15], fixed, true),
        (prompt, expected, false),
    ] {
        let mut c = Context::new(
            m.runtime_model()?,
            ContextOptions {
                maximum_sequences: 1,
                microbatch_tokens: 512,
                maximum_batch_tokens: 512,
                ..Default::default()
            },
        )?;
        let mut pos = 0;
        for (step, greedy) in want.into_iter().enumerate() {
            let batch = ids
                .iter()
                .enumerate()
                .map(|(i, n)| BatchToken::token(0, i + pos, *n as u32))
                .collect::<Vec<_>>();
            let rows = c.decode_batch(&batch)?;
            assert_eq!(rows.len(), ids.len());
            pos += ids.len();
            let mut next = 0;
            let mut hidden = Vec::new();
            for row in rows {
                let logits = row.logits.ok_or("missing logits")?;
                assert_eq!(logits.len(), m.vocabulary_size());
                let e = row.embedding.ok_or("missing embedding")?;
                assert_eq!(e.len(), width);
                for (i, &v) in logits.iter().enumerate() {
                    assert!(v.is_finite());
                    if i == 0 || v > logits[next] {
                        next = i;
                    }
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                if embeddings && step == 0 {
                    hidden.extend(e.iter().flat_map(|x| x.to_le_bytes()));
                }
            }
            bytes.extend(hidden);
            assert_eq!(next as i32, greedy);
            ids = vec![greedy];
        }
    }
    assert_eq!(
        bytes.len(),
        4 * ((16 + ids.len()) * m.vocabulary_size() + 8 * width)
    );
    Ok(bytes)
}
