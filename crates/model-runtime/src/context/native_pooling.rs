//! C decoder pooling is published once per sequence. If it spans
//! microbatches, later pools replace earlier pools; this is not a running
//! average over KV history or over the caller's whole logical batch.
use super::{
    MAX_NATIVE_WORK_BYTES, NativeBatchToken, NativeContext, invalid, native_batch::Planner,
};
use crate::{Error, OutputSelection, Pooling, Result, TokenOutput};
use std::collections::BTreeMap;

pub struct NativePooledOutputs {
    pub rows: Vec<TokenOutput>,
    pub sequences: BTreeMap<i32, Vec<f32>>,
}

impl NativeContext {
    /// Compute pooling in the same transaction as KV writes and attached
    /// samplers. An output consumer never sees a partially pooled result.
    pub fn decode_batch_with_pooling(
        &mut self,
        batch: &[NativeBatchToken],
        pooling: Pooling,
        cancelled: impl FnMut() -> bool,
        check: impl FnOnce(&[TokenOutput]) -> Result<()>,
    ) -> Result<NativePooledOutputs> {
        if pooling == Pooling::None {
            return Ok(NativePooledOutputs {
                rows: self.decode_batch_with_output_check(batch, cancelled, check)?,
                sequences: BTreeMap::new(),
            });
        }
        if pooling == Pooling::Rank || !self.execution.embeddings {
            return Err(Error::Unsupported(
                "decoder pooling requires embeddings and no classifier".into(),
            ));
        }
        let opts = self.options.clone();
        if batch.is_empty()
            || batch.len() > opts.maximum_batch_tokens
            || batch.iter().any(|row| {
                !matches!(
                    row.output,
                    OutputSelection::Embedding | OutputSelection::Both
                ) || row.sequences.len() > opts.maximum_sequences
            })
        {
            return Err(invalid("pooled decoder batch requires every embedding"));
        }
        let entries = batch.iter().map(|row| row.sequences.len()).sum::<usize>();
        let scratch = Planner::heap_bytes(batch.len(), opts.microbatch_tokens, opts.unified, true)?
            .checked_add(entries * size_of::<usize>())
            // Reserve the map payload and a replacement, plus an F64 accumulator.
            .and_then(|n| {
                n.checked_add(
                    (opts.maximum_sequences + 3)
                        .checked_mul(self.model.width())?
                        .checked_mul(4)?,
                )
            })
            .and_then(|n| n.checked_add(opts.maximum_sequences * 256))
            .ok_or_else(|| invalid("pooling work size overflow"))?;
        let limit = MAX_NATIVE_WORK_BYTES
            .checked_sub(scratch)
            .ok_or_else(|| invalid("pooling work exceeds native scratch budget"))?;
        let mut sequences = BTreeMap::new();
        let rows = self.decode_checked(batch, cancelled, limit, |rows| {
            if rows.len() != batch.len()
                || rows
                    .iter()
                    .enumerate()
                    .any(|(i, r)| r.batch_index != i || r.embedding.is_none())
            {
                return Err(invalid("missing decoder pooling output"));
            }
            let mut planner = Planner::new(batch, opts.microbatch_tokens, opts.unified, true)?;
            while let Some(chunk) = planner.next()? {
                // Each shared prefix row belongs to each listed sequence.
                let mut counts = [0usize; 256];
                for &index in &chunk.indices {
                    for &seq in &batch[index].sequences {
                        counts[seq as usize] += 1;
                    }
                }
                let mut grouped: [Vec<usize>; 256] = std::array::from_fn(|_| Vec::new());
                for (indices, count) in grouped.iter_mut().zip(counts) {
                    indices
                        .try_reserve_exact(count)
                        .map_err(|_| invalid("decoder pooling indices allocation failed"))?;
                }
                for index in chunk.indices {
                    for &seq in &batch[index].sequences {
                        grouped[seq as usize].push(index);
                    }
                }
                for (id, indices) in grouped.iter().enumerate().filter(|(_, x)| !x.is_empty()) {
                    let selected = indices.iter().map(|&i| {
                        (
                            rows[i].position,
                            rows[i].embedding.as_deref().expect("checked embeddings"),
                        )
                    });
                    sequences.insert(id as i32, crate::pooling::select(selected, pooling)?);
                }
            }
            check(rows)
        })?;
        Ok(NativePooledOutputs { rows, sequences })
    }
}
