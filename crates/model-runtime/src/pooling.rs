//! Pool the final normalized hidden vectors, not the vocabulary projection.
//! Sequence callers control the row order and the microbatch boundary.
use crate::{Encoded, Error, Pooling, Result};

pub(crate) fn select<'a>(
    rows: impl Iterator<Item = (usize, &'a [f32])> + Clone,
    pooling: Pooling,
) -> Result<Vec<f32>> {
    let (_, first) = rows
        .clone()
        .next()
        .ok_or_else(|| Error::InvalidConfig("cannot pool an empty sequence".into()))?;
    let width = first.len();
    if width == 0 || rows.clone().any(|(_, row)| row.len() != width) {
        return Err(Error::InvalidConfig(
            "inconsistent decoder embedding width".into(),
        ));
    }
    // min_by_key retains the first tied minimum. max_by_key returns the
    // last tied maximum, matching the two upstream CLS index comparisons.
    let mut result = Vec::new();
    result
        .try_reserve_exact(width)
        .map_err(|_| Error::Unsupported("pooled embedding allocation failed".into()))?;
    match pooling {
        Pooling::First | Pooling::Last => {
            let (_, selected) = if pooling == Pooling::First {
                rows.min_by_key(|(pos, _)| *pos)
            } else {
                rows.max_by_key(|(pos, _)| *pos)
            }
            .expect("nonempty rows");
            result.extend_from_slice(selected);
        }
        Pooling::Mean => {
            // llm_graph_input_mean stores a repeated F32 reciprocal.
            // Each product rounds as F32 before the scalar F64 reduction.
            let reciprocal = 1.0f32 / rows.clone().count() as f32;
            let mut sum = Vec::new();
            sum.try_reserve_exact(width)
                .map_err(|_| Error::Unsupported("pooled sum allocation failed".into()))?;
            sum.resize(width, 0f64);
            for (_, row) in rows {
                for (acc, value) in sum.iter_mut().zip(row) {
                    *acc += f64::from(*value * reciprocal);
                }
            }
            result.extend(sum.into_iter().map(|value| value as f32));
        }
        Pooling::Rank | Pooling::None => {
            return Err(Error::Unsupported(
                "expected mean, first or last decoder pooling".into(),
            ));
        }
    }
    Ok(result)
}

impl Encoded {
    /// Build a causal embedding response for a complete, ordered sequence.
    /// The per-token outputs remain available alongside the optional pool.
    pub fn from_causal_tokens(tokens: Vec<Vec<f32>>, pooling: Pooling) -> Result<Self> {
        let Some(first) = tokens.first() else {
            return Err(Error::InvalidConfig("empty decoder sequence".into()));
        };
        if first.is_empty() || tokens.iter().any(|row| row.len() != first.len()) {
            return Err(Error::InvalidConfig(
                "inconsistent decoder embedding width".into(),
            ));
        }
        let pooled = if pooling == Pooling::None {
            None
        } else {
            Some(select(
                tokens.iter().map(Vec::as_slice).enumerate(),
                pooling,
            )?)
        };
        Ok(Self { tokens, pooled })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn position_order_and_empty_or_ragged_outputs() {
        let rows = [(4, &[12.0][..]), (1, &[5.0]), (1, &[6.0]), (4, &[13.0])];
        assert_eq!(select(rows.into_iter(), Pooling::First).unwrap(), [5.0]);
        assert_eq!(select(rows.into_iter(), Pooling::Last).unwrap(), [13.0]);
        assert_eq!(select(rows.into_iter(), Pooling::Mean).unwrap(), [9.0]);
        assert!(Encoded::from_causal_tokens(vec![], Pooling::None).is_err());
        assert!(Encoded::from_causal_tokens(vec![vec![1.0], vec![]], Pooling::Mean).is_err());
        assert!(Encoded::from_causal_tokens(vec![vec![1.0]], Pooling::Rank).is_err());
    }
}
