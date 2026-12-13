//! A retained, row-bound execution graph for the native dense decoder.
//!
//! Token values, positions, KV slots and masks are rebound on every dispatch.
//! The graph owns only executable layout, never a borrow of caller memory or
//! stale model outputs. Its arena holds the two live matrices (hidden and Q).
use super::{NativeBatchToken, invalid, native_batch::Microbatch};
use crate::{Input, OutputSelection, Result};
use std::mem::size_of;
use std::ops::Range;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NativeGraphStats {
    pub compiled: u64,
    pub reused: u64,
    pub reallocations_same: u64,
    pub reallocations_different: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Attention {
    Flash,
    Dense,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Shape {
    pub width: usize,
    pub query_width: usize,
    pub layers: usize,
    pub row_len: usize,
    pub first_stream: usize,
    pub streams: usize,
    pub per_stream: usize,
    pub attention: Attention,
    pub embeddings: bool,
}
#[derive(Debug, Clone)]
pub(super) struct Row {
    pub span: Range<usize>,
    pub stream: usize,
    embedded: bool,
    pub output: OutputSelection,
}
#[derive(Debug, Clone)]
pub(super) struct Layer {
    pub index: usize,
    pub attention: Attention,
}
#[derive(Debug, Clone, Default)]
pub(super) struct Scheduler {
    shape: Option<Shape>,
    pub rows: Vec<Row>,
    pub layers: Vec<Layer>,
    pub outputs: Vec<usize>,
    pub arena: Vec<f32>,
    pub stats: NativeGraphStats,
}

fn checked_add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .ok_or_else(|| invalid("native graph size overflow"))
}
fn checked_mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| invalid("native graph dimension overflow"))
}
fn reset<T>(v: &mut Vec<T>, count: usize) -> Result<bool> {
    v.clear();
    if v.capacity() >= count {
        return Ok(false);
    }
    // Drop undersized memory before allocating the replacement; never require
    // two copies of a growing arena or retain any pointers into its old storage.
    *v = Vec::new();
    v.try_reserve_exact(count)
        .map_err(|_| invalid("native graph allocation failed"))?;
    Ok(true)
}
impl Scheduler {
    pub fn descriptor_bytes(rows: usize, layers: usize) -> Result<usize> {
        checked_add(
            checked_mul(rows, size_of::<Row>() + size_of::<usize>())?,
            checked_mul(layers, size_of::<Layer>())?,
        )
    }
    pub fn storage_bytes(&self) -> Result<usize> {
        checked_add(
            Self::descriptor_bytes(
                self.rows.capacity().max(self.outputs.capacity()),
                self.layers.capacity(),
            )?,
            checked_mul(self.arena.capacity(), size_of::<f32>())?,
        )
    }
    pub fn invalidate(&mut self) {
        self.shape = None;
    }
    fn nodes(&self) -> Result<usize> {
        // Each input amounts to one gather; each layer has projection, attention,
        // and residual/FFN stages. Selected rows have one final normalization/head.
        checked_add(
            checked_add(self.rows.len(), checked_mul(self.layers.len(), 3)?)?,
            self.outputs.len(),
        )
    }
    pub fn prepare(
        &mut self,
        shape: Shape,
        batch: &[NativeBatchToken],
        chunk: &Microbatch,
    ) -> Result<()> {
        if self.shape == Some(shape)
            && self.rows.len() == chunk.indices.len()
            && self.rows.iter().zip(&chunk.indices).all(|(row, &i)| {
                row.embedded == matches!(batch[i].input, Input::Embedding(_))
                    && row.output == batch[i].output
            })
        {
            self.stats.reused = self.stats.reused.saturating_add(1);
            return Ok(());
        }
        let count = chunk.indices.len();
        if count == 0
            || shape.per_stream == 0
            || checked_mul(shape.streams, shape.per_stream)? != count
        {
            return Err(invalid("native graph stream shape mismatch"));
        }
        let elements = checked_mul(count, checked_add(shape.width, shape.query_width)?)?;
        let old_nodes = self.nodes()?;
        self.invalidate();
        let mut grew = reset(&mut self.rows, count)?;
        grew |= reset(&mut self.outputs, count)?;
        grew |= reset(&mut self.layers, shape.layers)?;
        grew |= reset(&mut self.arena, elements)?;
        self.arena.resize(elements, 0.0);
        for (i, &source) in chunk.indices.iter().enumerate() {
            let output = batch[source].output;
            if output != OutputSelection::None {
                self.outputs.push(i);
            }
            self.rows.push(Row {
                span: i * shape.width..(i + 1) * shape.width,
                stream: shape.first_stream + i / shape.per_stream,
                embedded: matches!(batch[source].input, Input::Embedding(_)),
                output,
            });
        }
        for index in 0..shape.layers {
            self.layers.push(Layer {
                index,
                attention: shape.attention,
            });
        }
        if grew && self.stats.compiled > 0 {
            let counter = if self.nodes()? == old_nodes {
                &mut self.stats.reallocations_same
            } else {
                &mut self.stats.reallocations_different
            };
            *counter = counter.saturating_add(1);
        }
        self.stats.compiled = self.stats.compiled.saturating_add(1);
        self.shape = Some(shape);
        Ok(())
    }
}
