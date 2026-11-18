//! The decoder's retained host output allocation from output_reserve().
//!
//! Source logits, embeddings, sampled floats and sampled tokens share one
//! allocation. Changing view sizes without growth preserves the actual words
//! in that allocation; growth replaces the whole allocation with zeroes.

use crate::Result;
use crate::sampler::backend::Row;
use std::ops::Range;
use std::ptr;

#[derive(Clone, Copy, Default)]
pub(super) struct Layout {
    pub(super) rows: usize,
    vocabulary: usize,
    embedding_width: usize,
    logits: usize,
    embeddings: usize,
    sampled_logits: Option<usize>,
    sampled_probs: Option<usize>,
    sampled_tokens: Option<usize>,
    sampled_candidates: Option<usize>,
    words: usize,
}

fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .ok_or_else(|| "decoder output offset overflow".into())
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| "decoder output size overflow".into())
}

impl Layout {
    pub(super) fn new(
        outputs: usize,
        sequences: usize,
        vocabulary: usize,
        embedding_width: usize,
        embeddings: bool,
        sampling: bool,
    ) -> Result<Self> {
        let rows = outputs.max(sequences);
        // Every decoder admitted by ContextHandle has a logits-producing graph.
        let logits = mul(vocabulary, rows)?;
        let embeddings = if embeddings {
            mul(embedding_width, rows)?
        } else {
            0
        };
        let mut words = add(logits, embeddings)?;
        let mut sampled_logits = None;
        let mut sampled_probs = None;
        let mut sampled_tokens = None;
        let mut sampled_candidates = None;
        if sampling {
            sampled_logits = Some(words);
            words = add(words, logits)?;
            sampled_probs = Some(words);
            words = add(words, logits)?;
            sampled_tokens = Some(words);
            words = add(words, rows)?;
            sampled_candidates = Some(words);
            words = add(words, logits)?;
        }
        if mul(words, 4)? > crate::ggml_memory::MAX_GRAPH_BYTES {
            return Err("decoder output allocation exceeds the two-GiB limit".into());
        }
        Ok(Self {
            rows,
            vocabulary,
            embedding_width,
            logits,
            embeddings,
            sampled_logits,
            sampled_probs,
            sampled_tokens,
            sampled_candidates,
            words,
        })
    }
}

#[derive(Default)]
pub(super) struct DecoderOutput {
    // Length is the source allocation size, independent of Vec's spare capacity.
    storage: Vec<f32>,
    layout: Layout,
    // Source reorders complete rows lazily when an output getter is called.
    swaps: Vec<(usize, usize)>,
}

impl DecoderOutput {
    pub(super) fn grows(&self, layout: Layout) -> bool {
        layout.words > self.storage.len()
    }
    pub(super) fn allocated(&self) -> bool {
        !self.storage.is_empty()
    }
    pub(super) fn reserve(&mut self, layout: Layout) -> Result<()> {
        if self.grows(layout) {
            let mut storage = Vec::new();
            storage
                .try_reserve_exact(layout.words)
                .map_err(|_| "decoder output allocation failed")?;
            storage.resize(layout.words, 0.0);
            self.storage = storage;
        }
        self.layout = layout;
        if let Some(offset) = layout.sampled_tokens {
            // This reset happens on every reserve, including a reused buffer.
            // I32 -1 is stored as its exact four bytes, without float arithmetic.
            self.storage[offset..offset + layout.rows].fill(f32::from_bits(u32::MAX));
        }
        Ok(())
    }
    pub(super) fn clear_swaps(&mut self) {
        self.swaps.clear();
    }
    pub(super) fn set_swaps(&mut self, swaps: Vec<(usize, usize)>) {
        self.swaps = swaps;
    }
    pub(super) fn swaps(&self) -> &[(usize, usize)] {
        &self.swaps
    }

    fn row_range(
        &self,
        base: usize,
        stride: usize,
        row: usize,
        count: usize,
    ) -> Result<Range<usize>> {
        if row >= self.layout.rows || count > stride {
            return Err("decoder output row exceeds its logical view".into());
        }
        let start = add(base, mul(row, stride)?)?;
        let end = add(start, count)?;
        if end > self.storage.len() {
            return Err("decoder output row exceeds its allocation".into());
        }
        Ok(start..end)
    }
    pub(super) fn write_logits(&mut self, row: usize, values: &[f32]) -> Result<()> {
        if values.len() != self.layout.vocabulary {
            return Err("decoder logits width differs from vocabulary".into());
        }
        let range = self.row_range(0, self.layout.vocabulary, row, values.len())?;
        self.storage[range].copy_from_slice(values);
        Ok(())
    }
    pub(super) fn write_embeddings(&mut self, row: usize, values: &[f32]) -> Result<()> {
        if self.layout.embeddings == 0 || values.len() != self.layout.embedding_width {
            return Err("decoder embedding output has no matching reserved view".into());
        }
        let range = self.row_range(
            self.layout.logits,
            self.layout.embedding_width,
            row,
            values.len(),
        )?;
        self.storage[range].copy_from_slice(values);
        Ok(())
    }
    pub(super) fn write_sampling(&mut self, row: usize, values: &Row) -> Result<()> {
        let logits = self
            .layout
            .sampled_logits
            .ok_or("sampled output has no reserved view")?;
        let probs = self
            .layout
            .sampled_probs
            .ok_or("sampled probabilities have no reserved view")?;
        let tokens = self
            .layout
            .sampled_tokens
            .ok_or("sampled tokens have no reserved view")?;
        let candidates = self
            .layout
            .sampled_candidates
            .ok_or("sampled candidates have no reserved view")?;
        let lr = self.row_range(logits, self.layout.vocabulary, row, values.logits.len())?;
        let pr = self.row_range(probs, self.layout.vocabulary, row, values.probs.len())?;
        let cr = self.row_range(
            candidates,
            self.layout.vocabulary,
            row,
            values.candidates.len(),
        )?;
        let tr = self.row_range(tokens, 1, row, 1)?;
        self.storage[lr].copy_from_slice(&values.logits);
        self.storage[pr].copy_from_slice(&values.probs);
        for (destination, &token) in self.storage[cr].iter_mut().zip(&values.candidates) {
            *destination = f32::from_bits(token as u32);
        }
        if let Some(token) = values.token {
            self.storage[tr.start] = f32::from_bits(token as u32);
        }
        Ok(())
    }

    pub(super) fn logits(&self) -> &[f32] {
        &self.storage[..self.layout.logits]
    }
    pub(super) fn logits_pointer(&mut self) -> *mut f32 {
        if self.layout.logits == 0 {
            ptr::null_mut()
        } else {
            self.storage.as_mut_ptr()
        }
    }
    pub(super) fn embeddings_pointer(&mut self) -> *mut f32 {
        if self.layout.embeddings == 0 {
            ptr::null_mut()
        } else {
            self.storage[self.layout.logits..self.layout.logits + self.layout.embeddings]
                .as_mut_ptr()
        }
    }
    pub(super) fn logits_row_pointer(&mut self, row: usize) -> Result<*mut f32> {
        let range = self.row_range(0, self.layout.vocabulary, row, self.layout.vocabulary)?;
        Ok(self.storage[range].as_mut_ptr())
    }
    pub(super) fn embeddings_row_pointer(&mut self, row: usize) -> Result<*mut f32> {
        if self.layout.embeddings == 0 {
            return Err("embeddings were not enabled".into());
        }
        let range = self.row_range(
            self.layout.logits,
            self.layout.embedding_width,
            row,
            self.layout.embedding_width,
        )?;
        Ok(self.storage[range].as_mut_ptr())
    }
    fn sampled_pointer(
        &mut self,
        base: Option<usize>,
        row: usize,
        count: usize,
    ) -> Option<*mut f32> {
        if count == 0 {
            return None;
        }
        let range = self
            .row_range(base?, self.layout.vocabulary, row, count)
            .ok()?;
        Some(self.storage[range].as_mut_ptr())
    }
    pub(super) fn sampled_logits_pointer(&mut self, row: usize, count: usize) -> Option<*mut f32> {
        self.sampled_pointer(self.layout.sampled_logits, row, count)
    }
    pub(super) fn sampled_probs_pointer(&mut self, row: usize, count: usize) -> Option<*mut f32> {
        self.sampled_pointer(self.layout.sampled_probs, row, count)
    }
    pub(super) fn sampled_candidates_pointer(
        &mut self,
        row: usize,
        count: usize,
    ) -> Option<*mut i32> {
        self.sampled_pointer(self.layout.sampled_candidates, row, count)
            .map(|pointer| pointer.cast())
    }
    pub(super) fn sampled_token(&self, row: usize) -> Option<i32> {
        let range = self
            .row_range(self.layout.sampled_tokens?, 1, row, 1)
            .ok()?;
        Some(self.storage[range.start].to_bits() as i32)
    }
    pub(super) fn sampled_logits(&self, row: usize, count: usize) -> Result<&[f32]> {
        let range = self.row_range(
            self.layout.sampled_logits.ok_or("no sampled logits view")?,
            self.layout.vocabulary,
            row,
            count,
        )?;
        Ok(&self.storage[range])
    }
    pub(super) fn sampled_probs(&self, row: usize, count: usize) -> Result<&[f32]> {
        let range = self.row_range(
            self.layout
                .sampled_probs
                .ok_or("no sampled probabilities view")?,
            self.layout.vocabulary,
            row,
            count,
        )?;
        Ok(&self.storage[range])
    }
    pub(super) fn sampled_candidate(&self, row: usize, index: usize) -> Result<i32> {
        let range = self.row_range(
            self.layout
                .sampled_candidates
                .ok_or("no sampled candidate view")?,
            self.layout.vocabulary,
            row,
            add(index, 1)?,
        )?;
        Ok(self.storage[range.start + index].to_bits() as i32)
    }

    /// Apply the source's pending swaps to full physical rows, including words
    /// whose producer did not write a new value. Reservation itself does not
    /// discard swaps left by an earlier decode.
    pub(super) fn reorder(&mut self, sampling_active: bool) -> Result<Vec<(usize, usize)>> {
        let mut views = Vec::new();
        if self.layout.logits != 0 {
            views.push((0, self.layout.vocabulary));
        }
        if self.layout.embeddings != 0 {
            views.push((self.layout.logits, self.layout.embedding_width));
        }
        if sampling_active && !self.swaps.is_empty() {
            views.push((
                self.layout
                    .sampled_logits
                    .ok_or("pending sampling reorder has no logits view")?,
                self.layout.vocabulary,
            ));
            views.push((
                self.layout
                    .sampled_probs
                    .ok_or("pending sampling reorder has no probabilities view")?,
                self.layout.vocabulary,
            ));
            views.push((
                self.layout
                    .sampled_candidates
                    .ok_or("pending sampling reorder has no candidates view")?,
                self.layout.vocabulary,
            ));
            views.push((
                self.layout
                    .sampled_tokens
                    .ok_or("pending sampling reorder has no token view")?,
                1,
            ));
        }
        // Old pending row indices may exceed a smaller current logical view;
        // the source applies them to its still-retained allocation. Check that
        // physical extent before the first mutation instead of inventing rows.
        for &(a, b) in &self.swaps {
            for &(base, width) in &views {
                if add(base, mul(add(a.max(b), 1)?, width)?)? > self.storage.len() {
                    return Err("pending output reorder exceeds the retained allocation".into());
                }
            }
        }
        for &(a, b) in &self.swaps {
            for &(base, width) in &views {
                for column in 0..width {
                    self.storage
                        .swap(base + a * width + column, base + b * width + column);
                }
            }
        }
        Ok(std::mem::take(&mut self.swaps))
    }
}
