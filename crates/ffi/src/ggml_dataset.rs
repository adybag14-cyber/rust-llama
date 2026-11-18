//! Sharded dataset ownership and the two frozen native shuffle profiles.

use crate::ggml_context::GgmlContext;
use crate::ggml_memory::{allocate_context, descriptor, read, write, zeros};
use crate::ggml_storage::{CpuBuffer, tensor_nbytes};
use crate::ggml_types::GgmlInitParams;
use crate::{GgmlTensor, Result, reference};
use llama_behavior::sampling::Mt19937;
use std::ptr;
use std::sync::Arc;

pub struct GgmlDataset {
    // The buffer outlives all reads; descriptors belong to the retained context.
    _buffer: Arc<CpuBuffer>,
    _context: Box<GgmlContext>,
    pub(crate) data: *mut GgmlTensor,
    pub(crate) labels: *mut GgmlTensor,
    pub(crate) ndata: i64,
    shard: i64,
    data_bytes_per_shard: usize,
    label_bytes_per_shard: usize,
    permutation: Vec<usize>,
}

impl GgmlDataset {
    pub(crate) fn new(
        data_type: i32,
        label_type: i32,
        width: i64,
        label_width: i64,
        ndata: i64,
        shard: i64,
    ) -> Result<Box<Self>> {
        if width <= 0 || label_width < 0 || ndata <= 0 || shard <= 0 {
            return Err("dataset requires positive data width, row/shard counts and nonnegative label width".into());
        }
        let nshards = usize::try_from(ndata / shard).map_err(|_| "dataset shard count overflow")?;
        if nshards > crate::MAX_FOREIGN_ELEMENTS {
            return Err("dataset shard count exceeds the supported limit".into());
        }
        // SAFETY: the metadata pool is fresh and owned, with no foreign pointer.
        let mut context = unsafe {
            GgmlContext::new(GgmlInitParams {
                mem_size: 736,
                mem_buffer: ptr::null_mut(),
                no_alloc: 1,
            })?
        };
        let data =
            unsafe { context.tensor(data_type, [width, ndata, 1, 1], None, ptr::null_mut(), 0)? };
        let data_bytes_per_shard = tensor_nbytes(unsafe { reference(data)? })?
            .checked_mul(shard as usize)
            .ok_or("dataset shard byte size overflow")?
            / ndata as usize;
        let labels = if label_width == 0 {
            ptr::null_mut()
        } else {
            unsafe {
                context.tensor(
                    label_type,
                    [label_width, ndata, 1, 1],
                    None,
                    ptr::null_mut(),
                    0,
                )?
            }
        };
        let label_bytes_per_shard = if labels.is_null() {
            0
        } else {
            tensor_nbytes(unsafe { reference(labels)? })?
                .checked_mul(shard as usize)
                .ok_or("dataset label shard byte size overflow")?
                / ndata as usize
        };
        let buffer = unsafe { allocate_context(&mut context)? }
            .ok_or("dataset has no payload allocation")?;
        let mut permutation = Vec::new();
        permutation
            .try_reserve_exact(nshards)
            .map_err(|_| "dataset shard permutation allocation failed")?;
        permutation.extend(0..nshards);
        Ok(Box::new(Self {
            _buffer: buffer,
            _context: context,
            data,
            labels,
            ndata,
            shard,
            data_bytes_per_shard,
            label_bytes_per_shard,
            permutation,
        }))
    }

    pub(crate) fn shuffle(&mut self, rng: &mut Mt19937, rows: i64) -> Result<()> {
        if rows > self.ndata {
            return Err("dataset shuffle split exceeds the row count".into());
        }
        let count = if rows < 0 {
            self.permutation.len()
        } else {
            if rows % self.shard != 0 {
                return Err("dataset shuffle split must contain complete shards".into());
            }
            rows as usize / self.shard as usize
        };
        native_shuffle(&mut self.permutation[..count], rng)
    }

    fn batch_shards(&self, bytes: usize, index: i64) -> Result<std::ops::Range<usize>> {
        if index < 0
            || self.data_bytes_per_shard == 0
            || !bytes.is_multiple_of(self.data_bytes_per_shard)
        {
            return Err(
                "dataset batch must contain complete shards and have a nonnegative index".into(),
            );
        }
        let count = bytes / self.data_bytes_per_shard;
        let begin = (index as usize)
            .checked_mul(count)
            .ok_or("dataset batch index overflow")?;
        let end = begin
            .checked_add(count)
            .ok_or("dataset batch range overflow")?;
        if end > self.permutation.len() {
            return Err("dataset batch exceeds the stored shards".into());
        }
        Ok(begin..end)
    }

    /// Build a disjoint owned batch before publishing anything to a caller.
    /// # Safety
    /// Dataset-owned payloads are live and no retained foreign pointer writes
    /// them until the copy completes.
    pub(crate) unsafe fn batch(&self, bytes: usize, index: i64) -> Result<(Vec<u8>, Vec<u8>)> {
        let range = self.batch_shards(bytes, index)?;
        let label_bytes = range
            .len()
            .checked_mul(self.label_bytes_per_shard)
            .ok_or("dataset batch label size overflow")?;
        let mut data = zeros(bytes)?;
        let mut labels = zeros(label_bytes)?;
        let data_tensor = unsafe { reference(self.data)? };
        let label_tensor = if self.labels.is_null() {
            None
        } else {
            Some(unsafe { reference(self.labels)? })
        };
        for (out, shard) in self.permutation[range].iter().copied().enumerate() {
            let from = shard
                .checked_mul(self.data_bytes_per_shard)
                .ok_or("dataset shard source overflow")?;
            let start = out * self.data_bytes_per_shard;
            unsafe {
                read(
                    data_tensor,
                    from,
                    &mut data[start..start + self.data_bytes_per_shard],
                )?
            };
            if let Some(tensor) = label_tensor {
                let from = shard
                    .checked_mul(self.label_bytes_per_shard)
                    .ok_or("dataset label source overflow")?;
                let start = out * self.label_bytes_per_shard;
                unsafe {
                    read(
                        tensor,
                        from,
                        &mut labels[start..start + self.label_bytes_per_shard],
                    )?
                };
            }
        }
        Ok((data, labels))
    }

    /// # Safety
    /// Destination descriptors/buffers are live and exclusive; dataset payloads
    /// have no concurrent writer. Dataset and destination metadata may not alias.
    pub(crate) unsafe fn copy_batch(
        &self,
        data: *mut GgmlTensor,
        labels: *mut GgmlTensor,
        index: i64,
    ) -> Result<()> {
        if labels.is_null() != self.labels.is_null() {
            return Err("dataset and batch label presence differ".into());
        }
        let output = unsafe { reference(data)? };
        if !descriptor(output)?.is_contiguous()
            || output.type_ != unsafe { reference(self.data)? }.type_
        {
            return Err("dataset batch must be contiguous and match the data type".into());
        }
        let bytes = tensor_nbytes(output)?;
        let count = self.batch_shards(bytes, index)?.len();
        if !labels.is_null() {
            let label_output = unsafe { reference(labels)? };
            if !descriptor(label_output)?.is_contiguous()
                || label_output.type_ != unsafe { reference(self.labels)? }.type_
                || tensor_nbytes(label_output)?
                    != count
                        .checked_mul(self.label_bytes_per_shard)
                        .ok_or("batch label size overflow")?
            {
                return Err("dataset label batch has incompatible storage".into());
            }
        }
        let (data_bytes, label_bytes) = unsafe { self.batch(bytes, index)? };
        unsafe { write(output, 0, &data_bytes)? };
        if !labels.is_null() {
            unsafe { write(reference(labels)?, 0, &label_bytes)? };
        }
        Ok(())
    }
}

// Both qualified C++ standard libraries use Lemire's 32-bit downscaling for
// these bounded index ranges. Rejection consumes the same MT19937 words.
fn uniform_below(rng: &mut Mt19937, bound: u32) -> u32 {
    debug_assert!(bound > 0);
    let mut product = u64::from(rng.next_u32()) * u64::from(bound);
    let mut low = product as u32;
    if low < bound {
        let threshold = bound.wrapping_neg() % bound;
        while low < threshold {
            product = u64::from(rng.next_u32()) * u64::from(bound);
            low = product as u32;
        }
    }
    (product >> 32) as u32
}

fn native_shuffle(values: &mut [usize], rng: &mut Mt19937) -> Result<()> {
    if values.len() < 2 {
        return Ok(());
    }
    let count = u32::try_from(values.len())
        .map_err(|_| "dataset permutation exceeds the native RNG index domain")?;
    if cfg!(all(target_os = "windows", target_env = "msvc")) {
        for index in 1..values.len() {
            let other = uniform_below(rng, index as u32 + 1) as usize;
            values.swap(index, other);
        }
    } else if cfg!(all(target_os = "linux", target_env = "gnu")) {
        if u64::from(u32::MAX) / u64::from(count) >= u64::from(count) {
            let mut index = 1usize;
            if count.is_multiple_of(2) {
                values.swap(index, uniform_below(rng, 2) as usize);
                index += 1;
            }
            while index < values.len() {
                let first_range = index as u32 + 1;
                let second_range = first_range + 1;
                let choice = uniform_below(rng, first_range * second_range);
                values.swap(index, (choice / second_range) as usize);
                values.swap(index + 1, (choice % second_range) as usize);
                index += 2;
            }
        } else {
            for index in 1..values.len() {
                values.swap(index, uniform_below(rng, index as u32 + 1) as usize);
            }
        }
    } else {
        return Err(
            "dataset shuffle is qualified only for the frozen MSVC and GNU native profiles".into(),
        );
    }
    Ok(())
}
