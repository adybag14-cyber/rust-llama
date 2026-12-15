//! Source-profile row math and checked native quantized matrix-vector execution.

pub mod native_rows;

use crate::{Error, Result};

use std::sync::OnceLock;

#[derive(Debug, Clone)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    // Always populated for F32. For packed matrices only the legacy
    // borrowed APIs require contiguous dense storage to outlive a call.
    values: OnceLock<Vec<f32>>,
    packed: Option<(llama_quant::DType, Vec<u8>)>,
}

impl PartialEq for Matrix {
    fn eq(&self, other: &Self) -> bool {
        self.rows == other.rows
            && self.cols == other.cols
            && self.packed == other.packed
            && (self.packed.is_some() || self.values.get() == other.values.get())
    }
}
impl Matrix {
    /// Row-major weights: rows are output units, columns input units. This is
    /// the dense GGML `{input, output}` memory order, with `ne[0]` contiguous.
    pub fn new(rows: usize, cols: usize, values: Vec<f32>) -> Result<Self> {
        if rows == 0 || cols == 0 || rows.checked_mul(cols) != Some(values.len()) {
            return Err(Error::Shape(format!(
                "{rows} x {cols} matrix has {} values",
                values.len()
            )));
        }
        finite(&values, "matrix weights")?;
        Ok(Self {
            rows,
            cols,
            values: values.into(),
            packed: None,
        })
    }
    /// Keep the original GGML representation for native activation quantization.
    /// Unsupported native dot formats are rejected at load rather than falling
    /// back to decoded-F32 multiplication.
    pub fn from_quantized(
        rows: usize,
        cols: usize,
        dtype: llama_quant::DType,
        bytes: Vec<u8>,
    ) -> Result<Self> {
        llama_quant::matvec_activation_dtype(dtype)
            .map_err(|e| Error::Unsupported(e.to_string()))?;
        if rows == 0 || cols == 0 {
            return Err(Error::Shape(
                "quantized matrix dimensions must be positive".into(),
            ));
        }
        let row_bytes = dtype
            .row_bytes(cols)
            .map_err(|e| Error::Shape(e.to_string()))?;
        let expected = row_bytes
            .checked_mul(rows)
            .ok_or_else(|| Error::Shape("quantized matrix size overflow".into()))?;
        if bytes.len() != expected {
            return Err(Error::Shape(format!(
                "quantized matrix expected {expected} bytes, got {}",
                bytes.len()
            )));
        }
        let elements = rows
            .checked_mul(cols)
            .ok_or_else(|| Error::Shape("quantized matrix element overflow".into()))?;
        if elements > (isize::MAX as usize) / size_of::<f32>() {
            return Err(Error::Shape("decoded matrix exceeds address space".into()));
        }
        if dtype == llama_quant::DType::F32 {
            let values = llama_quant::dequantize(dtype, &bytes, elements)
                .map_err(|e| Error::Shape(e.to_string()))?;
            return Self::new(rows, cols, values);
        }
        let matrix = Self {
            rows,
            cols,
            values: OnceLock::new(),
            packed: Some((dtype, bytes)),
        };
        // Keep the original validation boundary: a malformed or non-finite
        // **last** block must fail at load, not only when a row is selected.
        matrix.visit_values(|values| finite(values, "matrix weights"))?;
        Ok(matrix)
    }

    /// Visit the exact row-major F32 stream, without retaining a second
    /// model-size allocation. Chunking follows compression blocks, not
    /// matrix rows: neither very wide nor very short rows grow the scratch.
    pub(crate) fn visit_values(&self, mut visit: impl FnMut(&[f32]) -> Result<()>) -> Result<()> {
        if let Some(values) = self.values.get() {
            return visit(values);
        }
        let (dtype, bytes) = self
            .packed
            .as_ref()
            .ok_or_else(|| Error::Shape("missing matrix payload".into()))?;
        let mut scratch = [0.0_f32; 4096];
        let blocks = scratch.len() / dtype.block_size();
        if blocks == 0 {
            return Err(Error::Shape("weight block exceeds decode scratch".into()));
        }
        for chunk in bytes.chunks(blocks * dtype.type_size()) {
            let n = (chunk.len() / dtype.type_size()) * dtype.block_size();
            llama_quant::dequantize_into(*dtype, chunk, &mut scratch[..n])
                .map_err(|e| Error::Shape(e.to_string()))?;
            visit(&scratch[..n])?;
        }
        Ok(())
    }
    /// Included by the model fingerprint because activation conversion changes
    /// arithmetic even when two representations decode to the same F32 values.
    pub(crate) fn storage_identity(&self) -> Option<(u32, &[u8])> {
        self.packed
            .as_ref()
            .map(|(dtype, bytes)| (dtype.id(), bytes.as_slice()))
    }
    pub fn owned_bytes(&self) -> Result<usize> {
        self.values
            .get()
            .map_or(0, Vec::capacity)
            .checked_mul(size_of::<f32>())
            .and_then(|bytes| {
                bytes.checked_add(
                    self.packed
                        .as_ref()
                        .map_or(0, |(_, bytes)| bytes.capacity()),
                )
            })
            .ok_or_else(|| Error::Shape("matrix storage accounting overflow".into()))
    }
    pub fn try_clone(&self) -> Result<Self> {
        fn copy<T: Copy>(source: &[T]) -> Result<Vec<T>> {
            let mut out = Vec::new();
            out.try_reserve_exact(source.len())
                .map_err(|_| Error::Shape("matrix copy allocation".into()))?;
            out.extend_from_slice(source);
            Ok(out)
        }
        Ok(Self {
            rows: self.rows,
            cols: self.cols,
            values: match self.values.get() {
                Some(values) => copy(values)?.into(),
                None => OnceLock::new(),
            },
            packed: self
                .packed
                .as_ref()
                .map(|(dtype, bytes)| Ok((*dtype, copy(bytes)?)))
                .transpose()?,
        })
    }
    /// Copied little-endian source storage, when activation arithmetic needs
    /// the packed matrix. Dense F32 weights are available through values().
    pub fn packed_bytes(&self) -> Option<&[u8]> {
        self.packed.as_ref().map(|(_, bytes)| bytes.as_slice())
    }
    pub fn storage_dtype(&self) -> llama_quant::DType {
        self.packed
            .as_ref()
            .map_or(llama_quant::DType::F32, |(dtype, _)| *dtype)
    }
    pub fn zeros(rows: usize, cols: usize) -> Result<Self> {
        let size = rows
            .checked_mul(cols)
            .ok_or_else(|| Error::Shape("matrix size overflow".into()))?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(size)
            .map_err(|_| Error::Shape("matrix allocation too large".into()))?;
        values.resize(size, 0.0);
        Self::new(rows, cols, values)
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn cols(&self) -> usize {
        self.cols
    }
    /// Does the matrix currently retain a complete F32 view? This never
    /// decodes weights. Another reader may publish the view concurrently.
    pub fn has_decoded_values(&self) -> bool {
        self.values.get().is_some()
    }
    /// Check the entire logical decoded size before accessing/materializing it.
    /// The limit concerns F32 payload; retained packed bytes are additional.
    /// This limit also applies to dense and already decoded weights. It is
    /// not a bound on total process memory or concurrent decoding scratch.
    pub fn try_values_with_budget(&self, max_decoded_bytes: usize) -> Result<&[f32]> {
        let bytes = self
            .rows
            .checked_mul(self.cols)
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .ok_or_else(|| Error::Shape("decoded matrix byte size overflow".into()))?;
        if bytes > max_decoded_bytes {
            return Err(Error::Shape(format!(
                "decoded matrix requires {bytes} bytes, exceeding budget {max_decoded_bytes}"
            )));
        }
        self.try_values()
    }
    /// Explicitly materialize a stable F32 view. On a packed matrix this
    /// allocates rows * cols * 4 bytes on first access. Use read_row for
    /// token lookup and multiply for projection without the full cache.
    pub fn try_values(&self) -> Result<&[f32]> {
        if let Some(values) = self.values.get() {
            return Ok(values);
        }
        let (dtype, bytes) = self
            .packed
            .as_ref()
            .ok_or_else(|| Error::Shape("missing matrix payload".into()))?;
        let decoded = llama_quant::dequantize(*dtype, bytes, self.rows * self.cols)
            .map_err(|e| Error::Shape(e.to_string()))?;
        // A concurrent reader may already have cached the same immutable
        // values. Never publish a partial allocation or cache an error.
        let _ = self.values.set(decoded);
        Ok(self
            .values
            .get()
            .expect("initialized by this or another reader"))
    }
    /// Infallible compatibility view. As with Vec::clone, the caller must
    /// have room for the allocation. Prefer try_values for large inputs.
    pub fn values(&self) -> &[f32] {
        self.try_values()
            .expect("unable to allocate the full F32 matrix view")
    }
    fn check_row(&self, row: usize) -> Result<()> {
        if row >= self.rows {
            return Err(Error::Shape(format!(
                "row {row} outside {} rows",
                self.rows
            )));
        }
        Ok(())
    }
    /// Borrowing a row retains an F32 view for the lifetime of this matrix.
    /// Call read_row instead for a bounded, owned row from packed storage.
    pub fn row(&self, row: usize) -> Result<&[f32]> {
        self.check_row(row)?;
        Ok(&self.try_values()?[row * self.cols..(row + 1) * self.cols])
    }
    /// Copy or decode exactly one row; never materialize all packed values.
    pub fn read_row(&self, row: usize) -> Result<Vec<f32>> {
        self.check_row(row)?;
        if let Some(values) = self.values.get() {
            let mut out = Vec::new();
            out.try_reserve_exact(self.cols)
                .map_err(|_| Error::Shape("row allocation".into()))?;
            out.extend_from_slice(&values[row * self.cols..(row + 1) * self.cols]);
            return Ok(out);
        }
        let (dtype, bytes) = self
            .packed
            .as_ref()
            .ok_or_else(|| Error::Shape("missing matrix payload".into()))?;
        // Constructors checked row width, alignment and total byte count.
        let stride = bytes.len() / self.rows;
        llama_quant::dequantize(*dtype, &bytes[row * stride..(row + 1) * stride], self.cols)
            .map_err(|e| Error::Shape(e.to_string()))
    }
    pub fn multiply(&self, input: &[f32]) -> Result<Vec<f32>> {
        if input.len() != self.cols {
            return Err(Error::Shape(format!(
                "matrix expected {} inputs, got {}",
                self.cols,
                input.len()
            )));
        }
        finite(input, "matrix input")?;
        // A packed projection never requests or retains a dense view.
        // Only reuse an explicitly published F16 view: unlike e.g. BF16
        // and F8, its dot contract is exactly the dense scalar operation.
        let output = match (&self.packed, self.values.get()) {
            (None | Some((llama_quant::DType::F16, _)), Some(values)) => {
                let mut out = Vec::new();
                out.try_reserve_exact(self.rows).map_err(|_| {
                    Error::Shape(llama_quant::QuantError::AllocationFailed.to_string())
                })?;
                out.extend(values.chunks_exact(self.cols).map(|row| {
                    row.iter()
                        .zip(input)
                        // Positive zero seed; round each product before the
                        // sequential binary64 accumulation, not after it.
                        .fold(0.0f64, |sum, (a, b)| sum + f64::from(a * b))
                        as f32
                }));
                out
            }
            (Some((dtype, bytes)), _) => {
                llama_quant::matvec(*dtype, bytes, self.rows, self.cols, input)
                    .map_err(|e| Error::Shape(e.to_string()))?
            }
            (None, None) => return Err(Error::Shape("missing matrix payload".into())),
        };
        finite(&output, "matrix output")?;
        Ok(output)
    }
    pub(crate) fn shape(&self, rows: usize, cols: usize, name: &str) -> Result<()> {
        if self.rows == rows && self.cols == cols {
            Ok(())
        } else {
            Err(Error::Shape(format!(
                "{name}: expected {rows} x {cols}, got {} x {}",
                self.rows, self.cols
            )))
        }
    }
}
pub(crate) fn finite(values: &[f32], name: &str) -> Result<()> {
    if values.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(Error::NonFinite(name.into()))
    }
}
pub(crate) fn vector(values: &[f32], len: usize, name: &str) -> Result<()> {
    if values.len() != len {
        return Err(Error::Shape(format!(
            "{name}: expected {len} values, got {}",
            values.len()
        )));
    }
    finite(values, name)
}
pub(crate) fn optional_bias(bias: &Option<Vec<f32>>, len: usize, name: &str) -> Result<()> {
    if let Some(bias) = bias {
        vector(bias, len, name)?;
    }
    Ok(())
}
pub(crate) fn add(a: &mut [f32], b: &[f32]) {
    debug_assert_eq!(a.len(), b.len());
    for (a, b) in a.iter_mut().zip(b) {
        *a += b;
    }
}
pub(crate) fn bias(a: &mut [f32], bias: &Option<Vec<f32>>) {
    if let Some(b) = bias {
        add(a, b);
    }
}
pub(crate) fn scale_projection(values: &mut [f32], factor: f32) {
    if factor != 1.0 {
        for x in values {
            *x *= factor;
        }
    }
}

fn rms_scale(input: &[f32], epsilon: f32) -> Result<f32> {
    // GGML scalar norm accumulates squares in ggml_float (double) and rounds
    // the mean to float before adding epsilon.
    let sum: f64 = input.iter().map(|x| (*x * *x) as f64).sum();
    let scale = 1.0 / ((sum / input.len() as f64) as f32 + epsilon).sqrt();
    if !scale.is_finite() || scale <= 0.0 {
        return Err(Error::NonFinite("RMS normalization scale".into()));
    }
    Ok(scale)
}
pub(crate) fn rms_normalize_unweighted(input: &mut [f32], epsilon: f32) -> Result<()> {
    let scale = rms_scale(input, epsilon)?;
    for x in &mut *input {
        *x *= scale;
    }
    finite(input, "unweighted RMS normalization")
}
pub(crate) fn rms_norm(input: &[f32], weight: &[f32], epsilon: f32) -> Result<Vec<f32>> {
    let scale = rms_scale(input, epsilon)?;
    let output: Vec<f32> = input
        .iter()
        .zip(weight)
        .map(|(x, w)| x * scale * w)
        .collect();
    finite(&output, "RMS normalization output")?;
    Ok(output)
}
pub(crate) fn layer_norm(
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
    epsilon: f32,
) -> Result<Vec<f32>> {
    if input.is_empty() || input.len() != weight.len() || input.len() != bias.len() {
        return Err(Error::Shape("invalid layer normalization row".into()));
    }
    let mut centered = layer_norm_bare(input, epsilon)?;
    for ((value, weight), bias) in centered.iter_mut().zip(weight).zip(bias) {
        *value = *value * weight + bias;
    }
    finite(&centered, "layer normalization output")?;
    Ok(centered)
}
pub(crate) fn layer_norm_bare(input: &[f32], epsilon: f32) -> Result<Vec<f32>> {
    if input.is_empty() {
        return Err(Error::Shape("empty layer normalization row".into()));
    }
    let mean = input.iter().map(|x| *x as f64).sum::<f64>() as f32 / input.len() as f32;
    let mut centered = Vec::new();
    centered
        .try_reserve_exact(input.len())
        .map_err(|_| Error::InvalidState("layer normalization allocation failed".into()))?;
    centered.extend_from_slice(input);
    // Source cvar selects its own SSE2 grouped F32 square sum on GNU x64.
    // Return is F64; the NORM graph casts variance once before adding epsilon.
    let variance = native_rows::center_f32_and_variance(&mut centered, mean) as f32;
    let scale = (variance + epsilon).sqrt().recip();
    if !scale.is_finite() || scale <= 0.0 {
        return Err(Error::NonFinite("layer normalization scale".into()));
    }
    for value in &mut centered {
        *value *= scale;
    }
    finite(&centered, "layer normalization output")?;
    Ok(centered)
}
pub(crate) fn gelu(x: f32) -> f32 {
    // The frozen CPU vec.h unconditionally enables GGML_GELU_FP16. Its F32
    // operator uses an F16-indexed / F16-valued table between -10 and 10.
    // Recompute the same table entry in Rust rather than keeping a foreign
    // implementation or silently substituting higher-precision GELU.
    if x <= -10.0 {
        return 0.0;
    }
    if x >= 10.0 {
        return x;
    }
    let x = round_f16(x);
    round_f16(0.5 * x * (1.0 + (0.797_884_6 * x * (1.0 + 0.044_715 * x * x)).tanh()))
}
fn round_f16(x: f32) -> f32 {
    let bits = x.to_bits();
    let magnitude = bits & 0x7fff_ffff;
    if magnitude < 0x3880_0000 {
        return ((x as f64 * 16_777_216.0).round_ties_even() / 16_777_216.0) as f32;
    }
    if magnitude >= 0x7f80_0000 {
        return x;
    }
    let rounded = (magnitude + 0xfff + ((magnitude >> 13) & 1)) & !0x1fff;
    if rounded >= 0x4780_0000 {
        f32::from_bits((bits & 0x8000_0000) | 0x7f80_0000)
    } else {
        f32::from_bits((bits & 0x8000_0000) | rounded)
    }
}
pub(crate) fn softplus(x: f32) -> f32 {
    // The frozen ggml_compute_softplus_f32 rounds 1 + exp(x) to F32 before log.
    // log1p(exp(x)) changes small deltas and therefore persistent SSM state.
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}
pub(crate) fn softmax(values: &mut [f32]) -> Result<()> {
    if values.is_empty() {
        return Err(Error::Shape("empty attention row".into()));
    }
    if values
        .iter()
        .any(|value| value.is_nan() || *value == f32::INFINITY)
    {
        return Err(Error::NonFinite("attention scores".into()));
    }
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        return Err(Error::NonFinite(
            "attention row has no unmasked values".into(),
        ));
    }
    let sum = native_rows::softmax_exp_sum_f32_in_place(values, max);
    if !sum.is_finite() || sum <= 0.0 {
        return Err(Error::NonFinite("attention normalization sum".into()));
    }
    let inverse = (1.0 / sum) as f32;
    for x in values {
        *x *= inverse;
    }
    Ok(())
}

/// Columns occupied by gathered K/V rows inside the original softmax row.
///
/// GGML keeps empty, unrelated-sequence, future and padded columns in place.
/// Removing them changes SSE2 four-lane grouping and the normalization sum.
/// An absent index map denotes contiguous columns starting at zero. The caller
/// supplies the original row width; it is never inferred from visible rows.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AttentionLayout<'a> {
    pub row_len: usize,
    pub columns: Option<&'a [usize]>,
}
impl AttentionLayout<'_> {
    /// Dense non-flash graph rows use a multiple of 256 columns, including
    /// BERT/no-cache attention. Zero and overflowing lengths are rejected.
    pub fn contiguous_padded(count: usize) -> Result<Self> {
        if count == 0 {
            return Err(Error::Shape("empty attention row".into()));
        }
        let row_len = count
            .checked_add(255)
            .map(|n| n / 256 * 256)
            .ok_or_else(|| Error::Shape("attention padding overflow".into()))?;
        Ok(Self {
            row_len,
            columns: None,
        })
    }
    fn validate(self, count: usize) -> Result<()> {
        if self.row_len == 0 || count == 0 || count > self.row_len {
            return Err(Error::Shape("invalid attention row width".into()));
        }
        if let Some(columns) = self.columns
            && (columns.len() != count
                || columns.last().is_some_and(|&column| column >= self.row_len)
                || columns.windows(2).any(|pair| pair[0] >= pair[1]))
        {
            return Err(Error::Shape("invalid attention physical columns".into()));
        }
        Ok(())
    }
    fn column(self, row: usize) -> usize {
        self.columns.map_or(row, |columns| columns[row])
    }
}

/// Attention with dense contiguous source columns, including GQA. Strict
/// sequential contexts and no-cache encoders use this path. NativeContext
/// supplies its physical hole/stream layout through attention_with_layout.
pub(crate) fn attention(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    scale: f32,
) -> Result<Vec<f32>> {
    let width = kv_heads
        .checked_mul(head_dim)
        .filter(|&width| width != 0)
        .ok_or_else(|| Error::Shape("invalid attention KV width".into()))?;
    attention_with_layout(
        query,
        keys,
        values,
        heads,
        kv_heads,
        head_dim,
        scale,
        AttentionLayout::contiguous_padded(keys.len() / width)?,
    )
}

/// Execute the original full softmax row while storing only visible K/V rows.
/// The grouped shape arguments retain the source head/GQA mapping explicitly.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_with_layout(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    scale: f32,
    layout: AttentionLayout<'_>,
) -> Result<Vec<f32>> {
    attention_with_policy(
        query,
        keys,
        values,
        heads,
        kv_heads,
        head_dim,
        scale,
        layout,
        AttentionPolicy::default(),
    )
}

/// A sliding layer masks older rows before the softmax but does not move
/// physical columns. An optional cap applies to the unmasked QK logits only.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct AttentionPolicy {
    pub window: Option<usize>,
    pub cap: Option<f32>,
    /// Physical spacing between rows, at least the active KV width.
    pub kv_stride: Option<usize>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_with_policy(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    scale: f32,
    layout: AttentionLayout<'_>,
    policy: AttentionPolicy,
) -> Result<Vec<f32>> {
    let kv_width = kv_heads
        .checked_mul(head_dim)
        .filter(|&width| width != 0)
        .ok_or_else(|| Error::Shape("invalid attention KV width".into()))?;
    let stride = policy.kv_stride.unwrap_or(kv_width);
    if heads == 0
        || stride < kv_width
        || !heads.is_multiple_of(kv_heads)
        || heads.checked_mul(head_dim) != Some(query.len())
        || keys.len() != values.len()
        || !keys.len().is_multiple_of(stride)
        || !scale.is_finite()
    {
        return Err(Error::Shape("invalid attention tensor shape".into()));
    }
    let count = keys.len() / stride;
    layout.validate(count)?;
    let first = match policy.window {
        Some(0) => return Err(Error::Shape("empty sliding attention window".into())),
        Some(length) => count.saturating_sub(length),
        None => 0,
    };
    if policy
        .cap
        .is_some_and(|x| !x.is_finite() || x <= 0.0 || !x.recip().is_finite())
    {
        return Err(Error::Shape("invalid attention soft cap".into()));
    }
    // Frozen scalar ggml_vec_dot_f32 rounds each product to F32, then sums
    // in ggml_float (F64). This applies to QK and probability-times-V.
    let mut output = Vec::new();
    output
        .try_reserve_exact(query.len())
        .map_err(|_| Error::InvalidState("attention output allocation failed".into()))?;
    output.resize(query.len(), 0.0f64);
    let mut scores = Vec::new();
    scores
        .try_reserve_exact(layout.row_len)
        .map_err(|_| Error::InvalidState("attention row allocation failed".into()))?;
    scores.resize(layout.row_len, f32::NEG_INFINITY);
    for head in 0..heads {
        scores.fill(f32::NEG_INFINITY);
        let kv_head = head / (heads / kv_heads);
        let q = &query[head * head_dim..(head + 1) * head_dim];
        for token in first..count {
            let offset = token * stride + kv_head * head_dim;
            let dot = q
                .iter()
                .zip(&keys[offset..offset + head_dim])
                .map(|(a, b)| f64::from(a * b))
                .sum::<f64>() as f32;
            if !dot.is_finite() {
                return Err(Error::NonFinite("attention dot product".into()));
            }
            let score = policy
                .cap
                .map_or(dot, |limit| (dot * limit.recip()).tanh() * limit)
                * scale;
            if !score.is_finite() {
                return Err(Error::NonFinite("attention score".into()));
            }
            scores[layout.column(token)] = score;
        }
        softmax(&mut scores)?;
        for token in first..count {
            let probability = scores[layout.column(token)];
            let offset = token * stride + kv_head * head_dim;
            for d in 0..head_dim {
                output[head * head_dim + d] += f64::from(probability * values[offset + d]);
            }
        }
    }
    let mut result = Vec::new();
    result
        .try_reserve_exact(output.len())
        .map_err(|_| Error::InvalidState("attention result allocation failed".into()))?;
    result.extend(output.into_iter().map(|x| x as f32));
    finite(&result, "attention output")?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn attention_masks_and_physical_layout_bounds_fail_safely() {
        let mut row = [0.0, f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
        softmax(&mut row).unwrap();
        assert_eq!(row, [1.0, 0.0, 0.0, 0.0]);
        for mut invalid in [
            [f32::NEG_INFINITY; 4],
            [0.0, f32::INFINITY, 0.0, 0.0],
            [0.0, f32::NAN, 0.0, 0.0],
        ] {
            let before = invalid.map(f32::to_bits);
            assert!(softmax(&mut invalid).is_err());
            assert_eq!(before, invalid.map(f32::to_bits));
        }
        let query = [0.5, 1.0];
        let keys = [1.0, 2.0, 3.0, 4.0];
        for columns in [&[0, 0][..], &[1, 0], &[0, 4], &[0]] {
            assert!(
                attention_with_layout(
                    &query,
                    &keys,
                    &keys,
                    1,
                    1,
                    2,
                    1.0,
                    AttentionLayout {
                        row_len: 4,
                        columns: Some(columns)
                    },
                )
                .is_err()
            );
        }
        for row_len in [0, 1, usize::MAX] {
            assert!(
                attention_with_layout(
                    &query,
                    &keys,
                    &keys,
                    1,
                    1,
                    2,
                    1.0,
                    AttentionLayout {
                        row_len,
                        columns: None
                    },
                )
                .is_err()
            );
        }
        assert!(AttentionLayout::contiguous_padded(0).is_err());
        assert!(AttentionLayout::contiguous_padded(usize::MAX).is_err());
        assert!(layer_norm(&[], &[], &[], 1e-5).is_err());
        assert!(layer_norm(&[1.0], &[], &[0.0], 1e-5).is_err());
    }
    #[test]
    fn half_rounding_handles_normal_and_subnormal_ties_even() {
        assert_eq!(round_f16(1.0 + 1.0 / 2048.0), 1.0);
        assert_eq!(round_f16(1.0 + 3.0 / 2048.0), 1.0 + 2.0 / 1024.0);
        assert_eq!(round_f16(1.0 / 33_554_432.0), 0.0);
        assert_eq!(round_f16(3.0 / 33_554_432.0), 2.0 / 16_777_216.0);
        assert_eq!(
            round_f16(-1.0 / 33_554_432.0).to_bits(),
            (-0.0f32).to_bits()
        );
        assert_eq!(gelu(-10.0), 0.0);
        assert_eq!(gelu(10.0), 10.0);
    }
    #[test]
    fn overflowing_normalization_cannot_silently_create_zero_embeddings() {
        assert!(rms_norm(&[f32::MAX; 4], &[1.0; 4], 1e-5).is_err());
        assert!(layer_norm(&[f32::MAX; 4], &[1.0; 4], &[0.0; 4], 1e-5).is_err());
    }
}

#[cfg(test)]
mod packed_matrix_tests {
    use super::*;
    use llama_quant::DType;
    #[test]
    fn dense_f32_uses_the_same_positive_zero_seed_as_the_scalar_dot() {
        // All terms of rows 0 and 1 round to -0.0 in F32. Starting the
        // reduction at -0.0 would leak its sign into weighted MoE slots.
        // Row 2 also distinguishes a double accumulator from an F32 sum.
        let tiny = f32::from_bits(1);
        let weights = [
            0.0,
            -0.0,
            0.0,
            tiny,
            -tiny,
            tiny,
            -67_108_864.0,
            2.0,
            67_108_864.0,
        ];
        let input = [-0.5, 0.5, -0.5];
        for row in weights[..6].as_chunks::<3>().0 {
            for (&x, y) in row.iter().zip(input) {
                assert_eq!((x * y).to_bits(), (-0.0f32).to_bits());
            }
        }
        let raw: Vec<_> = weights.iter().copied().flat_map(f32::to_le_bytes).collect();
        let scalar = llama_quant::matvec(llama_quant::DType::F32, &raw, 3, 3, &input).unwrap();
        for actual in [
            scalar,
            Matrix::new(3, 3, weights.to_vec())
                .unwrap()
                .multiply(&input)
                .unwrap(),
            Matrix::from_quantized(3, 3, llama_quant::DType::F32, raw)
                .unwrap()
                .multiply(&input)
                .unwrap(),
        ] {
            assert_eq!(
                actual.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
                [0, 0, 1.0f32.to_bits()]
            );
        }
    }

    #[test]
    fn streaming_fingerprints_and_rows_match_the_dense_view_for_every_cpu_dtype() {
        use crate::Fingerprint;
        let mut supported = 0;
        for dtype in DType::ALL {
            if llama_quant::matvec_activation_dtype(dtype).is_err() {
                continue;
            }
            // More than one scratch chunk per row and a partial last chunk.
            // Small finite scale bit patterns differ for each row.
            let (rows, cols) = (7, 17 * 256);
            let stride = dtype.row_bytes(cols).unwrap();
            let mut bytes = vec![0; rows * stride];
            for (i, row) in bytes.chunks_exact_mut(stride).enumerate() {
                row.fill(0x21 + i as u8);
            }
            let all = llama_quant::dequantize(dtype, &bytes, rows * cols).unwrap();
            let mut previous = Fingerprint::new();
            previous.usize(rows);
            previous.usize(cols);
            previous.floats(&all);
            if dtype != DType::F32 {
                previous.bytes(b"packed-matvec-v1");
                previous.bytes(&dtype.id().to_le_bytes());
                previous.usize(bytes.len());
                previous.bytes(&bytes);
            }
            let expected = previous.finish();
            let matrix = Matrix::from_quantized(rows, cols, dtype, bytes).unwrap();
            let before = matrix.owned_bytes().unwrap();
            let uncached = matrix.try_clone().unwrap();
            let digest = || {
                let mut h = Fingerprint::new();
                h.matrix(&matrix);
                h.finish()
            };
            assert_eq!(digest(), expected, "{dtype:?}");
            assert!(matrix.read_row(rows).is_err());
            assert!(matrix.row(usize::MAX).is_err());
            for r in [6, 2, 0, 4, 5, 1, 3] {
                let values = matrix.read_row(r).unwrap();
                assert!(
                    values
                        .iter()
                        .zip(&all[r * cols..(r + 1) * cols])
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{dtype:?} row {r}"
                );
            }
            assert_eq!(matrix.owned_bytes().unwrap(), before);
            if dtype != DType::F32 {
                assert_eq!(before, rows * stride);
            }
            let payload = rows * cols * size_of::<f32>();
            let dense = dtype == DType::F32;
            assert_eq!(matrix.has_decoded_values(), dense);
            assert!(matches!(
                matrix.try_values_with_budget(payload - 1),
                Err(Error::Shape(_))
            ));
            assert_eq!(matrix.has_decoded_values(), dense);
            assert_eq!(matrix.owned_bytes().unwrap(), before);
            let view = matrix.try_values_with_budget(payload).unwrap();
            assert_eq!(view.len(), all.len());
            assert!(
                view.iter()
                    .zip(&all)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            assert!(matrix.has_decoded_values());
            assert!(matrix.try_values_with_budget(payload - 1).is_err());
            assert!(std::ptr::eq(view, matrix.values()));
            assert_eq!(matrix.try_values().unwrap(), all);
            assert_eq!(matrix.row(1).unwrap(), &all[cols..2 * cols]);
            assert_eq!(matrix, uncached, "cache must be observationally irrelevant");
            assert_eq!(digest(), expected);
            assert_eq!(matrix.try_clone().unwrap(), uncached);
            assert_eq!(
                matrix.owned_bytes().unwrap(),
                before
                    + if dtype == DType::F32 {
                        0
                    } else {
                        rows * cols * 4
                    }
            );
            supported += 1;
        }
        assert_eq!(supported, 29);
    }

    #[test]
    fn explicit_budgets_preserve_packed_projection_bits_before_and_after_decode() {
        let (rows, cols) = (4, 256);
        let weights: Vec<_> = (0..rows * cols)
            .map(|i| ((i * 31 % 113) as f32 - 56.0) / 17.0)
            .collect();
        let input: Vec<_> = (0..cols).map(|i| (i as f32 * 0.137).cos()).collect();
        let bits = |x: &[f32]| x.iter().copied().map(f32::to_bits).collect::<Vec<_>>();
        for dtype in [
            DType::F16,
            DType::BF16,
            DType::Q4_0,
            DType::Q8_0,
            DType::Q4_K,
            DType::Q6_K,
        ] {
            let bytes = llama_quant::quantize(dtype, &weights).unwrap();
            let view = llama_quant::dequantize(dtype, &bytes, rows * cols).unwrap();
            let expected = llama_quant::matvec(dtype, &bytes, rows, cols, &input).unwrap();
            let matrix = Matrix::from_quantized(rows, cols, dtype, bytes).unwrap();
            let twin = matrix.try_clone().unwrap();
            let original = matrix.owned_bytes().unwrap();
            let cap = rows * cols * size_of::<f32>();
            assert_eq!(
                bits(&matrix.multiply(&input).unwrap()),
                bits(&expected),
                "{dtype:?}"
            );
            assert!(matrix.try_values_with_budget(cap - 1).is_err());
            assert!(!matrix.has_decoded_values());
            assert_eq!(matrix.owned_bytes().unwrap(), original);
            assert_eq!(
                bits(matrix.try_values_with_budget(cap).unwrap()),
                bits(&view)
            );
            assert!(matrix.has_decoded_values());
            assert_eq!(matrix.owned_bytes().unwrap(), original + cap);
            assert!(!twin.has_decoded_values());
            assert_eq!(matrix, twin);
            assert_eq!(
                bits(&matrix.multiply(&input).unwrap()),
                bits(&expected),
                "{dtype:?}"
            );
        }
    }

    #[test]
    fn packed_validation_rejects_nonfinite_values_past_the_last_full_chunk() {
        for (dtype, bits) in [(DType::F16, 0x7c00u16), (DType::BF16, 0x7fc0)] {
            let mut bytes = vec![0; 2 * 8193];
            bytes[2 * 8192..].copy_from_slice(&bits.to_le_bytes());
            assert!(matches!(
                Matrix::from_quantized(3, 2731, dtype, bytes),
                Err(crate::Error::NonFinite(_))
            ));
        }
        let mut bytes = vec![0; 129 * DType::Q4_0.type_size()];
        let scale = 128 * DType::Q4_0.type_size();
        bytes[scale..scale + 2].copy_from_slice(&0x7c00u16.to_le_bytes());
        assert!(matches!(
            Matrix::from_quantized(129, 32, DType::Q4_0, bytes),
            Err(crate::Error::NonFinite(_))
        ));
    }

    #[test]
    fn simultaneous_readers_share_one_stable_compatibility_view() {
        let weights: Vec<_> = (0..8192).map(|i| (i as f32 - 200.) / 8192.).collect();
        let bytes = llama_quant::quantize(DType::Q8_0, &weights).unwrap();
        let matrix = Matrix::from_quantized(128, 64, DType::Q8_0, bytes).unwrap();
        let start = std::sync::Barrier::new(4);
        std::thread::scope(|scope| {
            let workers: Vec<_> = (0..4)
                .map(|i| {
                    scope.spawn({
                        let start = &start;
                        let m = &matrix;
                        move || {
                            let row = m.read_row(i).unwrap();
                            start.wait();
                            let cap = 8192 * size_of::<f32>();
                            assert!(m.try_values_with_budget(cap - 1).is_err());
                            let bounded = m.try_values_with_budget(cap).unwrap();
                            let values = m.try_values().unwrap();
                            assert!(std::ptr::eq(bounded, values));
                            assert_eq!(&values[i * 64..(i + 1) * 64], &row);
                            values.as_ptr() as usize
                        }
                    })
                })
                .collect();
            for worker in workers {
                assert_eq!(worker.join().unwrap(), matrix.values().as_ptr() as usize);
            }
        });
    }

    #[test]
    fn packed_matrix_preserves_storage_and_native_activation_quantization() {
        let weights = (0..64)
            .map(|i| (i % 7) as f32 * 0.7 - 2.0)
            .collect::<Vec<_>>();
        let input = (0..32).map(|i| (i as f32 * 0.31).sin()).collect::<Vec<_>>();
        let bytes = llama_quant::quantize(DType::Q4_0, &weights).unwrap();
        let decoded = llama_quant::dequantize(DType::Q4_0, &bytes, 64).unwrap();
        let packed = Matrix::from_quantized(2, 32, DType::Q4_0, bytes.clone()).unwrap();
        let dense = Matrix::new(2, 32, decoded.clone()).unwrap();
        assert_eq!(packed.values(), decoded);
        assert_eq!(packed.row(1).unwrap(), &decoded[32..]);
        assert_eq!(packed.storage_identity(), Some((2, bytes.as_slice())));
        assert_eq!(dense.storage_identity(), None);
        assert_eq!(
            packed.multiply(&input).unwrap(),
            llama_quant::matvec(DType::Q4_0, &bytes, 2, 32, &input).unwrap()
        );
        assert!(
            (packed.multiply(&input).unwrap()[0] - dense.multiply(&input).unwrap()[0]).abs() > 1e-4
        );
        assert_eq!(packed.clone(), packed);
    }
    #[test]
    fn every_source_cpu_weight_type_loads_and_executes_through_matrix() {
        let mut supported = 0;
        for dtype in DType::ALL {
            if llama_quant::matvec_activation_dtype(dtype).is_err() {
                continue;
            }
            let cols = dtype.block_size();
            let matrix =
                Matrix::from_quantized(1, cols, dtype, vec![0; dtype.type_size()]).unwrap();
            assert_eq!(matrix.storage_dtype(), dtype);
            assert_eq!(
                matrix.multiply(&vec![1.0; cols]).unwrap(),
                vec![0.0],
                "{dtype:?}"
            );
            supported += 1;
        }
        assert_eq!(supported, 29);
    }
    #[test]
    fn unsupported_dot_types_are_rejected_at_load() {
        assert!(matches!(
            Matrix::from_quantized(1, 256, DType::Q8_K, vec![0; 292]),
            Err(Error::Unsupported(_))
        ));
        assert!(Matrix::from_quantized(1, 31, DType::Q4_0, vec![0; 18]).is_err());
        assert!(Matrix::from_quantized(1, 32, DType::Q4_0, vec![0; 17]).is_err());
    }
}

#[cfg(test)]
mod native_attention_tests {
    use super::attention;

    /// Captured from the original DLL's unmodified BERT graph. Inputs and
    /// expected results come from the reference, including later-layer inputs,
    /// so an earlier Rust error cannot contaminate the fixture.
    #[test]
    fn twelve_bert_layers_match_original_scalar_attention() {
        let bytes = include_bytes!("../tests/fixtures/bert-attention-reference.bin");
        assert_eq!(&bytes[..8], b"RLAATTN1");
        let mut offset = 8usize;
        let read_u32 = |offset: &mut usize| {
            let value = u32::from_le_bytes(bytes[*offset..*offset + 4].try_into().unwrap());
            *offset += 4;
            value as usize
        };
        let read_floats = |offset: &mut usize, count: usize| {
            let values: Vec<f32> = bytes[*offset..*offset + count * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            *offset += count * 4;
            values
        };
        let layers = read_u32(&mut offset);
        assert_eq!(layers, 12);
        let mut compared = 0usize;
        for layer in 0..layers {
            let heads = read_u32(&mut offset);
            let kv_heads = read_u32(&mut offset);
            let head_dim = read_u32(&mut offset);
            let count = read_u32(&mut offset);
            assert_eq!((heads, kv_heads, head_dim, count), (12, 12, 32, 10));
            let width = heads * head_dim;
            let q = read_floats(&mut offset, count * width);
            let k = read_floats(&mut offset, count * kv_heads * head_dim);
            let v = read_floats(&mut offset, count * kv_heads * head_dim);
            let expected = read_floats(&mut offset, count * width);
            let scale = (head_dim as f32).sqrt().recip();
            for (token, query) in q.chunks_exact(width).enumerate() {
                let actual = attention(query, &k, &v, heads, kv_heads, head_dim, scale)
                    .expect("valid reference attention");
                for (dimension, (&a, &e)) in actual
                    .iter()
                    .zip(&expected[token * width..(token + 1) * width])
                    .enumerate()
                {
                    let error = (f64::from(a) - f64::from(e)).abs();
                    let tolerance = 1e-6 + 1e-6 * f64::from(e).abs();
                    assert!(
                        a.is_finite() && error <= tolerance,
                        "layer {layer}, token {token}, dimension {dimension}: {a} vs {e}"
                    );
                    compared += 1;
                }
            }
        }
        assert_eq!(offset, bytes.len());
        assert_eq!(compared, 46_080);
    }
}
