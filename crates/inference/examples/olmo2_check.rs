//! Compare hash-pinned original OLMo2 captures. This program never writes
//! expected data and requires explicit model, reference and host-profile pins.
use llama_conformance::digest::sha256;
use llama_inference::{LoadOptions, Model};
use llama_model_runtime::{
    BatchToken, Context, ContextOptions, NativeBatchToken, NativeContext, NativeContextOptions,
    NativeExecutionOptions, NativeKvType, NativeProfile,
};
use std::{error::Error, fs, io, path::Path};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
fn invalid(message: impl Into<String>) -> Box<dyn Error> {
    io::Error::new(io::ErrorKind::InvalidData, message.into()).into()
}
fn require(condition: bool, message: &str) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(invalid(message))
    }
}
struct Reader<'a> {
    bytes: &'a [u8],
    position: usize,
}
impl<'a> Reader<'a> {
    fn take(&mut self, count: usize) -> Result<&'a [u8]> {
        let end = self
            .position
            .checked_add(count)
            .ok_or_else(|| invalid("reference offset overflow"))?;
        let bytes = self
            .bytes
            .get(self.position..end)
            .ok_or_else(|| invalid("truncated original reference"))?;
        self.position = end;
        Ok(bytes)
    }
    fn word(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn count(&mut self) -> Result<usize> {
        Ok(self.word()? as usize)
    }
    fn floats(&mut self, count: usize) -> Result<Vec<f32>> {
        let bytes = self.take(
            count
                .checked_mul(4)
                .ok_or_else(|| invalid("reference array overflow"))?,
        )?;
        let values: Vec<_> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        require(
            values.iter().all(|v| v.is_finite()),
            "nonfinite original reference",
        )?;
        Ok(values)
    }
}
#[derive(Default)]
struct Metrics {
    model_words: usize,
    model_exact_words: usize,
    maximum_absolute_error: f64,
    maximum_budget_ratio: f64,
}
fn model_row(actual: &[f32], expected: &[f32], metrics: &mut Metrics) -> Result<()> {
    require(
        actual.len() == expected.len(),
        "vocabulary row length changed",
    )?;
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        require(actual.is_finite(), "nonfinite Rust model logit")?;
        let delta = (f64::from(actual) - f64::from(expected)).abs();
        let bound = 0.0002 + 0.00002 * f64::from(expected).abs();
        if delta > bound {
            return Err(invalid(format!(
                "logit {index}: Rust {actual}, original {expected}, error {delta} > {bound}"
            )));
        }
        metrics.model_words += 1;
        metrics.model_exact_words += usize::from(actual.to_bits() == expected.to_bits());
        metrics.maximum_absolute_error = metrics.maximum_absolute_error.max(delta);
        metrics.maximum_budget_ratio = metrics.maximum_budget_ratio.max(delta / bound);
    }
    Ok(())
}
fn greedy(values: &[f32]) -> usize {
    let mut best = 0;
    for i in 1..values.len() {
        if values[i] > values[best] {
            best = i;
        }
    }
    best
}
fn pinned(path: &Path, digest: &str) -> Result<Vec<u8>> {
    require(
        digest.len() == 64
            && digest
                .bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
        "lowercase SHA-256 required",
    )?;
    require(
        fs::metadata(path)?.len() < 8 * 1024 * 1024,
        "bounded tiny input size",
    )?;
    let bytes = fs::read(path)?;
    require(sha256(&bytes) == digest, "pinned input changed")?;
    Ok(bytes)
}
pub(crate) fn replay(args: &[String]) -> Result<()> {
    require(
        args.len() == 6,
        "usage: olmo2_check MODEL.gguf MODEL_SHA256 ORIGINAL.bin ORIGINAL_SHA256 msvc|gnu",
    )?;
    let profile = if cfg!(all(target_arch = "x86_64", target_env = "msvc")) {
        "msvc"
    } else if cfg!(all(
        target_arch = "x86_64",
        target_os = "linux",
        target_env = "gnu"
    )) {
        "gnu"
    } else {
        return Err(invalid("original profiles cover MSVC and GNU/Linux only"));
    };
    require(
        args[5] == profile,
        "reference profile differs from the compiled target",
    )?;
    let model_bytes = pinned(Path::new(&args[1]), &args[2])?;
    let bytes = pinned(Path::new(&args[3]), &args[4])?;
    let mut reference = Reader {
        bytes: &bytes,
        position: 0,
    };
    require(reference.take(8)? == b"OLM2OR1\0", "original capture magic")?;
    let width = reference.count()?;
    let vocabulary = reference.count()?;
    let layers = reference.count()?;
    let heads = reference.count()?;
    let kv_heads = reference.count()?;
    let ff = reference.count()?;
    require(
        (2..=256).contains(&width)
            && vocabulary == 512
            && (1..=4).contains(&layers)
            && (1..=8).contains(&heads)
            && (1..=heads).contains(&kv_heads)
            && width.is_multiple_of(heads)
            && (width / heads).is_multiple_of(2)
            && heads.is_multiple_of(kv_heads)
            && (1..=512).contains(&ff),
        "bounded original geometry",
    )?;
    let loaded = Model::load_with_options(
        &args[1],
        &LoadOptions {
            context_length: 64,
            max_decoded_weight_bytes: 64 * 1024 * 1024,
        },
    )?;
    let native = loaded.runtime_model()?;
    let llama_model_runtime::Model::Transformer(model) = native.as_ref() else {
        return Err(invalid("loader did not select OLMo2"));
    };
    require(
        model.architecture().name == "olmo2",
        "loader selected a different transformer",
    )?;
    let c = model.config();
    require(
        (
            c.width,
            c.vocabulary,
            model.layer_count(),
            c.heads,
            c.kv_heads,
            c.feed_forward,
        ) == (width, vocabulary, layers, heads, kv_heads, ff),
        "loaded model differs from original geometry",
    )?;
    let mut metrics = Metrics::default();
    // Exact normalization replay lives in the private model-runtime test module,
    // which calls the same learned-RMS helper used by actual OLMo2 inference.
    // This executable parses and hash-binds these rows but reports only its own
    // full-model comparison, without substituting a second normalization kernel.
    require(
        reference.count()? == 5,
        "complete original normalization row count",
    )?;
    require(
        bytes.len() == 33064 + 12 * (4 * width + width / heads * kv_heads),
        "exact learned-RMS capture size",
    )?;
    for role in 0..5 {
        require(
            reference.count()? == role,
            "original normalization role ordering",
        )?;
        let row_width = if role == 1 { c.kv_width()? } else { width };
        require(
            reference.count()? == row_width,
            "original flat-Q/K or branch norm width",
        )?;
        let epsilon = reference.word()?;
        require(
            epsilon == c.rms_epsilon.to_bits(),
            "normalization epsilon differs",
        )?;
        let _input = reference.floats(row_width)?;
        let weights = reference.floats(row_width)?;
        let scales = model
            .olmo2_rms_rows(0)
            .ok_or_else(|| invalid("missing OLMo2 RMS scale rows"))?;
        let actual_weights = scales[role];
        require(
            weights.len() == actual_weights.len()
                && weights
                    .iter()
                    .zip(actual_weights)
                    .all(|(&a, &b)| a.to_bits() == b.to_bits()),
            "captured learned norm weights differ from loaded model",
        )?;
        let _normalized = reference.floats(row_width)?;
    }
    require(
        reference.count()? == 2,
        "both original cache schedules required",
    )?;
    for schedule_index in 0..2 {
        let expected_schedule: &[usize] = if schedule_index == 0 {
            &[1, 1, 1, 1, 1, 1, 1, 1]
        } else {
            &[4, 1, 1, 1, 1]
        };
        require(
            reference.count()? == expected_schedule.len(),
            "original schedule length",
        )?;
        for &count in expected_schedule {
            require(reference.count()? == count, "original schedule batch size")?;
        }
        require(reference.count()? == 8, "complete original token count")?;
        let mut tokens = Vec::new();
        for _ in 0..8 {
            let token = reference.word()?;
            require((token as usize) < vocabulary, "original token range")?;
            tokens.push(token);
        }
        require(
            tokens == [1, 7, 2, 11, 3, 5, 0, 13],
            "frozen original token sequence",
        )?;
        // The original CPU captures predate the change to YaRN metadata
        // gains in OLMo2. Use that dialect for the entire frozen corpus,
        // never infer a profile from a filename, token or reference value.
        let decoder = |profile| {
            NativeContext::new_with_profile(
                native.clone(),
                NativeContextOptions {
                    context_tokens: 64,
                    maximum_sequences: 1,
                    microbatch_tokens: 8,
                    maximum_batch_tokens: 8,
                    unified: true,
                },
                NativeKvType::F32,
                NativeKvType::F32,
                NativeExecutionOptions::default(),
                profile,
            )
        };
        let mut frozen = decoder(NativeProfile::Frozen)?;
        let mut current = decoder(NativeProfile::Upstream4a32c88f)?;
        let mut context = Context::new(
            native.clone(),
            ContextOptions {
                maximum_sequences: 1,
                microbatch_tokens: 8,
                maximum_batch_tokens: 8,
                max_state_bytes: 8 * 1024 * 1024,
            },
        )?;
        let mut position = 0;
        for &count in expected_schedule {
            let batch: Vec<_> = (0..count)
                .map(|i| BatchToken::token(0, position + i, tokens[position + i]))
                .collect();
            let native_batch: Vec<_> = batch.iter().cloned().map(NativeBatchToken::from).collect();
            let outputs = frozen.decode_batch(&native_batch)?;
            // Also exercise both current interfaces independently. This
            // comparison is not counted as a second original capture.
            let strict = context.decode_batch(&batch)?;
            let modern = current.decode_batch(&native_batch)?;
            require(
                strict.len() == count && modern.len() == count,
                "current output count",
            )?;
            for (a, b) in strict.iter().zip(&modern) {
                let a = a
                    .logits
                    .as_deref()
                    .ok_or_else(|| invalid("strict logits absent"))?;
                let b = b
                    .logits
                    .as_deref()
                    .ok_or_else(|| invalid("current logits absent"))?;
                require(
                    a.len() == vocabulary
                        && b.len() == vocabulary
                        && a.iter()
                            .zip(b)
                            .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits()),
                    "strict and current OLMo2 cache logits differ",
                )?;
            }
            require(outputs.len() == count, "complete Rust output selection")?;
            for output in outputs {
                let logits = output.logits.ok_or_else(|| invalid("Rust logits absent"))?;
                model_row(&logits, &reference.floats(vocabulary)?, &mut metrics)?;
                require(
                    greedy(&logits) == reference.count()?,
                    "original greedy token differs",
                )?;
            }
            position += count;
        }
        require(
            context.next_position(0) == Some(8)
                && current.next_position(0)? == 8
                && frozen.next_position(0)? == 8,
            "Rust cache progression differs",
        )?;
    }
    require(
        reference.position == bytes.len(),
        "unconsumed original reference bytes",
    )?;
    require(
        pinned(Path::new(&args[1]), &args[2])? == model_bytes,
        "model changed during replay",
    )?;
    require(
        pinned(Path::new(&args[3]), &args[4])? == bytes,
        "reference changed during replay",
    )?;
    println!(
        "{{\"status\":\"passed\",\"profile\":\"{profile}\",\"model_sha256\":\"{}\",\"reference_sha256\":\"{}\",\"normalization_rows_present\":5,\"normalization_evaluated\":false,\"model_words\":{},\"model_words_exact\":{},\"maximum_absolute_error\":{},\"maximum_budget_ratio\":{},\"pretrained_qualified\":false}}",
        args[2],
        args[4],
        metrics.model_words,
        metrics.model_exact_words,
        metrics.maximum_absolute_error,
        metrics.maximum_budget_ratio
    );
    Ok(())
}

fn main() -> Result<()> {
    replay(&std::env::args().collect::<Vec<_>>())
}
