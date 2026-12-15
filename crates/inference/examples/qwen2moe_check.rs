//! Compare hash-pinned original Qwen2-MoE captures. This program never writes
//! expected data and requires explicit model, reference and host-profile pins.
use llama_conformance::digest::sha256;
use llama_inference::{LoadOptions, Model};
use llama_model_runtime::{BatchToken, Context, ContextOptions};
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
    fn raw_floats(&mut self, count: usize) -> Result<Vec<f32>> {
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
        Ok(values)
    }
    fn floats(&mut self, count: usize) -> Result<Vec<f32>> {
        let values = self.raw_floats(count)?;
        require(
            values.iter().all(|v| v.is_finite()),
            "nonfinite original reference",
        )?;
        Ok(values)
    }
}
#[derive(Default)]
struct Metrics {
    trace_words: usize,
    trace_nan_words: usize,
    trace_ids: usize,
    model_words: usize,
    model_exact_words: usize,
    maximum_absolute_error: f64,
    maximum_budget_ratio: f64,
}
fn exact(actual: &[f32], expected: &[f32], label: &str, metrics: &mut Metrics) -> Result<()> {
    require(
        actual.len() == expected.len(),
        "expert graph stage length changed",
    )?;
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        if actual.to_bits() != expected.to_bits() {
            return Err(invalid(format!(
                "{label}[{index}]: Rust {:08x}, original {:08x}",
                actual.to_bits(),
                expected.to_bits()
            )));
        }
        metrics.trace_words += 1;
    }
    Ok(())
}
// NaN payload/sign are not a portable contract. Require both observed values
// to be NaN; every finite/infinite value, including signed zero, stays bit exact.
fn ieee(actual: &[f32], expected: &[f32], label: &str, metrics: &mut Metrics) -> Result<()> {
    require(
        actual.len() == expected.len(),
        "shared graph stage length changed",
    )?;
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        if expected.is_nan() {
            require(
                actual.is_nan(),
                &format!("{label}[{index}]: original NaN classification differs"),
            )?;
            metrics.trace_nan_words += 1;
        } else {
            exact(
                &[actual],
                &[expected],
                &format!("{label}[{index}]"),
                metrics,
            )?;
        }
    }
    Ok(())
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
        "usage: qwen2moe_check MODEL.gguf MODEL_SHA256 ORIGINAL.bin ORIGINAL_SHA256 msvc|gnu",
    )?;
    let profile = if cfg!(all(
        target_arch = "x86_64",
        target_os = "windows",
        target_env = "msvc"
    )) {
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
    require(reference.take(8)? == b"QW2MOE1\0", "original capture magic")?;
    let width = reference.count()?;
    let vocabulary = reference.count()?;
    let layers = reference.count()?;
    let experts = reference.count()?;
    let used = reference.count()?;
    let ff = reference.count()?;
    let shared = reference.count()?;
    require(
        (1..=256).contains(&width)
            && (14..=1024).contains(&vocabulary)
            && (1..=4).contains(&layers)
            && (1..=16).contains(&experts)
            && (1..=experts).contains(&used)
            && (1..=512).contains(&ff)
            && (1..=512).contains(&shared),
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
    let llama_model_runtime::Model::Moe(model) = native.as_ref() else {
        return Err(invalid("loader did not select Qwen2-MoE"));
    };
    let config = model.routing();
    require(
        config.kind == llama_model_runtime::moe::MoeKind::Qwen2,
        "loader selected a different router",
    )?;
    let c = &config.attention;
    require(
        (
            c.width,
            c.vocabulary,
            model.layer_count(),
            config.experts,
            config.used,
            c.feed_forward,
            config
                .shared_width
                .ok_or_else(|| invalid("missing shared expert"))?,
        ) == (width, vocabulary, layers, experts, used, ff, shared),
        "loaded model differs from original geometry",
    )?;
    let mut metrics = Metrics::default();
    require(
        reference.count()? == layers * 4,
        "complete original expert input count",
    )?;
    for trace_index in 0..layers * 4 {
        let layer = reference.count()?;
        let variant = reference.count()?;
        require(
            (layer, variant) == (trace_index / 4, trace_index % 4),
            "original expert trace ordering",
        )?;
        let input = reference.floats(width)?;
        let actual = model.trace_qwen2_experts(layer, &input)?;
        exact(
            &actual.router_logits,
            &reference.floats(experts)?,
            "router logits",
            &mut metrics,
        )?;
        exact(
            &actual.probabilities,
            &reference.floats(experts)?,
            "router probabilities",
            &mut metrics,
        )?;
        let mut ids = Vec::with_capacity(used);
        for _ in 0..used {
            let id = reference.word()?;
            require((id as usize) < experts, "original expert index")?;
            ids.push(id as i32);
        }
        require(
            actual.selected_experts == ids,
            "original selected expert slot order differs",
        )?;
        metrics.trace_ids += used;
        exact(
            &actual.selected_weights,
            &reference.floats(used)?,
            "unnormalized selected weights",
            &mut metrics,
        )?;
        exact(
            &actual.weighted_experts,
            &reference.floats(width * used)?,
            "weighted experts",
            &mut metrics,
        )?;
        exact(
            &actual.routed_output,
            &reference.floats(width)?,
            "ordered routed output",
            &mut metrics,
        )?;
        exact(
            &actual.shared_router_logits,
            &reference.floats(1)?,
            "shared router",
            &mut metrics,
        )?;
        ieee(
            &actual.shared_gate,
            &reference.raw_floats(1)?,
            "shared SiLU/input gate",
            &mut metrics,
        )?;
        exact(
            &actual.shared_output,
            &reference.floats(width)?,
            "shared FFN",
            &mut metrics,
        )?;
        ieee(
            &actual.weighted_shared_output,
            &reference.raw_floats(width)?,
            "weighted shared FFN",
            &mut metrics,
        )?;
        ieee(
            &actual.output,
            &reference.raw_floats(width)?,
            "routed plus shared output",
            &mut metrics,
        )?;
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
            let outputs = context.decode_batch(&batch)?;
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
            context.next_position(0) == Some(8),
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
        "{{\"status\":\"passed\",\"profile\":\"{profile}\",\"model_sha256\":\"{}\",\"reference_sha256\":\"{}\",\"trace_words_exact\":{},\"trace_ids_exact\":{},\"trace_nan_words_classified\":{},\"model_words\":{},\"model_words_exact\":{},\"maximum_absolute_error\":{},\"maximum_budget_ratio\":{},\"pretrained_qualified\":false}}",
        args[2],
        args[4],
        metrics.trace_words,
        metrics.trace_ids,
        metrics.trace_nan_words,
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
