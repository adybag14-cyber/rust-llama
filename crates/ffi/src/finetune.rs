//! A safe front end to the same dense CPU trainer used by the two C entry
//! points. No C handles, dynamic libraries or spawned helper processes.
//! Dataset and rate semantics: examples/training/finetune.cpp, common/common.cpp.
//! Copyright (c) 2023–2026 The llama.cpp authors, MIT license.
#![forbid(unsafe_code)]

use crate::Result;
use llama_gguf::{GgufSet, Limits, ShardLimits};
use llama_model_runtime::llama::training::{Optimizer, Parameters, Report, Schedule, Trainer};
use options::{Corpus, Options};
use std::{
    ffi::OsString,
    fs::{self, File},
    io::{self, Read, Write},
    path::{Path, PathBuf},
};

mod options;
#[cfg(test)]
mod tests;

const MAX_TEXT: usize = 65_536;
const MAX_WINDOWS: usize = 4096;

fn regular(path: &Path) -> Result<File> {
    let check = |meta: fs::Metadata| {
        if meta.is_file() {
            Ok(())
        } else {
            Err(format!("expected a regular file: {}", path.display()))
        }
    };
    check(fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?)?;
    let f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    check(f.metadata().map_err(|e| e.to_string())?)?;
    Ok(f)
}

fn load(path: &Path) -> Result<crate::ModelHandle> {
    // Parse the same open handle that supplies the weights. Limit the header
    // separately: a tiny tensor set need not imply a tiny vocabulary.
    let limits = ShardLimits {
        max_shards: 1,
        max_metadata_storage_bytes: 64 << 20,
        gguf: Limits {
            max_metadata_bytes: 32 << 20,
            max_string_bytes: 1 << 20,
            max_array_values: 262144,
            max_total_values: 1 << 20,
            max_tensors: 4096,
            max_metadata_entries: 4096,
            max_tensor_read_bytes: 16_000_000,
        },
    };
    let files = GgufSet::from_file_at(regular(path)?, 0, limits).map_err(|e| e.to_string())?;
    if files
        .metadata()
        .get("general.architecture")
        .and_then(|v| v.as_str())
        != Some("llama")
    {
        return Err("fine-tuning requires a Llama model".into());
    }
    let mut budget = 16_000_000_u64;
    for t in files.tensors() {
        if t.dtype != llama_quant::DType::F32 {
            return Err(format!("training requires F32 weights: {}", t.name));
        }
        budget = budget
            .checked_sub(t.byte_len)
            .ok_or("training model exceeds four million weights")?;
    }
    let handle = crate::model::load_for_training(files)?;
    if handle.data.save_profile.is_none() {
        return Err("this model does not support the dense GGUF checkpoint writer".into());
    }
    Ok(handle)
}

fn read_text(corpus: &Corpus) -> Result<String> {
    let text = match corpus {
        Corpus::Prompt(text) => text.to_owned(),
        Corpus::File(path) => {
            let mut text = String::new();
            regular(path)?
                .take(MAX_TEXT as u64 + 1)
                .read_to_string(&mut text)
                .map_err(|e| format!("could not read UTF-8 corpus: {e}"))?;
            if text.len() > MAX_TEXT {
                return Err("training text is over 65536 bytes".into());
            }
            // The original opens a text stream and drops a single final LF.
            #[cfg(windows)]
            let mut text = text.replace("\r\n", "\n");
            if text.ends_with('\n') {
                text.pop();
            }
            text
        }
    };
    if text.is_empty() || text.len() > MAX_TEXT || text.contains(['\0', '\u{1a}']) {
        return Err("expected 1..65536 bytes of UTF-8 training text without NUL or DOS EOF".into());
    }
    Ok(text)
}

struct Dataset {
    width: usize,
    stride: usize,
    windows: usize,
    split: usize,
}
impl Dataset {
    fn new(width: usize, tokens: usize, opts: &Options) -> Result<Self> {
        if width == 0
            || width > 8192
            || !width.is_multiple_of(256)
            || opts.batch < width
            || opts.micro < width
        {
            return Err("full training requires a 256-aligned context up to 8192, covered by both -b and -ub".into());
        }
        let stride = width / 2;
        // Deliberately no extra final window: this is common_opt_dataset_init.
        // Reject short corpora before subtracting from an unsigned length.
        let windows = tokens.saturating_sub(width + 1) / stride;
        let split = (windows as f32 * (1.0 - opts.validation)) as usize;
        if split == 0 {
            let need = width + 1 + stride;
            return Err(format!(
                "no training windows: {tokens} tokens, need at least {need} before validation; add text or reduce -c / -val-split"
            ));
        }
        if split > windows || windows > MAX_WINDOWS / opts.epochs {
            return Err("training exceeds 4096 total windows across epochs".into());
        }
        Ok(Self {
            width,
            stride,
            windows,
            split,
        })
    }
}

#[derive(Default)]
struct Metrics {
    loss: f64,
    correct: usize,
    examples: usize,
    tokens: usize,
}
impl Metrics {
    fn add(&mut self, batch: &Report) {
        self.loss += f64::from(batch.loss);
        self.correct += batch.correct;
        self.examples += 1;
        self.tokens += batch.predictions.len();
    }
    fn summary(&self) -> String {
        if self.examples == 0 {
            return "none".into();
        }
        format!(
            "loss={:.7} correct={}/{}",
            self.loss / self.examples as f64,
            self.correct,
            self.tokens
        )
    }
}

fn check_output(path: &Path) -> Result<()> {
    if path.file_name().is_none() {
        return Err("missing checkpoint filename".into());
    }
    match fs::symlink_metadata(path) {
        Ok(_) => {
            return Err(format!(
                "output exists; choose a new filename: {}",
                path.display()
            ));
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(format!("cannot inspect output: {e}")),
    }
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    if !parent.is_dir() {
        return Err(format!("no output directory: {}", parent.display()));
    }
    Ok(())
}

fn train(opts: Options, out: &mut impl Write) -> Result<()> {
    check_output(&opts.output)?;
    let text = read_text(&opts.corpus)?;
    let handle = load(&opts.model)?;
    let data = &handle.data;
    let context = match opts.context {
        0 => usize::try_from(data.train_context).map_err(|_| "invalid training context")?,
        n => n,
    }
    .checked_next_multiple_of(256)
    .ok_or("context overflow")?;
    let ids = data
        .vocab
        .tokenizer
        .tokenize(&text, true, false)
        .map_err(|e| e.to_string())?;
    let tokens = ids
        .into_iter()
        .map(u32::try_from)
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|_| "invalid token ID")?;
    let d = Dataset::new(context, tokens.len(), &opts)?;
    let schedule = Schedule {
        context,
        batch: context,
        microbatch: context,
    };
    let mut trainer = Trainer::new(data.runtime()?.as_ref(), schedule, opts.optimizer, |_| {
        Ok(true)
    })
    .map_err(|e| e.to_string())?;
    writeln!(
        out,
        "CPU {:?}: tokens={} context={} stride={} train={} validation={} epochs={}",
        opts.optimizer,
        tokens.len(),
        context,
        d.stride,
        d.split,
        d.windows - d.split,
        opts.epochs
    )
    .map_err(|e| e.to_string())?;
    if opts.dry_run {
        return writeln!(out, "Dry run: no updates, no output file.").map_err(|e| e.to_string());
    }
    let mut lease = crate::training::Lease::new(data)?;
    for epoch in 0..opts.epochs {
        let lr = opts.learning_rate(epoch);
        let params = Parameters {
            adamw_alpha: lr,
            sgd_alpha: lr,
            adamw_decay: opts.decay,
            sgd_decay: opts.decay,
            ..Parameters::default()
        };
        let mut training = Metrics::default();
        let mut validation = Metrics::default();
        for i in 0..d.windows {
            let start = i * d.stride;
            let window = &tokens[start..start + d.width + 1];
            let metrics = if i < d.split {
                &mut training
            } else {
                &mut validation
            };
            trainer
                .sequence(
                    &window[..d.width],
                    &window[1..],
                    i < d.split,
                    || Ok(params),
                    |batch, _| {
                        metrics.add(batch);
                        Ok(())
                    },
                )
                .map_err(|e| format!("epoch {} window {}: {e}", epoch + 1, i + 1))?;
        }
        writeln!(
            out,
            "epoch {}/{} lr={lr:e} updates={} train {} validation {}",
            epoch + 1,
            opts.epochs,
            trainer.updates(),
            training.summary(),
            validation.summary()
        )
        .map_err(|e| e.to_string())?;
    }
    lease.publish(trainer.model())?;
    crate::model_save::save_new(data, &opts.output)?;
    writeln!(out, "Saved {}", opts.output.display())
        .map_err(|e| format!("model saved; output stream failed: {e}"))
}

/// Run the bounded native fine-tuning CLI with arguments **after** the program name.
/// Progress is independent of checkpoint data. An existing output path is never replaced.
pub fn run(
    args: impl IntoIterator<Item = OsString>,
    mut out: impl Write,
) -> std::result::Result<(), String> {
    let mut bounded = Vec::new();
    let mut bytes = 0_usize;
    for arg in args {
        bytes = bytes.saturating_add(arg.len());
        if bytes > 131072 || bounded.len() >= 128 {
            return Err("fine-tuning argument limit".into());
        }
        bounded.push(arg);
    }
    match options::parse(bounded)? {
        Some(opts) => train(opts, &mut out),
        None => writeln!(out, "{}", options::USAGE).map_err(|e| e.to_string()),
    }
}
