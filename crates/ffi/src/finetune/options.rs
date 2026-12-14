//! The bounded CPU subset of common/arg.cpp used by examples/training.
//! Copyright (c) 2023–2026 The llama.cpp authors, MIT license.
use super::*;
use std::{ffi::OsString, str::FromStr};

pub(super) const USAGE: &str = "\
llama-finetune -m MODEL.gguf (-f TEXT | -p PROMPT) -o NEW.gguf [options]

Train all weights of one small, dense F32 Llama model on CPU.
The output must not exist. The source will not be overwritten.

  -c,  --ctx-size N          context (0 = model; rounded up to 256)
  -b,  --batch-size N        logical batch (default 2048)
  -ub, --ubatch-size N       physical batch (default 512)
  -opt, --optimizer NAME     adamw (default) or sgd
  -epochs, --epochs N        number of epochs (default 2)
  -lr, --learning-rate X     initial learning rate (default 1e-5)
  -lr-min, --learning-rate-min X
                             optional positive final rate below the initial rate
  -decay-epochs, --learning-rate-decay-epochs X
                             optional duration for exponential learning-rate decay
  -wd, --weight-decay X      decoupled weight decay in [0,1] (default 0)
  -val-split, --val-split X  fraction held out at the end (default 0.05)
  --dry-run                  validate model, corpus and schedule; write nothing
  -h, --help                 show this text

Both batch sizes must cover one context. Use -c 256 for small models.
See crates/ffi/TRAINING.md for input, model and resource limits.";

pub(super) enum Corpus {
    File(PathBuf),
    Prompt(String),
}

pub(super) struct Options {
    pub model: PathBuf,
    pub corpus: Corpus,
    pub output: PathBuf,
    pub context: usize,
    pub batch: usize,
    pub micro: usize,
    pub optimizer: Optimizer,
    pub epochs: usize,
    pub lr: f32,
    pub minimum: Option<f32>,
    pub duration: Option<f32>,
    pub decay: f32,
    pub validation: f32,
    pub dry_run: bool,
}

fn scalar<T: FromStr>(flag: &str, text: &std::ffi::OsStr) -> Result<T> {
    text.to_str()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| format!("invalid value for {flag}"))
}

fn once<T>(slot: &mut Option<T>, value: T, name: &str) -> Result<()> {
    if slot.replace(value).is_some() {
        return Err(format!("provide exactly one {name}"));
    }
    Ok(())
}

pub(super) fn parse(args: impl IntoIterator<Item = OsString>) -> Result<Option<Options>> {
    let (mut model, mut corpus, mut output) = (None, None, None);
    let mut context = 0;
    let mut batch = 2048;
    let mut micro = 512;
    let mut optimizer = Optimizer::AdamW;
    let mut epochs = 2;
    let mut lr = 1e-5_f32;
    let mut minimum = None;
    let mut duration = None;
    let mut decay = 0.0;
    let mut validation = 0.05;
    let mut dry_run = false;
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        let flag = arg.to_str().ok_or("non-UTF-8 option")?;
        match flag {
            "-h" | "--help" => return Ok(None),
            "--dry-run" => {
                dry_run = true;
                continue;
            }
            _ => {}
        }
        let value = args
            .next()
            .ok_or_else(|| format!("missing value or unsupported option: {flag}"))?;
        if value.is_empty() {
            return Err(format!("empty value for {flag}"));
        }
        match flag {
            "-m" | "--model" => once(&mut model, PathBuf::from(value), "model")?,
            "-f" | "--file" => once(
                &mut corpus,
                Corpus::File(PathBuf::from(value)),
                "corpus (-f or -p)",
            )?,
            "-p" | "--prompt" => {
                let prompt = value.into_string().map_err(|_| "prompt must be UTF-8")?;
                once(&mut corpus, Corpus::Prompt(prompt), "corpus (-f or -p)")?;
            }
            "-o" | "--output" | "--output-file" => {
                once(&mut output, PathBuf::from(value), "output")?
            }
            "-c" | "--ctx-size" => context = scalar(flag, &value)?,
            "-b" | "--batch-size" => batch = scalar(flag, &value)?,
            "-ub" | "--ubatch-size" => micro = scalar(flag, &value)?,
            "-epochs" | "--epochs" => epochs = scalar(flag, &value)?,
            "-opt" | "--optimizer" => {
                optimizer = match value.to_str().map(str::to_ascii_lowercase).as_deref() {
                    Some("sgd") => Optimizer::Sgd,
                    Some("adamw") => Optimizer::AdamW,
                    _ => return Err("optimizer must be adamw or sgd".into()),
                };
            }
            "-lr" | "--learning-rate" => lr = scalar(flag, &value)?,
            "-lr-min" | "--learning-rate-min" => minimum = Some(scalar::<f32>(flag, &value)?),
            "-decay-epochs" | "--learning-rate-decay-epochs" => {
                duration = Some(scalar::<f32>(flag, &value)?)
            }
            "-wd" | "--weight-decay" => decay = scalar(flag, &value)?,
            "-val-split" | "--val-split" => validation = scalar(flag, &value)?,
            "-t" | "--threads" | "-tb" | "--threads-batch" if value == "1" => {}
            "-ngl" | "--n-gpu-layers" | "--gpu-layers" if value == "0" => {}
            "-fa" | "--flash-attn" if value == "off" => {}
            _ => return Err(format!("unsupported option or mode: {flag}")),
        }
    }
    if !(1..=1024).contains(&epochs) || context > 8192 || batch == 0 || micro == 0 {
        return Err("expected 1..1024 epochs, context at most 8192, positive batches".into());
    }
    if !lr.is_finite()
        || lr <= 0.0
        || !(0.0..=1.0).contains(&decay)
        || !(0.0..1.0).contains(&validation)
    {
        return Err(
            "expected finite positive rate, decay in [0,1] and validation fraction in [0,1)".into(),
        );
    }
    if minimum.is_some_and(|v| v <= 0.0 || v >= lr || !(lr / v).is_finite())
        || duration.is_some_and(|v| !v.is_finite() || v <= 0.0 || minimum.is_none())
    {
        return Err(
            "decay requires a positive minimum below the initial rate and a positive duration"
                .into(),
        );
    }
    Ok(Some(Options {
        model: model.ok_or("missing input model (-m)")?,
        corpus: corpus.ok_or("missing training text (-f or -p)")?,
        output: output.ok_or("missing output model (-o)")?,
        context,
        batch,
        micro,
        optimizer,
        epochs,
        lr,
        minimum,
        duration,
        decay,
        validation,
        dry_run,
    }))
}

impl Options {
    pub(super) fn learning_rate(&self, epoch: usize) -> f32 {
        let Some(minimum) = self.minimum else {
            return self.lr;
        };
        let epochs = self.epochs as f32;
        let duration = self.duration.unwrap_or(epochs).min(epochs);
        let epoch = epoch as f32;
        if epoch == 0.0 {
            self.lr
        } else if epoch >= duration {
            minimum
        } else {
            // Preserve the original float operations rather than replacing
            // this with log2 or an f64 geometric interpolation.
            let half_lives = (self.lr / minimum).ln() / std::f32::consts::LN_2;
            self.lr * 0.5_f32.powf(epoch * (half_lives / duration))
        }
    }
}
