//! Report local GGUF payload density without dequantizing any weights.
#![forbid(unsafe_code)]

use llama_gguf::bpw::{self, Report};
use std::{
    ffi::OsString,
    io::{self, Write},
    path::{Path, PathBuf},
    process::ExitCode,
};

const USAGE: &str = "\
Usage: gguf-bpw [-s|--single] [-v|--verbose] [--] MODEL.gguf ...
  -s, --single    Measure only the named file, not its other shards.
  -v, --verbose   Show per-type shares, stored payload size and bits per weight.

Local files only. BPW excludes all GGUF metadata and alignment padding.
The read column counts bytes returned to the Rust reader, including read-ahead.";

fn size(n: u64) -> String {
    if n < 1 << 30 {
        format!("{:.2} MiB", n as f64 / (1 << 20) as f64)
    } else {
        format!("{:.2} GiB", n as f64 / (1 << 30) as f64)
    }
}

fn count(n: u64) -> String {
    // model_weight_count_rounded_notation(min_digits=3). The strict
    // threshold comparisons are intentional (one million is 1000K).
    let (scale, suffix) = match n {
        ..1000 => return n.to_string(),
        1000..=1_000_000 => (1e-3, "K"),
        1_000_001..=1_000_000_000 => (1e-6, "M"),
        1_000_000_001..=1_000_000_000_000 => (1e-9, "B"),
        _ => (1e-12, "T"),
    };
    let value = n as f64 * scale;
    let digits = (value.round_ties_even() as u64).to_string().len();
    let precision = 3_usize.saturating_sub(digits);
    format!("{value:.precision$}{suffix}")
}

fn display(out: &mut impl Write, path: &Path, report: &Report, verbose: bool) -> io::Result<()> {
    let t = report.total;
    let bits = t
        .bits_per_weight()
        .map_or_else(|| "-".to_owned(), |x| format!("{x:.4}"));
    writeln!(
        out,
        "{bits:>8}  {:>11}  {:>9}  {:>7}  {:>6}  {:>10}  {}",
        size(t.bytes),
        count(t.weights),
        t.tensors,
        report.shards,
        size(report.read_bytes),
        path.display()
    )?;
    if verbose && t.weights > 0 {
        writeln!(
            out,
            "          {:<8}  {:>7}  {:>9}  {:>6}  {:>7}  {:>11}",
            "type", "tensors", "weights", "share", "BPW", "bytes"
        )?;
        for (dtype, row) in &report.by_type {
            let name = format!("{dtype:?}");
            let share = 100.0 * (row.weights as f64 / t.weights as f64);
            let bits = row
                .bits_per_weight()
                .map_or_else(|| "nan".to_owned(), |x| format!("{x:.4}"));
            writeln!(
                out,
                "          {name:<8}  {:>7}  {:>9}  {share:5.1}%  {bits:>7}  {:>11}",
                row.tensors,
                count(row.weights),
                size(row.bytes)
            )?;
        }
    }
    Ok(())
}

fn run(
    args: impl IntoIterator<Item = OsString>,
    out: &mut impl Write,
    err: &mut impl Write,
) -> io::Result<ExitCode> {
    let mut models = Vec::new();
    let (mut verbose, mut single, mut flags) = (false, false, true);
    for arg in args {
        if flags {
            match arg.to_str() {
                Some("-h" | "--help") => {
                    writeln!(out, "{USAGE}")?;
                    return Ok(ExitCode::SUCCESS);
                }
                Some("-v" | "--verbose") => {
                    verbose = true;
                    continue;
                }
                Some("-s" | "--single") => {
                    single = true;
                    continue;
                }
                Some("-sv" | "-vs") => {
                    single = true;
                    verbose = true;
                    continue;
                }
                Some("--") => {
                    flags = false;
                    continue;
                }
                Some(s) if s.starts_with('-') => {
                    writeln!(err, "gguf-bpw: unknown option {s}")?;
                    return Ok(ExitCode::FAILURE);
                }
                _ => {}
            }
        }
        if models.len() >= 1024 {
            writeln!(err, "gguf-bpw: too many models (maximum 1024)")?;
            return Ok(ExitCode::FAILURE);
        }
        models.push(PathBuf::from(arg));
    }
    if models.is_empty() {
        writeln!(out, "{USAGE}")?;
        return Ok(ExitCode::SUCCESS);
    }
    writeln!(
        out,
        "{:>8}  {:>11}  {:>9}  {:>7}  {:>6}  {:>10}  model",
        "BPW", "tensor data", "weights", "tensors", "shards", "read"
    )?;
    let mut status = ExitCode::SUCCESS;
    for path in models {
        if path.to_string_lossy().contains("://") {
            writeln!(err, "gguf-bpw: expected a local file, not a URL")?;
            status = ExitCode::FAILURE;
            continue;
        }
        match bpw::measure(&path, single) {
            Ok(report) => {
                display(out, &path, &report, verbose)?;
                if report.total.weights == 0 {
                    writeln!(err, "gguf-bpw: {}: no weights, so no BPW", path.display())?;
                }
            }
            Err(e) => {
                writeln!(err, "gguf-bpw: {}: {e}", path.display())?;
                status = ExitCode::FAILURE;
            }
        }
    }
    Ok(status)
}

fn main() -> ExitCode {
    run(
        std::env::args_os().skip(1),
        &mut io::stdout().lock(),
        &mut io::stderr().lock(),
    )
    .unwrap_or(ExitCode::FAILURE)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn display_uses_the_reference_precision_at_boundaries() {
        for (n, text) in [
            (0, "0"),
            (999, "999"),
            (1000, "1.00K"),
            (4410, "4.41K"),
            (1_000_000, "1000K"),
            (1_000_001, "1.00M"),
            (1_000_000_000, "1000M"),
            (1_000_000_000_001, "1.00T"),
        ] {
            assert_eq!(count(n), text);
        }
        assert_eq!(size(1 << 30), "1.00 GiB");
        assert_eq!(size(1 << 20), "1.00 MiB");
    }
}
