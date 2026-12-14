//! Copy one GGUF file in another byte order. Never edits the input.
#![forbid(unsafe_code)]
use llama_gguf::{
    Endian,
    endian::{convert_file, inspect_file},
};
use std::{ffi::OsString, path::PathBuf, process::ExitCode};

const USAGE: &str = "Usage:
  gguf-convert-endian INPUT.gguf {big|little|native} NEW.gguf
  gguf-convert-endian --dry-run INPUT.gguf {big|little|native}

One regular local file or shard. Output must not exist.
Input is never edited. Publication requires hard links in the destination folder.";

fn run() -> Result<(), String> {
    let mut dry = false;
    let mut positional = Vec::<OsString>::new();
    let mut flags = true;
    for arg in std::env::args_os().skip(1) {
        if flags {
            match arg.to_str() {
                Some("-h" | "--help") => {
                    println!("{USAGE}");
                    return Ok(());
                }
                Some("--dry-run") => {
                    dry = true;
                    continue;
                }
                Some("--") => {
                    flags = false;
                    continue;
                }
                Some(s) if s.starts_with('-') => return Err(format!("unknown argument {s}")),
                _ => {}
            }
        }
        positional.push(arg);
    }
    if positional.len() != if dry { 2 } else { 3 } {
        return Err(USAGE.into());
    }
    let target = match positional[1].to_str() {
        Some("native") if cfg!(target_endian = "big") => Endian::Big,
        Some("native" | "little") => Endian::Little,
        Some("big") => Endian::Big,
        _ => return Err("byte order must be big, little or native".into()),
    };
    let input = PathBuf::from(&positional[0]);
    let info = if dry {
        inspect_file(input, target)
    } else {
        convert_file(input, &positional[2], target)
    }
    .map_err(|e| e.to_string())?;
    println!(
        "{}: {:?} -> {:?}, {} tensors, {} bytes",
        if dry { "Validated" } else { "Written" },
        info.source,
        info.target,
        info.tensors,
        info.bytes
    );
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("gguf-convert-endian: {e}");
            ExitCode::FAILURE
        }
    }
}
