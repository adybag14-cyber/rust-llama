//! Explicit replay of a separately sealed original record.
//! Usage: verify_rerank_oracle RECORD_JSON RECORD_SHA256 MODEL_DIRECTORY
#[path = "../tests/support/rerank_oracle.rs"]
mod oracle;

use llama_behavior::json::{self, Value};
use std::{error::Error, fs::File, io::Read, path::Path};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 3 {
        return Err("usage: verify_rerank_oracle RECORD_JSON RECORD_SHA256 MODEL_DIRECTORY".into());
    }
    let expected = args[1].to_str().ok_or("record SHA256 must be text")?;
    let mut bytes = Vec::new();
    File::open(&args[0])?
        .take(8 * 1024 * 1024 + 1)
        .read_to_end(&mut bytes)?;
    let report = oracle::replay(&bytes, expected, Path::new(&args[2]))?;
    println!("{}", json::stringify(&report)?);
    if report.get("failed").and_then(Value::as_u64) != Some(0) {
        return Err("one or more original cases differ; this replay is not qualified".into());
    }
    Ok(())
}
