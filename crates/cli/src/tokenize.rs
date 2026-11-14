//! Native local-file tokenizer command from tools/tokenize/tokenize.cpp.
//! See docs/TOKENIZE_CLI.md for the retained source behavior and scope.
#![forbid(unsafe_code)]
use llama_gguf::GgufSet;
use llama_platform_loader::{native_args, tokenize_stdio};
use llama_tokenizer::Tokenizer;
use std::{
    error::Error,
    ffi::OsString,
    fs::File,
    io::{self, Read, Write},
    path::{Path, PathBuf},
};
type Result<T> = std::result::Result<T, Box<dyn Error>>;
const MAX_INPUT: usize = 4 * 1024 * 1024;
const HELP: &str = "\
llama-tokenize: native Rust vocabulary-only tokenization\n\
Usage: llama-tokenize -m MODEL (-p PROMPT | -f FILE | --stdin) [options]\n\n\
  -m, --model PATH       Local GGUF model or vocabulary file\n\
  -p, --prompt TEXT      Prompt (last value wins)\n\
  -f, --file PATH        Prompt file; preserves every input byte\n\
  -bf, --binary-file PATH  Binary prompt file\n\
      --stdin           Read stdin after model load; takes precedence\n\
      --ids             Print a Python-compatible list of token IDs\n\
      --show-count      Print total number of tokens\n\
      --no-bos          Disable automatic model BOS/special additions\n\
      --no-parse-special  Treat control token text literally\n\
  -e, --escape          Process escapes (default)\n\
      --no-escape       Preserve backslash sequences\n\
      --log-disable     Suppress diagnostic errors\n\
  -h, --help            Show this help\n\n\
Input is bounded to 4 MiB; models use the checked GGUF parser limits.\n\
LLAMA_ARG_MODEL supplies a default model; -m overrides it.\n";
fn bad(message: impl Into<String>) -> Box<dyn Error> {
    io::Error::new(io::ErrorKind::InvalidInput, message.into()).into()
}
fn read_input(reader: impl Read) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    reader
        .take((MAX_INPUT + 1) as u64)
        .read_to_end(&mut bytes)?;
    if bytes.len() > MAX_INPUT {
        return Err(bad("tokenization input exceeds 4 MiB"));
    }
    Ok(bytes)
}
fn prompt_path(value: OsString) -> Result<PathBuf> {
    #[cfg(windows)]
    {
        Ok(native_args::windows_narrow_path(&value)?.into())
    }
    #[cfg(not(windows))]
    {
        Ok(value.into())
    }
}
fn model_path(value: OsString) -> Result<PathBuf> {
    #[cfg(windows)]
    {
        Ok(tokenize_stdio::model_path(&native_args::label_bytes(
            &value,
        )?)?)
    }
    #[cfg(not(windows))]
    {
        Ok(value.into())
    }
}
fn file_input(path: &Path) -> Result<Vec<u8>> {
    read_input(File::open(path)?)
}
struct Args {
    model: Option<PathBuf>,
    prompt: Vec<u8>,
    file: Option<PathBuf>,
    stdin: bool,
    ids: bool,
    no_bos: bool,
    parse_special: bool,
    count: bool,
    escape: bool,
    help: bool,
    quiet: bool,
}
impl Args {
    fn parse() -> Result<Self> {
        let mut result = Self {
            model: std::env::var_os("LLAMA_ARG_MODEL")
                .filter(|p| !p.is_empty())
                .map(model_path)
                .transpose()?,
            prompt: Vec::new(),
            file: None,
            stdin: false,
            ids: false,
            no_bos: false,
            parse_special: true,
            count: false,
            escape: true,
            help: false,
            quiet: false,
        };
        let mut args = std::env::args_os().skip(1);
        while let Some(argument) = args.next() {
            let raw = native_args::label_bytes(&argument)?;
            let mut flag =
                String::from_utf8(raw.into_owned()).map_err(|_| bad("option is not UTF-8"))?;
            if flag.starts_with("--") {
                flag = flag.replace('_', "-");
            }
            match flag.as_str() {
                "-h" | "--help" => result.help = true,
                "--stdin" => result.stdin = true,
                "--ids" => result.ids = true,
                "--no-bos" => result.no_bos = true,
                "--no-parse-special" => result.parse_special = false,
                "--show-count" => result.count = true,
                "-e" | "--escape" => result.escape = true,
                "--no-escape" => result.escape = false,
                "--log-disable" => result.quiet = true,
                "-m" | "--model" | "-p" | "--prompt" | "-f" | "--file" | "-bf"
                | "--binary-file" => {
                    let value = args
                        .next()
                        .ok_or_else(|| bad(format!("expected value for {flag}")))?;
                    match flag.as_str() {
                        "-m" | "--model" => result.model = Some(model_path(value)?),
                        "-p" | "--prompt" => {
                            result.prompt = native_args::label_bytes(&value)?.into_owned();
                            if result.prompt.len() > MAX_INPUT {
                                return Err(bad("prompt exceeds 4 MiB"));
                            }
                        }
                        _ => {
                            // The common parser opens every -f immediately, even
                            // if a later file/prompt/stdin option takes precedence.
                            let path = prompt_path(value)?;
                            result.prompt = file_input(&path)?;
                            if matches!(flag.as_str(), "-f" | "--file")
                                && result.prompt.last() == Some(&b'\n')
                            {
                                result.prompt.pop();
                            }
                            result.file = Some(path);
                        }
                    }
                }
                _ => return Err(bad(format!("unsupported argument: {flag}; use --help"))),
            }
        }
        if result.escape {
            process_escapes(&mut result.prompt);
        }
        Ok(result)
    }
}

/// common.cpp uses strtol on exactly two characters after \x. In addition to
/// ordinary hex pairs it accepts a sign or leading ASCII whitespace and a
/// single hex digit; preserve that source-defined behavior.
fn hex_pair(pair: &[u8]) -> Option<u8> {
    fn digit(b: u8) -> Option<u8> {
        match b {
            b'0'..=b'9' => Some(b - b'0'),
            b'a'..=b'f' => Some(b - b'a' + 10),
            b'A'..=b'F' => Some(b - b'A' + 10),
            _ => None,
        }
    }
    let second = digit(pair[1])?;
    if let Some(first) = digit(pair[0]) {
        return Some(first * 16 + second);
    }
    match pair[0] {
        b'+' | b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c => Some(second),
        b'-' => Some(0_u8.wrapping_sub(second)),
        _ => None,
    }
}
fn process_escapes(bytes: &mut Vec<u8>) {
    let mut input = 0;
    let mut output = 0;
    while input < bytes.len() {
        if bytes[input] == b'\\' && input + 1 < bytes.len() {
            input += 1;
            let replacement = match bytes[input] {
                b'n' => Some(b'\n'),
                b'r' => Some(b'\r'),
                b't' => Some(b'\t'),
                b'\'' => Some(b'\''),
                b'"' => Some(b'"'),
                b'\\' => Some(b'\\'),
                b'x' if input + 2 < bytes.len() => {
                    let parsed = hex_pair(&bytes[input + 1..input + 3]);
                    if parsed.is_some() {
                        input += 2;
                    }
                    parsed
                }
                _ => None,
            };
            if let Some(byte) = replacement {
                bytes[output] = byte;
                output += 1;
            } else {
                bytes[output] = b'\\';
                bytes[output + 1] = bytes[input];
                output += 2;
            }
        } else {
            bytes[output] = bytes[input];
            output += 1;
        }
        input += 1;
    }
    bytes.truncate(output);
}
fn run(args: Args) -> Result<()> {
    let mut output = tokenize_stdio::Output;
    if args.help {
        output.write_all(HELP.as_bytes())?;
        output.flush()?;
        return Ok(());
    }
    let model = args
        .model
        .as_ref()
        .filter(|p| !p.as_os_str().is_empty())
        .ok_or_else(|| bad("--model is required"))?;
    if !args.stdin && args.file.is_none() && args.prompt.is_empty() {
        return Err(bad("must specify one of: --stdin, --file or --prompt"));
    }
    let mut prompt = if let Some(path) = &args.file {
        let mut input = file_input(path)?;
        if args.escape {
            process_escapes(&mut input);
        }
        input
    } else {
        args.prompt
    };
    // GgufSet owns the parsed files, validates all shards, and reads no weight
    // payload for tokenization. Raw metadata uses the model C-string view.
    let files = GgufSet::open(model)?;
    let tokenizer = Tokenizer::from_metadata(files.metadata())?;
    if args.stdin {
        prompt = read_input(tokenize_stdio::Input)?;
        if args.escape {
            process_escapes(&mut prompt);
        }
    }
    let tokens = tokenizer.tokenize_bytes(
        &prompt,
        tokenizer.add_bos && !args.no_bos,
        args.parse_special,
    )?;
    if args.ids {
        output.write_all(b"[")?;
    }
    for (index, token) in tokens.iter().enumerate() {
        if args.ids {
            if index != 0 {
                output.write_all(b", ")?;
            }
            write!(output, "{token}")?;
        } else {
            write!(output, "{token:6} -> '")?;
            if output.piece(&tokenizer.token_piece(*token, true)?)? {
                output.write_all(b"' (utf-8 decode failure)\n")?;
            } else {
                output.write_all(b"'\n")?;
            }
        }
    }
    if args.ids {
        output.write_all(b"]\n")?;
    }
    if args.count {
        writeln!(output, "Total number of tokens: {}", tokens.len())?;
    }
    output.flush()?;
    Ok(())
}
fn main() {
    tokenize_stdio::initialize();
    let args = Args::parse();
    let quiet = args.as_ref().is_ok_and(|args| args.quiet);
    if let Err(error) = args.and_then(run) {
        if !quiet {
            eprintln!("llama-tokenize: {error}");
        }
        std::process::exit(1);
    }
}
