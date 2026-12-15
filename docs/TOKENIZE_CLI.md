# Standalone local tokenizer command

`llama-tokenize` is a native Rust port of the local, vocabulary-only path in
the frozen `tools/tokenize/tokenize.cpp`. It reads model metadata and tokenizer
tables without loading inference weights. No original llama/ggml code is linked
or invoked by this product.

## Use

```text
cargo run --offline --locked -p rust-llama-cli --bin llama-tokenize -- -m model.gguf -p "Hello" --ids
llama-tokenize -m model.gguf -f prompt.bin --no-escape --show-count
llama-tokenize -m model.gguf --stdin --no-bos
```

The supported options are `-m/--model`, `-p/--prompt`, `-f/--file`,
`-bf/--binary-file`, `--stdin`, `--ids`, `--show-count`, `--no-bos`,
`--no-parse-special`, `-e/--escape`, `--no-escape`, `--log-disable`,
and `-h/--help`. Long-option underscores are normalized to hyphens.
`LLAMA_ARG_MODEL` supplies a default that an explicit model option overrides.
Input is bounded to 4 MiB before escape processing, and the existing checked
GGUF parser, vocabulary and shard limits also apply.

The shared original argument parser has additional configuration, download and
general model options. Those options are outside this command's current local
slice. Unsupported options fail explicitly. Help text, load logging and error
diagnostic wording are the bounded Rust interface; they are not claimed to be
byte-identical to all original common-parser diagnostics.

## Retained source behavior

- Stdin takes precedence over a file or prompt, but a specified file is opened
  during argument parsing and read again before the model is loaded. An invalid
  earlier file still fails even when a later source would take precedence.
- A selected file takes precedence over `-p` regardless of their order. Its
  final read preserves every byte, including the trailing newline and NUL.
  Empty files and empty stdin are valid inputs. An absent or empty prompt
  without either source is an error.
- Stdin is consumed after successful model loading. A missing model therefore
  reports its error without waiting for an interactive EOF.
- Escaping and special-token parsing default to enabled. The escape scanner
  retains the original two-character `strtol` treatment after `\x`, including
  signed and whitespace-prefixed hex pairs, and leaves unknown escapes intact.
- Automatic special additions use the original expression
  `tokenizer.add_bos && !no_bos`. `--no-parse-special` treats control-token text
  literally. The common `--parse-special` flag is not in the frozen tokenizer
  example's option set and is rejected.
- ID mode prints the original list formatting. Piece mode uses six-column
  token IDs and displays special pieces. Like the original `printf("%s")`,
  displayed pieces end at their first NUL; input tokenization remains byte
  preserving.
- On Windows, argument bytes follow the active ANSI code page. Prompt file
  paths follow the source's narrow `ifstream` behavior, while model paths
  interpret those narrow bytes as UTF-8 through the source's `ggml_fopen`
  convention. The OS conversions live in the platform boundary.
- Windows stdin/stdout use the CRT text streams, preserving CRLF conversion and
  Ctrl-Z input behavior. Console initialization selects UTF-8. Valid UTF-8
  pieces use `WriteConsoleW`; invalid console pieces use the original hex
  rendering and decode-failure suffix. Redirected output preserves raw piece
  bytes with the native text-mode newline handling.

The command uses `GgufSet` and its native C-string metadata projection. It
validates shard/payload structure more strictly than the original vocabulary-only
loader; arbitrary malformed-file diagnostic equivalence is not claimed.

## Independent conformance

The baseline ZIP SHA-256 is
`2db1e23f619fcabfd628481683c57b1e3e90db86bd045900a04b6073e1843122`.
The unchanged tokenizer source SHA-256 is
`db0cd035294b91009250029a1435a1a688d72eb489c406b630d2293b30d6fb34`.

The original command was compiled independently on Windows MSVC and Linux GNU.
Each profile supplies 130 captured executions: 118 successful cases and 12
expected failures. The corpus covers SPM, BPE, WordPiece, Unigram, RWKV, PLaMo2
and the test tokenizer, prompt/file/stdin precedence, byte input, newlines,
escape edge cases, control tokens, formatting, environment defaults and checked
argument/model failures. Expected stdout bytes and exit statuses are captured
only from the original. Original stderr is preserved and hash-bound as evidence,
but is not compared as if the Rust diagnostics were identical.

Windows ordinary tests execute 124 cases. The six active-ANSI argument cases
are an explicit native prerequisite because an arbitrary CI machine may have a
different active code page. A separate 36-case isolated-console fixture covers
three tokenizers, Unicode/invalid-byte/newline/ID output, and initial console
pages 437, 1252 and 65001. The console comparison retains the returned UTF-16
character stream, cursor location, read-unit count, final page and exit status.
It removes only right-hand space padding from 512-unit chunks of the returned
stream. This is a console API observation, not a screenshot or font-rendering
claim. Every console test owns a child console and restores its code page.

```text
cargo test --offline --locked -p rust-llama-cli --test tokenize_native
cargo test --offline --locked -p rust-llama-cli --test tokenize_native --release
cargo test --offline --locked -p rust-llama-cli --test tokenize_native frozen_windows_narrow_prompt_arguments -- --ignored --exact
cargo test --offline --locked -p rust-llama-cli --test tokenize_console -- --ignored
cargo clippy --offline --locked -p rust-llama-cli --bin llama-tokenize --test tokenize_native --test tokenize_console -- -D warnings
```

Fixtures are hash-bound by `docs/tokenize-cli-fixture-manifest.tsv`. Component
receipts and original capture/build scripts remain in the
[archived capture directory](https://github.com/adybag14-cyber/rust-llama/tree/24b3456aaf84a2bbcc23bda02a7b4d0d98402706/evidence/2026-11-14/tokenize-cli). Earlier failed test-harness attempts remain
visible there; reference expectations are never generated from the Rust output.

## Remaining boundaries

Remote model acquisition, preset/config-file behavior, every common CLI flag,
complete original help/logging, Windows GNU and other operating systems,
interactive terminal rendering beyond the captured Win32 API behavior, and
unbounded inputs remain outside this qualification. The tokenizer algorithms'
own family-specific conformance limits still apply. This local command does not
close the broad application or full-port release gates.
