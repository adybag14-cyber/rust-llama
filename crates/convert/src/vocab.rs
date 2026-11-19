//! Dense Llama vocabulary emission using retained sidecars.
use crate::codec::SourceProfile;
use crate::config::{Architecture, Config};
use crate::util::{JsonBudget, Metadata, integer, object, text, truth};
use crate::{Error, Limits, Result, reserve, string};
use crate::{sentencepiece, special};
use llama_checkpoint::{Number, SourceDirectory, Value as Json};
use llama_gguf::RawValue as Value;

pub(crate) struct Files {
    pub tokenizer: Option<Json>,
    pub config: Option<Json>,
    pub added: Option<Json>,
}
impl Files {
    pub fn load(source: &mut SourceDirectory, budget: &mut JsonBudget) -> Result<Self> {
        fn read(
            source: &mut SourceDirectory,
            budget: &mut JsonBudget,
            name: &str,
        ) -> Result<Option<Json>> {
            source
                .read_optional(name)?
                .map(|bytes| budget.parse(bytes))
                .transpose()
        }
        Ok(Self {
            tokenizer: read(source, budget, "tokenizer.json")?,
            config: read(source, budget, "tokenizer_config.json")?,
            added: read(source, budget, "added_tokens.json")?,
        })
    }
}
pub(crate) fn looks_special(value: &str) -> bool {
    matches!(value, "<pad>" | "<mask>" | "<2mass>" | "[@BOS@]")
        || (value.starts_with("<|") && value.ends_with("|>"))
        || (value.starts_with("<｜") && value.ends_with("｜>"))
        || (value.starts_with("<unused") && value.ends_with('>'))
}
fn vocab_size(value: Option<&Json>, fallback: usize, max: usize) -> Result<usize> {
    let size = match value.filter(|v| truth(v)) {
        Some(value) => usize::try_from(integer(value)?)
            .map_err(|_| Error::Invalid("negative vocabulary size"))?,
        None => fallback,
    };
    if size > max {
        return Err(Error::Limit("conversion vocabulary size"));
    }
    Ok(size)
}
fn position(value: &Json, size: usize) -> Result<Option<usize>> {
    match value {
        Json::Number(Number::Integer(value)) => {
            if !value.is_negative() {
                return match value.as_u64() {
                    Some(v) if v < (size as u64) => Ok(Some(v as usize)),
                    _ => Ok(None),
                };
            }
            let signed = value.as_i64().ok_or(Error::Invalid(
                "negative added-token index exceeds vocabulary",
            ))?;
            let target = (size as i128) + i128::from(signed);
            if target < 0 {
                return Err(Error::Invalid(
                    "negative added-token index exceeds vocabulary",
                ));
            }
            Ok(Some(target as usize))
        }
        Json::Bool(value) => {
            if usize::from(*value) >= size {
                Ok(None)
            } else {
                Ok(Some(usize::from(*value)))
            }
        }
        Json::Number(Number::Float(value)) if *value >= size as f64 => Ok(None),
        _ => Err(Error::Invalid("added token list index is not an integer")),
    }
}
fn key_position(value: &str, size: usize, profile: SourceProfile) -> Result<Option<usize>> {
    let value = crate::python_unicode::strip(value, profile)?;
    let (negative, digits) = if let Some(rest) = value.strip_prefix('-') {
        (true, rest)
    } else {
        (false, value.strip_prefix('+').unwrap_or(value))
    };
    let mut count = 0usize;
    let mut number = 0usize;
    let mut overflow = false;
    let mut previous_digit = false;
    for ch in digits.chars() {
        if ch == '_' {
            if !previous_digit {
                return Err(Error::Invalid("invalid added token integer key"));
            }
            previous_digit = false;
            continue;
        }
        let digit = crate::python_unicode::decimal(ch as u32, profile)?
            .ok_or(Error::Invalid("invalid added token integer key"))?;
        count += 1;
        if count > 4300 {
            return Err(Error::Limit("Python decimal integer key digit limit"));
        }
        previous_digit = true;
        match number
            .checked_mul(10)
            .and_then(|n| n.checked_add(digit as usize))
        {
            Some(n) => number = n,
            None => overflow = true,
        }
    }
    if count == 0 || !previous_digit {
        return Err(Error::Invalid("invalid added token integer key"));
    }
    if !negative {
        return if overflow || number >= size {
            Ok(None)
        } else {
            Ok(Some(number))
        };
    }
    if number == 0 {
        return if size == 0 { Ok(None) } else { Ok(Some(0)) };
    }
    if overflow || number > size {
        return Err(Error::Invalid(
            "negative added token key exceeds vocabulary",
        ));
    }
    Ok(Some(size - number))
}
fn sentencepiece_vocab(
    raw: &[u8],
    files: &Files,
    config: &Config,
    out: &mut Metadata,
    limits: &Limits,
    profile: SourceProfile,
) -> Result<usize> {
    let parsed = sentencepiece::Model::parse(raw, limits.max_vocabulary, limits.max_proto_fields)?;
    let _source_special_getters = parsed.special_ids;
    let phi3 = config.family == Architecture::Phi3;
    let configured_size = config.find(&["vocab_size_per_layer_input", "vocab_size"])?;
    let negative_size = if matches!(
        config.family,
        Architecture::Gemma | Architecture::Gemma2 | Architecture::Mamba | Architecture::Mpt
    ) {
        configured_size
            .filter(|v| truth(v))
            .map(integer)
            .transpose()?
            .filter(|n| *n < 0)
    } else {
        None
    };
    let size = if negative_size.is_some() {
        // Python range(n) and list*n are empty for negative n. The subclass
        // still emits its scalar tokenizer fields and unbounded EOT default.
        0
    } else if phi3 {
        let size = config
            .get("vocab_size")?
            .map(integer)
            .transpose()?
            .map(usize::try_from)
            .transpose()
            .map_err(|_| Error::Invalid("Phi-3 vocabulary size"))?
            .unwrap_or(parsed.pieces.len());
        if size > limits.max_vocabulary {
            return Err(Error::Limit("Phi-3 vocabulary size"));
        }
        if size < parsed.pieces.len() {
            return Err(Error::Invalid(
                "Phi-3 vocabulary is smaller than SentencePiece",
            ));
        }
        size
    } else {
        vocab_size(
            config.find(&["vocab_size_per_layer_input", "vocab_size"])?,
            parsed.pieces.len(),
            limits.max_vocabulary,
        )?
    };
    let mut tokens = Vec::new();
    let mut scores = Vec::new();
    let mut types = Vec::new();
    reserve(&mut tokens, size, "SPM output tokens")?;
    reserve(&mut scores, size, "SPM scores")?;
    reserve(&mut types, size, "SPM token types")?;
    for id in 0..size {
        if let Some(piece) = parsed.pieces.get(id) {
            tokens.push(Value::String(crate::bytes(piece.text.as_bytes())?));
            // GetScore crosses the native float -> Python float -> GGUF float
            // boundary. Signaling NaNs are quieted while sign/payload survive.
            let bits = piece.score.to_bits();
            let bits = if bits & 0x7f800000 == 0x7f800000 && bits & 0x007fffff != 0 {
                bits | 0x00400000
            } else {
                bits
            };
            scores.push(Value::F32(f32::from_bits(bits)));
            types.push(Value::I32(if piece.kind == 4 {
                1
            } else {
                piece.kind as i32
            }));
        } else {
            tokens.push(Value::String(format!("[PAD{id}]").into_bytes()));
            scores.push(Value::F32(-10000.0));
            types.push(Value::I32(5));
        }
    }
    if let Some(added) = files.added.as_ref() {
        for (name, id) in object(added)?.entries() {
            if let Some(bound) = negative_size {
                let ignored = match id {
                    Json::Number(Number::Integer(n)) => {
                        !n.is_negative() || n.as_i64().is_some_and(|n| n >= bound)
                    }
                    Json::Bool(_) => true,
                    Json::Number(Number::Float(n)) => *n >= bound as f64,
                    _ => false,
                };
                if !ignored {
                    return Err(Error::Invalid(
                        "added token indexes empty negative vocabulary",
                    ));
                }
                continue;
            }
            let Some(id) = position(id, size)? else {
                continue;
            };
            tokens[id] = Value::String(crate::bytes(
                name.as_str()
                    .ok_or(Error::Invalid("added token is not Unicode scalar text"))?
                    .as_bytes(),
            )?);
            scores[id] = Value::F32(-1000.0);
            types[id] = Value::I32(4);
        }
    }
    if let Some(config) = files.config.as_ref()
        && let Some(added) = object(config)?.get("added_tokens_decoder")
    {
        for (id, value) in object(added)?.entries() {
            if let Some(bound) = negative_size {
                let key = id
                    .as_str()
                    .ok_or(Error::Invalid("added token key is not Unicode"))?;
                // A valid negative key with magnitude <= -bound, or any
                // nonnegative key, is skipped by Python's signed comparison.
                // A more negative key indexes an empty list and must fail.
                let magnitude = usize::try_from(bound.unsigned_abs())
                    .map_err(|_| Error::Limit("negative vocabulary bound"))?;
                key_position(key, magnitude, profile)?;
                object(value)?
                    .get("content")
                    .ok_or(Error::Invalid("added token content is absent"))?;
                continue;
            }
            let id = id
                .as_str()
                .ok_or(Error::Invalid("added token index is not Unicode"))?;
            let index = key_position(id, size, profile)?;
            let value = object(value)?;
            let token = text(
                value
                    .get("content")
                    .ok_or(Error::Invalid("added token content is absent"))?,
            )?;
            let Some(id) = index else {
                if phi3 {
                    return Err(Error::Invalid(
                        "Phi-3 configured token index exceeds vocabulary",
                    ));
                }
                continue;
            };
            let special =
                value.get("special").is_some_and(truth) || (!phi3 && looks_special(token));
            let token = if special || phi3 {
                string(token)?
            } else {
                token.replace('▁', " ")
            };
            tokens[id] = Value::String(token.into_bytes());
            scores[id] = Value::F32(-1000.0);
            types[id] = Value::I32(if special { 3 } else { 4 });
        }
    }
    if phi3
        && let Some(added) = files
            .tokenizer
            .as_ref()
            .map(object)
            .transpose()?
            .and_then(|o| o.get("added_tokens"))
    {
        let added = added
            .as_array()
            .ok_or(Error::Invalid("Phi-3 JSON added tokens require an array"))?;
        for value in added {
            let item = object(value)?;
            let id = phi3_position(
                item.get("id")
                    .ok_or(Error::Invalid("Phi-3 JSON token ID is absent"))?,
                size,
                profile,
            )?;
            let token = text(
                item.get("content")
                    .ok_or(Error::Invalid("Phi-3 JSON token content is absent"))?,
            )?;
            tokens[id] = Value::String(crate::bytes(token.as_bytes())?);
            scores[id] = Value::F32(-1000.0);
            types[id] = Value::I32(if item.get("special").is_some_and(truth) {
                3
            } else {
                4
            });
        }
    }
    out.string("tokenizer.ggml.model", "llama")?;
    out.string("tokenizer.ggml.pre", "default")?;
    for (key, kind, values) in [
        ("tokenizer.ggml.tokens", 8, tokens),
        ("tokenizer.ggml.scores", 6, scores),
        ("tokenizer.ggml.token_type", 5, types),
    ] {
        if !values.is_empty() {
            out.put(
                key,
                Value::Array {
                    element_type: kind,
                    values,
                },
            )?;
        }
    }
    Ok(size)
}

// Phi-3's tokenizer.json overlay explicitly calls Python int(id), whereas
// added_tokens.json directly indexes the list. Preserve that distinction.
fn phi3_position(value: &Json, size: usize, profile: SourceProfile) -> Result<usize> {
    let index = match value {
        Json::Text(value) => key_position(
            value
                .as_str()
                .ok_or(Error::Invalid("Phi-3 token ID is not Unicode"))?,
            size,
            profile,
        )?,
        Json::Number(Number::Float(value)) => {
            if !value.is_finite() {
                return Err(Error::Invalid("Phi-3 token index is nonfinite"));
            }
            let truncated = value.trunc();
            if truncated < -(size as f64) || truncated >= size as f64 {
                return Err(Error::Invalid("Phi-3 token index exceeds vocabulary"));
            }
            Some(if truncated < 0.0 {
                (size as i64 + truncated as i64) as usize
            } else {
                truncated as usize
            })
        }
        _ => position(value, size)?,
    };
    index.ok_or(Error::Invalid("Phi-3 token index exceeds vocabulary"))
}

pub(crate) fn write(
    source: &mut SourceDirectory,
    config: &Config,
    budget: &mut JsonBudget,
    out: &mut Metadata,
    limits: &Limits,
    profile: SourceProfile,
) -> Result<()> {
    if config.family == Architecture::Mamba
        && source.read_optional("tokenizer.json")?.is_none()
        && source.read_optional("tokenizer.model")?.is_none()
    {
        // The builtin source path ignores unrelated tokenizer sidecars.
        return crate::mamba::builtin_vocab(config, out, limits);
    }
    let mut files = Files::load(source, budget)?;
    if config.family == Architecture::Mpt {
        return write_mpt(&files, source, config, budget, out, limits, profile);
    }
    let serialized_tokenizer = files.tokenizer.is_some();
    crate::bert::fill_tokenizer(source, &mut files, config, budget, limits)?;
    if files.tokenizer.is_none() && source.read_optional("tekken.json")?.is_some() {
        return Err(Error::Unsupported("Mistral Tekken conversion vocabulary"));
    }
    if config.family == Architecture::Llama
        && let Some(value) = files
            .config
            .as_ref()
            .map(object)
            .transpose()?
            .and_then(|o| o.get("add_prefix_space"))
            .filter(|v| !matches!(v, Json::Null))
    {
        out.boolean("tokenizer.ggml.add_space_prefix", truth(value))?;
    }
    // Phi-3 deliberately checks this exact class string and requires the
    // key when a tokenizer_config sidecar exists. Other classes use its
    // SentencePiece path without constructing an AutoTokenizer.
    let phi3_gpt2 = if config.family == Architecture::Phi3 {
        match files.config.as_ref() {
            Some(value) => {
                let value = object(value)?
                    .get("tokenizer_class")
                    .ok_or(Error::Invalid("Phi-3 tokenizer_class is absent"))?;
                matches!(value, Json::Text(t) if t.as_str() == Some("GPT2Tokenizer"))
            }
            None => false,
        }
    } else {
        false
    };
    let spm = if phi3_gpt2
        || config.family == Architecture::Mamba && files.tokenizer.is_some()
        || matches!(
            config.family,
            Architecture::Gpt2
                | Architecture::GptNeoX
                | Architecture::Bloom
                | Architecture::Falcon
                | Architecture::StarCoder
                | Architecture::StarCoder2
                | Architecture::Phi2
                | Architecture::Bert
        ) {
        None
    } else {
        source.read_optional("tokenizer.model")?
    };
    if config.family == Architecture::Phi3 && !phi3_gpt2 && spm.is_none() {
        return Err(Error::Invalid("Phi-3 tokenizer.model is absent"));
    }
    if matches!(config.family, Architecture::Gemma | Architecture::Gemma2) && spm.is_none() {
        return Err(Error::Invalid("Gemma tokenizer.model is absent"));
    }
    let (bound, load_merges) = if let Some(raw) = spm {
        (
            Some(sentencepiece_vocab(
                raw, &files, config, out, limits, profile,
            )?),
            false,
        )
    } else {
        crate::hf_bpe::write(&files, source, config, budget, out, limits, profile)?
    };
    special::write(
        source,
        config.root(),
        files.tokenizer.as_ref().filter(|_| serialized_tokenizer),
        files.config.as_ref(),
        budget,
        out,
        special::SpecialOptions {
            bound,
            load_merges,
            types: special::DEFAULT_TYPES,
            defaults: &[],
            profile,
        },
    )?;
    if config.family == Architecture::Gemma {
        // The old prefix/suffix/middle/fsep setter names do not exist in the
        // frozen writer. SpecialVocab still resolves their input overrides;
        // only its EOT field is emitted. Repeated common fields retain their
        // original insertion order through Metadata::put.
        special::write(
            source,
            config.root(),
            files.tokenizer.as_ref(),
            files.config.as_ref(),
            budget,
            out,
            special::SpecialOptions {
                bound: None,
                load_merges: false,
                types: &["prefix", "suffix", "middle", "fsep", "eot"],
                defaults: &[
                    ("prefix", 67),
                    ("suffix", 69),
                    ("middle", 68),
                    ("fsep", 70),
                    ("eot", 107),
                ],
                profile,
            },
        )?;
    }
    if matches!(config.family, Architecture::Gemma | Architecture::Gemma2) {
        out.boolean("tokenizer.ggml.add_space_prefix", false)?;
    }
    if config.family == Architecture::Llama
        && let Some(value) = config.get("vocab_size")?
    {
        if matches!(integer(value), Ok(32016)) {
            special::write(
                source,
                config.root(),
                files.tokenizer.as_ref(),
                files.config.as_ref(),
                budget,
                out,
                special::SpecialOptions {
                    bound: None,
                    load_merges: false,
                    types: &["prefix", "suffix", "middle", "eot"],
                    defaults: &[
                        ("prefix", 32007),
                        ("suffix", 32008),
                        ("middle", 32009),
                        ("eot", 32010),
                    ],
                    profile,
                },
            )?;
        }
        if matches!(integer(value), Ok(49152)) {
            out.boolean("tokenizer.ggml.add_bos_token", false)?;
        }
    }
    Ok(())
}

// MPT tries the entire GPT2 vocabulary routine, including special-token
// metadata, before falling back to SEA-LION's SentencePiece configuration.
// Preserve fields already emitted by an unsuccessful first attempt.
fn write_mpt(
    files: &Files,
    source: &mut SourceDirectory,
    config: &Config,
    budget: &mut JsonBudget,
    out: &mut Metadata,
    limits: &Limits,
    profile: SourceProfile,
) -> Result<()> {
    let gpt2 = crate::hf_bpe::write(files, source, config, budget, out, limits, profile).and_then(
        |(bound, load_merges)| {
            special::write(
                source,
                config.root(),
                files.tokenizer.as_ref(),
                files.config.as_ref(),
                budget,
                out,
                special::SpecialOptions {
                    bound,
                    load_merges,
                    types: special::DEFAULT_TYPES,
                    defaults: &[],
                    profile,
                },
            )
        },
    );
    match gpt2 {
        Ok(()) => return Ok(()),
        // A fallback must not bypass a declared resource budget.
        Err(error @ (Error::Limit(_) | Error::Checkpoint(llama_checkpoint::Error::Limit(_)))) => {
            return Err(error);
        }
        Err(_) => {}
    }
    let raw = source
        .read_optional("tokenizer.model")?
        .ok_or(Error::Invalid("MPT fallback tokenizer.model is absent"))?;
    let size = sentencepiece_vocab(raw, files, config, out, limits, profile)?;
    special::write(
        source,
        config.root(),
        files.tokenizer.as_ref(),
        files.config.as_ref(),
        budget,
        out,
        special::SpecialOptions {
            bound: Some(size),
            load_merges: false,
            types: special::DEFAULT_TYPES,
            defaults: &[],
            profile,
        },
    )?;
    out.boolean("tokenizer.ggml.add_bos_token", false)?;
    out.uint("tokenizer.ggml.padding_token_id", 3)?;
    out.uint("tokenizer.ggml.eos_token_id", 1)?;
    out.uint("tokenizer.ggml.unknown_token_id", 0)?;
    Ok(())
}
