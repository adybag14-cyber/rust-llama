//! Bounded WordPiece normalization and decoding for the frozen HF converter.
//! Scalar categories and lowercase expansions are independently captured from
//! Tokenizers 0.22.2 on both native reference hosts.
use crate::hf_backend::nfc;
use crate::hf_wordpiece_data as data;
use crate::util::{object, text};
use crate::{Error, Result};
use llama_checkpoint::{Number, Object, Value as Json};

pub(crate) fn flags(ch: char) -> u8 {
    let cp = ch as u32;
    let at = data::FLAGS.partition_point(|&(first, _, _)| first <= cp);
    if at > 0 && cp <= data::FLAGS[at - 1].1 {
        data::FLAGS[at - 1].2
    } else {
        0
    }
}
fn charge(work: &mut usize, amount: usize) -> Result<()> {
    *work = work
        .checked_sub(amount)
        .ok_or(Error::Limit("HF tokenizer work budget"))?;
    Ok(())
}
fn append(out: &mut String, value: &str, max: usize, work: &mut usize) -> Result<()> {
    let size = out
        .len()
        .checked_add(value.len())
        .ok_or(Error::Limit("HF WordPiece text size"))?;
    if size > max {
        return Err(Error::Limit("HF WordPiece text size"));
    }
    charge(work, value.len())?;
    out.try_reserve(value.len())
        .map_err(|_| Error::Limit("HF WordPiece text allocation"))?;
    out.push_str(value);
    Ok(())
}
fn boolean(value: Option<&Json>, default: Option<bool>) -> Result<bool> {
    match value {
        Some(Json::Bool(v)) => Ok(*v),
        None => default.ok_or(Error::Invalid("BERT normalizer boolean is absent")),
        _ => Err(Error::Invalid("BERT normalizer boolean has the wrong type")),
    }
}
fn optional_boolean(value: Option<&Json>) -> Result<Option<bool>> {
    match value {
        None | Some(Json::Null) => Ok(None),
        Some(Json::Bool(v)) => Ok(Some(*v)),
        _ => Err(Error::Invalid("BERT strip_accents has the wrong type")),
    }
}
#[derive(Debug, Clone, Copy)]
pub(crate) struct BertNormalization {
    pub clean: bool,
    pub cjk: bool,
    pub strip: Option<bool>,
    pub lower: bool,
}
impl BertNormalization {
    /// Schema validation occurs first. An unknown legacy tag can select the
    /// field-based Bert variant, whereas a known alternate tag takes precedence.
    pub fn parse(value: Option<&Json>) -> Result<Option<Self>> {
        let Some(value) = value.filter(|v| !matches!(v, Json::Null)) else {
            return Ok(None);
        };
        let value = object(value)?;
        let kind = value.get("type").and_then(|v| text(v).ok());
        if matches!(
            kind,
            Some(
                "Strip"
                    | "StripAccents"
                    | "NFC"
                    | "NFD"
                    | "NFKC"
                    | "NFKD"
                    | "Sequence"
                    | "Lowercase"
                    | "Nmt"
                    | "Precompiled"
                    | "Replace"
                    | "Prepend"
                    | "ByteLevel"
            )
        ) {
            return Ok(None);
        }
        if value.get("clean_text").is_none()
            || value.get("handle_chinese_chars").is_none()
            || value.get("lowercase").is_none()
        {
            return Ok(None);
        }
        Ok(Some(Self {
            clean: boolean(value.get("clean_text"), None)?,
            cjk: boolean(value.get("handle_chinese_chars"), None)?,
            strip: optional_boolean(value.get("strip_accents"))?,
            lower: boolean(value.get("lowercase"), None)?,
        }))
    }
    pub fn apply_class_options(&mut self, config: Option<&Object>) -> Result<()> {
        let get = |key| config.and_then(|c| c.get(key));
        self.lower = boolean(get("do_lower_case"), Some(true))?;
        self.cjk = boolean(get("tokenize_chinese_chars"), Some(true))?;
        self.strip = optional_boolean(get("strip_accents"))?;
        Ok(())
    }
    pub fn normalize(self, input: &str, max: usize, work: &mut usize) -> Result<String> {
        if input.len() > max {
            return Err(Error::Limit("HF WordPiece input size"));
        }
        let mut cleaned = String::new();
        for ch in input.chars() {
            charge(work, 1)?;
            let bits = flags(ch);
            if self.clean && bits & 1 != 0 {
                continue;
            }
            let ch = if self.clean && bits & 2 != 0 { ' ' } else { ch };
            if self.cjk && bits & 16 != 0 {
                append(&mut cleaned, " ", max, work)?;
            }
            let mut encoded = [0; 4];
            append(&mut cleaned, ch.encode_utf8(&mut encoded), max, work)?;
            if self.cjk && bits & 16 != 0 {
                append(&mut cleaned, " ", max, work)?;
            }
        }
        let strip = self.strip.unwrap_or(self.lower);
        let decomposed = if strip {
            Some(nfc::decompose(&cleaned, max, work)?)
        } else {
            None
        };
        let source = decomposed.as_deref().unwrap_or(&cleaned);
        let mut output = String::new();
        for ch in source.chars() {
            charge(work, 1)?;
            if strip && flags(ch) & 32 != 0 {
                continue;
            }
            if self.lower
                && let Ok(at) = data::LOWER.binary_search_by_key(&(ch as u32), |v| v.0)
            {
                append(&mut output, data::LOWER[at].1, max, work)?;
            } else {
                let mut encoded = [0; 4];
                append(&mut output, ch.encode_utf8(&mut encoded), max, work)?;
            }
        }
        Ok(output)
    }
}

pub(crate) fn max_word_chars(model: &Object) -> Result<usize> {
    match model.get("max_input_chars_per_word") {
        Some(Json::Number(Number::Integer(v))) => v
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .ok_or(Error::Invalid("WordPiece maximum character count")),
        _ => Err(Error::Invalid("WordPiece maximum character count")),
    }
}

#[derive(Clone, Copy)]
pub(crate) enum Decoder<'a> {
    Join,
    WordPiece { prefix: &'a str, cleanup: bool },
}
impl<'a> Decoder<'a> {
    pub fn parse(value: Option<&'a Json>, depth: usize) -> Result<Option<Self>> {
        match crate::hf_schema::decoder(value, depth)? {
            "None" => Ok(Some(Self::Join)),
            "WordPiece" => {
                let value = object(value.ok_or(Error::Invalid("WordPiece decoder is absent"))?)?;
                Ok(Some(Self::WordPiece {
                    prefix: text(
                        value
                            .get("prefix")
                            .ok_or(Error::Invalid("WordPiece decoder prefix"))?,
                    )?,
                    cleanup: boolean(value.get("cleanup"), None)?,
                }))
            }
            "Sequence" => {
                let value = object(value.ok_or(Error::Invalid("decoder sequence is absent"))?)?;
                let children = value
                    .get("decoders")
                    .and_then(Json::as_array)
                    .ok_or(Error::Invalid("decoder sequence children"))?;
                if children.len() == 1 {
                    Self::parse(Some(&children[0]), depth + 1)
                } else {
                    Ok(None)
                }
            }
            _ => Ok(None),
        }
    }
    pub fn decode<'b>(
        self,
        tokens: impl IntoIterator<Item = &'b str>,
        max: usize,
        work: &mut usize,
    ) -> Result<String> {
        let mut result = String::new();
        for (index, token) in tokens.into_iter().enumerate() {
            let mut piece = String::new();
            let token = match self {
                Self::WordPiece { prefix, .. } if index > 0 && token.starts_with(prefix) => {
                    &token[prefix.len()..]
                }
                _ => {
                    if index > 0 {
                        append(&mut piece, " ", max, work)?;
                    }
                    token
                }
            };
            append(&mut piece, token, max, work)?;
            if matches!(self, Self::WordPiece { cleanup: true, .. }) {
                for (from, to) in [
                    (" .", "."),
                    (" ?", "?"),
                    (" !", "!"),
                    (" ,", ","),
                    (" ' ", "'"),
                    (" n't", "n't"),
                    (" 'm", "'m"),
                    (" do not", " don't"),
                    (" 's", "'s"),
                    (" 've", "'ve"),
                    (" 're", "'re"),
                ] {
                    if !piece.contains(from) {
                        continue;
                    }
                    let mut replaced = String::new();
                    let mut at = 0;
                    for (found, _) in piece.match_indices(from) {
                        append(&mut replaced, &piece[at..found], max, work)?;
                        append(&mut replaced, to, max, work)?;
                        at = found + from.len();
                    }
                    append(&mut replaced, &piece[at..], max, work)?;
                    piece = replaced;
                }
            }
            append(&mut result, &piece, max, work)?;
        }
        Ok(result)
    }
}
