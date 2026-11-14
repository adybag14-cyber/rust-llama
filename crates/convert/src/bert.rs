//! Dense BERT conversion metadata and source-defined classifier labels.
use crate::config::{Architecture, Config};
use crate::hf_bpe::IndexKey;
use crate::util::{JsonBudget, Metadata, integer, object, present, text, truth};
use crate::{Error, Limits, Result, reserve};
use llama_checkpoint::{SourceDirectory, Value as Json};
use llama_gguf::RawValue as Value;

pub(crate) fn labels(config: &Config, limits: &Limits) -> Result<Option<Value>> {
    if config.family != Architecture::Bert {
        return Ok(None);
    }
    let normalized = config.normalized_key("id2label")?;
    let value = if normalized {
        present(config.root().get("id2label"))
    } else {
        config.get("id2label")?
    };
    if normalized && value.is_none() {
        let count = present(config.root().get("num_labels"))
            .map(integer)
            .transpose()?
            .unwrap_or(2)
            .max(0);
        let count =
            usize::try_from(count).map_err(|_| Error::Limit("BERT classifier label count"))?;
        if count > limits.max_vocabulary {
            return Err(Error::Limit("BERT classifier label count"));
        }
        if count == 0 || count == 2 {
            return Ok(None);
        }
        let mut values = Vec::new();
        reserve(&mut values, count, "BERT default labels")?;
        for index in 0..count {
            values.push(Value::String(format!("LABEL_{index}").into_bytes()));
        }
        return Ok(Some(Value::Array {
            element_type: 8,
            values,
        }));
    }
    let Some(value) = value.filter(|v| truth(v)) else {
        return Ok(None);
    };
    let map = object(value)?;
    if map.len() > limits.max_vocabulary {
        return Err(Error::Limit("BERT classifier label count"));
    }
    let mut ordered = Vec::new();
    reserve(&mut ordered, map.len(), "BERT label ordering")?;
    if normalized {
        for (order, (key, value)) in map.entries().enumerate() {
            let key = key
                .as_str()
                .ok_or(Error::Invalid("BERT label key is not Unicode"))?;
            ordered.push((IndexKey::from_key(key, config.profile)?, order, value));
        }
        ordered.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut values = Vec::new();
        reserve(&mut values, ordered.len(), "BERT unique labels")?;
        let zero = IndexKey::from_key("0", config.profile)?;
        let mut zero_value = None;
        let mut at = 0;
        while at < ordered.len() {
            let mut end = at + 1;
            while end < ordered.len() && ordered[at].0.cmp(&ordered[end].0).is_eq() {
                end += 1;
            }
            let value = ordered[end - 1].2;
            if ordered[at].0.cmp(&zero).is_eq() {
                zero_value = Some(value);
            }
            values.push(value);
            at = end;
        }
        if values.len() == 2 {
            let first =
                zero_value.ok_or(Error::Invalid("BERT two-label map has no integer zero key"))?;
            if matches!(text(first), Ok("LABEL_0")) {
                return Ok(None);
            }
        }
        return Ok(Some(crate::bloom::ordered_array(&values)?));
    }
    // Raw/nested JSON keys remain strings. The frozen constructor's integer
    // lookup for a two-label map therefore fails before metadata generation.
    if map.len() == 2 {
        return Err(Error::Invalid(
            "raw BERT two-label map has no integer zero key",
        ));
    }
    let mut rows = Vec::new();
    reserve(&mut rows, map.len(), "raw BERT label ordering")?;
    for (key, value) in map.entries() {
        rows.push((
            key.as_str()
                .ok_or(Error::Invalid("BERT label key is not Unicode"))?,
            value,
        ));
    }
    rows.sort_unstable_by(|a, b| a.0.cmp(b.0));
    let mut values = Vec::new();
    reserve(&mut values, rows.len(), "raw BERT labels")?;
    values.extend(rows.into_iter().map(|v| v.1));
    Ok(Some(crate::bloom::ordered_array(&values)?))
}

pub(crate) fn classification_metadata(
    config: &Config,
    limits: &Limits,
    out: &mut Metadata,
) -> Result<()> {
    if let Some(labels) = labels(config, limits)? {
        out.put("bert.classifier.output_labels", labels)?;
    }
    Ok(())
}

/// The ordinary BertTokenizer slow fallback is a deterministic WordPiece
/// construction from vocab.txt. It does not execute Python or tokenizer code.
pub(crate) fn fill_tokenizer(
    source: &mut SourceDirectory,
    files: &mut crate::vocab::Files,
    config: &Config,
    budget: &mut JsonBudget,
    limits: &Limits,
) -> Result<()> {
    if config.family != Architecture::Bert || files.tokenizer.is_some() {
        return Ok(());
    }
    let options = files.config.as_ref().map(object).transpose()?;
    let special_map = if options.is_none_or(|v| v.get("added_tokens_decoder").is_none()) {
        source
            .read_optional("special_tokens_map.json")?
            .map(|raw| budget.parse(raw))
            .transpose()?
    } else {
        None
    };
    let special_map = special_map.as_ref().map(object).transpose()?;
    let class = match present(options.and_then(|v| v.get("tokenizer_class"))) {
        Some(value) => text(value)?,
        None => config.auto_tokenizer_fallback()?,
    };
    if !matches!(class, "BertTokenizer" | "BertTokenizerFast") {
        return Err(Error::Unsupported(
            "missing tokenizer.json requires the BERT vocab.txt constructor",
        ));
    }
    let flag = |name, default| -> Result<bool> {
        match options.and_then(|v| v.get(name)) {
            None => Ok(default),
            Some(Json::Bool(v)) => Ok(*v),
            _ => Err(Error::Invalid("BERT slow tokenizer boolean")),
        }
    };
    let lower = flag("do_lower_case", true)?;
    let cjk = flag("tokenize_chinese_chars", true)?;
    let accents = match options.and_then(|v| v.get("strip_accents")) {
        None | Some(Json::Null) => "null",
        Some(Json::Bool(true)) => "true",
        Some(Json::Bool(false)) => "false",
        _ => return Err(Error::Invalid("BERT slow tokenizer strip_accents")),
    };
    let special = |key, default| -> Result<&str> {
        // The legacy sidecar overlays the configured special-token names
        // before the slow vocabulary is converted into the fast backend.
        match special_map
            .and_then(|v| v.get(key))
            .or_else(|| options.and_then(|v| v.get(key)))
        {
            None => Ok(default),
            Some(Json::Object(value)) => text(
                value
                    .get("content")
                    .ok_or(Error::Invalid("BERT special token content"))?,
            ),
            Some(value) => text(value),
        }
    };
    let unk = special("unk_token", "[UNK]")?;
    let cls = special("cls_token", "[CLS]")?;
    let sep = special("sep_token", "[SEP]")?;
    let raw = source.read_required("vocab.txt")?;
    let raw =
        std::str::from_utf8(raw).map_err(|_| Error::Invalid("BERT vocab.txt is not UTF-8"))?;
    let mut tokens = Vec::new();
    let (mut start, mut at) = (0, 0);
    while at < raw.len() {
        let byte = raw.as_bytes()[at];
        if matches!(byte, b'\n' | b'\r') {
            reserve(&mut tokens, 1, "BERT vocab.txt rows")?;
            tokens.push(&raw[start..at]);
            if tokens.len() > limits.max_vocabulary {
                return Err(Error::Limit("BERT vocab.txt rows"));
            }
            at += 1;
            if byte == b'\r' && raw.as_bytes().get(at) == Some(&b'\n') {
                at += 1;
            }
            start = at;
        } else {
            at += 1;
        }
    }
    if start < raw.len() {
        reserve(&mut tokens, 1, "BERT vocab.txt final row")?;
        tokens.push(&raw[start..]);
    }
    if tokens.len() > limits.max_vocabulary {
        return Err(Error::Limit("BERT vocab.txt rows"));
    }
    let lookup = |name| tokens.iter().rposition(|v| *v == name);
    let special_id = |name| {
        lookup(name).or_else(|| lookup(unk)).ok_or(Error::Invalid(
            "BERT slow special token has no vocabulary ID",
        ))
    };
    let cls_id = special_id(cls)?;
    let sep_id = special_id(sep)?;
    let mut encoded = String::new();
    let mut append = |value: &str| -> Result<()> {
        let size = encoded
            .len()
            .checked_add(value.len())
            .ok_or(Error::Limit("BERT tokenizer construction"))?;
        if size > limits.max_working_bytes {
            return Err(Error::Limit("BERT tokenizer construction"));
        }
        encoded
            .try_reserve(value.len())
            .map_err(|_| Error::Limit("BERT tokenizer construction"))?;
        encoded.push_str(value);
        Ok(())
    };
    fn quoted(mut append: impl FnMut(&str) -> Result<()>, value: &str) -> Result<()> {
        append("\"")?;
        for ch in value.chars() {
            match ch {
                '"' => append("\\\"")?,
                '\\' => append("\\\\")?,
                ch if (ch as u32) < 32 => append(&format!("\\u{:04x}", ch as u32))?,
                ch => {
                    let mut local = [0; 4];
                    append(ch.encode_utf8(&mut local))?;
                }
            }
        }
        append("\"")
    }
    append(
        "{\"version\":\"1.0\",\"added_tokens\":[],\"normalizer\":{\"type\":\"BertNormalizer\",\"clean_text\":true,\"handle_chinese_chars\":",
    )?;
    append(if cjk { "true" } else { "false" })?;
    append(",\"lowercase\":")?;
    append(if lower { "true" } else { "false" })?;
    append(",\"strip_accents\":")?;
    append(accents)?;
    append(
        "},\"pre_tokenizer\":{\"type\":\"BertPreTokenizer\"},\"decoder\":{\"type\":\"WordPiece\",\"prefix\":\"##\",\"cleanup\":true},\"model\":{\"type\":\"WordPiece\",\"unk_token\":",
    )?;
    quoted(&mut append, unk)?;
    append(",\"continuing_subword_prefix\":\"##\",\"max_input_chars_per_word\":100,\"vocab\":{")?;
    for (id, token) in tokens.iter().enumerate() {
        if id != 0 {
            append(",")?;
        }
        quoted(&mut append, token)?;
        append(":")?;
        append(&id.to_string())?;
    }
    append("}},\"post_processor\":{\"type\":\"BertProcessing\",\"cls\":[")?;
    quoted(&mut append, cls)?;
    append(",")?;
    append(&cls_id.to_string())?;
    append("],\"sep\":[")?;
    quoted(&mut append, sep)?;
    append(",")?;
    append(&sep_id.to_string())?;
    append("]}}")?;
    files.tokenizer = Some(budget.parse(encoded.as_bytes())?);
    Ok(())
}
