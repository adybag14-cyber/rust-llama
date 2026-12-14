//! Absolute-position BERT encoders using the audited BGE WordPiece pipeline.
use crate::{
    Error, Limits, Result, bytes,
    config::Config,
    frozen::TensorName,
    reserve, string,
    util::{Metadata, object, optional_text, present, text, u32_value},
    vocab::Files,
};
use llama_checkpoint::SourceDirectory;
use llama_gguf::RawValue as Value;

const fn row(
    key: &'static str,
    canonical: &'static str,
    kind: &'static str,
    block: bool,
) -> TensorName {
    TensorName {
        key,
        canonical,
        kind,
        block,
    }
}
pub(crate) const NAMES: &[TensorName] = &[
    row(
        "embeddings.word_embeddings",
        "token_embd",
        "TOKEN_EMBD",
        false,
    ),
    row(
        "embeddings.position_embeddings",
        "position_embd",
        "POS_EMBD",
        false,
    ),
    row(
        "embeddings.token_type_embeddings",
        "token_types",
        "TOKEN_TYPES",
        false,
    ),
    row(
        "embeddings.LayerNorm",
        "token_embd_norm",
        "TOKEN_EMBD_NORM",
        false,
    ),
    row(
        "encoder.layer.{bid}.attention.self.query",
        "blk.{bid}.attn_q",
        "ATTN_Q",
        true,
    ),
    row(
        "encoder.layer.{bid}.attention.self.key",
        "blk.{bid}.attn_k",
        "ATTN_K",
        true,
    ),
    row(
        "encoder.layer.{bid}.attention.self.value",
        "blk.{bid}.attn_v",
        "ATTN_V",
        true,
    ),
    row(
        "encoder.layer.{bid}.attention.output.dense",
        "blk.{bid}.attn_output",
        "ATTN_OUT",
        true,
    ),
    row(
        "encoder.layer.{bid}.attention.output.LayerNorm",
        "blk.{bid}.attn_output_norm",
        "ATTN_OUT_NORM",
        true,
    ),
    row(
        "encoder.layer.{bid}.intermediate.dense",
        "blk.{bid}.ffn_up",
        "FFN_UP",
        true,
    ),
    row(
        "encoder.layer.{bid}.output.dense",
        "blk.{bid}.ffn_down",
        "FFN_DOWN",
        true,
    ),
    row(
        "encoder.layer.{bid}.output.LayerNorm",
        "blk.{bid}.layer_output_norm",
        "LAYER_OUT_NORM",
        true,
    ),
];

pub(crate) fn filter(raw: &[u8], max: usize) -> Result<Option<String>> {
    let raw = raw.strip_prefix(b"bert.").unwrap_or(raw);
    let name =
        std::str::from_utf8(raw).map_err(|_| Error::Invalid("non-Unicode BERT tensor name"))?;
    if matches!(
        name,
        "embeddings.position_ids" | "pooler.dense.weight" | "pooler.dense.bias"
    ) || name.starts_with("cls.predictions")
        || name.starts_with("cls.seq_relationship")
    {
        return Ok(None);
    }
    let s = if let Some(base) = name.strip_suffix(".gamma") {
        format!("{base}.weight")
    } else if let Some(base) = name.strip_suffix(".beta") {
        format!("{base}.bias")
    } else {
        string(name)?
    };
    if s.len() > max {
        return Err(Error::Limit("BERT tensor name"));
    }
    Ok(Some(s))
}

/// Ordered after the optional sentence-transformers pooling fields.
pub(crate) fn labels(config: &Config, out: &mut Metadata) -> Result<()> {
    if optional_text(config.get("position_embedding_type")?)?.is_some_and(|s| s != "absolute")
        || optional_text(config.get("hidden_act")?)?.is_some_and(|s| s != "gelu")
        || config.get("is_decoder")?.is_some_and(crate::util::truth)
        || config
            .get("add_cross_attention")?
            .is_some_and(crate::util::truth)
    {
        return Err(Error::Unsupported(
            "BERT requires absolute-position GELU encoder",
        ));
    }
    for name in [
        "hidden_size",
        "num_attention_heads",
        "num_hidden_layers",
        "intermediate_size",
        "max_position_embeddings",
    ] {
        if u32_value(config.required(&[name])?)? == 0 {
            return Err(Error::Invalid("zero BERT dimension"));
        }
    }
    let Some(labels) = present(config.get("id2label")?) else {
        return Ok(());
    };
    let labels = object(labels)?;
    if labels.is_empty()
        || (labels.len() == 2 && optional_text(labels.get("0"))? == Some("LABEL_0"))
    {
        return Ok(());
    }
    let mut values = Vec::new();
    reserve(&mut values, labels.len(), "BERT label array")?;
    for i in 0..labels.len() {
        let label = labels
            .get(&i.to_string())
            .ok_or(Error::Invalid("noncontiguous BERT label ids"))?;
        values.push(Value::String(bytes(text(label)?.as_bytes())?));
    }
    out.put(
        "bert.classifier.output_labels",
        Value::Array {
            element_type: 8,
            values,
        },
    )
}

// Full tokenizer sidecar identities, not model-name checks. Do not assign
// the same pre-tokenizer to another normalizer, vocabulary or postprocessor.
// The original probe hash 0876d13b... occurs twice at 261cd49c; its *last*
// assignment is jina-v2-en, not bert-bge.
const BGE_PROFILE: &[(&str, &str)] = &[
    (
        "tokenizer.json",
        "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    ),
    (
        "tokenizer_config.json",
        "9261e7d79b44c8195c1cada2b453e55b00aeb81e907a6664974b4d7776172ab3",
    ),
    (
        "special_tokens_map.json",
        "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3",
    ),
];

pub(crate) fn vocab(
    source: &mut SourceDirectory,
    config: &Config,
    files: &Files,
    out: &mut Metadata,
    limits: &Limits,
) -> Result<usize> {
    for &(path, digest) in BGE_PROFILE {
        let data = source.read_optional(path)?.ok_or(Error::Unsupported(
            "BERT requires the audited BGE tokenizer files",
        ))?;
        if llama_conformance::digest::sha256(data) != digest {
            return Err(Error::Unsupported("unverified BERT tokenizer profile"));
        }
    }
    if files.added.is_some()
        || source.read_optional("vocab.txt")?.is_some_and(|b| {
            llama_conformance::digest::sha256(b)
                != "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"
        })
    {
        return Err(Error::Unsupported("unverified BERT vocabulary overlay"));
    }
    let root = object(
        files
            .tokenizer
            .as_ref()
            .ok_or(Error::Invalid("BERT tokenizer"))?,
    )?;
    let model = object(
        root.get("model")
            .ok_or(Error::Invalid("BERT tokenizer model"))?,
    )?;
    let vocab = object(
        model
            .get("vocab")
            .ok_or(Error::Invalid("BERT WordPiece vocabulary"))?,
    )?;
    let size = u32_value(config.required(&["vocab_size"])?)? as usize;
    if size != vocab.len() {
        return Err(Error::Invalid("BERT vocabulary and embedding count differ"));
    }
    if size > limits.max_vocabulary {
        return Err(Error::Limit("BERT vocabulary size"));
    }
    let mut names = Vec::new();
    reserve(&mut names, size, "BERT vocabulary ordering")?;
    names.resize(size, None);
    for (name, id) in vocab.entries() {
        let slot = names
            .get_mut(u32_value(id)? as usize)
            .ok_or(Error::Invalid("BERT vocabulary id"))?;
        if slot
            .replace(name.as_str().ok_or(Error::Invalid("BERT token text"))?)
            .is_some()
        {
            return Err(Error::Invalid("duplicate BERT vocabulary id"));
        }
    }
    let mut types = Vec::new();
    reserve(&mut types, size, "BERT token types")?;
    types.resize(size, Value::I32(1));
    let added = root
        .get("added_tokens")
        .and_then(|v| v.as_array())
        .ok_or(Error::Invalid("BERT control tokens"))?;
    for value in added {
        let record = object(value)?;
        let id = u32_value(record.get("id").ok_or(Error::Invalid("BERT control id"))?)? as usize;
        if !record.get("special").is_some_and(crate::util::truth)
            || names.get(id).copied().flatten() != optional_text(record.get("content"))?
        {
            return Err(Error::Invalid("BERT control token mismatch"));
        }
        *types.get_mut(id).ok_or(Error::Invalid("BERT control id"))? = Value::I32(3);
    }
    let mut tokens = Vec::new();
    reserve(&mut tokens, size, "BERT token list")?;
    for (name, kind) in names.into_iter().zip(&types) {
        let name = name.ok_or(Error::Invalid("BERT vocabulary gap"))?;
        let token = if matches!(kind, Value::I32(3)) {
            bytes(name.as_bytes())?
        } else if let Some(suffix) = name.strip_prefix("##") {
            bytes(suffix.as_bytes())?
        } else {
            format!("\u{2581}{name}").into_bytes()
        };
        tokens.push(Value::String(token));
    }
    let ntypes = present(config.get("type_vocab_size")?)
        .map(u32_value)
        .transpose()?
        .unwrap_or(2);
    if ntypes == 0 {
        return Err(Error::Invalid("empty BERT type embeddings"));
    }
    out.uint("tokenizer.ggml.token_type_count", ntypes)?;
    out.string("tokenizer.ggml.model", "bert")?;
    out.string("tokenizer.ggml.pre", "jina-v2-en")?;
    out.put(
        "tokenizer.ggml.tokens",
        Value::Array {
            element_type: 8,
            values: tokens,
        },
    )?;
    out.put(
        "tokenizer.ggml.token_type",
        Value::Array {
            element_type: 5,
            values: types,
        },
    )?;
    Ok(size)
}
