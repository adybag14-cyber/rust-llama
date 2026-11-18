//! Retained model templates. Named reranking is independent of the ordinary
//! chat formatter and does not change its existing admission or byte behavior.
use crate::{Error, Result};
use llama_gguf::{GgufSet, RawValue, Value, native_scalar};
use std::collections::BTreeMap;

#[derive(Debug, Clone)]
pub(crate) struct ModelTemplates {
    chat: Option<Vec<u8>>,
    rerank: NamedTemplate,
}

#[derive(Debug, Clone)]
enum NamedTemplate {
    Absent,
    Bytes(Vec<u8>),
    // Only the two frozen x64 native profiles have qualified scalar formatting.
    // Other targets keep the unsupported boundary explicit at rerank access.
    FloatingScalar,
}

fn copy(bytes: &[u8]) -> Result<Vec<u8>> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(bytes.len())
        .map_err(|_| Error::Invalid("chat template byte allocation".into()))?;
    result.extend_from_slice(bytes);
    Ok(result)
}

// Scalar metadata skips arrays before the first insertion. The semantic
// projection used by ordinary model getters retains them instead.
fn rerank_scalar<'a>(
    entries: impl Iterator<Item = (&'a [u8], &'a RawValue)>,
) -> Option<&'a RawValue> {
    const KEY: &[u8] = b"tokenizer.chat_template.rerank";
    entries
        .filter(|(key, _)| key.starts_with(KEY) && (key.len() == KEY.len() || key[KEY.len()] == 0))
        .map(|(_, value)| value)
        .find(|value| !matches!(value, RawValue::Array { .. }))
}

impl ModelTemplates {
    pub(crate) fn from_gguf(files: &GgufSet) -> Result<Self> {
        let rerank = rerank_scalar(
            files
                .raw_metadata_order()
                .map(|key| (key, &files.raw_metadata()[key])),
        );
        Self::from_metadata(files.metadata(), rerank)
    }

    fn from_metadata(
        metadata: &BTreeMap<String, Value>,
        rerank: Option<&RawValue>,
    ) -> Result<Self> {
        // Preserve the existing ordinary chat-template admission exactly.
        let chat = match metadata.get("tokenizer.chat_template") {
            Some(value @ (Value::String(_) | Value::ByteString(_))) => {
                Some(copy(value.as_bytes().ok_or_else(|| {
                    Error::Invalid("string metadata has no byte representation".into())
                })?)?)
            }
            Some(_) => {
                return Err(Error::Unsupported(
                    "multiple/nonstrings chat templates".into(),
                ));
            }
            None => None,
        };
        // llama_model_base::load_hparams skips arrays before insertion into
        // its scalar map. Read that original-order view, independently of the
        // semantic model projection used for ordinary chat admission.
        let rerank = match rerank {
            None | Some(RawValue::Array { .. }) => NamedTemplate::Absent,
            Some(value @ (RawValue::String(_) | RawValue::ByteString(_))) => {
                let bytes = value.as_bytes().ok_or_else(|| {
                    Error::Invalid("string metadata has no byte representation".into())
                })?;
                let end = bytes
                    .iter()
                    .position(|&byte| byte == 0)
                    .unwrap_or(bytes.len());
                NamedTemplate::Bytes(copy(&bytes[..end])?)
            }
            Some(RawValue::Bool(value)) => NamedTemplate::Bytes(value.to_string().into_bytes()),
            Some(RawValue::U8(value)) => NamedTemplate::Bytes(value.to_string().into_bytes()),
            Some(RawValue::I8(value)) => NamedTemplate::Bytes(value.to_string().into_bytes()),
            Some(RawValue::U16(value)) => NamedTemplate::Bytes(value.to_string().into_bytes()),
            Some(RawValue::I16(value)) => NamedTemplate::Bytes(value.to_string().into_bytes()),
            Some(RawValue::U32(value)) => NamedTemplate::Bytes(value.to_string().into_bytes()),
            Some(RawValue::I32(value)) => NamedTemplate::Bytes(value.to_string().into_bytes()),
            Some(RawValue::U64(value)) => NamedTemplate::Bytes(value.to_string().into_bytes()),
            Some(RawValue::I64(value)) => NamedTemplate::Bytes(value.to_string().into_bytes()),
            Some(RawValue::F32(value)) => match native_scalar::current_profile() {
                Some(profile) => NamedTemplate::Bytes(
                    native_scalar::format_f32(*value, profile)
                        .map_err(Error::Invalid)?
                        .into_bytes(),
                ),
                None => NamedTemplate::FloatingScalar,
            },
            Some(RawValue::F64(value)) => match native_scalar::current_profile() {
                Some(profile) => NamedTemplate::Bytes(
                    native_scalar::format_f64(*value, profile)
                        .map_err(Error::Invalid)?
                        .into_bytes(),
                ),
                None => NamedTemplate::FloatingScalar,
            },
        };
        Ok(Self { chat, rerank })
    }

    pub(crate) fn as_deref(&self) -> Option<&[u8]> {
        self.chat.as_deref()
    }

    pub(crate) fn rerank(&self) -> Result<Option<&[u8]>> {
        match &self.rerank {
            NamedTemplate::Absent => Ok(None),
            NamedTemplate::Bytes(bytes) => Ok(Some(bytes)),
            NamedTemplate::FloatingScalar => Err(Error::Unsupported(
                "floating scalar rerank templates require a qualified x64 GNU/MSVC target".into(),
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use llama_gguf::{Limits, RawGguf, RawTensorDescriptor, write_raw_header};
    use std::io::Cursor;

    fn named(value: &RawValue) -> ModelTemplates {
        ModelTemplates::from_metadata(&BTreeMap::new(), Some(value)).unwrap()
    }

    fn raw(entries: &[(&[u8], RawValue)]) -> RawGguf<Cursor<Vec<u8>>> {
        let refs: Vec<_> = entries.iter().map(|(key, value)| (*key, value)).collect();
        let mut bytes = Vec::new();
        write_raw_header(
            &mut bytes,
            &refs,
            &[] as &[RawTensorDescriptor<'_>],
            &Limits::default(),
        )
        .unwrap();
        RawGguf::read(Cursor::new(bytes), Limits::default()).unwrap()
    }

    #[test]
    fn named_template_preserves_bytes_c_prefix_and_independent_chat() {
        let value = RawValue::ByteString(b"{query}\xff\0ignored".to_vec());
        let metadata = BTreeMap::from([(
            "tokenizer.chat_template".into(),
            Value::String("chat".into()),
        )]);
        let templates = ModelTemplates::from_metadata(&metadata, Some(&value)).unwrap();
        assert_eq!(templates.as_deref(), Some(b"chat".as_slice()));
        assert_eq!(templates.rerank().unwrap(), Some(b"{query}\xff".as_slice()));
        let empty = RawValue::String(Vec::new());
        assert_eq!(named(&empty).rerank().unwrap(), Some(b"".as_slice()));
    }

    #[test]
    fn named_scalars_arrays_and_target_profile_keep_source_distinctions() {
        for (input, expected) in [
            (RawValue::I64(i64::MIN), "-9223372036854775808"),
            (RawValue::U64(u64::MAX), "18446744073709551615"),
            (RawValue::Bool(true), "true"),
            (RawValue::Bool(false), "false"),
        ] {
            assert_eq!(named(&input).rerank().unwrap(), Some(expected.as_bytes()));
        }
        let array = RawValue::Array {
            element_type: 8,
            values: vec![RawValue::String(b"ignored".to_vec())],
        };
        assert!(named(&array).rerank().unwrap().is_none());
        let templates = named(&RawValue::F32(1.25));
        assert!(templates.as_deref().is_none());
        if native_scalar::current_profile().is_some() {
            assert_eq!(templates.rerank().unwrap(), Some(b"1.250000".as_slice()));
        } else {
            assert!(matches!(templates.rerank(), Err(Error::Unsupported(_))));
        }
    }

    #[test]
    fn floating_named_templates_retain_scalar_width_and_native_spelling() {
        let Some(profile) = native_scalar::current_profile() else {
            assert!(matches!(
                named(&RawValue::F64(1.25)).rerank(),
                Err(Error::Unsupported(_))
            ));
            return;
        };
        let f64_snan = if profile == native_scalar::Profile::Msvc {
            "nan(snan)"
        } else {
            "nan"
        };
        let indefinite = if profile == native_scalar::Profile::Msvc {
            "-nan(ind)"
        } else {
            "-nan"
        };
        for (value, expected) in [
            (RawValue::F32(-0.0), "-0.000000"),
            (RawValue::F64(-0.0), "-0.000000"),
            (RawValue::F64(0.0078125), "0.007812"),
            (RawValue::F64(0.0234375), "0.023438"),
            (RawValue::F32(f32::from_bits(0x7f81_2345)), "nan"),
            (
                RawValue::F64(f64::from_bits(0x7ff0_1234_5678_9abc)),
                f64_snan,
            ),
            (RawValue::F32(f32::from_bits(0xffc0_0000)), indefinite),
            (
                RawValue::F64(f64::from_bits(0xfff8_0000_0000_0000)),
                indefinite,
            ),
        ] {
            assert_eq!(named(&value).rerank().unwrap(), Some(expected.as_bytes()));
        }
    }

    #[test]
    fn named_template_skips_array_alias_before_first_scalar() {
        let file = raw(&[
            (
                b"tokenizer.chat_template.rerank\0array",
                RawValue::Array {
                    element_type: 8,
                    values: vec![RawValue::String(b"ignored".to_vec())],
                },
            ),
            (
                b"tokenizer.chat_template.rerank",
                RawValue::String(b"{query}/{document}\0ignored".to_vec()),
            ),
        ]);
        // The semantic model view really does stop at the earlier array.
        assert!(matches!(
            file.metadata_native(b"tokenizer.chat_template.rerank"),
            Some(RawValue::Array { .. })
        ));
        let scalar = rerank_scalar(file.metadata_order().map(|key| (key, &file.metadata[key])));
        let templates = ModelTemplates::from_metadata(&BTreeMap::new(), scalar).unwrap();
        assert_eq!(
            templates.rerank().unwrap(),
            Some(b"{query}/{document}".as_slice())
        );
    }

    #[test]
    fn named_template_keeps_first_scalar_wire_order_and_exact_key_prefix() {
        let file = raw(&[
            (
                b"tokenizer.chat_template.reranking",
                RawValue::String(b"wrong longer key".to_vec()),
            ),
            (
                b"tokenizer.chat_template.rerank\0z-first",
                RawValue::Bool(false),
            ),
            (
                b"tokenizer.chat_template.rerank\0a-second",
                RawValue::String(b"wrong map order".to_vec()),
            ),
            (
                b"tokenizer.chat_template.rerank",
                RawValue::String(b"wrong exact-key preference".to_vec()),
            ),
        ]);
        let scalar = rerank_scalar(file.metadata_order().map(|key| (key, &file.metadata[key])));
        let templates = ModelTemplates::from_metadata(&BTreeMap::new(), scalar).unwrap();
        assert_eq!(templates.rerank().unwrap(), Some(b"false".as_slice()));
    }
}
