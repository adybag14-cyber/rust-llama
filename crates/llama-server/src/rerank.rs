//! Bounded text reranking for the frozen Jina/TEI wire contracts.
//!
//! Reference: tools/server/server-context.cpp::handle_rerank_impl and
//! tools/server/server-common.cpp::format_{prompt,response}_rerank. The runtime
//! supplies raw classifier scores; embedding normalization is never applied.
use crate::provider::{InferenceProvider, ProviderError, RerankInfo};
use crate::stream::CancellationToken;
use llama_behavior::json::{self, Value};

pub(crate) struct Prepared {
    pub inputs: Vec<Vec<i32>>,
    documents: Vec<String>,
    top_n: usize,
    tei: bool,
    return_text: bool,
    model: String,
    prompt_tokens: u64,
}

fn input_limit() -> ProviderError {
    ProviderError::new(
        413,
        "request_too_large",
        "Reranking input exceeds the configured limit",
    )
}

fn parse_item(item: &Value) -> Result<String, ProviderError> {
    if let Some(text) = item.as_str() {
        return Ok(text.to_owned());
    }
    let object = item.as_object().ok_or_else(|| ProviderError::invalid(
        "rerank input must be a string or an object of the form {\"text\": ..., \"image\": ...}",
    ))?;
    if ["video", "fps", "max_frames"]
        .iter()
        .any(|key| object.contains_key(*key))
    {
        return Err(ProviderError::invalid(
            "video/fps/max_frames are not supported for rerank input",
        ));
    }
    let text = match object.get("text") {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(parts)) => {
            let mut bytes = 0_usize;
            for part in parts {
                let part = part.as_str().ok_or_else(|| {
                    ProviderError::invalid("\"text\" array elements must be strings")
                })?;
                bytes = bytes.checked_add(part.len()).ok_or_else(input_limit)?;
            }
            let mut text = String::new();
            text.try_reserve_exact(bytes).map_err(|_| input_limit())?;
            for part in parts {
                text.push_str(part.as_str().expect("text parts validated above"));
            }
            text
        }
        _ => {
            return Err(ProviderError::invalid(
                "\"text\" must be a string or an array of strings",
            ));
        }
    };
    match object.get("image") {
        None | Some(Value::Null) => {}
        Some(Value::Array(images)) => {
            if images.iter().any(|image| image.as_str().is_none()) {
                return Err(ProviderError::invalid(
                    "\"image\" array elements must be strings",
                ));
            }
            if !images.is_empty() {
                return Err(ProviderError::unsupported(
                    "Multimodal reranking is not implemented",
                ));
            }
        }
        Some(Value::String(_)) => {
            return Err(ProviderError::unsupported(
                "Multimodal reranking is not implemented",
            ));
        }
        _ => {
            return Err(ProviderError::invalid(
                "\"image\" must be a string or an array of strings",
            ));
        }
    }
    Ok(text)
}

fn top_n(body: &Value, default: usize) -> Result<usize, ProviderError> {
    // json_value<int> falls back for null/non-arithmetic input and converts
    // boolean false/true to 0/1. Only representable signed 32-bit conversions
    // are admitted until wider native conversions have independent evidence.
    let value = match body.get("top_n") {
        Some(Value::Integer(value)) => i32::try_from(*value)
            .map_err(|_| ProviderError::invalid("\"top_n\" integer value must fit in i32"))?,
        Some(Value::Unsigned(value)) => i32::try_from(*value)
            .map_err(|_| ProviderError::invalid("\"top_n\" integer value must fit in i32"))?,
        Some(Value::Bool(value)) => i32::from(*value),
        Some(Value::Number(value)) => {
            let truncated = value.trunc();
            if !value.is_finite()
                || truncated < f64::from(i32::MIN)
                || truncated > f64::from(i32::MAX)
            {
                return Err(ProviderError::invalid(
                    "\"top_n\" floating value must fit in i32",
                ));
            }
            truncated as i32
        }
        _ => return Ok(default),
    };
    if value < 0 {
        return Err(ProviderError::invalid("\"top_n\" must be >= 0"));
    }
    Ok((value as usize).min(default))
}

pub(crate) fn prepare(
    body: &Value,
    info: RerankInfo,
    provider: &dyn InferenceProvider,
    max_inputs: usize,
    max_tokens: usize,
    max_prompt_bytes: usize,
    cancel: &CancellationToken,
) -> Result<Prepared, ProviderError> {
    if cancel.is_cancelled() {
        return Err(ProviderError::cancelled());
    }
    let query = body
        .get("query")
        .ok_or_else(|| ProviderError::invalid("\"query\" must be provided"))?;
    let query = parse_item(query)?;
    let tei = body.get("texts").is_some();
    // The original json_value<json> falls back only for absent/null documents;
    // a non-null, incorrectly shaped documents value masks a valid texts value.
    let documents = body
        .get("documents")
        .filter(|value| !value.is_null())
        .or_else(|| body.get("texts").filter(|value| !value.is_null()))
        .and_then(Value::as_array)
        .filter(|documents| !documents.is_empty())
        .ok_or_else(|| {
            ProviderError::invalid("\"documents\" must be a non-empty array of strings or objects")
        })?;
    if documents.len() > max_inputs {
        return Err(input_limit());
    }
    if info.vocabulary_size == 0 || info.context_length == 0 {
        return Err(ProviderError::internal(
            "Provider returned invalid reranking dimensions",
        ));
    }
    let documents: Vec<String> = documents.iter().map(parse_item).collect::<Result<_, _>>()?;
    let top_n = top_n(body, documents.len())?;
    let mut inputs = Vec::with_capacity(documents.len());
    let mut token_count = 0_usize;
    let mut remaining_prompt_bytes = max_prompt_bytes;
    for document in &documents {
        if cancel.is_cancelled() {
            return Err(ProviderError::cancelled());
        }
        let input = provider.rerank_tokens(&query, document, remaining_prompt_bytes)?;
        remaining_prompt_bytes = remaining_prompt_bytes
            .checked_sub(input.prompt_bytes)
            .ok_or_else(input_limit)?;
        let tokens = input.tokens;
        if tokens.is_empty() {
            return Err(ProviderError::invalid(
                "Reranking pair cannot have an empty token sequence",
            ));
        }
        if tokens.len() > info.context_length {
            return Err(ProviderError::invalid(format!(
                "Reranking pair has {} tokens; context limit is {}",
                tokens.len(),
                info.context_length,
            )));
        }
        if tokens
            .iter()
            .any(|&token| token < 0 || token as usize >= info.vocabulary_size)
        {
            return Err(ProviderError::invalid(
                "Reranking pair contains an invalid token ID",
            ));
        }
        token_count = token_count
            .checked_add(tokens.len())
            .ok_or_else(input_limit)?;
        if token_count > max_tokens {
            return Err(input_limit());
        }
        inputs.push(tokens);
    }
    // Keep token usage in the defined range of the source int32 accumulator.
    if token_count > i32::MAX as usize {
        return Err(input_limit());
    }
    let model = body
        .get("model")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .or_else(|| provider.models().first().map(|model| model.id.clone()))
        .unwrap_or_else(|| "provider".into());
    Ok(Prepared {
        inputs,
        documents,
        top_n,
        tei,
        return_text: tei
            && body
                .get("return_text")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        model,
        prompt_tokens: token_count as u64,
    })
}

/// Original template expansion is one pass over template bytes. User text
/// inserted for either marker is never scanned for another substitution.
pub(crate) fn expand_template(
    template: &[u8],
    query: &[u8],
    document: &[u8],
    limit: usize,
) -> Result<Vec<u8>, ProviderError> {
    let mut bytes = 0_usize;
    let mut pos = 0;
    while pos < template.len() {
        let (size, step) = if template[pos..].starts_with(b"{query}") {
            (query.len(), 7)
        } else if template[pos..].starts_with(b"{document}") {
            (document.len(), 10)
        } else {
            (1, 1)
        };
        bytes = bytes.checked_add(size).ok_or_else(input_limit)?;
        if bytes > limit {
            return Err(input_limit());
        }
        pos += step;
    }
    let mut result = Vec::new();
    result.try_reserve_exact(bytes).map_err(|_| input_limit())?;
    pos = 0;
    while pos < template.len() {
        if template[pos..].starts_with(b"{query}") {
            result.extend_from_slice(query);
            pos += 7;
        } else if template[pos..].starts_with(b"{document}") {
            result.extend_from_slice(document);
            pos += 10;
        } else {
            result.push(template[pos]);
            pos += 1;
        }
    }
    Ok(result)
}

fn response_limit() -> ProviderError {
    ProviderError::new(
        413,
        "response_too_large",
        "Reranking output exceeds the configured response limit",
    )
}

fn append(body: &mut String, text: &str, limit: usize) -> Result<(), ProviderError> {
    if text.len() > limit.saturating_sub(body.len()) {
        return Err(response_limit());
    }
    body.push_str(text);
    Ok(())
}

fn append_json(body: &mut String, value: &Value, limit: usize) -> Result<(), ProviderError> {
    let text = json::stringify_with_limits(
        value,
        json::Limits {
            max_bytes: limit.saturating_sub(body.len()),
            max_depth: 8,
            max_nodes: 16,
        },
    )
    .map_err(|_| response_limit())?;
    append(body, &text, limit)
}

/// Reduce GNU's median-pivot partitioning to its all-comparisons-false case.
/// The insertion finish moves no elements in this domain. Each partition is
/// balanced, so the native introsort depth fallback is unreachable here.
/// This operates on indices, not a table of observed permutations.
fn gnu_equal_order<T>(ranks: &mut [T]) {
    if ranks.len() <= 16 {
        return;
    }
    ranks.swap(0, ranks.len() / 2);
    let mut lower = 1;
    let mut upper = ranks.len();
    loop {
        upper -= 1;
        if lower >= upper {
            break;
        }
        ranks.swap(lower, upper);
        lower += 1;
    }
    let (left, right) = ranks.split_at_mut(lower);
    gnu_equal_order(right);
    gnu_equal_order(left);
}

fn sort_ranks(ranks: &mut [(usize, f32)]) -> Result<(), ProviderError> {
    if ranks.len() > 16 {
        let all_equal = ranks.iter().all(|rank| rank.1 == ranks[0].1);
        if all_equal {
            if ranks.len() > 64 {
                return Err(ProviderError::unsupported(
                    "All-equal reranking above 64 documents requires native sort qualification",
                ));
            }
            if cfg!(all(
                target_os = "linux",
                target_arch = "x86_64",
                target_env = "gnu"
            )) {
                gnu_equal_order(ranks);
            } else if !cfg!(all(
                target_os = "windows",
                target_arch = "x86_64",
                target_env = "msvc"
            )) {
                return Err(ProviderError::unsupported(
                    "All-equal reranking above sixteen documents requires a qualified native sort profile",
                ));
            }
            // MSVC preserves the input order in every captured all-equal case.
            // The equivalent partition branch is present in adjacent inspected
            // STL versions; its original 14.51 header identity remains unclosed.
            return Ok(());
        }
        let mut keys: Vec<f32> = ranks.iter().map(|&(_, score)| score).collect();
        keys.sort_by(|left, right| left.partial_cmp(right).expect("finite scores"));
        if keys.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(ProviderError::unsupported(
                "Mixed tied reranking scores above sixteen documents require native sort qualification",
            ));
        }
    }
    ranks.sort_by(|left, right| right.1.partial_cmp(&left.1).expect("finite scores"));
    Ok(())
}

pub(crate) fn response(
    request: &Prepared,
    scores: Vec<f32>,
    limit: usize,
) -> Result<String, ProviderError> {
    if scores.len() != request.inputs.len() || scores.iter().any(|score| !score.is_finite()) {
        return Err(ProviderError::internal(
            "Provider returned invalid reranking scores",
        ));
    }
    let mut ranks: Vec<(usize, f32)> = scores.into_iter().enumerate().collect();
    if request.top_n != 0 {
        sort_ranks(&mut ranks)?;
    }
    ranks.truncate(request.top_n);
    let mut body = String::with_capacity(limit.min(8192));
    if request.tei {
        append(&mut body, "[", limit)?;
    } else {
        append(&mut body, "{\"model\":", limit)?;
        append_json(&mut body, &Value::String(request.model.clone()), limit)?;
        append(
            &mut body,
            &format!(
                ",\"object\":\"list\",\"usage\":{{\"prompt_tokens\":{},\"total_tokens\":{}}},\"results\":[",
                request.prompt_tokens, request.prompt_tokens,
            ),
            limit,
        )?;
    }
    for (position, (index, score)) in ranks.iter().enumerate() {
        if position != 0 {
            append(&mut body, ",", limit)?;
        }
        let label = if request.tei {
            "score"
        } else {
            "relevance_score"
        };
        let mut element = std::collections::BTreeMap::from([
            ("index".into(), Value::Unsigned(*index as u64)),
            (label.into(), Value::Number(f64::from(*score))),
        ]);
        if request.return_text {
            element.insert(
                "text".into(),
                Value::String(request.documents[*index].clone()),
            );
        }
        append_json(&mut body, &Value::Object(element), limit)?;
    }
    append(&mut body, if request.tei { "]" } else { "]}" }, limit)?;
    Ok(body)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::*;
    use crate::stream::CancellationToken;

    struct TokenObserver;
    impl InferenceProvider for TokenObserver {
        fn status(&self) -> ProviderStatus {
            ProviderStatus::Ready
        }
        fn models(&self) -> Vec<ModelInfo> {
            vec![ModelInfo {
                id: "observer".into(),
                owned_by: "test".into(),
            }]
        }
        fn generate(
            &self,
            _: &GenerationRequest,
            _: &mut dyn TokenSink,
            _: &CancellationToken,
        ) -> Result<GenerationSummary, ProviderError> {
            Err(ProviderError::unsupported("test-only"))
        }
        fn rerank_tokens(
            &self,
            query: &str,
            document: &str,
            _: usize,
        ) -> Result<RerankInput, ProviderError> {
            Ok(RerankInput {
                tokens: [1]
                    .into_iter()
                    .chain(query.bytes().map(i32::from))
                    .chain([2])
                    .chain(document.bytes().map(i32::from))
                    .chain([2])
                    .collect(),
                prompt_bytes: query.len() + document.len(),
            })
        }
    }
    fn request(body: &str) -> Result<Prepared, ProviderError> {
        prepare(
            &json::parse(body).unwrap(),
            RerankInfo {
                vocabulary_size: 256,
                context_length: 128,
            },
            &TokenObserver,
            64,
            8192,
            4096,
            &CancellationToken::new(),
        )
    }

    #[test]
    fn source_key_precedence_text_concatenation_and_usage_before_truncation() {
        let prepared = request(r#"{"query":{"text":["q","x"]},"documents":[{"text":["a","b"]},{}],"texts":["ignored"],"return_text":true,"top_n":1}"#).unwrap();
        assert_eq!(
            prepared.inputs,
            vec![vec![1, 113, 120, 2, 97, 98, 2], vec![1, 113, 120, 2, 2]]
        );
        let value = json::parse(&response(&prepared, vec![0.5, 7.0], 4096).unwrap()).unwrap();
        assert_eq!(value.as_array().unwrap().len(), 1);
        assert_eq!(
            value.as_array().unwrap()[0].get("index").unwrap().as_u64(),
            Some(1)
        );
        assert_eq!(
            value.as_array().unwrap()[0].get("text").unwrap().as_str(),
            Some("")
        );
        let prepared = request(r#"{"query":"q","documents":["a","bc"],"top_n":0}"#).unwrap();
        assert_eq!(prepared.inputs.len(), 2);
        let value = json::parse(&response(&prepared, vec![-7.5, 10.0], 4096).unwrap()).unwrap();
        assert!(value.get("results").unwrap().as_array().unwrap().is_empty());
        assert_eq!(
            value
                .get("usage")
                .unwrap()
                .get("total_tokens")
                .unwrap()
                .as_u64(),
            Some(11)
        );
    }

    #[test]
    fn source_null_fallback_wrong_shapes_and_top_n_coercions() {
        assert!(request(r#"{"query":"q","documents":null,"texts":["x"]}"#).is_ok());
        for body in [
            r#"{"query":"q","documents":{},"texts":["x"]}"#,
            r#"{"query":"q","documents":[]}"#,
            r#"{"documents":["x"]}"#,
            r#"{"query":{"text":[1]},"documents":["x"]}"#,
            r#"{"query":{"fps":null},"documents":["x"]}"#,
            r#"{"query":"q","documents":["x"],"top_n":-1}"#,
        ] {
            assert_eq!(request(body).err().unwrap().status, 400, "{body}");
        }
        for (top, expected) in [
            ("null", 2),
            ("\"1\"", 2),
            ("1.9", 1),
            ("true", 1),
            ("false", 0),
            ("2147483647", 2),
        ] {
            let prepared = request(&format!(
                "{{\"query\":\"q\",\"documents\":[\"x\",\"y\"],\"top_n\":{top}}}"
            ))
            .unwrap();
            assert_eq!(prepared.top_n, expected);
        }
        for top in [
            "2147483648",
            "4294967296",
            "-2147483649",
            "18446744073709551615",
            "1e100",
        ] {
            let body = format!("{{\"query\":\"q\",\"documents\":[\"x\"],\"top_n\":{top}}}");
            assert_eq!(request(&body).err().unwrap().status, 400, "{body}");
        }
        assert_eq!(
            request(r#"{"query":"q","documents":[{"image":"url"}]}"#)
                .err()
                .unwrap()
                .status,
            501
        );
        assert!(request(r#"{"query":"q","documents":[{"image":[]}] }"#).is_ok());
    }

    #[test]
    fn template_is_byte_preserving_nonrecursive_and_bounded_before_allocation() {
        assert_eq!(
            expand_template(
                b"{query}--{document}--{query}\xff",
                b"{document}",
                b"z",
                100
            )
            .unwrap(),
            b"{document}--z--{document}\xff"
        );
        assert_eq!(
            expand_template(b"{query}", b"abc", b"", 2)
                .unwrap_err()
                .status,
            413
        );
        assert_eq!(expand_template(b"{qu", b"abc", b"z", 3).unwrap(), b"{qu");
    }

    #[test]
    fn score_and_response_bounds_never_return_partial_json() {
        let prepared = request(r#"{"query":"q","documents":["x","y"]}"#).unwrap();
        assert_eq!(
            response(&prepared, vec![f32::NAN, 0.0], 4096)
                .unwrap_err()
                .status,
            500
        );
        assert_eq!(
            response(&prepared, vec![0.0], 4096).unwrap_err().status,
            500
        );
        assert_eq!(
            response(&prepared, vec![0.0, 1.0], 8).unwrap_err().status,
            413
        );
        let value = json::parse(&response(&prepared, vec![-7.5, 10.0], 4096).unwrap()).unwrap();
        assert_eq!(
            value.get("results").unwrap().as_array().unwrap()[0]
                .get("relevance_score")
                .unwrap()
                .as_f64(),
            Some(10.0)
        );
    }

    #[test]
    fn mixed_ties_and_unqualified_sizes_fail_while_signed_zero_stays_equal() {
        let mut mixed: Vec<_> = (0..17)
            .map(|index| (index, if index == 0 { 1.0 } else { 0.0 }))
            .collect();
        assert_eq!(sort_ranks(&mut mixed).unwrap_err().status, 501);
        let mut oversized: Vec<_> = (0..65).map(|index| (index, 0.0)).collect();
        assert_eq!(sort_ranks(&mut oversized).unwrap_err().status, 501);
        if cfg!(any(
            all(
                target_os = "windows",
                target_arch = "x86_64",
                target_env = "msvc"
            ),
            all(
                target_os = "linux",
                target_arch = "x86_64",
                target_env = "gnu"
            ),
        )) {
            let mut zeroes: Vec<_> = (0..17)
                .map(|index| (index, if index % 2 == 0 { 0.0 } else { -0.0 }))
                .collect();
            assert!(sort_ranks(&mut zeroes).is_ok());
        }
    }
}
