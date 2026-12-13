//! Dense BERT GGUF loader, following the frozen src/models/bert.cpp names/shapes.
use crate::loader::{bias, details, float, matrix, uint, unsupported, vector};
use crate::{Error, Executor, LoadOptions, Model, Result};
use llama_gguf::{GgufSet, Value};
use llama_model_runtime::bert::BertClassifier;
use llama_model_runtime::{BertConfig, BertLayer, BertModel, BertWeights, Matrix, Pooling};
use llama_tokenizer::Tokenizer;
use std::{collections::BTreeSet, path::Path, sync::Arc};

pub(crate) fn load(mut g: GgufSet, path: &Path, options: &LoadOptions) -> Result<Model> {
    let m = g.metadata();
    if let Some(t) = m.get("general.type").and_then(Value::as_str)
        && t != "model"
    {
        return Err(unsupported(format!("GGUF general.type={t}")));
    }
    if m.get("tokenizer.ggml.model").and_then(Value::as_str) != Some("bert") {
        return Err(unsupported(
            "dense BERT currently requires its WordPiece vocabulary",
        ));
    }
    if m.get("bert.attention.causal")
        .is_some_and(|v| v.as_bool() != Some(false))
    {
        return Err(unsupported("causal BERT attention"));
    }
    let tokenizer = Tokenizer::from_metadata(m)?;
    let width = uint(m, "bert.embedding_length", None)?;
    let heads = uint(m, "bert.attention.head_count", None)?;
    let kv_heads = uint(m, "bert.attention.head_count_kv", Some(heads))?;
    let layers = uint(m, "bert.block_count", None)?;
    let train_context = uint(m, "bert.context_length", None)?;
    let token_types = uint(m, "tokenizer.ggml.token_type_count", None)?;
    if width == 0 || heads == 0 || !width.is_multiple_of(heads) {
        return Err(Error::Invalid(
            "invalid BERT embedding/head dimensions".into(),
        ));
    }
    if layers == 0 || layers > 512 || token_types == 0 || train_context == 0 {
        return Err(Error::Invalid(
            "invalid BERT layer, token-type or context count".into(),
        ));
    }
    for key in [
        "bert.expert_count",
        "bert.expert_used_count",
        "bert.attention.sliding_window",
    ] {
        if uint(m, key, Some(0))? != 0 {
            return Err(unsupported(key));
        }
    }
    for key in ["bert.attention.key_length", "bert.attention.value_length"] {
        if uint(m, key, Some(width / heads))? != width / heads {
            return Err(unsupported(key));
        }
    }
    if !m.contains_key("bert.attention.layer_norm_epsilon") {
        return Err(Error::Invalid(
            "missing bert.attention.layer_norm_epsilon".into(),
        ));
    }
    let config = BertConfig {
        vocabulary: tokenizer.vocabulary_size(),
        width,
        feed_forward: uint(m, "bert.feed_forward_length", None)?,
        heads,
        kv_heads,
        // The complete position table has the training shape. The facade
        // enforces a smaller caller-requested context limit before encoding.
        max_positions: train_context,
        layer_norm_epsilon: float(m, "bert.attention.layer_norm_epsilon", 1e-12)?,
    };
    let embedding_pooling = match uint(m, "bert.pooling_type", Some(0))? {
        0 => Pooling::None,
        1 => Pooling::Mean,
        2 => Pooling::First,
        3 => Pooling::Last,
        4 => Pooling::Rank,
        value => return Err(unsupported(format!("BERT pooling type {value}"))),
    };
    let output_count = match m.get("bert.classifier.output_labels") {
        None => 1,
        Some(value) => {
            let labels = value
                .as_array()
                .ok_or_else(|| Error::Invalid("BERT classifier labels must be an array".into()))?;
            if labels.iter().any(|value| value.as_bytes().is_none()) {
                return Err(Error::Invalid(
                    "BERT classifier labels must be byte strings".into(),
                ));
            }
            labels.len().max(1)
        }
    };
    let classifier_mean_pooling = uint(m, "bert.classifier.pooling_type", Some(0))? == 1;
    let kv_width = config.kv_width()?;
    let (id, template, decoded_weight_bytes) = details(&g, path, options)?;
    // The native CPU binary graph has no F32-left / half-right dispatch.
    // Optional classifier biases are inactive when their paired matrix is absent.
    let dense_head = g.tensor("cls.weight").is_some();
    let output_head = g.tensor("cls.output.weight").is_some();
    for tensor in g.tensors() {
        let active_vector = match tensor.name.as_str() {
            "cls.bias" => dense_head,
            "cls.output.bias" => output_head,
            name => name.ends_with(".bias") || name.ends_with("_norm.weight"),
        };
        if active_vector && tensor.dtype.id() != 0 {
            return Err(unsupported(format!(
                "BERT active norm/bias tensor {} requires F32 for the source binary graph",
                tensor.name
            )));
        }
    }
    let mut used = BTreeSet::new();
    let token_embedding = matrix(
        &mut g,
        &mut used,
        "token_embd.weight",
        config.vocabulary,
        width,
    )?;
    let position_embedding = matrix(
        &mut g,
        &mut used,
        "position_embd.weight",
        train_context,
        width,
    )?;
    let token_type_embedding = if let Some(tensor) = g.tensor("token_types.weight") {
        if tensor.dtype.id() != 0 {
            return Err(unsupported(
                "BERT token_types.weight requires F32 for the source add graph",
            ));
        }
        Some(matrix(
            &mut g,
            &mut used,
            "token_types.weight",
            token_types,
            width,
        )?)
    } else {
        None
    };
    let embedding_norm = vector(&mut g, &mut used, "token_embd_norm.weight", width)?;
    let embedding_norm_bias = vector(&mut g, &mut used, "token_embd_norm.bias", width)?;
    let mut weights = Vec::with_capacity(layers);
    for i in 0..layers {
        let key = |s: &str| format!("blk.{i}.{s}");
        let Projections {
            weights: [query, key_matrix, value],
            biases: [query_bias, key_bias, value_bias],
        } = projections(&mut g, &mut used, i, width, kv_width)?;
        weights.push(BertLayer {
            query,
            key: key_matrix,
            value,
            query_bias,
            key_bias,
            value_bias,
            attention_output: matrix(&mut g, &mut used, &key("attn_output.weight"), width, width)?,
            attention_output_bias: bias(&mut g, &mut used, &key("attn_output.bias"), width)?,
            attention_norm: vector(&mut g, &mut used, &key("attn_output_norm.weight"), width)?,
            attention_norm_bias: vector(&mut g, &mut used, &key("attn_output_norm.bias"), width)?,
            up: matrix(
                &mut g,
                &mut used,
                &key("ffn_up.weight"),
                config.feed_forward,
                width,
            )?,
            up_bias: bias(&mut g, &mut used, &key("ffn_up.bias"), config.feed_forward)?,
            down: matrix(
                &mut g,
                &mut used,
                &key("ffn_down.weight"),
                width,
                config.feed_forward,
            )?,
            down_bias: bias(&mut g, &mut used, &key("ffn_down.bias"), width)?,
            output_norm: vector(&mut g, &mut used, &key("layer_output_norm.weight"), width)?,
            output_norm_bias: vector(&mut g, &mut used, &key("layer_output_norm.bias"), width)?,
        });
    }
    let classifier = BertClassifier {
        dense: if g.tensor("cls.weight").is_some() {
            Some(matrix(&mut g, &mut used, "cls.weight", width, width)?)
        } else {
            None
        },
        dense_bias: bias(&mut g, &mut used, "cls.bias", width)?,
        output: if g.tensor("cls.output.weight").is_some() {
            Some(matrix(
                &mut g,
                &mut used,
                "cls.output.weight",
                output_count,
                width,
            )?)
        } else {
            None
        },
        output_bias: bias(&mut g, &mut used, "cls.output.bias", output_count)?,
        output_count,
        mean_pooling: classifier_mean_pooling,
    };
    let unused: Vec<_> = g
        .tensors()
        .iter()
        .filter(|t| !used.contains(&t.name))
        .map(|t| t.name.as_str())
        .collect();
    if !unused.is_empty() {
        return Err(unsupported(format!(
            "BERT model contains unimplemented tensors: {}",
            unused.join(", ")
        )));
    }
    let bert = BertModel::new(
        config,
        BertWeights {
            token_embedding,
            position_embedding,
            token_type_embedding,
            embedding_norm,
            embedding_norm_bias,
            layers: weights,
        },
    )?
    .with_classifier(classifier)?;
    Ok(Model {
        runtime: Executor::Bert(Arc::new(bert)),
        tokenizer,
        id,
        template,
        decoded_weight_bytes,
        context_limit: train_context.min(options.context_length),
        embedding_pooling: Some(embedding_pooling),
    })
}

/// Split contiguous GGML rows, not individual scalar columns. Keeping packed
/// rows intact preserves the activation quantizer and dot-product profile.
fn split_rows<T: Copy>(data: &[T], sizes: [usize; 3]) -> Result<[Vec<T>; 3]> {
    let mut rest = data;
    let mut output = [Vec::new(), Vec::new(), Vec::new()];
    for (count, part) in sizes.into_iter().zip(&mut output) {
        let (head, tail) = rest
            .split_at_checked(count)
            .ok_or_else(|| Error::Invalid("truncated BERT QKV".into()))?;
        part.try_reserve_exact(count)
            .map_err(|_| Error::Invalid("BERT QKV allocation".into()))?;
        part.extend_from_slice(head);
        rest = tail;
    }
    if !rest.is_empty() {
        return Err(Error::Invalid("excess BERT QKV rows".into()));
    }
    Ok(output)
}

struct Projections {
    weights: [Matrix; 3],
    biases: [Option<Vec<f32>>; 3],
}

fn projections(
    g: &mut GgufSet,
    used: &mut BTreeSet<String>,
    i: usize,
    width: usize,
    kv: usize,
) -> Result<Projections> {
    let name = |s: &str| format!("blk.{i}.attn_{s}");
    let rows = [width, kv, kv];
    let total = width
        .checked_add(kv)
        .and_then(|v| v.checked_add(kv))
        .ok_or_else(|| Error::Invalid("BERT QKV row overflow".into()))?;
    let key = name("qkv.weight");
    let mut biases = None;
    let weights = if let Some(t) = g.tensor(&key) {
        if !crate::loader::same_shape(&t.dimensions, &[width as u64, total as u64]) {
            return Err(Error::Invalid(format!("BERT fused QKV shape for {key}")));
        }
        let dtype = t.dtype;
        used.insert(key.clone());
        let lengths = |per_row: usize| -> Result<[usize; 3]> {
            total
                .checked_mul(per_row)
                .ok_or_else(|| Error::Invalid("BERT QKV allocation overflow".into()))?;
            Ok(rows.map(|r| r * per_row))
        };
        if let Some(fused) = bias(g, used, &name("qkv.bias"), total)? {
            biases = Some(split_rows(&fused, rows)?.map(Some));
        }
        if dtype.id() == 0 {
            let [q, k, v] = split_rows(&g.read_f32(&key)?, lengths(width)?)?;
            [
                Matrix::new(width, width, q)?,
                Matrix::new(kv, width, k)?,
                Matrix::new(kv, width, v)?,
            ]
        } else {
            let per_row = dtype
                .row_bytes(width)
                .map_err(|e| Error::Invalid(e.to_string()))?;
            let packed = crate::loader::packed_payload(g, &key, dtype.id())?;
            let [q, k, v] = split_rows(&packed, lengths(per_row)?)?;
            drop(packed);
            [
                Matrix::from_quantized(width, width, dtype, q)?,
                Matrix::from_quantized(kv, width, dtype, k)?,
                Matrix::from_quantized(kv, width, dtype, v)?,
            ]
        }
    } else {
        [
            matrix(g, used, &name("q.weight"), width, width)?,
            matrix(g, used, &name("k.weight"), kv, width)?,
            matrix(g, used, &name("v.weight"), kv, width)?,
        ]
    };
    let biases = match biases {
        Some(b) => b,
        None => [
            bias(g, used, &name("q.bias"), width)?,
            bias(g, used, &name("k.bias"), kv)?,
            bias(g, used, &name("v.bias"), kv)?,
        ],
    };
    Ok(Projections { weights, biases })
}
