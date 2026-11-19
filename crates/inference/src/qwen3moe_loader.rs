//! Frozen Qwen3-MoE loading, with explicit scalar/uniform-array boundaries.
use crate::loader::{
    details, float, matrix, require_causal, require_unscaled_rope, uint, unsupported, vector,
};
use crate::qwen3_loader::{load_qkv, validate_active_vector_storage};
use crate::{Error, Executor, LoadOptions, Model, Result};
use llama_gguf::{GgufSet, Value};
use llama_model_runtime::{
    Qwen3Config, Qwen3MoeConfig, Qwen3MoeLayer, Qwen3MoeModel, Qwen3MoeWeights,
};
use llama_tensor::{DType, Tensor, TensorDesc};
use llama_tokenizer::Tokenizer;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
    sync::Arc,
};

fn uniform_u32(
    metadata: &BTreeMap<String, Value>,
    key: &str,
    layers: usize,
    default: Option<usize>,
) -> Result<usize> {
    match metadata.get(key) {
        Some(Value::Array {
            element_type,
            values,
        }) => {
            if *element_type != 4 || values.len() != layers {
                return Err(Error::Invalid(format!(
                    "{key} must have {layers} UINT32 elements"
                )));
            }
            let Some(Value::U32(first)) = values.first() else {
                return Err(Error::Invalid(format!("{key} requires UINT32 elements")));
            };
            for value in values {
                match value {
                    Value::U32(value) if value == first => {}
                    Value::U32(_) => {
                        return Err(unsupported(format!(
                            "Qwen3-MoE varying per-layer array {key}"
                        )));
                    }
                    _ => return Err(Error::Invalid(format!("{key} requires UINT32 elements"))),
                }
            }
            Ok(*first as usize)
        }
        _ => uint(metadata, key, default),
    }
}

fn expert_bank(
    g: &mut GgufSet,
    used: &mut BTreeSet<String>,
    name: &str,
    input: usize,
    output: usize,
    experts: usize,
) -> Result<Tensor> {
    let tensor = g
        .tensor(name)
        .ok_or_else(|| Error::Invalid(format!("missing tensor {name}")))?;
    let shape = [input, output, experts, 1];
    if tensor.dimensions.len() > 4
        || (0..4).any(|i| tensor.dimensions.get(i).copied().unwrap_or(1) != shape[i] as u64)
    {
        return Err(Error::Invalid(format!(
            "tensor {name} expected GGML shape {shape:?}, found {:?}",
            tensor.dimensions
        )));
    }
    let dtype = tensor.dtype;
    llama_quant::matvec_activation_dtype(dtype)
        .map_err(|e| unsupported(format!("Qwen3-MoE expert tensor {name}: {e}")))?;
    used.insert(name.into());
    if dtype == DType::F32 {
        return Tensor::from_f32(shape, &g.read_f32(name)?)
            .map_err(|e| Error::Invalid(format!("tensor {name}: {e}")));
    }
    let mut bytes = g.read_tensor(name)?;
    if g.tensor_endian(name) == Some(llama_gguf::Endian::Big) {
        if matches!(dtype.id(), 1 | 30) {
            for word in bytes.as_chunks_mut::<2>().0 {
                word.reverse();
            }
        } else if dtype.id() != 43 {
            return Err(unsupported("big-endian packed expert arithmetic"));
        }
    }
    let desc = TensorDesc::contiguous(dtype, shape)
        .map_err(|e| Error::Invalid(format!("tensor {name}: {e}")))?;
    Tensor::from_bytes(desc, bytes).map_err(|e| Error::Invalid(format!("tensor {name}: {e}")))
}

pub(super) fn load(mut g: GgufSet, path: &Path, options: &LoadOptions) -> Result<Model> {
    let metadata = g.metadata();
    let tokenizer = Tokenizer::from_metadata(metadata)?;
    let layers = uint(metadata, "qwen3moe.block_count", None)?;
    if layers == 0 || layers > 512 {
        return Err(Error::Invalid("layer count must be 1..=512".into()));
    }
    let experts = uint(metadata, "qwen3moe.expert_count", Some(0))?;
    let experts_used = uniform_u32(metadata, "qwen3moe.expert_used_count", layers, Some(0))?;
    if experts == 0 || experts > 1024 || experts_used == 0 || experts_used > experts {
        return Err(Error::Invalid(
            "Qwen3-MoE requires 1..=1024 experts and 1..=experts selected slots".into(),
        ));
    }
    let groups = uint(metadata, "qwen3moe.expert_group_count", Some(0))?;
    let _groups_used = uint(metadata, "qwen3moe.expert_group_used_count", Some(0))?;
    if groups >= experts {
        return Err(Error::Invalid(
            "expert group count must be smaller than expert count".into(),
        ));
    }
    if groups > 1 {
        return Err(unsupported("Qwen3-MoE grouped expert routing"));
    }
    let feed_forward = uniform_u32(metadata, "qwen3moe.feed_forward_length", layers, Some(0))?;
    let expert_length = uniform_u32(
        metadata,
        "qwen3moe.expert_feed_forward_length",
        layers,
        Some(0),
    )?;
    // The original fallback is signed integer division; divisibility is not a
    // requirement. An explicit positive expert length makes dense FFN optional.
    let expert_length = if expert_length != 0 {
        expert_length
    } else {
        feed_forward / experts_used
    };
    let train_context = uint(metadata, "qwen3moe.context_length", None)?;
    let width = uint(metadata, "qwen3moe.embedding_length", None)?;
    let heads = uniform_u32(metadata, "qwen3moe.attention.head_count", layers, None)?;
    let default_head = width
        .checked_div(heads)
        .ok_or_else(|| Error::Invalid("Qwen3-MoE attention head count must be positive".into()))?;
    let head_dim = uint(
        metadata,
        "qwen3moe.attention.key_length",
        Some(default_head),
    )?;
    let value_length = uint(
        metadata,
        "qwen3moe.attention.value_length",
        Some(default_head),
    )?;
    if !metadata.contains_key("qwen3moe.attention.layer_norm_rms_epsilon") {
        return Err(Error::Invalid(
            "missing qwen3moe.attention.layer_norm_rms_epsilon".into(),
        ));
    }
    let config = Qwen3MoeConfig {
        attention: Qwen3Config {
            vocabulary: tokenizer.vocabulary_size(),
            width,
            feed_forward: expert_length,
            heads,
            head_dim,
            kv_heads: uniform_u32(
                metadata,
                "qwen3moe.attention.head_count_kv",
                layers,
                Some(heads),
            )?,
            max_context: train_context.min(options.context_length),
            rms_epsilon: float(metadata, "qwen3moe.attention.layer_norm_rms_epsilon", 1e-5)?,
            rope_base: float(metadata, "qwen3moe.rope.freq_base", 10000.)?,
        },
        experts,
        experts_used,
    };
    config.validate()?;
    let c = &config.attention;
    let query_width = c.query_width()?;
    if value_length != head_dim {
        return Err(unsupported(
            "Qwen3-MoE requires equal key and value head lengths",
        ));
    }
    if uint(metadata, "qwen3moe.rope.dimension_count", Some(head_dim))? != head_dim {
        return Err(unsupported("Qwen3-MoE requires full-head NeoX RoPE"));
    }
    if uint(metadata, "qwen3moe.attention.sliding_window", Some(0))? != 0 {
        return Err(unsupported("Qwen3-MoE sliding-window metadata"));
    }
    require_causal(metadata, "qwen3moe", true)?;
    require_unscaled_rope(metadata, "qwen3moe")?;
    let pooling = uint(metadata, "qwen3moe.pooling_type", Some(0))?;
    if pooling != 0 && pooling != u32::MAX as usize {
        return Err(unsupported(
            "Qwen3-MoE pooled embedding or reranker execution",
        ));
    }
    // This architecture never loads expert_weights_scale or SwiGLU-clamp
    // metadata. Unknown such keys remain ignored, as in the frozen loader.
    validate_active_vector_storage(&g, layers)?;
    let (id, template, decoded_weight_bytes) = details(&g, path, options)?;
    let mut used = BTreeSet::new();
    let token_embedding = matrix(&mut g, &mut used, "token_embd.weight", c.vocabulary, width)?;
    let output_norm = vector(&mut g, &mut used, "output_norm.weight", width)?;
    let output = if g.tensor("output.weight").is_some() {
        Some(matrix(
            &mut g,
            &mut used,
            "output.weight",
            c.vocabulary,
            width,
        )?)
    } else {
        None
    };
    let mut weights = Vec::new();
    weights
        .try_reserve_exact(layers)
        .map_err(|_| Error::Invalid("Qwen3-MoE layer allocation".into()))?;
    for index in 0..layers {
        let key = |name: &str| format!("blk.{index}.{name}");
        weights.push(Qwen3MoeLayer {
            attention_norm: vector(&mut g, &mut used, &key("attn_norm.weight"), width)?,
            qkv: load_qkv(&mut g, &mut used, c, index)?,
            attention_output: matrix(
                &mut g,
                &mut used,
                &key("attn_output.weight"),
                width,
                query_width,
            )?,
            query_norm: vector(&mut g, &mut used, &key("attn_q_norm.weight"), head_dim)?,
            key_norm: vector(&mut g, &mut used, &key("attn_k_norm.weight"), head_dim)?,
            feed_forward_norm: vector(&mut g, &mut used, &key("ffn_norm.weight"), width)?,
            router: matrix(
                &mut g,
                &mut used,
                &key("ffn_gate_inp.weight"),
                experts,
                width,
            )?,
            gate: expert_bank(
                &mut g,
                &mut used,
                &key("ffn_gate_exps.weight"),
                width,
                expert_length,
                experts,
            )?,
            up: expert_bank(
                &mut g,
                &mut used,
                &key("ffn_up_exps.weight"),
                width,
                expert_length,
                experts,
            )?,
            down: expert_bank(
                &mut g,
                &mut used,
                &key("ffn_down_exps.weight"),
                expert_length,
                width,
                experts,
            )?,
        });
    }
    let unconsumed: Vec<_> = g
        .tensors()
        .iter()
        .filter(|t| !used.contains(&t.name))
        .map(|t| t.name.as_str())
        .collect();
    if !unconsumed.is_empty() {
        return Err(unsupported(format!(
            "model contains unimplemented tensors: {}",
            unconsumed.join(", ")
        )));
    }
    let model = Qwen3MoeModel::new(
        config,
        Qwen3MoeWeights {
            token_embedding,
            layers: weights,
            output_norm,
            output,
        },
    )?;
    Ok(Model {
        runtime: Executor::Decoder(Arc::new(llama_model_runtime::Model::Qwen3Moe(model))),
        tokenizer,
        id,
        template,
        decoded_weight_bytes,
        context_limit: train_context.min(options.context_length),
        embedding_pooling: None,
    })
}
