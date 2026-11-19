//! Frozen Qwen2-MoE loading, with explicit scalar/uniform-array boundaries.
use crate::loader::{
    details, float, matrix, require_causal, require_unscaled_rope, uint, unsupported, vector,
};
use crate::qwen2_loader::{load_qkv, validate_active_vector_storage};
use crate::{Error, Executor, LoadOptions, Model, Result};
use llama_gguf::{GgufSet, Value};
use llama_model_runtime::{
    Qwen2Config, Qwen2MoeConfig, Qwen2MoeLayer, Qwen2MoeModel, Qwen2MoeWeights,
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
                            "Qwen2-MoE varying per-layer array {key}"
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
        .map_err(|e| unsupported(format!("Qwen2-MoE expert tensor {name}: {e}")))?;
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
    let layers = uint(metadata, "qwen2moe.block_count", None)?;
    if layers == 0 || layers > 512 {
        return Err(Error::Invalid("layer count must be 1..=512".into()));
    }
    let experts = uint(metadata, "qwen2moe.expert_count", Some(0))?;
    let experts_used = uniform_u32(metadata, "qwen2moe.expert_used_count", layers, Some(0))?;
    if experts == 0 || experts > 1024 || experts_used == 0 || experts_used > experts {
        return Err(Error::Invalid(
            "Qwen2-MoE requires 1..=1024 experts and 1..=experts selected slots".into(),
        ));
    }
    let groups = uint(metadata, "qwen2moe.expert_group_count", Some(0))?;
    let _groups_used = uint(metadata, "qwen2moe.expert_group_used_count", Some(0))?;
    if groups >= experts {
        return Err(Error::Invalid(
            "expert group count must be smaller than expert count".into(),
        ));
    }
    if groups > 1 {
        return Err(unsupported("Qwen2-MoE grouped expert routing"));
    }
    let feed_forward = uniform_u32(metadata, "qwen2moe.feed_forward_length", layers, Some(0))?;
    let expert_length = uniform_u32(
        metadata,
        "qwen2moe.expert_feed_forward_length",
        layers,
        Some(0),
    )?;
    // The original fallback is signed integer division; divisibility is not a
    // requirement. Dense FFN may be omitted when both expert and shared widths
    // are explicitly positive.
    let expert_length = if expert_length != 0 {
        expert_length
    } else {
        feed_forward / experts_used
    };
    let shared_length = uint(
        metadata,
        "qwen2moe.expert_shared_feed_forward_length",
        Some(0),
    )?;
    let shared_length = if shared_length != 0 {
        shared_length
    } else {
        feed_forward
    };
    let train_context = uint(metadata, "qwen2moe.context_length", None)?;
    let width = uint(metadata, "qwen2moe.embedding_length", None)?;
    let heads = uniform_u32(metadata, "qwen2moe.attention.head_count", layers, None)?;
    let default_head = width
        .checked_div(heads)
        .ok_or_else(|| Error::Invalid("Qwen2-MoE attention head count must be positive".into()))?;
    let head_dim = uint(
        metadata,
        "qwen2moe.attention.key_length",
        Some(default_head),
    )?;
    let value_length = uint(
        metadata,
        "qwen2moe.attention.value_length",
        Some(default_head),
    )?;
    if !metadata.contains_key("qwen2moe.attention.layer_norm_rms_epsilon") {
        return Err(Error::Invalid(
            "missing qwen2moe.attention.layer_norm_rms_epsilon".into(),
        ));
    }
    let config = Qwen2MoeConfig {
        attention: Qwen2Config {
            vocabulary: tokenizer.vocabulary_size(),
            width,
            feed_forward: expert_length,
            heads,
            kv_heads: uniform_u32(
                metadata,
                "qwen2moe.attention.head_count_kv",
                layers,
                Some(heads),
            )?,
            max_context: train_context.min(options.context_length),
            rms_epsilon: float(metadata, "qwen2moe.attention.layer_norm_rms_epsilon", 1e-5)?,
            rope_base: float(metadata, "qwen2moe.rope.freq_base", 10000.)?,
        },
        experts,
        experts_used,
        shared_feed_forward: shared_length,
    };
    config.validate()?;
    let c = &config.attention;
    if head_dim != c.head_dim()? || value_length != head_dim {
        return Err(unsupported(
            "Qwen2-MoE requires embedding/head-count key and value lengths",
        ));
    }
    if uint(metadata, "qwen2moe.rope.dimension_count", Some(head_dim))? != head_dim {
        return Err(unsupported("Qwen2-MoE requires full-head NeoX RoPE"));
    }
    if uint(metadata, "qwen2moe.attention.sliding_window", Some(0))? != 0 {
        return Err(unsupported("Qwen2-MoE sliding-window metadata"));
    }
    require_causal(metadata, "qwen2moe", true)?;
    require_unscaled_rope(metadata, "qwen2moe")?;
    let pooling = uint(metadata, "qwen2moe.pooling_type", Some(0))?;
    if pooling != 0 && pooling != u32::MAX as usize {
        return Err(unsupported(
            "Qwen2-MoE pooled embedding or reranker execution",
        ));
    }
    // This architecture never loads expert_weights_scale or SwiGLU-clamp
    // metadata. Unknown such keys remain ignored, as in the frozen loader.
    validate_active_vector_storage(&g, layers)?;
    let (id, template, decoded_weight_bytes) = details(&g, path, options)?;
    let mut used = BTreeSet::new();
    let token_embedding = matrix(&mut g, &mut used, "token_embd.weight", c.vocabulary, width)?;
    let output_norm = vector(&mut g, &mut used, "output_norm.weight", width)?;
    // Unlike Qwen3-MoE, the frozen Qwen2-MoE loader does not tie a missing
    // output tensor to token embeddings (its create_tensor flags are zero).
    let output = matrix(&mut g, &mut used, "output.weight", c.vocabulary, width)?;
    let mut weights = Vec::new();
    weights
        .try_reserve_exact(layers)
        .map_err(|_| Error::Invalid("Qwen2-MoE layer allocation".into()))?;
    for index in 0..layers {
        let key = |name: &str| format!("blk.{index}.{name}");
        weights.push(Qwen2MoeLayer {
            attention_norm: vector(&mut g, &mut used, &key("attn_norm.weight"), width)?,
            qkv: load_qkv(&mut g, &mut used, c, index)?,
            attention_output: matrix(&mut g, &mut used, &key("attn_output.weight"), width, width)?,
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
            shared_router: matrix(
                &mut g,
                &mut used,
                &key("ffn_gate_inp_shexp.weight"),
                1,
                width,
            )?,
            shared_gate: matrix(
                &mut g,
                &mut used,
                &key("ffn_gate_shexp.weight"),
                shared_length,
                width,
            )?,
            shared_up: matrix(
                &mut g,
                &mut used,
                &key("ffn_up_shexp.weight"),
                shared_length,
                width,
            )?,
            shared_down: matrix(
                &mut g,
                &mut used,
                &key("ffn_down_shexp.weight"),
                width,
                shared_length,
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
    let model = Qwen2MoeModel::new(
        config,
        Qwen2MoeWeights {
            token_embedding,
            layers: weights,
            output_norm,
            output,
        },
    )?;
    Ok(Model {
        runtime: Executor::Decoder(Arc::new(llama_model_runtime::Model::Qwen2Moe(model))),
        tokenizer,
        id,
        template,
        decoded_weight_bytes,
        context_limit: train_context.min(options.context_length),
        embedding_pooling: None,
    })
}
