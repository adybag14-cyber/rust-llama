//! Shared shape and F32 operand checks for dense full-head GQA.
use crate::Result;
use crate::loader::{bias, matrix, unsupported};
use llama_gguf::GgufSet;
use llama_model_runtime::{DenseConfig, DenseQkv};
use std::collections::BTreeSet;

// Frozen GGML binary operations keep the F32 activation as src0. Their CPU
// mixed-type branches cannot consume a low-precision active norm/bias as src1.
// Validate these descriptors before decoding any weights. Partial fused bias
// groups are deliberately ignored by the original graph, so their stored types
// remain admissible and are decoded only for checked model ownership/identity.
pub(super) fn require_f32_if_present(g: &GgufSet, name: &str) -> Result<()> {
    if let Some(tensor) = g.tensor(name)
        && tensor.dtype.id() != 0
    {
        return Err(unsupported(format!(
            "dense decoder active norm/bias tensor {name} requires F32 storage"
        )));
    }
    Ok(())
}

pub(super) fn validate_active_vector_storage(g: &GgufSet, layers: usize) -> Result<()> {
    require_f32_if_present(g, "output_norm.weight")?;
    for index in 0..layers {
        let key = |name: &str| format!("blk.{index}.{name}");
        for name in [
            "attn_norm.weight",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "ffn_norm.weight",
            "post_attention_norm.weight",
            "post_ffw_norm.weight",
        ] {
            require_f32_if_present(g, &key(name))?;
        }
        let biases = [key("attn_q.bias"), key("attn_k.bias"), key("attn_v.bias")];
        if g.tensor(&key("attn_qkv.weight")).is_none() {
            for name in &biases {
                require_f32_if_present(g, name)?;
            }
        } else if g.tensor(&key("attn_qkv.bias")).is_some() {
            require_f32_if_present(g, &key("attn_qkv.bias"))?;
        } else if biases.iter().all(|name| g.tensor(name).is_some()) {
            for name in &biases {
                require_f32_if_present(g, name)?;
            }
        }
    }
    Ok(())
}

pub(super) fn qkv(
    g: &mut GgufSet,
    used: &mut BTreeSet<String>,
    config: &DenseConfig,
    index: usize,
) -> Result<DenseQkv> {
    let key = |name: &str| format!("blk.{index}.{name}");
    let query_width = config.query_width()?;
    let kv_width = config.kv_width()?;
    let qkv = if g.tensor(&key("attn_qkv.weight")).is_some() {
        let projection = matrix(
            g,
            used,
            &key("attn_qkv.weight"),
            config.qkv_width()?,
            config.width,
        )?;
        let fused_bias = bias(g, used, &key("attn_qkv.bias"), config.qkv_width()?)?;
        let (query_bias, key_bias, value_bias) = if fused_bias.is_none() {
            (
                bias(g, used, &key("attn_q.bias"), query_width)?,
                bias(g, used, &key("attn_k.bias"), kv_width)?,
                bias(g, used, &key("attn_v.bias"), kv_width)?,
            )
        } else {
            (None, None, None)
        };
        DenseQkv::Fused {
            projection,
            bias: fused_bias,
            query_bias,
            key_bias,
            value_bias,
        }
    } else {
        DenseQkv::Separate {
            query: matrix(g, used, &key("attn_q.weight"), query_width, config.width)?,
            key: matrix(g, used, &key("attn_k.weight"), kv_width, config.width)?,
            value: matrix(g, used, &key("attn_v.weight"), kv_width, config.width)?,
            query_bias: bias(g, used, &key("attn_q.bias"), query_width)?,
            key_bias: bias(g, used, &key("attn_k.bias"), kv_width)?,
            value_bias: bias(g, used, &key("attn_v.bias"), kv_width)?,
        }
    };

    Ok(qkv)
}
