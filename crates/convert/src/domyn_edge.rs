//! Explicit Domyn Edge layout and geometry at upstream 4a32c88f.
use crate::{
    Error, Result,
    config::Config,
    frozen::TensorName,
    reserve,
    util::{Metadata, present, text, u32_value},
};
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
    row("model.embed_tokens", "token_embd", "TOKEN_EMBD", false),
    row("model.norm", "output_norm", "OUTPUT_NORM", false),
    row("lm_head", "output", "OUTPUT", false),
    row(
        "model.layers.{bid}.pre_attention_norm",
        "blk.{bid}.attn_norm",
        "ATTN_NORM",
        true,
    ),
    row(
        "model.layers.{bid}.post_attention_norm",
        "blk.{bid}.post_attention_norm",
        "ATTN_POST_NORM",
        true,
    ),
    row(
        "model.layers.{bid}.attention.q_proj",
        "blk.{bid}.attn_q",
        "ATTN_Q",
        true,
    ),
    row(
        "model.layers.{bid}.attention.k_proj",
        "blk.{bid}.attn_k",
        "ATTN_K",
        true,
    ),
    row(
        "model.layers.{bid}.attention.v_proj",
        "blk.{bid}.attn_v",
        "ATTN_V",
        true,
    ),
    row(
        "model.layers.{bid}.attention.o_proj",
        "blk.{bid}.attn_output",
        "ATTN_OUT",
        true,
    ),
    row(
        "model.layers.{bid}.attention.k_norm",
        "blk.{bid}.attn_k_norm",
        "ATTN_K_NORM",
        true,
    ),
    row(
        "model.layers.{bid}.pre_feedforward_norm",
        "blk.{bid}.ffn_norm",
        "FFN_NORM",
        true,
    ),
    row(
        "model.layers.{bid}.post_feedforward_norm",
        "blk.{bid}.post_ffw_norm",
        "FFN_POST_NORM",
        true,
    ),
    row(
        "model.layers.{bid}.feedforward.gate_proj",
        "blk.{bid}.ffn_gate",
        "FFN_GATE",
        true,
    ),
    row(
        "model.layers.{bid}.feedforward.up_proj",
        "blk.{bid}.ffn_up",
        "FFN_UP",
        true,
    ),
    row(
        "model.layers.{bid}.feedforward.down_proj",
        "blk.{bid}.ffn_down",
        "FFN_DOWN",
        true,
    ),
];

pub(crate) fn metadata(config: &Config, out: &mut Metadata) -> Result<()> {
    let array = |name| {
        config
            .required(&[name])?
            .as_array()
            .filter(|v| v.len() == config.layers)
            .ok_or(Error::Invalid("Domyn Edge needs one value per layer"))
    };
    let positions = array("position_layers")?;
    let heads = array("head_sizes")?;
    let mut dims = [None, None];
    let mut flags = Vec::new();
    reserve(&mut flags, config.layers, "Domyn layer flags")?;
    for (position, head) in positions.iter().zip(heads) {
        let local = match text(position)? {
            "rope" => true,
            "nope" => false,
            _ => return Err(Error::Unsupported("Domyn position type")),
        };
        flags.push(Value::Bool(local));
        let dim = u32_value(head)?;
        if dim == 0 || !dim.is_multiple_of(2) {
            return Err(Error::Invalid("Domyn head size must be positive and even"));
        }
        let slot = &mut dims[usize::from(local)];
        if slot.is_some_and(|v| v != dim) {
            return Err(Error::Unsupported(
                "varying head size within Domyn attention type",
            ));
        }
        *slot = Some(dim);
    }
    let [Some(full), Some(local)] = dims else {
        return Err(Error::Invalid(
            "Domyn Edge needs both full and local layers",
        ));
    };
    let window = if let Some(value) = present(config.get("sliding_window")?) {
        u32_value(value)?
    } else {
        // HF window_sizes stores the number of earlier tokens, excluding
        // the current token. GGUF's sliding window includes that token.
        let sizes = array("window_sizes")?;
        let mut size = None;
        for (flag, value) in flags.iter().zip(sizes) {
            if !matches!(flag, Value::Bool(true)) {
                continue;
            }
            let row = value
                .as_array()
                .filter(|r| r.len() == 2)
                .ok_or(Error::Invalid("Domyn local window pair"))?;
            let left = u32_value(&row[0])?;
            if left == 0 || u32_value(&row[1])? != 0 || size.is_some_and(|v| v != left) {
                return Err(Error::Unsupported(
                    "Domyn local windows must be positive, uniform and causal",
                ));
            }
            size = Some(left);
        }
        size.and_then(|n| n.checked_add(1))
            .ok_or(Error::Limit("Domyn sliding window"))?
    };
    if window == 0 {
        return Err(Error::Invalid("empty Domyn sliding window"));
    }
    out.json_uint("domynedge.vocab_size", config.required(&["vocab_size"])?)?;
    let pattern = Value::Array {
        element_type: 7,
        values: flags,
    };
    out.put("domynedge.attention.rope_pattern", pattern.clone())?;
    out.put("domynedge.attention.sliding_window_pattern", pattern)?;
    out.uint("domynedge.attention.sliding_window", window)?;
    out.uint("domynedge.attention.key_length", full)?;
    out.uint("domynedge.attention.value_length", full)?;
    out.uint("domynedge.attention.key_length_swa", local)?;
    out.uint("domynedge.attention.value_length_swa", local)?;
    out.uint("domynedge.rope.dimension_count_swa", local)
}

/// Current converter extension. Keep the frozen probe table unmodified.
pub(crate) fn pre_tokenizer(hash: &str) -> Option<&'static str> {
    (hash == "32d85c31273f8019248f2559fed492d929ea28b17e51d81d3bb36fff23ca72b3")
        .then_some("domyn-edge")
}
