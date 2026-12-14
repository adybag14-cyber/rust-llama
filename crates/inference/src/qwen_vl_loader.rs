//! Read the additional rotary and residual layout without relaxing the
//! language loader's validation of tensors or its decoded size limit.
use crate::{
    Error, Result,
    loader::{float, uint, unsupported},
};
use llama_gguf::{GgufSet, Value};
use llama_model_runtime::{Model, QwenVlModel};

pub(super) enum Layout {
    Text,
    Projected {
        sections: [usize; 4],
        deepstack: usize,
    },
}
impl Layout {
    pub(super) fn read(g: &GgufSet, arch: &str) -> Result<Self> {
        if !matches!(arch, "qwen2vl" | "qwen3vl" | "qwen3vlmoe") {
            return Ok(Self::Text);
        }
        let key = |k: &str| format!("{arch}.{k}");
        let m = g.metadata();
        let invalid = || {
            Error::Invalid(format!(
                "{arch}: expected four nonnegative i32 rotary sections"
            ))
        };
        let Some(Value::Array {
            element_type: 5,
            values,
        }) = m.get(&key("rope.dimension_sections"))
        else {
            return Err(invalid());
        };
        let mut sections = [0usize; 4];
        if values.len() != sections.len() {
            return Err(invalid());
        }
        for (section, value) in sections.iter_mut().zip(values) {
            let Value::I32(n) = value else {
                return Err(invalid());
            };
            *section = usize::try_from(*n).map_err(|_| invalid())?;
        }
        let deepstack = uint(m, &key("n_deepstack_layers"), Some(0))?;
        if deepstack > uint(m, &key("block_count"), None)? || (arch == "qwen2vl" && deepstack != 0)
        {
            return Err(Error::Invalid(format!(
                "{arch}: invalid number of DeepStack layers"
            )));
        }
        if arch == "qwen3vlmoe"
            && (float(m, &key("expert_weights_scale"), 1.0)? != 1.0
                || uint(m, &key("expert_feed_forward_length"), Some(0))? == 0)
        {
            return Err(unsupported(
                "Qwen3-VL-MoE needs explicit expert width and unit routing scale",
            ));
        }
        // The Qwen2-VL graph may declare output_b but does not apply
        // it. Never feed it into the regular Qwen2 output matmul.
        if g.tensor("output.bias").is_some() {
            return Err(unsupported("Qwen-VL logits bias"));
        }
        if float(m, &key("attention.scale"), 0.0)? != 0.0
            || g.tensors()
                .iter()
                .any(|t| t.name.ends_with(".attn_output.bias"))
        {
            return Err(unsupported("custom Qwen-VL attention scale or output bias"));
        }
        Ok(Self::Projected {
            sections,
            deepstack,
        })
    }

    pub(super) fn bind(self, base: Model) -> Result<Model> {
        match self {
            Self::Text => Ok(base),
            Self::Projected {
                sections,
                deepstack,
            } => Ok(Model::QwenVl(QwenVlModel::new(base, sections, deepstack)?)),
        }
    }
}
