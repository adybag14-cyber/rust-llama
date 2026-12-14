//! Explicit text geometry for the Qwen3.5 shared-input converter.
use crate::config::Config;
use crate::util::{
    Metadata, f32_value, integer, optional_text, present, real, text, truth, u32_value,
};
use crate::{Error, OutputType, Result, reserve};
use llama_gguf::RawValue as Value;

/// Source dimensions are in HF order. A linear layer is described by the
/// explicit layer list when present, otherwise by the periodic schedule.
pub(crate) struct Geometry {
    pub width: u32,
    pub vocab: u32,
    pub ffn: u32,
    pub heads: u32,
    pub kv: u32,
    pub dim: u32,
    pub kernel: u32,
    pub state: u32,
    pub groups: u32,
    pub values: u32,
    pub inner: u32,
    pub channels: u32,
    pub linear: Vec<bool>,
    pub tied: bool,
    context: u32,
    epsilon: f32,
    sections: [i32; 4],
    theta: f32,
    rotary: u32,
    flags: bool,
    interval: u32,
}
impl Geometry {
    pub(crate) fn read(c: &Config) -> Result<Self> {
        let n = |key: &str| -> Result<u32> {
            let v = u32_value(c.required(&[key])?)?;
            if v == 0 {
                return Err(Error::Invalid("empty Qwen3.5 dimension"));
            }
            Ok(v)
        };
        let width = n("hidden_size")?;
        let heads = n("num_attention_heads")?;
        let kv = n("num_key_value_heads")?;
        let dim = n("head_dim")?;
        let kernel = n("linear_conv_kernel_dim")?;
        let state = n("linear_key_head_dim")?;
        let groups = n("linear_num_key_heads")?;
        let values = n("linear_num_value_heads")?;
        if c.layers == 0
            || kernel < 2
            || !heads.is_multiple_of(kv)
            || !values.is_multiple_of(groups)
            || n("linear_value_head_dim")? != state
            || c.get("attention_bias")?.is_some_and(truth)
            || present(c.get("attn_output_gate")?).is_some_and(|v| !truth(v))
            || optional_text(c.get("hidden_act")?)?.is_some_and(|s| s != "silu")
        {
            return Err(Error::Unsupported(
                "Qwen3.5 projection geometry or activation",
            ));
        }
        let inner = state
            .checked_mul(values)
            .ok_or(Error::Limit("delta width"))?;
        let channels = state
            .checked_mul(groups)
            .and_then(|n| n.checked_mul(2))
            .and_then(|n| n.checked_add(inner))
            .ok_or(Error::Limit("delta channels"))?;
        let interval = present(c.get("full_attention_interval")?)
            .map(u32_value)
            .transpose()?
            .unwrap_or(4);
        if interval == 0 {
            return Err(Error::Invalid("zero Qwen3.5 attention interval"));
        }
        let mut linear = Vec::new();
        reserve(&mut linear, c.layers, "linear layer list")?;
        let list = present(c.get("layer_types")?);
        if let Some(types) = list {
            let types = types
                .as_array()
                .filter(|l| l.len() == c.layers)
                .ok_or(Error::Invalid("Qwen3.5 layer list length"))?;
            for layer in types {
                linear.push(match text(layer)? {
                    "linear_attention" => true,
                    "full_attention" => false,
                    _ => return Err(Error::Unsupported("Qwen3.5 layer type")),
                });
            }
        } else {
            linear.extend((1..=c.layers).map(|i| !i.is_multiple_of(interval as usize)));
        }
        let rope = c.rope()?;
        if optional_text(rope.full("rope_type")?)?.is_some_and(|v| v != "default")
            || present(rope.full("mrope_interleaved")?).is_some_and(|v| !truth(v))
        {
            return Err(Error::Unsupported("Qwen3.5 rotary variant"));
        }
        let theta = f32_value(
            rope.full("rope_theta")?
                .ok_or(Error::Invalid("Qwen3.5 rope base"))?,
        )?;
        let epsilon = f32_value(c.required(&["rms_norm_eps"])?)?;
        let fraction = present(rope.full("partial_rotary_factor")?)
            .map(real)
            .transpose()?
            .unwrap_or(0.25);
        let rotary = (f64::from(dim) * fraction) as u32;
        if !theta.is_finite()
            || theta <= 0.
            || !epsilon.is_finite()
            || epsilon <= 0.
            || !(0.0..=1.0).contains(&fraction)
            || rotary == 0
            || !rotary.is_multiple_of(2)
        {
            return Err(Error::Invalid("Qwen3.5 numerical parameters"));
        }
        let mut sections = [11, 11, 10, 0];
        if let Some(s) = present(rope.full("mrope_section")?) {
            let values = s
                .as_array()
                .filter(|v| (3..=4).contains(&v.len()))
                .ok_or(Error::Invalid("Qwen3.5 mrope section count"))?;
            for (slot, v) in sections.iter_mut().zip(values) {
                *slot = i32::try_from(integer(v)?)
                    .map_err(|_| Error::Invalid("Qwen3.5 mrope width"))?;
            }
        }
        if sections[3] != 0
            || sections.iter().any(|&s| s < 0)
            || sections.iter().copied().map(i64::from).sum::<i64>() != i64::from(rotary / 2)
        {
            return Err(Error::Invalid("Qwen3.5 rotary sections"));
        }
        Ok(Self {
            width,
            vocab: n("vocab_size")?,
            ffn: n("intermediate_size")?,
            heads,
            kv,
            dim,
            kernel,
            state,
            groups,
            values,
            inner,
            channels,
            linear,
            tied: c.get("tie_word_embeddings")?.is_some_and(truth),
            context: n("max_position_embeddings")?,
            epsilon,
            sections,
            theta,
            rotary,
            flags: list.is_some(),
            interval,
        })
    }
    pub(crate) fn metadata(&self, out: &mut Metadata, output: OutputType) -> Result<()> {
        for (key, n) in [
            (
                "qwen35.block_count",
                u32::try_from(self.linear.len()).map_err(|_| Error::Limit("Qwen3.5 layers"))?,
            ),
            ("qwen35.context_length", self.context),
            ("qwen35.embedding_length", self.width),
            ("qwen35.feed_forward_length", self.ffn),
            ("qwen35.attention.head_count", self.heads),
            ("qwen35.attention.head_count_kv", self.kv),
        ] {
            out.uint(key, n)?;
        }
        out.put(
            "qwen35.rope.dimension_sections",
            Value::Array {
                element_type: 5,
                values: self.sections.into_iter().map(Value::I32).collect(),
            },
        )?;
        out.float("qwen35.rope.freq_base", self.theta)?;
        out.float("qwen35.attention.layer_norm_rms_epsilon", self.epsilon)?;
        for (key, n) in [
            ("qwen35.attention.key_length", self.dim),
            ("qwen35.attention.value_length", self.dim),
            (
                "general.file_type",
                output
                    .file_type()
                    .ok_or(Error::Invalid("unresolved Qwen3.5 output type"))?,
            ),
            ("qwen35.ssm.conv_kernel", self.kernel),
            ("qwen35.ssm.state_size", self.state),
            ("qwen35.ssm.group_count", self.groups),
            ("qwen35.ssm.time_step_rank", self.values),
            ("qwen35.ssm.inner_size", self.inner),
        ] {
            out.uint(key, n)?;
        }
        if self.flags {
            let mut values = Vec::new();
            reserve(&mut values, self.linear.len(), "recurrent layer metadata")?;
            values.extend(self.linear.iter().copied().map(Value::Bool));
            out.put(
                "qwen35.attention.recurrent_layers",
                Value::Array {
                    element_type: 7,
                    values,
                },
            )?;
        }
        out.uint("qwen35.full_attention_interval", self.interval)?;
        out.uint("qwen35.rope.dimension_count", self.rotary)
    }
}

/// Reorder grouped value heads [key, lane] into [lane, key]. Projection
/// and convolution inputs have a fixed Q/K prefix; out_proj instead has
/// an independent value permutation on every row.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Reorder {
    pub groups: u32,
    pub values: u32,
    pub prefix: u64,
    pub block: u64,
    pub repeats: u32,
}
impl Reorder {
    pub(crate) fn apply(self, input: &[u8], output: &mut [u8], bytes: usize) -> Result<()> {
        let scaled = |n: u64| {
            usize::try_from(n)
                .ok()
                .and_then(|n| n.checked_mul(bytes))
                .ok_or(Error::Limit("value head reordering"))
        };
        let start = scaled(self.prefix)?;
        let chunk = scaled(self.block)?;
        let groups = self.groups as usize;
        let heads = self.values as usize;
        let stride = chunk
            .checked_mul(heads)
            .ok_or(Error::Limit("value head stride"))?;
        if groups == 0
            || !heads.is_multiple_of(groups)
            || stride == 0
            || input.len() != output.len()
            || stride
                .checked_mul(self.repeats as usize)
                .and_then(|n| n.checked_add(start))
                != Some(input.len())
        {
            return Err(Error::Invalid("value head permutation layout"));
        }
        output[..start].copy_from_slice(&input[..start]);
        let lanes = heads / groups;
        for (src, dst) in input[start..]
            .chunks_exact(stride)
            .zip(output[start..].chunks_exact_mut(stride))
        {
            for (i, part) in src.chunks_exact(chunk).enumerate() {
                let j = (i % lanes * groups + i / lanes) * chunk;
                dst[j..j + chunk].copy_from_slice(part);
            }
        }
        Ok(())
    }
}
