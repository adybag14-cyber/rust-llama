//! LFM2 dense text geometry shared by the writer and tensor planner.
use crate::config::Config;
use crate::util::{Metadata, f32_value, optional_text, present, real, text, u32_value};
use crate::{Error, OutputType, Result, reserve};
use llama_checkpoint::Value as Json;
use llama_gguf::RawValue as Value;

pub(crate) struct Geometry {
    pub width: u32,
    pub vocab: u32,
    pub ffn: u32,
    pub heads: u32,
    pub groups: u32,
    pub kernel: u32,
    pub full: Vec<bool>,
    pub tied: bool,
    context: u32,
    epsilon: f32,
    theta: f32,
}

fn flag(c: &Config, keys: &[&str], default: bool) -> Result<bool> {
    match c.find(keys)? {
        Some(Json::Bool(v)) => Ok(*v),
        None => Ok(default),
        _ => Err(Error::Invalid("LFM2 expected a boolean setting")),
    }
}

fn size(v: &Json) -> Result<u32> {
    if !matches!(v, Json::Number(_)) {
        return Err(Error::Invalid("LFM2 integer setting"));
    }
    u32_value(v)
}

fn feed_forward(c: &Config) -> Result<u32> {
    let raw = size(c.required(&["block_ff_dim", "intermediate_size"])?)?;
    if raw == 0 {
        return Err(Error::Invalid("zero LFM2 feed-forward size"));
    }
    if !flag(c, &["block_auto_adjust_ff_dim"], true)? {
        return Ok(raw);
    }
    // The upstream first truncates two thirds, *then* applies the optional
    // multiplier, truncates again, and only then rounds to a block size.
    let multiple = c
        .get("block_multiple_of")?
        .map(size)
        .transpose()?
        .unwrap_or(256);
    let multiplier = present(c.get("block_ffn_dim_multiplier")?)
        .map(real)
        .transpose()?
        .unwrap_or(1.);
    let scaled = (u64::from(raw) * 2 / 3) as f64 * multiplier;
    if multiple == 0 || !scaled.is_finite() || scaled < 1.0 || scaled >= f64::from(u32::MAX) + 1.0 {
        return Err(Error::Invalid("LFM2 adjusted feed-forward size"));
    }
    (scaled as u32)
        .div_ceil(multiple)
        .checked_mul(multiple)
        .ok_or(Error::Limit("LFM2 rounded feed-forward size"))
}

fn layer_schedule(c: &Config) -> Result<Vec<bool>> {
    if !(2..=512).contains(&c.layers) {
        return Err(Error::Unsupported("LFM2 block count"));
    }
    let mut rows = Vec::new();
    reserve(&mut rows, c.layers, "LFM2 block schedule")?;
    if let Some(v) = present(c.get("layer_types")?) {
        let names = v
            .as_array()
            .filter(|l| l.len() == c.layers)
            .ok_or(Error::Invalid("LFM2 layer type count"))?;
        for t in names {
            rows.push(match text(t)? {
                "conv" => false,
                "full_attention" => true,
                _ => return Err(Error::Unsupported("LFM2 operator type")),
            });
        }
    } else {
        let indices = c
            .required(&["full_attn_idxs"])?
            .as_array()
            .ok_or(Error::Invalid("LFM2 full attention indices"))?;
        rows.resize(c.layers, false);
        for i in indices {
            let slot = rows
                .get_mut(size(i)? as usize)
                .ok_or(Error::Invalid("LFM2 attention index out of range"))?;
            if *slot {
                return Err(Error::Invalid("repeated LFM2 attention index"));
            }
            *slot = true;
        }
    }
    if !rows.contains(&true) || !rows.contains(&false) {
        return Err(Error::Unsupported("non-hybrid LFM2 schedule"));
    }
    Ok(rows)
}

impl Geometry {
    pub(crate) fn read(c: &Config) -> Result<Self> {
        let n = |k: &str| -> Result<u32> {
            let value = size(c.required(&[k])?)?;
            if value == 0 {
                return Err(Error::Invalid("empty LFM2 dimension"));
            }
            Ok(value)
        };
        let width = n("hidden_size")?;
        let heads = n("num_attention_heads")?;
        let groups = n("num_key_value_heads")?;
        let kernel = c.get("conv_L_cache")?.map(size).transpose()?.unwrap_or(3);
        let theta = c
            .find(&["theta", "rope_theta"])?
            .map(f32_value)
            .transpose()?
            .unwrap_or(1_000_000.);
        let epsilon = c
            .get("norm_eps")?
            .map(f32_value)
            .transpose()?
            .unwrap_or(1e-5);
        if kernel < 2
            || !width.is_multiple_of(heads)
            || !heads.is_multiple_of(groups)
            || !(width / heads).is_multiple_of(2)
            || groups > i32::MAX as u32
            || !theta.is_finite()
            || theta <= 0.0
            || !epsilon.is_finite()
            || epsilon <= 0.0
            || flag(c, &["conv_bias"], false)?
            || flag(c, &["attention_bias"], false)?
            || !flag(c, &["block_use_swiglu"], true)?
            || !flag(c, &["use_pos_enc"], true)?
            || optional_text(c.get("hidden_act")?)?.is_some_and(|a| a != "silu")
            || present(c.get("rope_scaling")?).is_some()
            || present(c.get("rope_parameters")?).is_some()
            || present(c.get("sliding_window")?).is_some()
            || present(c.get("head_dim")?)
                .map(size)
                .transpose()?
                .is_some_and(|d| d != width / heads)
        {
            return Err(Error::Unsupported(
                "LFM2 geometry, activation or position encoding",
            ));
        }
        Ok(Self {
            width,
            heads,
            groups,
            kernel,
            theta,
            epsilon,
            vocab: n("vocab_size")?,
            context: n("max_position_embeddings")?,
            ffn: feed_forward(c)?,
            full: layer_schedule(c)?,
            tied: flag(c, &["tie_embedding", "tie_word_embeddings"], true)?,
        })
    }

    pub(crate) fn metadata(&self, out: &mut Metadata, output: OutputType) -> Result<()> {
        for (key, n) in [
            ("lfm2.block_count", self.full.len() as u32),
            ("lfm2.context_length", self.context),
            ("lfm2.embedding_length", self.width),
            ("lfm2.feed_forward_length", self.ffn),
            ("lfm2.attention.head_count", self.heads),
        ] {
            out.uint(key, n)?;
        }
        let mut values = Vec::new();
        reserve(&mut values, self.full.len(), "LFM2 KV head metadata")?;
        values.extend(
            self.full
                .iter()
                .map(|&full| Value::I32(if full { self.groups as i32 } else { 0 })),
        );
        out.put(
            "lfm2.attention.head_count_kv",
            Value::Array {
                element_type: 5,
                values,
            },
        )?;
        out.float("lfm2.rope.freq_base", self.theta)?;
        out.float("lfm2.attention.layer_norm_rms_epsilon", self.epsilon)?;
        out.uint(
            "general.file_type",
            output
                .file_type()
                .ok_or(Error::Invalid("unresolved LFM2 output type"))?,
        )?;
        out.uint("lfm2.vocab_size", self.vocab)?;
        out.uint("lfm2.shortconv.l_cache", self.kernel)
    }
}
