//! Shared Mamba tensor names, vocabulary, decay and Mamba-1 metadata.
use crate::{
    Error, OutputType, Result,
    codec::WorkingType,
    config::Config,
    frozen::TensorName,
    util::{Metadata, f32_value, optional_text, present, u32_value},
};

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

pub(crate) const NAMES: &[TensorName] = &names(false);
pub(crate) const NAMES_V2: &[TensorName] = &names(true);
const fn names(second: bool) -> [TensorName; 12] {
    [
        row("backbone.embeddings", "token_embd", "TOKEN_EMBD", false),
        row("backbone.embedding", "token_embd", "TOKEN_EMBD", false),
        row("backbone.norm_f", "output_norm", "OUTPUT_NORM", false),
        row("lm_head", "output", "OUTPUT", false),
        row(
            "backbone.layers.{bid}.norm",
            "blk.{bid}.attn_norm",
            "ATTN_NORM",
            true,
        ),
        row(
            "backbone.layers.{bid}.mixer.in_proj",
            "blk.{bid}.ssm_in",
            "SSM_IN",
            true,
        ),
        row(
            "backbone.layers.{bid}.mixer.conv1d",
            "blk.{bid}.ssm_conv1d",
            "SSM_CONV1D",
            true,
        ),
        if second {
            row(
                "backbone.layers.{bid}.mixer.norm",
                "blk.{bid}.ssm_norm",
                "SSM_NORM",
                true,
            )
        } else {
            row(
                "backbone.layers.{bid}.mixer.x_proj",
                "blk.{bid}.ssm_x",
                "SSM_X",
                true,
            )
        },
        row(
            "backbone.layers.{bid}.mixer.dt_proj",
            "blk.{bid}.ssm_dt",
            "SSM_DT",
            true,
        ),
        row(
            "backbone.layers.{bid}.mixer.A_log",
            "blk.{bid}.ssm_a",
            "SSM_A",
            true,
        ),
        row(
            "backbone.layers.{bid}.mixer.D",
            "blk.{bid}.ssm_d",
            "SSM_D",
            true,
        ),
        row(
            "backbone.layers.{bid}.mixer.out_proj",
            "blk.{bid}.ssm_out",
            "SSM_OUT",
            true,
        ),
    ]
}

pub(crate) fn padded_vocabulary(config: &Config, max: usize) -> Result<usize> {
    let size = u32_value(config.required(&["vocab_size"])?)?;
    let multiple = present(config.get("pad_vocab_size_multiple")?)
        .map(u32_value)
        .transpose()?
        .unwrap_or(if config.family == crate::config::Architecture::Mamba2 {
            16
        } else {
            8
        });
    if size == 0 || multiple == 0 {
        return Err(Error::Invalid("empty Mamba vocabulary or padding multiple"));
    }
    let rounded = size
        .div_ceil(multiple)
        .checked_mul(multiple)
        .ok_or(Error::Limit("Mamba vocabulary padding"))? as usize;
    if rounded > max {
        return Err(Error::Limit("Mamba padded vocabulary size"));
    }
    Ok(rounded)
}

pub(crate) fn metadata(config: &Config, out: &mut Metadata, output: OutputType) -> Result<()> {
    let field = |keys: &[&str], default: u32| -> Result<u32> {
        Ok(present(config.find(keys)?)
            .map(u32_value)
            .transpose()?
            .filter(|n| *n != 0)
            .unwrap_or(default))
    };
    let width = u32_value(config.required(&["hidden_size", "d_model"])?)?;
    let twice = width
        .checked_mul(2)
        .ok_or(Error::Limit("Mamba inner size"))?;
    let inner = field(&["intermediate_size", "d_inner"], twice)?;
    if width == 0 || config.layers == 0 || inner != twice {
        return Err(Error::Invalid(
            "Mamba-1 requires positive width, layers and expansion two",
        ));
    }
    let epsilon = present(config.find(&["layer_norm_epsilon", "rms_norm_eps"])?)
        .map(f32_value)
        .transpose()?
        .filter(|x| *x != 0.)
        .unwrap_or(1e-5);
    if !epsilon.is_finite() || epsilon <= 0. {
        return Err(Error::Invalid("invalid Mamba normalization epsilon"));
    }
    let falcon = optional_text(config.get("model_type")?)? == Some("falcon_mamba");
    out.uint("mamba.context_length", 1 << 20)?;
    out.uint("mamba.embedding_length", width)?;
    out.uint("mamba.feed_forward_length", 0)?;
    out.uint("mamba.attention.head_count", 0)?;
    out.uint(
        "mamba.block_count",
        u32::try_from(config.layers).map_err(|_| Error::Limit("Mamba layers"))?,
    )?;
    out.uint(
        "mamba.ssm.conv_kernel",
        field(&["conv_kernel", "d_conv"], 4)?,
    )?;
    out.uint("mamba.ssm.inner_size", inner)?;
    out.uint(
        "mamba.ssm.state_size",
        field(&["state_size", "d_state"], 16)?,
    )?;
    out.uint(
        "mamba.ssm.time_step_rank",
        field(&["time_step_rank", "dt_rank"], width.div_ceil(16))?,
    )?;
    out.float("mamba.attention.layer_norm_rms_epsilon", epsilon)?;
    out.boolean("mamba.ssm.dt_b_c_rms", falcon)?;
    out.uint(
        "general.file_type",
        output
            .file_type()
            .ok_or(Error::Invalid("unresolved Mamba type"))?,
    )
}

/// The source first promotes BF16 to F32, but the output of torch.exp for
/// an F16 input rounds to half before promotion to the F32 GGUF tensor.
pub(crate) fn decay(data: &mut [u8], kind: WorkingType) -> Result<()> {
    match kind {
        WorkingType::F16 => {
            for word in data.as_chunks_mut::<2>().0 {
                let x = llama_quant::f16_to_f32(u16::from_le_bytes(*word));
                let y = llama_quant::f32_to_f16(-x.exp());
                if !x.is_finite() || !llama_quant::f16_to_f32(y).is_finite() {
                    return Err(Error::Invalid("nonfinite Mamba decay"));
                }
                *word = y.to_le_bytes();
            }
        }
        WorkingType::F32 => {
            for word in data.as_chunks_mut::<4>().0 {
                let x = f32::from_le_bytes(*word);
                // Avoid OS-specific single-precision libm approximations.
                // The independent Torch vector oracle may still differ by
                // one F32 ULP (see docs/MAMBA_CONVERT.md).
                let y = -f64::from(x).exp() as f32;
                if !x.is_finite() || !y.is_finite() {
                    return Err(Error::Invalid("nonfinite Mamba decay"));
                }
                *word = y.to_le_bytes();
            }
        }
    }
    Ok(())
}
