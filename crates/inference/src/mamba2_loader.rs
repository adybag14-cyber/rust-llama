//! Checked complete-state Mamba-2 GGUF loading, no hybrid attention.
use crate::loader::{details, float, matrix, uint, unsupported, vector};
use crate::mamba_loader::scalar_matrix;
use crate::{Error, Executor, LoadOptions, Model, Result};
use llama_gguf::GgufSet;
use llama_model_runtime::{Mamba2Config, Mamba2Layer, Mamba2Model, Mamba2Weights};
use llama_tokenizer::Tokenizer;
use std::{collections::BTreeSet, path::Path, sync::Arc};

pub(super) fn load(mut g: GgufSet, path: &Path, options: &LoadOptions) -> Result<Model> {
    let m = g.metadata();
    let count = uint(m, "mamba2.block_count", None)?;
    if !(1..=512).contains(&count) {
        return Err(Error::Invalid("Mamba-2 layer count must be 1..=512".into()));
    }
    for key in [
        "mamba2.attention.head_count",
        "mamba2.feed_forward_length",
        "mamba2.expert_count",
    ] {
        if uint(m, key, Some(0))? != 0 {
            return Err(unsupported("hybrid Mamba-2 model"));
        }
    }
    for key in ["mamba2.ssm.dt_b_c_rms", "mamba2.ssm.norm_epsilon"] {
        if m.contains_key(key) {
            return Err(unsupported(format!("extra normalization metadata {key}")));
        }
    }
    let eps = "mamba2.attention.layer_norm_rms_epsilon";
    if !m.contains_key(eps) {
        return Err(Error::Invalid(format!("missing {eps}")));
    }
    let tokenizer = Tokenizer::from_metadata(m)?;
    let c = Mamba2Config {
        vocabulary: tokenizer.vocabulary_size(),
        width: uint(m, "mamba2.embedding_length", None)?,
        inner: uint(m, "mamba2.ssm.inner_size", None)?,
        state_size: uint(m, "mamba2.ssm.state_size", None)?,
        convolution_width: uint(m, "mamba2.ssm.conv_kernel", None)?,
        time_step_rank: uint(m, "mamba2.ssm.time_step_rank", None)?,
        groups: uint(m, "mamba2.ssm.group_count", None)?,
        max_context: uint(m, "mamba2.context_length", None)?.min(options.context_length),
        rms_epsilon: float(m, eps, 1e-5)?,
    };
    c.validate()?;
    let (id, template, decoded_weight_bytes) = details(&g, path, options)?;
    let mut used = BTreeSet::new();
    let token_embedding = matrix(
        &mut g,
        &mut used,
        "token_embd.weight",
        c.vocabulary,
        c.width,
    )?;
    let output_norm = vector(&mut g, &mut used, "output_norm.weight", c.width)?;
    let output = if g.tensor("output.weight").is_some() {
        Some(matrix(
            &mut g,
            &mut used,
            "output.weight",
            c.vocabulary,
            c.width,
        )?)
    } else {
        None
    };
    let channels = c.convolution_channels()?;
    let mut layers = Vec::with_capacity(count);
    for i in 0..count {
        let key = |name: &str| format!("blk.{i}.{name}");
        layers.push(Mamba2Layer {
            norm: vector(&mut g, &mut used, &key("attn_norm.weight"), c.width)?,
            input: matrix(
                &mut g,
                &mut used,
                &key("ssm_in.weight"),
                c.projection_width()?,
                c.width,
            )?,
            convolution: scalar_matrix(
                &mut g,
                &mut used,
                &key("ssm_conv1d.weight"),
                channels,
                c.convolution_width,
            )?,
            convolution_bias: vector(&mut g, &mut used, &key("ssm_conv1d.bias"), channels)?,
            dt_bias: vector(&mut g, &mut used, &key("ssm_dt.bias"), c.time_step_rank)?,
            a: scalar_matrix(&mut g, &mut used, &key("ssm_a"), c.time_step_rank, 1)?
                .values()
                .to_vec(),
            d: scalar_matrix(&mut g, &mut used, &key("ssm_d"), c.time_step_rank, 1)?
                .values()
                .to_vec(),
            group_norm: scalar_matrix(
                &mut g,
                &mut used,
                &key("ssm_norm.weight"),
                c.groups,
                c.inner / c.groups,
            )?
            .values()
            .to_vec(),
            output: matrix(&mut g, &mut used, &key("ssm_out.weight"), c.width, c.inner)?,
        });
    }
    if let Some(t) = g.tensors().iter().find(|t| !used.contains(&t.name)) {
        return Err(unsupported(format!("unconsumed Mamba-2 tensor {}", t.name)));
    }
    let context_limit = c.max_context;
    let model = Mamba2Model::new(
        c,
        Mamba2Weights {
            token_embedding,
            layers,
            output_norm,
            output,
        },
    )?;
    Ok(Model {
        runtime: Executor::Decoder(Arc::new(llama_model_runtime::Model::Mamba2(model))),
        tokenizer,
        id,
        template,
        decoded_weight_bytes,
        context_limit,
        embedding_pooling: None,
    })
}
