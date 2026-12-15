use crate::{Error, Executor, LoadOptions, Model, Result};
use llama_gguf::{GgufSet, Value};
use llama_model_runtime::{
    LlamaConfig, LlamaLayer, LlamaModel, LlamaProjectionScales, LlamaWeights, Matrix,
};
use llama_tokenizer::Tokenizer;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
    sync::Arc,
};

/// Frozen model hparams use exact GGUF UINT32 values, not arbitrary integers.
pub(super) fn uint(
    m: &BTreeMap<String, Value>,
    key: &str,
    default: Option<usize>,
) -> Result<usize> {
    match m.get(key) {
        Some(Value::U32(value)) => Ok(*value as usize),
        Some(_) => Err(Error::Invalid(format!("{key} must have GGUF UINT32 type"))),
        None => default.ok_or_else(|| Error::Invalid(format!("missing {key}"))),
    }
}
/// A uniform per-layer array is admissible only where the source adapter
/// actually reads one value per block. A heterogeneous table is not a scalar.
pub(super) fn uniform_u32(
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
            if *element_type != 4 {
                return Err(unsupported(format!("{key} non-UINT32 per-layer array")));
            }
            if values.len() != layers || values.is_empty() {
                return Err(Error::Invalid(format!(
                    "{key} must have {layers} UINT32 elements"
                )));
            }
            let Some(Value::U32(first)) = values.first() else {
                return Err(Error::Invalid(format!("{key} array element type mismatch")));
            };
            for value in values {
                match value {
                    Value::U32(value) if value == first => {}
                    Value::U32(_) => {
                        return Err(unsupported(format!("{key} varying per-layer geometry")));
                    }
                    _ => return Err(Error::Invalid(format!("{key} array element type mismatch"))),
                }
            }
            Ok(*first as usize)
        }
        _ => uint(metadata, key, default),
    }
}

pub(super) fn float(m: &BTreeMap<String, Value>, key: &str, default: f32) -> Result<f32> {
    match m.get(key) {
        None => Ok(default),
        Some(Value::F32(value)) if value.is_finite() => Ok(*value),
        Some(Value::F32(_)) => Err(Error::Invalid(format!("{key} must be finite"))),
        Some(_) => Err(Error::Invalid(format!("{key} must have GGUF FLOAT32 type"))),
    }
}
pub(super) fn require_causal(
    m: &BTreeMap<String, Value>,
    architecture: &str,
    causal: bool,
) -> Result<()> {
    let key = format!("{architecture}.attention.causal");
    match m.get(&key) {
        None => Ok(()),
        Some(Value::Bool(value)) if *value == causal => Ok(()),
        Some(Value::Bool(_)) => Err(unsupported(format!("nondefault {key}"))),
        Some(_) => Err(Error::Invalid(format!("{key} must be a boolean"))),
    }
}
/// Resolve GGUF precedence before applying the caller's context limit.
/// Unknown modes and unsupported LongRoPE tensors never fall back to linear.
pub(super) fn rope_scaling(
    m: &BTreeMap<String, Value>,
    architecture: &str,
) -> Result<llama_model_runtime::RopeScaling> {
    use llama_model_runtime::{RopeMode, RopeScaling};
    let key = |suffix: &str| format!("{architecture}.rope.scaling.{suffix}");
    let mode = match m.get(&key("type")) {
        None => RopeMode::Linear,
        Some(Value::String(kind)) => match kind.as_str() {
            "none" => RopeMode::None,
            "linear" => RopeMode::Linear,
            "longrope"
                if matches!(
                    architecture,
                    "phi3"
                        | "minicpm"
                        | "granite"
                        | "mistral3"
                        | "deci"
                        | "xverse"
                        | "exaone"
                        | "olmo2"
                ) =>
            {
                RopeMode::Linear
            }
            "yarn" => RopeMode::Yarn,
            _ => {
                return Err(unsupported(format!(
                    "{architecture} RoPE scaling mode {kind}"
                )));
            }
        },
        Some(_) => return Err(Error::Invalid(format!("{} must be a string", key("type")))),
    };
    let factor = if m.contains_key(&key("factor")) {
        float(m, &key("factor"), 0.0)?
    } else {
        float(m, &format!("{architecture}.rope.scale_linear"), 0.0)?
    };
    let original = uint(
        m,
        &key("original_context_length"),
        Some(uint(m, &format!("{architecture}.context_length"), None)?),
    )?;
    // The Xverse, EXAONE and OLMo2 readers treat an explicit zero original
    // context as unset; normalize before the runtime validates the plan.
    let original = if original == 0 && matches!(architecture, "exaone" | "xverse" | "olmo2") {
        uint(m, &format!("{architecture}.context_length"), None)?
    } else {
        original
    };
    let extension = float(m, &key("yarn_ext_factor"), -1.0)?;
    Ok(RopeScaling {
        mode,
        factor,
        original_context: Some(original),
        extension_factor: (extension >= 0.0).then_some(extension),
        attention_factor: float(m, &key("attn_factor"), 1.0)?,
        yarn_attention_factor: float(m, &key("yarn_attn_factor"), 1.0)?,
        beta_fast: float(m, &key("yarn_beta_fast"), 32.0)?,
        beta_slow: float(m, &key("yarn_beta_slow"), 1.0)?,
    })
}
fn shared_metadata(m: &BTreeMap<String, Value>, architecture: &str) -> Result<()> {
    match m.get("general.type") {
        None => {}
        Some(Value::String(kind)) if kind == "model" => {}
        Some(Value::String(kind)) => return Err(unsupported(format!("GGUF general.type={kind}"))),
        Some(_) => return Err(Error::Invalid("general.type must be a string".into())),
    }
    if uint(m, &format!("{architecture}.nextn_predict_layers"), Some(0))? != 0 {
        return Err(unsupported(format!("{architecture} NextN/MTP layers")));
    }
    if m.contains_key("prism.hadamard.version") {
        return Err(unsupported("PRISM Hadamard model transforms"));
    }
    Ok(())
}
pub(super) fn unsupported(s: impl Into<String>) -> Error {
    Error::Unsupported(s.into())
}

// GGML tensor shapes have four dimensions, with unspecified trailing axes
// equal to one. The source splitter may canonicalize those serialized axes.
pub(super) fn same_shape(actual: &[u64], expected: &[u64]) -> bool {
    actual.len() <= 4
        && expected.len() <= 4
        && (0..4).all(|axis| {
            actual.get(axis).copied().unwrap_or(1) == expected.get(axis).copied().unwrap_or(1)
        })
}

pub(super) fn vector(
    g: &mut GgufSet,
    used: &mut BTreeSet<String>,
    name: &str,
    n: usize,
) -> Result<Vec<f32>> {
    let t = g
        .tensor(name)
        .ok_or_else(|| Error::Invalid(format!("missing tensor {name}")))?;
    if !same_shape(&t.dimensions, &[n as u64]) {
        return Err(Error::Invalid(format!(
            "tensor {name} expected shape [{n}], found {:?}",
            t.dimensions
        )));
    }
    used.insert(name.into());
    Ok(g.read_f32(name)?)
}
pub(super) fn matrix(
    g: &mut GgufSet,
    used: &mut BTreeSet<String>,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<Matrix> {
    let t = g
        .tensor(name)
        .ok_or_else(|| Error::Invalid(format!("missing tensor {name}")))?;
    if !same_shape(&t.dimensions, &[cols as u64, rows as u64]) {
        return Err(Error::Invalid(format!(
            "tensor {name} expected GGML shape [{cols},{rows}], found {:?}",
            t.dimensions
        )));
    }
    let dtype = t.dtype;
    used.insert(name.into());
    if dtype.id() == 0 {
        return Ok(Matrix::new(rows, cols, g.read_f32(name)?)?);
    }
    let bytes = g.read_tensor_le(name)?;
    Ok(Matrix::from_quantized(rows, cols, dtype, bytes)?)
}
pub(super) fn bias(
    g: &mut GgufSet,
    used: &mut BTreeSet<String>,
    name: &str,
    n: usize,
) -> Result<Option<Vec<f32>>> {
    if g.tensor(name).is_some() {
        Ok(Some(vector(g, used, name, n)?))
    } else {
        Ok(None)
    }
}

pub(super) fn details(
    g: &GgufSet,
    path: &Path,
    options: &LoadOptions,
) -> Result<(String, crate::templates::ModelTemplates, usize)> {
    let m = g.metadata();
    let id = m
        .get("general.name")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| {
            path.file_stem()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned()
        });
    let template = crate::templates::ModelTemplates::from_gguf(g)?;
    let mut decoded_weight_bytes = 0usize;
    for tensor in g.tensors() {
        decoded_weight_bytes = decoded_weight_bytes
            .checked_add(
                tensor
                    .elements()?
                    .checked_mul(4)
                    .ok_or_else(|| Error::Invalid("decoded tensor byte count overflow".into()))?,
            )
            .ok_or_else(|| Error::Invalid("decoded model byte count overflow".into()))?;
    }
    if decoded_weight_bytes > options.max_decoded_weight_bytes {
        return Err(Error::Invalid(format!(
            "decoded model requires {decoded_weight_bytes} bytes, exceeding configured budget {}; the logical decoded F32 size exceeds the limit (not a resident-memory estimate)",
            options.max_decoded_weight_bytes
        )));
    }

    Ok((id, template, decoded_weight_bytes))
}

pub(crate) fn load(path: &Path, options: &LoadOptions) -> Result<Model> {
    validate_options(options)?;
    load_files(GgufSet::open(path)?, path, options)
}

pub(crate) fn load_splits<P: AsRef<Path>>(paths: &[P], options: &LoadOptions) -> Result<Model> {
    validate_options(options)?;
    let first = paths
        .first()
        .ok_or_else(|| Error::Invalid("list of GGUF splits is empty".into()))?;
    load_files(GgufSet::open_splits(paths)?, first.as_ref(), options)
}

fn validate_options(options: &LoadOptions) -> Result<()> {
    if options.context_length == 0 || options.max_decoded_weight_bytes == 0 {
        return Err(Error::Invalid(
            "context and weight budget must be nonzero".into(),
        ));
    }
    Ok(())
}

/// Keep the default admission rules independent of the source profile.
#[derive(Clone, Copy, PartialEq, Eq)]
enum OlmoClamp {
    Strict,
    Legacy,
}

impl Model {
    /// Load an OLMo model with the historical attention-clamp rule.
    ///
    /// A finite negative F32 clamp disables clamping, as in the original
    /// OLMo graph. No other metadata, architecture or resource restriction
    /// is relaxed. Ordinary loading continues to reject negative clamps.
    pub fn load_olmo_with_legacy_clamp(
        path: impl AsRef<Path>,
        options: &LoadOptions,
    ) -> Result<Self> {
        validate_options(options)?;
        let path = path.as_ref();
        load_files_with_clamp(GgufSet::open(path)?, path, options, OlmoClamp::Legacy)
    }
}

pub(crate) fn load_files(g: GgufSet, path: &Path, options: &LoadOptions) -> Result<Model> {
    load_files_with_clamp(g, path, options, OlmoClamp::Strict)
}

fn load_files_with_clamp(
    g: GgufSet,
    path: &Path,
    options: &LoadOptions,
    clamp: OlmoClamp,
) -> Result<Model> {
    use crate::Pooling;
    validate_options(options)?;
    let metadata = g.metadata();
    let architecture = metadata
        .get("general.architecture")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::Invalid("missing general.architecture".into()))?;
    if clamp == OlmoClamp::Legacy && architecture != "olmo" {
        return Err(unsupported("the legacy clamp profile requires OLMo"));
    }
    if clamp == OlmoClamp::Strict
        && architecture == "olmo"
        && float(metadata, "olmo.attention.clamp_kqv", 0.)? < 0.
    {
        return Err(Error::Invalid("negative OLMo attention clamp".into()));
    }
    let decoder_pooling = if architecture == "bert" {
        None // The encoder has a separate classifier and default policy.
    } else {
        let key = format!("{architecture}.pooling_type");
        match uint(metadata, &key, Some(u32::MAX as usize))? {
            n if n == u32::MAX as usize => None,
            0 => Some(Pooling::None),
            1 => Some(Pooling::Mean),
            2 => Some(Pooling::First),
            3 => Some(Pooling::Last),
            _ => return Err(unsupported(format!("unsupported decoder {key}"))),
        }
    };
    let mut model = load_executor(g, path, options)?;
    if model.supports_generation() {
        model.embedding_pooling = decoder_pooling;
    }
    Ok(model)
}

fn load_executor(mut g: GgufSet, path: &Path, options: &LoadOptions) -> Result<Model> {
    let m = g.metadata();
    let architecture = m
        .get("general.architecture")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::Invalid("missing general.architecture".into()))?;
    shared_metadata(m, architecture)?;
    if matches!(
        architecture,
        "qwen2moe" | "qwen3moe" | "qwen3vlmoe" | "olmoe" | "granitemoe"
    ) || (architecture == "llama" && uint(m, "llama.expert_count", Some(0))? > 0)
    {
        return crate::moe_loader::load(g, path, options);
    }
    if let Some(kind) = llama_model_runtime::transformer::Family::ALL
        .into_iter()
        .find(|x| x.name() == architecture)
    {
        return crate::transformer_loader::load(g, path, options, kind);
    }
    if architecture == "domynedge" {
        return crate::domyn_edge_loader::load(g, path, options);
    }
    if matches!(architecture, "gemma" | "gemma2" | "gemma3") {
        return crate::gemma_loader::load(g, path, options);
    }
    if architecture == "gptneox" {
        return crate::gptneox_loader::load(g, path, options);
    }
    if architecture == "gpt2" {
        return crate::gpt2_loader::load(g, path, options);
    }
    if architecture == "bloom" {
        return crate::bloom_loader::load(g, path, options);
    }
    if architecture == "bert" {
        return crate::bert_loader::load(g, path, options);
    }
    if matches!(architecture, "lfm2" | "lfm2moe") {
        return crate::lfm2_loader::load(g, path, options);
    }
    if matches!(architecture, "qwen35" | "qwen35moe" | "qwen3next") {
        return crate::qwen35_loader::load(g, path, options);
    }
    if matches!(architecture, "qwen3" | "qwen3vl") {
        return crate::qwen3_loader::load(g, path, options);
    }
    if matches!(architecture, "qwen2" | "qwen2vl") {
        return crate::qwen2_loader::load(g, path, options);
    }
    if architecture == "mamba2" {
        return crate::mamba2_loader::load(g, path, options);
    }
    if architecture == "mamba" {
        return crate::mamba_loader::load(g, path, options);
    }
    if architecture != "llama" {
        return Err(unsupported(format!(
            "model architecture {architecture}; see the runtime architecture registry for supported execution slices"
        )));
    }
    if let Some(t) = m.get("general.type").and_then(Value::as_str)
        && t != "model"
    {
        return Err(unsupported(format!("GGUF general.type={t}")));
    }
    let tokenizer = Tokenizer::from_metadata(m)?;
    let width = uint(m, "llama.embedding_length", None)?;
    let heads = uint(m, "llama.attention.head_count", None)?;
    if width == 0 || heads == 0 || !width.is_multiple_of(heads) {
        return Err(Error::Invalid("invalid embedding/head dimensions".into()));
    }
    let head_dim = width / heads;
    let kv_heads = uint(m, "llama.attention.head_count_kv", Some(heads))?;
    let layers = uint(m, "llama.block_count", None)?;
    if layers == 0 || layers > 512 {
        return Err(Error::Invalid("layer count must be 1..=512".into()));
    }
    let feed_forward = uint(m, "llama.feed_forward_length", None)?;
    let train_context = uint(m, "llama.context_length", None)?;
    if uint(m, "llama.rope.dimension_count", Some(head_dim))? != head_dim {
        return Err(unsupported("partial rotary embedding dimensions"));
    }
    for key in ["llama.attention.key_length", "llama.attention.value_length"] {
        if uint(m, key, Some(head_dim))? != head_dim {
            return Err(unsupported(format!("nonstandard {key}")));
        }
    }
    for key in [
        "llama.attention.sliding_window",
        "llama.expert_count",
        "llama.expert_used_count",
    ] {
        if uint(m, key, Some(0))? != 0 {
            return Err(unsupported(format!("nonzero {key}")));
        }
    }
    require_causal(m, "llama", true)?;
    let scaling = rope_scaling(m, "llama")?;
    for key in ["llama.attention.qk_norm", "llama.attention.qk_norm_rms"] {
        if m.get(key).is_some_and(|v| v.as_bool() != Some(false)) {
            return Err(unsupported(key.to_string()));
        }
    }
    let config = LlamaConfig {
        vocabulary: tokenizer.vocabulary_size(),
        width,
        feed_forward,
        heads,
        kv_heads,
        max_context: train_context.min(options.context_length),
        rms_epsilon: float(m, "llama.attention.layer_norm_rms_epsilon", 1e-5)?,
        rope_base: float(m, "llama.rope.freq_base", 10000.)?,
        attention_scale: match float(m, "llama.attention.scale", 0.)? {
            0. => None,
            v => Some(v),
        },
    };
    let kv_width = config.kv_width()?;
    let (id, template, decoded_weight_bytes) = details(&g, path, options)?;
    let mut used = BTreeSet::new();
    let token_embedding = matrix(
        &mut g,
        &mut used,
        "token_embd.weight",
        config.vocabulary,
        width,
    )?;
    let output_norm = vector(&mut g, &mut used, "output_norm.weight", width)?;
    let output = if g.tensor("output.weight").is_some() {
        Some(matrix(
            &mut g,
            &mut used,
            "output.weight",
            config.vocabulary,
            width,
        )?)
    } else {
        None
    };
    let mut weights = Vec::with_capacity(layers);
    let mut scales = Vec::with_capacity(layers);
    for i in 0..layers {
        let key = |s: &str| format!("blk.{i}.{s}");
        let mut factor = |projection: &str| -> Result<f32> {
            let mut scale = 1.0;
            // Dense Llama constructs input_scale tensors but the frozen CPU
            // graph does not multiply by them. Validate them even when inert.
            for suffix in ["scale", "input_scale"] {
                let name = key(&format!("{projection}.{suffix}"));
                if let Some(t) = g.tensor(&name) {
                    if t.dtype.id() != 0 {
                        return Err(unsupported(format!("{name} must use F32 storage")));
                    }
                    let value = vector(&mut g, &mut used, &name, 1)?[0];
                    if !value.is_finite() {
                        return Err(Error::Invalid(format!("{name} must be finite")));
                    }
                    if suffix == "scale" {
                        scale = value;
                    }
                }
            }
            Ok(scale)
        };
        scales.push(LlamaProjectionScales {
            query: factor("attn_q")?,
            key: factor("attn_k")?,
            value: factor("attn_v")?,
            attention_output: factor("attn_output")?,
            gate: factor("ffn_gate")?,
            down: factor("ffn_down")?,
            up: factor("ffn_up")?,
        });
        weights.push(LlamaLayer {
            attention_norm: vector(&mut g, &mut used, &key("attn_norm.weight"), width)?,
            query: matrix(&mut g, &mut used, &key("attn_q.weight"), width, width)?,
            key: matrix(&mut g, &mut used, &key("attn_k.weight"), kv_width, width)?,
            value: matrix(&mut g, &mut used, &key("attn_v.weight"), kv_width, width)?,
            attention_output: matrix(&mut g, &mut used, &key("attn_output.weight"), width, width)?,
            query_bias: bias(&mut g, &mut used, &key("attn_q.bias"), width)?,
            key_bias: bias(&mut g, &mut used, &key("attn_k.bias"), kv_width)?,
            value_bias: bias(&mut g, &mut used, &key("attn_v.bias"), kv_width)?,
            attention_output_bias: bias(&mut g, &mut used, &key("attn_output.bias"), width)?,
            feed_forward_norm: vector(&mut g, &mut used, &key("ffn_norm.weight"), width)?,
            gate: matrix(
                &mut g,
                &mut used,
                &key("ffn_gate.weight"),
                feed_forward,
                width,
            )?,
            up: matrix(
                &mut g,
                &mut used,
                &key("ffn_up.weight"),
                feed_forward,
                width,
            )?,
            down: matrix(
                &mut g,
                &mut used,
                &key("ffn_down.weight"),
                width,
                feed_forward,
            )?,
            gate_bias: bias(&mut g, &mut used, &key("ffn_gate.bias"), feed_forward)?,
            up_bias: bias(&mut g, &mut used, &key("ffn_up.bias"), feed_forward)?,
            down_bias: bias(&mut g, &mut used, &key("ffn_down.bias"), width)?,
        });
    }
    let factors = if let Some(t) = g.tensor("rope_freqs.weight") {
        if t.dtype.id() != 0 {
            return Err(unsupported("RoPE frequency factors must use F32 storage"));
        }
        vector(&mut g, &mut used, "rope_freqs.weight", head_dim / 2)?
    } else {
        Vec::new()
    };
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
    let llama = LlamaModel::new_with_projection_scales(
        config,
        LlamaWeights {
            token_embedding,
            layers: weights,
            output_norm,
            output,
        },
        scaling,
        factors,
        scales,
    )?;
    Ok(Model {
        runtime: Executor::Decoder(Arc::new(llama_model_runtime::Model::Llama(llama))),
        tokenizer,
        id,
        template,
        decoded_weight_bytes,
        context_limit: train_context.min(options.context_length),
        embedding_pooling: None,
    })
}

#[cfg(test)]
mod layer_fields {
    use super::*;
    #[test]
    fn only_counted_uniform_uint32_arrays_substitute_for_scalar_metadata() {
        let read = |kind, values| {
            let metadata = BTreeMap::from([(
                "test".to_owned(),
                Value::Array {
                    element_type: kind,
                    values,
                },
            )]);
            uniform_u32(&metadata, "test", 2, Some(17))
        };
        let n = Value::U32(3);
        assert_eq!(read(4, vec![n.clone(), n.clone()]).unwrap(), 3);
        assert!(read(4, vec![n.clone()]).is_err());
        assert!(read(4, vec![n.clone(), Value::U32(4)]).is_err());
        assert!(read(4, vec![n.clone(), Value::I32(3)]).is_err());
        assert!(read(5, vec![Value::I32(3), Value::I32(3)]).is_err());
        let scalar = BTreeMap::from([("test".to_owned(), n)]);
        assert_eq!(uniform_u32(&scalar, "test", 2, None).unwrap(), 3);
        assert_eq!(uniform_u32(&scalar, "absent", 2, Some(17)).unwrap(), 17);
        assert!(uniform_u32(&scalar, "absent", 2, None).is_err());
    }
}
