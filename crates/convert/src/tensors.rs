//! Ordered source contributions, dense transforms and bounded output buffers.
use crate::codec::{self, SourceProfile, WorkingType};
use crate::config::Architecture;
use crate::config::Config;
use crate::frozen::TensorName;
use crate::{Error, Limits, Options, OutputType, Result, reserve, string};
use llama_checkpoint::{Checkpoint, DType as SourceType, TypedLayout};
use llama_quant::DType;
use std::borrow::Cow;
use std::io::Read;
mod code;
mod experts;
mod heads;
mod internlm2;
mod lfm2;
mod qwen35;
mod rows;

#[derive(Debug)]
struct Contribution {
    name: String,
    file: usize,
    tensor: usize,
    order: usize,
}
#[derive(Debug, Clone)]
pub(crate) struct Component {
    file: usize,
    tensor: usize,
    source: SourceType,
    stored_bytes: usize,
    input_bytes: usize,
    scale: Option<f32>,
    shift_norm: bool,
    stripe: Option<experts::Stripe>,
    pub shape: Vec<u64>,
    heads: Option<usize>,
    transform: crate::gpt::Transform,
}
#[derive(Debug)]
pub(crate) struct Tensor {
    pub name: String,
    pub shape: Vec<u64>,
    pub dtype: DType,
    pub encoded_bytes: usize,
    work: WorkingType,
    parts: Vec<Component>,
}
#[derive(Debug)]
pub(crate) struct Plan {
    pub tensors: Vec<Tensor>,
    pub output_type: OutputType,
    pub parameters: u64,
    pub jais_alibi: Option<f32>,
}
impl Plan {
    pub fn new(
        checkpoint: &Checkpoint,
        config: &Config,
        options: &Options,
        limits: &Limits,
    ) -> Result<Self> {
        let mut values = contributions(checkpoint, config.family, limits)?;
        let liquid = (config.family == Architecture::Lfm2)
            .then(|| crate::lfm2::Geometry::read(config))
            .transpose()?;
        if liquid.is_some() && options.fuse_qkv {
            return Err(Error::Unsupported("LFM2 conversion with QKV fusion"));
        }
        let mut hybrid = (config.family == Architecture::Qwen35)
            .then(|| qwen35::Builder::new(config))
            .transpose()?;
        let mamba2 = (config.family == Architecture::Mamba2)
            .then(|| crate::mamba2::Geometry::read(config))
            .transpose()?;
        let output_type = if options.output_type == OutputType::Auto {
            let mut guessed = OutputType::F16;
            for value in &values {
                let layout = layout(checkpoint, value)?;
                if layout.shape.len() < 2 {
                    continue;
                }
                match layout.dtype {
                    SourceType::Bf16 => {
                        guessed = OutputType::Bf16;
                        break;
                    }
                    SourceType::F16 => {
                        guessed = OutputType::F16;
                        break;
                    }
                    _ => {}
                }
            }
            guessed
        } else {
            options.output_type
        };
        if options.vocab_only {
            return Ok(Self {
                tensors: Vec::new(),
                output_type,
                parameters: 0,
                jais_alibi: None,
            });
        }
        let mut fusion = Vec::new();
        reserve(&mut fusion, config.layers, "fusion layer descriptors")?;
        fusion.resize_with(config.layers, Fusion::default);
        // The Domyn Edge tensor registry in the current converter has
        // individual Q/K/V only. --fuse-qkv is intentionally a no-op.
        let fuse_qkv = options.fuse_qkv && config.family != Architecture::DomynEdge;
        if fuse_qkv {
            for value in &values {
                let Some(mapped) =
                    map_name(&value.name, config.layers, config.family.tensor_names())?
                else {
                    continue;
                };
                if let Some((layer, component, bias)) = qkv_slot(&mapped.name)
                    && let Some(entry) = fusion.get_mut(layer)
                {
                    if bias {
                        entry.bias_mask |= 1 << component;
                    } else {
                        entry.weight_mask |= 1 << component;
                    }
                }
            }
        }
        if config.family == Architecture::InternLM2 {
            let extra = values
                .iter()
                .filter(|item| item.name.ends_with(".attention.wqkv.weight"))
                .count();
            if extra
                .checked_mul(2)
                .and_then(|n| n.checked_add(values.len()))
                .is_none_or(|n| n > limits.checkpoint.max_tensors)
            {
                return Err(Error::Limit("InternLM2 split tensor count"));
            }
        }
        let mut jais_alibi = None;
        let mut embedding: Option<usize> = None;
        let mut head_norms = heads::Groups::default();
        let mut experts = experts::Experts::new(config, output_type, limits)?;
        let mut tensors: Vec<Tensor> = Vec::new();
        reserve(&mut tensors, values.len(), "output tensor descriptors")?;
        for value in values.drain(..) {
            if [
                ".attention.masked_bias",
                ".attention.bias",
                ".rotary_emb.inv_freq",
            ]
            .iter()
            .any(|suffix| value.name.ends_with(suffix))
            {
                continue;
            }
            let layout = layout(checkpoint, &value)?;
            if layout.shape.len() > 4 {
                return Err(Error::Unsupported("GGUF rank exceeds four"));
            }
            // Preserved FP8/ModelOpt is a separate conversion contract, not an F32 fallback.
            if layout.dtype == SourceType::F8E4M3 && options.output_type == OutputType::Auto {
                return Err(Error::Unsupported("automatic preserved FP8 conversion"));
            }
            codec::working_type(layout.dtype)?;
            if config.family == Architecture::Jais && value.name.ends_with("relative_pe.slopes") {
                jais_alibi = Some(code::jais_alibi(checkpoint, &value, &layout, config)?);
                continue;
            }
            let raw_name = if matches!(config.architecture.as_str(), "LlamaModel" | "Qwen2Model") {
                let mut name = string("model.")?;
                name.try_reserve(value.name.len())
                    .map_err(|_| Error::Limit("tensor name"))?;
                name.push_str(&value.name);
                name
            } else if config.family == Architecture::Bloom {
                // BloomModel removes every literal transformer. occurrence
                // only after the base contribution dictionary is built.
                // Normalizing earlier would hide canonical-name collisions.
                String::from_utf8(replace_bytes(value.name.as_bytes(), b"transformer.", b"")?)
                    .map_err(|_| Error::Invalid("BLOOM tensor name is not Unicode"))?
            } else {
                string(&value.name)?
            };
            let permute = config.family.llama_style()
                || config.family == Architecture::Deci
                || (matches!(
                    config.family,
                    Architecture::Olmo | Architecture::MiniCpm | Architecture::Xverse
                ) && raw_name.ends_with(".weight"));
            let heads = if !permute {
                None
            } else if raw_name.ends_with("q_proj.weight") || raw_name.ends_with("q_proj.bias") {
                Some(config.head_count()?)
            } else if raw_name.ends_with("k_proj.weight") || raw_name.ends_with("k_proj.bias") {
                let query = config.head_count()?;
                let key = config.kv_head_count()?.unwrap_or(query);
                // Xverse reverses the HF K permutation by grouped head
                // ratio rather than KV-head count when attention is grouped.
                if config.family == Architecture::Xverse && key != query {
                    if key == 0 || !query.is_multiple_of(key) {
                        return Err(Error::Invalid("invalid Xverse attention groups"));
                    }
                    Some(query / key)
                } else {
                    Some(key)
                }
            } else {
                None
            };
            if let Some(heads) = heads {
                let rows = *layout
                    .shape
                    .first()
                    .ok_or(Error::Invalid("cannot permute a scalar Q/K tensor"))?;
                let group = (heads as u64)
                    .checked_mul(2)
                    .ok_or(Error::Limit("head grouping"))?;
                if group == 0 || !rows.is_multiple_of(group) {
                    return Err(Error::Invalid(
                        "Q/K first dimension is not divisible by twice its head count",
                    ));
                }
            }
            let input_bytes = usize::try_from(layout.bytes)
                .map_err(|_| Error::Limit("source tensor byte size"))?;
            if input_bytes > limits.max_tensor_input_bytes {
                return Err(Error::Limit("source tensor bytes"));
            }
            let mut shape = layout.shape;
            if matches!(config.family, Architecture::Mamba | Architecture::Mamba2)
                && raw_name.ends_with(".mixer.conv1d.weight")
            {
                match shape.as_slice() {
                    [inner, 1, width] if *inner > 1 && *width > 1 => {
                        shape.remove(1);
                    }
                    [inner, width] if *inner > 1 && *width > 1 => (),
                    _ => return Err(Error::Invalid("Mamba depthwise convolution shape")),
                }
            }
            if let Some(geometry) = &mamba2 {
                geometry.reshape(&raw_name, &mut shape)?;
            }
            let stored_bytes = input_bytes;
            let input_bytes = if config.family == Architecture::Gemma3
                && raw_name.ends_with("embed_tokens.weight")
            {
                crate::gemma::embedding_bytes(config, &mut shape, input_bytes)?
            } else {
                input_bytes
            };
            let transform = crate::gpt::Transform::plan(config, &raw_name, &mut shape)?;
            let component = Component {
                scale: None,
                file: value.file,
                tensor: value.tensor,
                source: layout.dtype,
                stored_bytes,
                input_bytes,
                stripe: None,
                shift_norm: (config.family.is_gemma() || config.family == Architecture::Nemotron)
                    && raw_name.ends_with("norm.weight"),
                shape,
                heads,
                transform,
            };
            if let Some(g) = &liquid {
                tensors.push(lfm2::tensor(g, &raw_name, component, output_type, limits)?);
                continue;
            }
            if let Some(builder) = &mut hybrid {
                builder.consume(&raw_name, component, output_type, limits, &mut tensors)?;
                continue;
            }
            if config.family == Architecture::InternLM2
                && let Some(layer) = raw_name
                    .strip_prefix("model.layers.")
                    .and_then(|s| s.strip_suffix(".attention.wqkv.weight"))
            {
                internlm2::split(layer, component, config, output_type, limits, &mut tensors)?;
                continue;
            }
            if config.family == Architecture::Refact
                && code::refact(
                    &raw_name,
                    &component,
                    config,
                    output_type,
                    limits,
                    &mut tensors,
                )?
            {
                continue;
            }
            let mut component = if let Some(experts) = &mut experts {
                let Some(component) = experts.consume(&raw_name, component, &mut tensors)? else {
                    continue;
                };
                component
            } else {
                component
            };
            if config.family == Architecture::StableLm && raw_name.contains("_layernorm.norms.") {
                if let Some(tensor) =
                    head_norms.insert(config, &raw_name, component, output_type, limits)?
                {
                    tensors.push(tensor);
                }
                continue;
            }
            let mapped = heads::decoder_name(&raw_name, config)?.ok_or(Error::Invalid(
                "source tensor has no mapping for this architecture",
            ))?;
            if config.family == Architecture::Falcon && raw_name.contains("query_key_value") {
                let parts = code::falcon(component, config)?;
                tensors.push(make_tensor(
                    mapped.name,
                    mapped.kind,
                    parts,
                    output_type,
                    limits,
                )?);
                continue;
            }
            if config.family == Architecture::Jais {
                component.scale = code::jais_scale(config, &mapped)?
            }
            if mapped.kind.contains("EXP")
                || raw_name.ends_with(".lora_a")
                || raw_name.ends_with(".lora_b")
            {
                return Err(Error::Unsupported(
                    "expert or adapter tensor transformation",
                ));
            }
            if fuse_qkv && let Some((layer, slot, bias)) = qkv_slot(&mapped.name) {
                let entry = &mut fusion[layer];
                if entry.weight_mask == 7 && (entry.bias_mask == 0 || entry.bias_mask == 7) {
                    let slots = if bias {
                        &mut entry.bias
                    } else {
                        &mut entry.weight
                    };
                    if slots[slot].replace(component).is_some() {
                        return Err(Error::Invalid("duplicate canonical QKV component"));
                    }
                    if slots.iter().all(Option::is_some) {
                        let mut parts = Vec::new();
                        reserve(&mut parts, 3, "fused component descriptors")?;
                        for slot in slots {
                            parts.push(slot.take().expect("three present components"));
                        }
                        let mut name = string("blk.")?;
                        name.push_str(&layer.to_string());
                        name.push_str(if bias {
                            ".attn_qkv.bias"
                        } else {
                            ".attn_qkv.weight"
                        });
                        tensors.push(make_tensor(name, "ATTN_QKV", parts, output_type, limits)?);
                    }
                    continue;
                }
            }
            if config.family == Architecture::Mamba {
                if mapped.name == "token_embd.weight" {
                    embedding = Some(tensors.len());
                } else if mapped.name == "output.weight"
                    && let Some(i) = embedding
                    && equal_embeddings(
                        checkpoint,
                        &tensors[i].parts[0],
                        &component,
                        options
                            .source_profile
                            .unwrap_or_else(SourceProfile::current),
                        limits,
                    )?
                {
                    continue;
                }
            }
            let mut parts = Vec::new();
            reserve(&mut parts, 1, "component descriptor")?;
            parts.push(component);
            tensors.push(make_tensor(
                mapped.name,
                mapped.kind,
                parts,
                output_type,
                limits,
            )?);
        }
        if tensors.len() > limits.checkpoint.max_tensors {
            return Err(Error::Limit("split tensor count"));
        }
        if let Some(builder) = hybrid {
            builder.finish(&tensors)?;
        }
        head_norms.finish()?;
        if let Some(experts) = experts {
            experts.finish()?;
        }
        if fusion
            .iter()
            .any(|v| v.weight.iter().any(Option::is_some) || v.bias.iter().any(Option::is_some))
        {
            return Err(Error::Invalid("unconsumed QKV fusion component"));
        }
        let mut names = Vec::new();
        reserve(&mut names, tensors.len(), "output-name index")?;
        for tensor in &tensors {
            names.push(tensor.name.as_str());
        }
        names.sort_unstable();
        if names.windows(2).any(|p| p[0] == p[1]) {
            return Err(Error::Invalid("duplicate canonical GGUF tensor name"));
        }
        if let Some(g) = liquid {
            lfm2::finish(&g, tensors.len())?;
        }
        if let Some(geometry) = mamba2 {
            geometry.validate(
                &tensors,
                crate::mamba::padded_vocabulary(config, limits.max_vocabulary)?,
            )?;
        }
        let mut parameters = 0u64;
        for tensor in &tensors {
            let count = tensor
                .shape
                .iter()
                .try_fold(1u64, |n, d| n.checked_mul(*d))
                .ok_or(Error::Limit("parameter product"))?;
            parameters = parameters
                .checked_add(count)
                .ok_or(Error::Limit("parameter total"))?;
        }
        Ok(Self {
            tensors,
            output_type,
            parameters,
            jais_alibi,
        })
    }
}
fn layout(checkpoint: &Checkpoint, value: &Contribution) -> Result<TypedLayout> {
    let (_, file) = checkpoint
        .file(value.file)
        .ok_or(Error::Invalid("source file index"))?;
    Ok(file
        .tensors()
        .get(value.tensor)
        .ok_or(Error::Invalid("source tensor index"))?
        .typed_layout()?)
}
fn contributions(
    checkpoint: &Checkpoint,
    family: Architecture,
    limits: &Limits,
) -> Result<Vec<Contribution>> {
    let mut all = Vec::new();
    let mut order = 0usize;
    let mut text_bytes = 0usize;
    for file_index in 0..checkpoint.file_count() {
        let (_, file) = checkpoint
            .file(file_index)
            .ok_or(Error::Invalid("checkpoint owner index"))?;
        for (tensor_index, tensor) in file.tensors().iter().enumerate() {
            let Some(name) = filter_name(
                tensor.name().as_wtf8(),
                family,
                limits.max_tensor_name_bytes,
            )?
            else {
                continue;
            };
            text_bytes = text_bytes
                .checked_add(name.len())
                .filter(|n| *n <= limits.checkpoint.max_text_bytes)
                .ok_or(Error::Limit("filtered tensor-name bytes"))?;
            if all.len() >= limits.checkpoint.max_tensors {
                return Err(Error::Limit("source contributions"));
            }
            reserve(&mut all, 1, "source contribution descriptors")?;
            all.push(Contribution {
                name,
                file: file_index,
                tensor: tensor_index,
                order,
            });
            order = order.checked_add(1).ok_or(Error::Limit("source order"))?;
        }
    }
    // Python dict overwrites the value while keeping the first key's insertion order.
    all.sort_unstable_by(|a, b| a.name.cmp(&b.name).then(a.order.cmp(&b.order)));
    let mut unique: Vec<Contribution> = Vec::new();
    reserve(&mut unique, all.len(), "unique contributions")?;
    for value in all {
        if let Some(last) = unique.last_mut().filter(|last| last.name == value.name) {
            if matches!(
                family,
                Architecture::Mamba2 | Architecture::Qwen35 | Architecture::Lfm2
            ) {
                return Err(Error::Invalid(
                    "duplicate recurrent input after name normalization",
                ));
            }
            last.file = value.file;
            last.tensor = value.tensor;
        } else {
            unique.push(value);
        }
    }
    unique.sort_unstable_by_key(|v| v.order);
    Ok(unique)
}
fn replace_bytes(input: &[u8], from: &[u8], to: &[u8]) -> Result<Vec<u8>> {
    let count = input.windows(from.len()).filter(|v| *v == from).count();
    let size = input
        .len()
        .checked_sub(count * from.len())
        .and_then(|n| n.checked_add(count.checked_mul(to.len())?))
        .ok_or(Error::Limit("renamed tensor length"))?;
    let mut output = Vec::new();
    output
        .try_reserve_exact(size)
        .map_err(|_| Error::Limit("tensor name allocation"))?;
    let mut i = 0;
    while i < input.len() {
        if input[i..].starts_with(from) {
            output.extend_from_slice(to);
            i += from.len();
        } else {
            output.push(input[i]);
            i += 1;
        }
    }
    Ok(output)
}
fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|v| v == needle)
}
fn filter_name(raw: &[u8], family: Architecture, max: usize) -> Result<Option<String>> {
    if raw.len() > max {
        return Err(Error::Limit("source tensor name"));
    }
    if family == Architecture::Qwen35
        && (raw.starts_with(b"mtp.") || raw.starts_with(b"model.mtp."))
    {
        return Ok(None);
    }
    if family == Architecture::Bert {
        return crate::bert::filter(raw, max);
    }
    if matches!(family, Architecture::Gemma | Architecture::Gemma2) && raw == b"lm_head.weight" {
        return Ok(None);
    }
    if family == Architecture::Jais && raw.ends_with(b".attn.bias") {
        return Ok(None);
    }
    // Mamba-Codestral wraps the backbone and head in "model.".
    let first = if family == Architecture::Mamba2 {
        let raw = if raw.starts_with(b"model.backbone.") || raw.starts_with(b"model.lm_head.") {
            &raw[6..]
        } else {
            raw
        };
        if let Some(root) = raw.strip_suffix(b".dt_bias") {
            let suffix = b".dt_proj.bias";
            let n = root
                .len()
                .checked_add(suffix.len())
                .filter(|&n| n <= max)
                .ok_or(Error::Limit("Mamba-2 tensor name"))?;
            let mut renamed = Vec::new();
            reserve(&mut renamed, n, "Mamba-2 tensor name")?;
            renamed.extend_from_slice(root);
            renamed.extend_from_slice(suffix);
            Cow::Owned(renamed)
        } else {
            Cow::Borrowed(raw)
        }
    // Only the frozen Llama subclass strips this wrapper, before TextModel's
    // multimodal filter. Qwen, GPT and BLOOM inherit the base name unchanged.
    } else if family.llama_style() {
        Cow::Owned(replace_bytes(raw, b"text_model.", b"")?)
    } else {
        Cow::Borrowed(raw)
    };
    let check = first.strip_prefix(b"model.").unwrap_or(&first);
    if [
        b"mlp".as_slice(),
        b"vit.",
        b"vpm.",
        b"siglip2.",
        b"conformer.",
        b"connector.",
        b"merger.",
        b"resampler.",
        b"sound_encoder.",
        b"sound_projection.",
        b"speech_embeddings.",
    ]
    .iter()
    .any(|prefix| check.starts_with(prefix))
        || [
            b"visual.".as_slice(),
            b"vision.",
            b"audio.",
            b"talker.",
            b"vision_",
            b"audio_",
            b"token2wav.",
            b"code2wav.",
            b"projector.",
            b"pre_mm_projector_norm",
            b"image_newline",
            b"view_seperator",
            b"patch_embed",
            b"patch_embedding",
            b"patch_merger.",
            b"patch_merge_mlp.",
        ]
        .iter()
        .any(|part| contains(check, part))
    {
        return Ok(None);
    }
    // ModelBase tests this suffix before it removes the language_model wrapper.
    let second = if first.ends_with(b"e_score_correction_bias") {
        Cow::Owned(replace_bytes(
            &first,
            b"e_score_correction_bias",
            b"e_score_correction.bias",
        )?)
    } else {
        first
    };
    let third = replace_bytes(&second, b"language_model.", b"")?;
    Ok(Some(String::from_utf8(third).map_err(|_| {
        Error::Invalid("admitted tensor name is not Unicode scalar text")
    })?))
}
struct Mapped {
    name: String,
    kind: &'static str,
}
fn map_name(name: &str, layers: usize, table: &'static [TensorName]) -> Result<Option<Mapped>> {
    for suffix in ["", ".weight", ".bias"] {
        let Some(base) = (if suffix.is_empty() {
            Some(name)
        } else {
            name.strip_suffix(suffix)
        }) else {
            continue;
        };
        // The original map is assigned in declaration order; a later alias wins.
        for entry in table.iter().rev() {
            let number = if entry.block {
                if layers == 0 {
                    continue;
                }
                if let Some((before, after)) = entry.key.split_once("{bid}") {
                    let Some(value) = base
                        .strip_prefix(before)
                        .and_then(|s| s.strip_suffix(after))
                    else {
                        continue;
                    };
                    if value.is_empty()
                        || !value.bytes().all(|b| b.is_ascii_digit())
                        || (value.len() > 1 && value.starts_with('0'))
                    {
                        continue;
                    }
                    let Ok(number) = value.parse::<usize>() else {
                        continue;
                    };
                    if number >= layers {
                        continue;
                    }
                    Some(number)
                } else if base == entry.key {
                    Some(layers - 1)
                } else {
                    continue;
                }
            } else if base == entry.key {
                None
            } else {
                continue;
            };
            let mut result = if let Some((before, after)) = entry.canonical.split_once("{bid}") {
                let mut result = string(before)?;
                result.push_str(&number.expect("block mapping").to_string());
                result.push_str(after);
                result
            } else {
                string(entry.canonical)?
            };
            result.push_str(suffix);
            return Ok(Some(Mapped {
                name: result,
                kind: entry.kind,
            }));
        }
    }
    Ok(None)
}
fn qkv_slot(name: &str) -> Option<(usize, usize, bool)> {
    let rest = name.strip_prefix("blk.")?;
    let (index, rest) = rest.split_once('.')?;
    let index = index.parse().ok()?;
    let (projection, suffix) = rest.rsplit_once('.')?;
    let slot = match projection {
        "attn_q" => 0,
        "attn_k" => 1,
        "attn_v" => 2,
        _ => return None,
    };
    let bias = match suffix {
        "weight" => false,
        "bias" => true,
        _ => return None,
    };
    Some((index, slot, bias))
}
#[derive(Default)]
struct Fusion {
    weight_mask: u8,
    bias_mask: u8,
    weight: [Option<Component>; 3],
    bias: [Option<Component>; 3],
}
fn make_tensor(
    name: String,
    kind: &str,
    parts: Vec<Component>,
    output: OutputType,
    limits: &Limits,
) -> Result<Tensor> {
    let first = parts.first().ok_or(Error::Invalid("empty tensor plan"))?;
    let mut shape = Vec::new();
    reserve(&mut shape, first.shape.len(), "output shape")?;
    shape.extend_from_slice(&first.shape);
    if parts.len() > 1 {
        if shape.is_empty() {
            return Err(Error::Invalid("cannot concatenate scalar QKV"));
        }
        for part in &parts[1..] {
            if part.shape.len() != shape.len() || part.shape[1..] != shape[1..] {
                return Err(Error::Invalid(
                    "QKV shapes differ outside concatenation axis",
                ));
            }
            shape[0] = shape[0]
                .checked_add(part.shape[0])
                .ok_or(Error::Limit("fused dimension"))?;
        }
    }
    let work = if parts.iter().all(|p| p.source == SourceType::F16) {
        WorkingType::F16
    } else {
        WorkingType::F32
    };
    let count = shape
        .iter()
        .try_fold(1u64, |n, d| n.checked_mul(*d))
        .ok_or(Error::Limit("output element count"))?;
    let input_len = usize::try_from(count)
        .ok()
        .and_then(|n| n.checked_mul(work.bytes()))
        .ok_or(Error::Limit("working byte size"))?;
    let mut dtype = match output {
        OutputType::F32 => DType::F32,
        OutputType::F16 => DType::F16,
        OutputType::Bf16 => DType::BF16,
        OutputType::Q8_0 => DType::Q8_0,
        OutputType::Tq1_0 => DType::TQ1_0,
        OutputType::Tq2_0 => DType::TQ2_0,
        OutputType::Auto => return Err(Error::Invalid("unresolved output type")),
    };
    if shape.len() <= 1
        || name.ends_with("_norm.weight")
        || !name.ends_with(".weight")
        || matches!(
            kind,
            "FFN_GATE_INP"
                | "FFN_GATE_INP_SHEXP"
                | "POS_EMBD"
                | "TOKEN_TYPES"
                | "SSM_CONV1D"
                | "SHORTCONV_CONV"
        )
    {
        dtype = DType::F32;
    } else if matches!(dtype, DType::TQ1_0 | DType::TQ2_0)
        && matches!(kind, "TOKEN_EMBD" | "OUTPUT")
    {
        dtype = DType::F16;
    }
    let width = usize::try_from(shape.last().copied().unwrap_or(1))
        .map_err(|_| Error::Limit("row width"))?;
    let encoded_bytes = match codec::encoded_len(work, input_len, width, dtype) {
        Ok(n) => n,
        Err(codec::CodecError::RowWidth { .. }) => {
            dtype = DType::F16;
            codec::encoded_len(work, input_len, width, dtype)?
        }
        Err(e) => return Err(e.into()),
    };
    if encoded_bytes as u64 > limits.max_output_bytes {
        return Err(Error::Limit("tensor output bytes"));
    }
    Ok(Tensor {
        name,
        shape,
        dtype,
        encoded_bytes,
        work,
        parts,
    })
}
struct WorkBudget {
    allocated: usize,
    max: usize,
}
impl WorkBudget {
    fn buffer(&mut self, length: usize) -> Result<Vec<u8>> {
        self.allocated
            .checked_add(length)
            .filter(|n| *n <= self.max)
            .ok_or(Error::Limit("per-output tensor working allocations"))?;
        let mut data = Vec::new();
        data.try_reserve_exact(length)
            .map_err(|_| Error::Limit("tensor working allocation"))?;
        self.allocated = self
            .allocated
            .checked_add(data.capacity())
            .filter(|n| *n <= self.max)
            .ok_or(Error::Limit("actual tensor working allocation capacity"))?;
        data.resize(length, 0);
        Ok(data)
    }
}
/// Mamba exports sometimes repeat the embedding matrix under lm_head.
/// Match tensor *values*, not hints or raw storage: +/-zero compare equal,
/// NaNs never compare equal, and F16 and F32 can encode the same matrix.
/// Keep scratch independent of the vocabulary and within the caller's cap.
fn equal_embeddings(
    checkpoint: &Checkpoint,
    a: &Component,
    b: &Component,
    profile: SourceProfile,
    limits: &Limits,
) -> Result<bool> {
    if a.shape != b.shape || a.shape.len() != 2 {
        return Ok(false);
    }
    let mut budget = WorkBudget {
        allocated: 0,
        max: limits.max_working_bytes,
    };
    let mut left = checkpoint
        .file(a.file)
        .ok_or(Error::Invalid("embedding owner"))?
        .1
        .reader(a.tensor)?;
    let mut right = checkpoint
        .file(b.file)
        .ok_or(Error::Invalid("output owner"))?
        .1
        .reader(b.tensor)?;
    let mut remaining = usize::try_from(
        a.shape[0]
            .checked_mul(a.shape[1])
            .ok_or(Error::Limit("Mamba comparison size"))?,
    )
    .map_err(|_| Error::Limit("Mamba comparison size"))?;
    let la = a.source.bits() as usize / 8;
    let lb = b.source.bits() as usize / 8;
    if la == 0
        || lb == 0
        || remaining.checked_mul(la) != Some(a.stored_bytes)
        || remaining.checked_mul(lb) != Some(b.stored_bytes)
        || left.len() != a.stored_bytes as u64
        || right.len() != b.stored_bytes as u64
    {
        return Err(Error::Invalid("Mamba embedding storage"));
    }
    let max_size = la.max(lb);
    let block = (limits.max_working_bytes / (max_size + 8))
        .min(16384)
        .min(remaining);
    if block == 0 {
        return Err(Error::Limit("Mamba embedding comparison"));
    }
    let mut raw = budget.buffer(block * max_size)?;
    let mut x = budget.buffer(block * 4)?;
    let mut y = budget.buffer(block * 4)?;
    while remaining > 0 {
        let n = block.min(remaining);
        left.read_exact(&mut raw[..n * la])?;
        codec::prepare_into_with_profile(a.source, &raw[..n * la], true, profile, &mut x[..n * 4])?;
        right.read_exact(&mut raw[..n * lb])?;
        codec::prepare_into_with_profile(b.source, &raw[..n * lb], true, profile, &mut y[..n * 4])?;
        if x[..n * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .zip(y[..n * 4].as_chunks::<4>().0)
            .any(|(l, r)| f32::from_le_bytes(*l) != f32::from_le_bytes(*r))
        {
            return Ok(false);
        }
        remaining -= n;
    }
    Ok(true)
}

impl Tensor {
    pub fn encode(
        &self,
        checkpoint: &Checkpoint,
        profile: SourceProfile,
        limits: &Limits,
    ) -> Result<Vec<u8>> {
        let mut budget = WorkBudget {
            allocated: 0,
            max: limits.max_working_bytes,
        };
        let count = self
            .shape
            .iter()
            .try_fold(1u64, |n, d| n.checked_mul(*d))
            .ok_or(Error::Limit("tensor elements"))?;
        let bytes = usize::try_from(count)
            .ok()
            .and_then(|n| n.checked_mul(self.work.bytes()))
            .ok_or(Error::Limit("working bytes"))?;
        let mut joined = budget.buffer(bytes)?;
        let mut cursor = 0;
        for part in &self.parts {
            let (_, file) = checkpoint
                .file(part.file)
                .ok_or(Error::Invalid("file owner"))?;
            let mut reader = file.reader(part.tensor)?;
            if reader.len() != part.stored_bytes as u64 {
                return Err(Error::Invalid("typed source range changed"));
            }
            let mut raw = budget.buffer(part.input_bytes)?;
            if let Some(stripe) = part.stripe {
                stripe.read(&mut reader, &mut raw)?;
            } else {
                reader.read_exact(&mut raw)?;
            }
            let (kind, prepared_bytes) = codec::prepared_len(part.source, raw.len(), false)?;
            let mut prepared = budget.buffer(prepared_bytes)?;
            codec::prepare_into_with_profile(part.source, &raw, false, profile, &mut prepared)?;
            drop(raw);
            if self.name.ends_with(".ssm_a") {
                crate::decay::apply(&mut prepared, kind)?;
            }
            if let Some(scale) = part.scale {
                crate::code::scale(&mut prepared, kind, scale)?;
            }
            if part.shift_norm {
                crate::gemma::shift_norm(&mut prepared, kind)?;
            }
            if !part.transform.is_identity() {
                let mut transformed = budget.buffer(prepared.len())?;
                part.transform
                    .apply(&prepared, &mut transformed, kind.bytes())?;
                prepared = transformed;
            }
            if let Some(heads) = part.heads {
                let rows =
                    usize::try_from(part.shape[0]).map_err(|_| Error::Limit("permutation rows"))?;
                let mut permuted = budget.buffer(prepared.len())?;
                if let Some(row_bytes) = prepared.len().checked_div(rows) {
                    let width = rows / heads;
                    for head in 0..heads {
                        for j in 0..width / 2 {
                            for half in 0..2 {
                                let from = (head * width + half * (width / 2) + j) * row_bytes;
                                let to = (head * width + 2 * j + half) * row_bytes;
                                permuted[to..to + row_bytes]
                                    .copy_from_slice(&prepared[from..from + row_bytes]);
                            }
                        }
                    }
                }
                prepared = permuted;
            }
            let remaining = &mut joined[cursor..];
            if kind == self.work {
                remaining[..prepared.len()].copy_from_slice(&prepared);
                cursor += prepared.len();
            } else {
                let (_, promoted_len) = codec::prepared_len(SourceType::F16, prepared.len(), true)?;
                codec::prepare_into_with_profile(
                    SourceType::F16,
                    &prepared,
                    true,
                    profile,
                    &mut remaining[..promoted_len],
                )?;
                cursor += promoted_len;
            }
        }
        if cursor != joined.len() {
            return Err(Error::Invalid("planned concatenation length"));
        }
        let mut encoded = budget.buffer(self.encoded_bytes)?;
        let width = usize::try_from(self.shape.last().copied().unwrap_or(1))
            .map_err(|_| Error::Limit("row width"))?;
        codec::encode_into_with_profile(
            self.work,
            &joined,
            width,
            self.dtype,
            profile,
            &mut encoded,
        )?;
        Ok(encoded)
    }
}

#[cfg(test)]
mod bloom_alias_reference {
    use super::*;
    #[test]
    fn frozen_bloom_alias_lookup() {
        let raw = llama_checkpoint::json::parse(
            include_bytes!("../tests/fixtures/bloom-conversion/aliases.json"),
            llama_checkpoint::Limits::default(),
        )
        .unwrap();
        let object = raw.as_object().unwrap();
        let cases = object.get("cases").unwrap().as_array().unwrap();
        assert_eq!(cases.len(), 576);
        for case in cases {
            let row = case.as_object().unwrap();
            let name = row
                .get("name")
                .unwrap()
                .as_text()
                .unwrap()
                .as_str()
                .unwrap();
            let expected = row.get("result").unwrap();
            let result = map_name(name, 2, crate::bloom_tables::BLOOM_TENSOR_NAMES).unwrap();
            let expected = if matches!(expected, llama_checkpoint::Value::Null) {
                None
            } else {
                Some(expected.as_text().unwrap().as_str().unwrap())
            };
            assert_eq!(result.as_ref().map(|v| v.name.as_str()), expected, "{name}");
        }
    }
}

#[cfg(test)]
mod family_filter_reference {
    use super::*;
    use crate::util::{integer, object, text};
    use llama_checkpoint::Value as Json;

    #[test]
    fn native_bloom_related_family_filters() {
        let root = llama_checkpoint::json::parse(
            include_bytes!("../tests/fixtures/bloom-conversion/filter-reference.json"),
            llama_checkpoint::Limits::default(),
        )
        .unwrap();
        let root = object(&root).unwrap();
        let host = if cfg!(windows) { "windows" } else { "linux" };
        let profile = object(root.get("profiles").unwrap())
            .unwrap()
            .get(host)
            .unwrap();
        let families = profile.as_array().unwrap();
        assert_eq!(families.len(), 6);
        let mut decisions = 0;
        for family in families {
            let family = object(family).unwrap();
            let name = text(family.get("family").unwrap()).unwrap();
            let kind = match name {
                "llama" => Architecture::Llama,
                "qwen2" => Architecture::Qwen2,
                "qwen3" => Architecture::Qwen3,
                "gpt2" => Architecture::Gpt2,
                "gptneox" => Architecture::GptNeoX,
                "bloom" => Architecture::Bloom,
                _ => panic!("unrecognized native family {name}"),
            };
            for case in family.get("cases").unwrap().as_array().unwrap() {
                let case = object(case).unwrap();
                let input = text(case.get("name").unwrap()).unwrap();
                let expected = case.get("result").unwrap();
                let expected = match expected {
                    Json::Null => None,
                    value => Some(text(value).unwrap()),
                };
                assert_eq!(
                    filter_name(
                        input.as_bytes(),
                        kind,
                        Limits::default().max_tensor_name_bytes
                    )
                    .unwrap()
                    .as_deref(),
                    expected,
                    "{name}: {input:?}"
                );
                decisions += 1;
            }
        }
        assert_eq!(
            decisions,
            integer(root.get("decisions_per_host").unwrap()).unwrap()
        );
        assert!(decisions > 1000);
    }
}
