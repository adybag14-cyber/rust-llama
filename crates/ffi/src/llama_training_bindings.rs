//! Retained model-arena identities for the frozen dense Llama training graph.
//!
//! Binding order is the arena's actual descriptor order. Role lookup uses a
//! name multimap, so distinct descriptors with equal names remain distinct.
//! Filter order follows llama_context::opt_init and the literal llama_layer
//! field order, which differs from both GGUF order and tensor creation order.

use crate::ggml_memory;
use crate::user_model::UserModel;
use crate::{GgmlTensor, Result, reference};
use llama_gguf::Value;
use llama_model_runtime::training::{
    LlamaTrainingLayer, LlamaTrainingWeights, TrainingProjection, TrainingWeightBinding,
};
use llama_tensor::DType;
use std::collections::{BTreeMap, BTreeSet};

pub(crate) struct LlamaTrainingBindings {
    pub(crate) pointers: Vec<*mut GgmlTensor>,
    pub(crate) bindings: Vec<TrainingWeightBinding>,
    pub(crate) weights: LlamaTrainingWeights,
    pub(crate) filter_order: Vec<usize>,
    pub(crate) folded_weights: bool,
    pub(crate) precision_policy: bool,
    pub(crate) fused_qkv: bool,
    pub(crate) mixture_of_experts: bool,
}

type Names<'a> = BTreeMap<&'a str, Vec<usize>>;

fn reserve<T>(values: &mut Vec<T>, count: usize) -> Result<()> {
    values
        .try_reserve_exact(count)
        .map_err(|_| "Llama training binding allocation failed".into())
}

fn optional(names: &Names<'_>, name: &str) -> Result<Option<usize>> {
    match names.get(name).map(Vec::as_slice) {
        None => Ok(None),
        Some([index]) => Ok(Some(*index)),
        Some(_) => Err(format!("ambiguous loaded Llama tensor role: {name}")),
    }
}

fn required(names: &Names<'_>, name: &str) -> Result<usize> {
    optional(names, name)?.ok_or_else(|| format!("missing loaded Llama tensor role: {name}"))
}

#[derive(Clone, Copy)]
struct ProjectionRoles {
    graph: TrainingProjection,
    input_scale: Option<usize>,
}

fn projection(names: &Names<'_>, stem: &str) -> Result<ProjectionRoles> {
    Ok(ProjectionRoles {
        graph: TrainingProjection {
            weight: required(names, &format!("{stem}.weight"))?,
            bias: optional(names, &format!("{stem}.bias"))?,
            scale: optional(names, &format!("{stem}.scale"))?,
        },
        input_scale: optional(names, &format!("{stem}.input_scale"))?,
    })
}

fn uint(metadata: &BTreeMap<String, Value>, key: &str, default: Option<u32>) -> Result<u32> {
    match metadata.get(key) {
        Some(Value::U32(value)) => Ok(*value),
        Some(_) => Err(format!(
            "Llama training metadata requires GGUF UINT32: {key}"
        )),
        None => default.ok_or_else(|| format!("missing Llama training metadata: {key}")),
    }
}

fn folded_weights(metadata: &BTreeMap<String, Value>) -> Result<bool> {
    // Stray weight_names/block_size metadata has no effect without version.
    // tied_output is read separately and requires version 2 in the source.
    let tied = match metadata.get("prism.hadamard.tied_output") {
        None => false,
        Some(Value::Bool(value)) => *value,
        Some(_) => return Err("prism.hadamard.tied_output requires GGUF BOOL".into()),
    };
    match metadata.get("prism.hadamard.version") {
        None if !tied => Ok(false),
        None => Err("prism.hadamard.tied_output requires version 2".into()),
        Some(Value::U32(version)) if matches!(*version, 1 | 2) => {
            if (*version == 2) != tied {
                return Err("PRISM Hadamard version/tied_output mismatch".into());
            }
            Ok(true)
        }
        Some(Value::U32(_)) => Err("unsupported prism.hadamard.version".into()),
        Some(_) => Err("prism.hadamard.version requires GGUF UINT32".into()),
    }
}

fn precision_policy(metadata: &BTreeMap<String, Value>, loaded_names: &Names<'_>) -> Result<bool> {
    // llama_prec_policy::load returns immediately when name is absent. A false
    // prec_a4 entry only activates a policy if its name resolves to a descriptor.
    let Some(value) = metadata.get("general.tensor_extra.name") else {
        return Ok(false);
    };
    let Value::Array {
        element_type: 8,
        values: names,
    } = value
    else {
        return Err("general.tensor_extra.name requires a GGUF STRING array".into());
    };
    let Some(Value::Array {
        element_type: 7,
        values,
    }) = metadata.get("general.tensor_extra.prec_a4")
    else {
        return Err("general.tensor_extra.prec_a4 requires a GGUF BOOL array".into());
    };
    if names.len() != values.len() {
        return Err("general.tensor_extra.prec_a4 tensor/value length mismatch".into());
    }
    let mut active = false;
    for (name, value) in names.iter().zip(values) {
        let name = name
            .as_bytes()
            .ok_or("general.tensor_extra.name contains a non-string")?;
        let Value::Bool(allow_a4) = value else {
            return Err("general.tensor_extra.prec_a4 contains a non-boolean".into());
        };
        if !*allow_a4
            && std::str::from_utf8(name)
                .ok()
                .is_some_and(|name| loaded_names.contains_key(name))
        {
            active = true;
        }
    }
    Ok(active)
}

impl LlamaTrainingBindings {
    /// Bind actual arena descriptors without changing flags or reading weights.
    ///
    /// # Safety
    /// The arena and its descriptors remain live for every use of this object.
    /// No foreign descriptor or payload writer may overlap this operation.
    pub(crate) unsafe fn new(arena: &UserModel, layers: usize) -> Result<Self> {
        let metadata = arena.metadata();
        if metadata.get("general.architecture").and_then(Value::as_str) != Some("llama") {
            return Err("training bindings require the frozen Llama architecture".into());
        }
        if layers == 0
            || layers > 512
            || uint(metadata, "llama.block_count", None)? as usize != layers
        {
            return Err("Llama training layer count does not match the loaded model".into());
        }

        let slots = arena.tensor_pointers();
        let mut pointers = Vec::new();
        let mut bindings = Vec::new();
        reserve(&mut pointers, slots.len())?;
        reserve(&mut bindings, slots.len())?;
        let mut addresses = BTreeSet::new();
        for pointer in slots {
            if !addresses.insert(pointer as usize) {
                return Err("model arena repeats a descriptor slot".into());
            }
            // SAFETY: the caller guarantees the arena's immutable descriptors.
            let tensor = unsafe { reference(pointer)? };
            let name = String::from_utf8(crate::ggml_ops::name(tensor)?)
                .map_err(|_| "loaded Llama tensor name is not UTF-8")?;
            bindings.push(TrainingWeightBinding {
                arena_index: pointers.len(),
                name,
                desc: ggml_memory::descriptor(tensor)?,
            });
            pointers.push(pointer);
        }
        let mut names: Names<'_> = BTreeMap::new();
        for binding in &bindings {
            names
                .entry(&binding.name)
                .or_default()
                .push(binding.arena_index);
        }

        let folded_weights = folded_weights(metadata)?;
        let precision_policy = precision_policy(metadata, &names)?;
        let mixture_of_experts = uint(metadata, "llama.expert_count", Some(0))? != 0;
        let fused_qkv = (0..layers)
            .any(|layer| names.contains_key(format!("blk.{layer}.attn_qkv.weight").as_str()));
        // These source branches cannot be represented by dense split-QKV roles.
        // Fail before producing any misleading role indices or invoking filters.
        if mixture_of_experts || fused_qkv {
            return Err("Llama training bindings do not yet support MoE or fused QKV roles".into());
        }

        let tokens = names
            .get("token_embd.weight")
            .ok_or("missing loaded token embedding")?;
        let separate_output = optional(&names, "output.weight")?;
        let (token_embedding, output) = match (tokens.as_slice(), separate_output) {
            ([token], Some(output)) => (*token, output),
            // File-backed TENSOR_DUPLICATED reuses a descriptor in the same CPU
            // buffer-type context. The output filter still calls this role.
            ([token], None) => (*token, *token),
            // Preserve a genuinely separate output descriptor if the arena was
            // created with distinct input/output buffer-type contexts.
            ([token, output], None) => (*token, *output),
            _ => return Err("ambiguous tied Llama output descriptor identity".into()),
        };
        let output_norm = required(&names, "output_norm.weight")?;
        let output_scale = optional(&names, "output.scale")?;
        let output_input_scale = optional(&names, "output.input_scale")?;
        let rope_slots = names
            .get("rope_freqs.weight")
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        if !rope_slots.is_empty() && rope_slots.len() != 1 && rope_slots.len() != layers {
            return Err("Llama RoPE descriptor count cannot be assigned to its layers".into());
        }

        let mut loaded = BTreeSet::new();
        loaded.extend(tokens.iter().copied());
        loaded.extend([output_norm, output]);
        loaded.extend(output_scale);
        loaded.extend(output_input_scale);
        let mut layer_weights = Vec::new();
        reserve(&mut layer_weights, layers)?;
        let mut filter_order = Vec::new();
        reserve(&mut filter_order, layers * 31 + 2)?;
        // All other globals in opt_init are null for llama_model_llama. Its
        // token-embedding call is commented out; output/input scales are absent.
        filter_order.extend([output_norm, output]);
        for layer in 0..layers {
            let name = |role: &str| format!("blk.{layer}.{role}");
            let attention_norm = required(&names, &name("attn_norm.weight"))?;
            let query = projection(&names, &name("attn_q"))?;
            let key = projection(&names, &name("attn_k"))?;
            let value = projection(&names, &name("attn_v"))?;
            let attention_output = projection(&names, &name("attn_output"))?;
            let feed_forward_norm = required(&names, &name("ffn_norm.weight"))?;
            let gate = projection(&names, &name("ffn_gate"))?;
            let up = projection(&names, &name("ffn_up"))?;
            let down = projection(&names, &name("ffn_down"))?;
            let rope_factors = match rope_slots {
                [] => None,
                [shared] => Some(*shared),
                per_layer => Some(per_layer[layer]),
            };
            let begin = filter_order.len();
            filter_order.extend([
                attention_norm,
                query.graph.weight,
                key.graph.weight,
                value.graph.weight,
                attention_output.graph.weight,
            ]);
            filter_order.extend(
                [
                    query.graph.bias,
                    key.graph.bias,
                    value.graph.bias,
                    attention_output.graph.bias,
                ]
                .into_iter()
                .flatten(),
            );
            filter_order.extend([
                feed_forward_norm,
                gate.graph.weight,
                down.graph.weight,
                up.graph.weight,
            ]);
            filter_order.extend(
                [
                    gate.graph.bias,
                    down.graph.bias,
                    up.graph.bias,
                    rope_factors,
                ]
                .into_iter()
                .flatten(),
            );
            // llama_layer field order is gate/up/down here, unlike the earlier
            // gate/down/up weights and biases and unlike scale creation order.
            for projected in [query, key, value, attention_output, gate, up, down] {
                filter_order.extend(projected.graph.scale);
            }
            for projected in [query, key, value, attention_output, gate, up, down] {
                filter_order.extend(projected.input_scale);
            }
            loaded.extend(filter_order[begin..].iter().copied());
            layer_weights.push(LlamaTrainingLayer {
                attention_norm,
                query: query.graph,
                key: key.graph,
                value: value.graph,
                attention_output: attention_output.graph,
                feed_forward_norm,
                gate: gate.graph,
                up: up.graph,
                down: down.graph,
                rope_factors,
            });
        }
        if let Some(binding) = bindings
            .iter()
            .find(|binding| !loaded.contains(&binding.arena_index))
        {
            return Err(format!(
                "tensor has no loaded dense Llama source role: {}",
                binding.name
            ));
        }
        drop(names);
        Ok(Self {
            pointers,
            bindings,
            weights: LlamaTrainingWeights {
                token_embedding,
                output_norm,
                output: TrainingProjection {
                    weight: output,
                    bias: None,
                    scale: output_scale,
                },
                layers: layer_weights,
            },
            filter_order,
            folded_weights,
            precision_policy,
            fused_qkv,
            mixture_of_experts,
        })
    }

    /// Read each layer's current factors through its retained source descriptor.
    /// A shared descriptor is read for each source role, without caching a copy
    /// across API calls or merging distinct equal-name descriptors.
    ///
    /// # Safety
    /// The arena still owns every descriptor and payload; reads exclude foreign
    /// writers. The caller must hold the arena alive throughout later use.
    pub(crate) unsafe fn rope_factors(&self) -> Result<Vec<Option<Vec<f32>>>> {
        let mut result = Vec::new();
        reserve(&mut result, self.weights.layers.len())?;
        for layer in &self.weights.layers {
            let Some(index) = layer.rope_factors else {
                result.push(None);
                continue;
            };
            let pointer = *self.pointers.get(index).ok_or("invalid RoPE arena index")?;
            let binding = self.bindings.get(index).ok_or("missing RoPE binding")?;
            let tensor = unsafe { reference(pointer)? };
            let desc = ggml_memory::descriptor(tensor)?;
            if desc != binding.desc
                || crate::ggml_ops::name(tensor)?.as_slice() != binding.name.as_bytes()
            {
                return Err(
                    "retained RoPE descriptor changed after training initialization".into(),
                );
            }
            if desc.dtype != DType::F32
                || !desc.is_contiguous()
                || desc.ne[0] == 0
                || desc.ne[1..] != [1, 1, 1]
            {
                return Err("training RoPE factors require a contiguous F32 vector".into());
            }
            let mut bytes =
                ggml_memory::zeros(desc.byte_span().map_err(|error| error.to_string())?)?;
            unsafe { ggml_memory::read(tensor, 0, &mut bytes)? };
            let mut values = Vec::new();
            reserve(&mut values, desc.ne[0])?;
            for word in bytes.as_chunks::<4>().0 {
                values.push(f32::from_ne_bytes([word[0], word[1], word[2], word[3]]));
            }
            result.push(Some(values));
        }
        Ok(result)
    }
}
