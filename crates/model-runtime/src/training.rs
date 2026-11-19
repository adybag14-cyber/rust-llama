//! Metadata-only dense Llama training graphs from the frozen native builder.
//!
//! Values bind real model-arena descriptors and real batch/cache inputs. This
//! module never evaluates a tensor or constructs a replacement weight payload.
//! Ordered roots and explicit storage aliases preserve the partial-batch cache
//! writes while keeping attention's cache reads detached from current K/V.
use crate::{Error, LlamaConfig, Result};
use llama_tensor::{DType, GluOp, Op, RopeExtMode, RopeExtOptions, TensorDesc};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrainingValueId(usize);
impl TrainingValueId {
    pub fn index(self) -> usize {
        self.0
    }
}

/// The index is the original ordered model-arena slot, including duplicate names.
#[derive(Clone, Debug)]
pub struct TrainingWeightBinding {
    pub arena_index: usize,
    pub name: String,
    pub desc: TensorDesc,
}

#[derive(Clone, Copy, Debug)]
pub struct TrainingProjection {
    pub weight: usize,
    pub bias: Option<usize>,
    pub scale: Option<usize>,
}

/// Explicit roles avoid resolving tied output or repeated rope tensors by name.
#[derive(Clone, Copy, Debug)]
pub struct LlamaTrainingLayer {
    pub attention_norm: usize,
    pub query: TrainingProjection,
    pub key: TrainingProjection,
    pub value: TrainingProjection,
    pub attention_output: TrainingProjection,
    pub feed_forward_norm: usize,
    pub gate: TrainingProjection,
    pub up: TrainingProjection,
    pub down: TrainingProjection,
    pub rope_factors: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct LlamaTrainingWeights {
    pub token_embedding: usize,
    pub output_norm: usize,
    pub output: TrainingProjection,
    pub layers: Vec<LlamaTrainingLayer>,
}

#[derive(Clone, Copy, Debug)]
pub struct TrainingCacheDescriptors {
    pub keys: TensorDesc,
    pub values: TensorDesc,
}

/// All sizes describe the actual native context/microbatch, after context padding.
#[derive(Clone, Copy, Debug)]
pub struct LlamaTrainingBatch {
    pub context: usize,
    pub tokens: usize,
    pub outputs: usize,
    pub position: usize,
    pub full_training: bool,
    pub cache_capacity: usize,
    pub cache_rows: usize,
    pub value_cache_transposed: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct TrainingLimits {
    pub max_values: usize,
    pub max_storage_bytes: usize,
}

/// Source branches the caller must derive from the real model and context.
/// There is deliberately no default: omitting a modifier is not an admission
/// check. Clamp flags mean the source's positive/epsilon threshold is active.
#[derive(Clone, Copy, Debug)]
pub struct LlamaTrainingFeatures {
    pub non_causal_attention: bool,
    pub use_kq_norm: bool,
    pub qkv_clamp: bool,
    pub swiglu_clamp: bool,
    pub attention_soft_cap: bool,
    pub alibi: bool,
    pub embedding_scale: bool,
    pub adapters: bool,
    pub control_vectors: bool,
    pub folded_weights: bool,
    pub precision_policy: bool,
    pub cache_rotations: bool,
    pub sliding_window: bool,
    pub flash_attention: bool,
    pub fused_kv_rows: bool,
    pub embedding_outputs: bool,
    pub backend_sampling: bool,
    pub layer_input_outputs: bool,
    pub fused_qkv: bool,
    pub mixture_of_experts: bool,
}
impl LlamaTrainingFeatures {
    pub fn validate(&self) -> Result<()> {
        for (enabled, name) in [
            (self.non_causal_attention, "noncausal attention"),
            (self.use_kq_norm, "Q/K RMS normalization"),
            (self.qkv_clamp, "Q/K/V clamping"),
            (self.swiglu_clamp, "SwiGLU clamping"),
            (self.attention_soft_cap, "attention soft capping"),
            (self.alibi, "ALiBi bias"),
            (self.embedding_scale, "input embedding scaling"),
            (self.adapters, "active LoRA adapters"),
            (self.control_vectors, "active control vectors"),
            (self.folded_weights, "Hadamard-folded weights"),
            (self.precision_policy, "custom matrix precision policy"),
            (self.cache_rotations, "Hadamard cache rotations"),
            (self.sliding_window, "sliding-window attention"),
            (self.flash_attention, "flash attention"),
            (self.fused_kv_rows, "fused physical KV row lists"),
            (self.embedding_outputs, "embedding/pooling graph outputs"),
            (self.backend_sampling, "backend sampling graphs"),
            (self.layer_input_outputs, "layer-input graph outputs"),
            (self.fused_qkv, "fused Q/K/V projection"),
            (self.mixture_of_experts, "mixture-of-experts feed-forward"),
        ] {
            if enabled {
                return Err(Error::Unsupported(format!("dense Llama training {name}")));
            }
        }
        Ok(())
    }
}
impl Default for TrainingLimits {
    fn default() -> Self {
        Self {
            max_values: 65_536,
            max_storage_bytes: 2 * 1024 * 1024 * 1024,
        }
    }
}

#[derive(Clone, Debug)]
pub enum TrainingInput {
    Weight { arena_index: usize, name: String },
    Tokens,
    Positions,
    OutputIds,
    AttentionMask,
    KeyIndices,
    ValueIndices,
    CacheKeys { layer: usize },
    CacheValues { layer: usize },
}

#[derive(Clone, Debug)]
pub enum TrainingValueKind {
    Input(TrainingInput),
    Compute {
        op: Op,
        sources: Vec<TrainingValueId>,
    },
}

#[derive(Clone, Copy, Debug)]
pub enum TrainingStorage {
    Fresh,
    /// Canonical backing value and byte offset, independent of operation edges.
    View {
        source: TrainingValueId,
        byte_offset: usize,
    },
}

#[derive(Clone, Debug)]
pub struct TrainingValue {
    pub desc: TensorDesc,
    pub value: TrainingValueKind,
    pub storage: TrainingStorage,
    pub copy_destination: Option<TrainingValueId>,
    pub name: Option<String>,
    pub input_flag: bool,
    pub matmul_acc_precision: Option<i32>,
}

#[derive(Clone, Debug)]
pub struct TrainingPlan {
    pub values: Vec<TrainingValue>,
    pub expand: Vec<TrainingValueId>,
    /// Apply each root after this many values have been constructed, before
    /// constructing the next value. Native graph visits assign default names
    /// that later view/reshape/CONT constructors can observe.
    pub expansion_events: Vec<TrainingExpansion>,
    pub tokens: TrainingValueId,
    pub logits: TrainingValueId,
    pub cache_writes: Vec<TrainingValueId>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrainingExpansion {
    pub root: TrainingValueId,
    pub after_values: usize,
}

fn invalid(message: impl Into<String>) -> Error {
    Error::InvalidConfig(message.into())
}
fn checked<T>(value: llama_tensor::Result<T>) -> Result<T> {
    value.map_err(|error| Error::Shape(error.to_string()))
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| invalid("training tensor size overflow"))
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .ok_or_else(|| invalid("training tensor size overflow"))
}
fn contiguous(dtype: DType, shape: [usize; 4]) -> Result<TensorDesc> {
    checked(TensorDesc::contiguous(dtype, shape))
}

struct Builder<'a> {
    bindings: &'a [TrainingWeightBinding],
    weight_values: Vec<Option<TrainingValueId>>,
    values: Vec<TrainingValue>,
    expand: Vec<TrainingValueId>,
    expansion_events: Vec<TrainingExpansion>,
    writes: Vec<TrainingValueId>,
    limits: TrainingLimits,
    storage_bytes: usize,
}
impl<'a> Builder<'a> {
    fn new(bindings: &'a [TrainingWeightBinding], limits: TrainingLimits) -> Result<Self> {
        if limits.max_values == 0
            || bindings.len() > limits.max_values
            || limits.max_storage_bytes > isize::MAX as usize
        {
            return Err(invalid("training metadata or storage budget"));
        }
        for (index, binding) in bindings.iter().enumerate() {
            if binding.arena_index != index
                || binding.name.len() >= 64
                || binding.name.contains('\0')
            {
                return Err(invalid(
                    "training weights must preserve ordered native arena identity",
                ));
            }
            checked(binding.desc.validate())?;
        }
        let mut weight_values = Vec::new();
        weight_values
            .try_reserve_exact(bindings.len())
            .map_err(|_| invalid("training metadata allocation"))?;
        weight_values.resize(bindings.len(), None);
        Ok(Self {
            bindings,
            weight_values,
            values: Vec::new(),
            expand: Vec::new(),
            expansion_events: Vec::new(),
            writes: Vec::new(),
            limits,
            storage_bytes: 0,
        })
    }
    fn desc(&self, value: TrainingValueId) -> TensorDesc {
        self.values[value.0].desc
    }
    fn push(
        &mut self,
        desc: TensorDesc,
        value: TrainingValueKind,
        storage: TrainingStorage,
        name: Option<String>,
        input_flag: bool,
    ) -> Result<TrainingValueId> {
        checked(desc.validate())?;
        if self.values.len() >= self.limits.max_values {
            return Err(invalid("training plan node budget"));
        }
        if let TrainingValueKind::Compute { sources, .. } = &value
            && sources.iter().any(|source| source.0 >= self.values.len())
        {
            return Err(invalid("training operation source must precede its result"));
        }
        match storage {
            TrainingStorage::Fresh => {
                self.storage_bytes = add(self.storage_bytes, checked(desc.byte_span())?)?;
                if self.storage_bytes > self.limits.max_storage_bytes {
                    return Err(invalid("training projected storage budget"));
                }
            }
            TrainingStorage::View {
                source,
                byte_offset,
            } => {
                if source.0 >= self.values.len()
                    || add(byte_offset, checked(desc.byte_span())?)?
                        > checked(self.desc(source).byte_span())?
                {
                    return Err(invalid("training alias escapes its backing tensor"));
                }
            }
        }
        self.values
            .try_reserve(1)
            .map_err(|_| invalid("training metadata allocation"))?;
        let id = TrainingValueId(self.values.len());
        self.values.push(TrainingValue {
            desc,
            value,
            storage,
            copy_destination: None,
            name,
            input_flag,
            matmul_acc_precision: None,
        });
        Ok(id)
    }
    fn input(
        &mut self,
        input: TrainingInput,
        desc: TensorDesc,
        name: &str,
        flag: bool,
    ) -> Result<TrainingValueId> {
        self.push(
            desc,
            TrainingValueKind::Input(input),
            TrainingStorage::Fresh,
            Some(name.into()),
            flag,
        )
    }
    fn compute(
        &mut self,
        op: Op,
        sources: &[TrainingValueId],
        desc: TensorDesc,
        storage: TrainingStorage,
    ) -> Result<TrainingValueId> {
        let mut owned = Vec::new();
        owned
            .try_reserve_exact(sources.len())
            .map_err(|_| invalid("training source allocation"))?;
        owned.extend_from_slice(sources);
        self.push(
            desc,
            TrainingValueKind::Compute { op, sources: owned },
            storage,
            None,
            false,
        )
    }
    fn alias(&self, source: TrainingValueId, offset: usize) -> Result<TrainingStorage> {
        match self.values[source.0].storage {
            TrainingStorage::Fresh => Ok(TrainingStorage::View {
                source,
                byte_offset: offset,
            }),
            TrainingStorage::View {
                source,
                byte_offset,
            } => Ok(TrainingStorage::View {
                source,
                byte_offset: add(byte_offset, offset)?,
            }),
        }
    }
    fn name(&mut self, value: TrainingValueId, name: &str, layer: Option<usize>) {
        self.values[value.0].name =
            Some(layer.map_or_else(|| name.into(), |index| format!("{name}-{index}")));
    }
    fn root(&mut self, value: TrainingValueId) -> Result<()> {
        self.expand
            .try_reserve(1)
            .map_err(|_| invalid("training expansion allocation"))?;
        self.expansion_events
            .try_reserve(1)
            .map_err(|_| invalid("training expansion-event allocation"))?;
        self.expand.push(value);
        self.expansion_events.push(TrainingExpansion {
            root: value,
            after_values: self.values.len(),
        });
        Ok(())
    }
    fn weight(
        &mut self,
        index: usize,
        names: &[&str],
        shape: [usize; 4],
    ) -> Result<TrainingValueId> {
        let binding = self
            .bindings
            .get(index)
            .ok_or_else(|| invalid("training weight role outside model arena"))?;
        if !names.contains(&binding.name.as_str()) || binding.desc != contiguous(DType::F32, shape)?
        {
            return Err(invalid(format!(
                "training weight role/type/layout mismatch: {}",
                binding.name
            )));
        }
        if let Some(value) = self.weight_values[index] {
            return Ok(value);
        }
        let input = TrainingInput::Weight {
            arena_index: index,
            name: binding.name.clone(),
        };
        let value = self.input(input, binding.desc, &binding.name.clone(), false)?;
        self.weight_values[index] = Some(value);
        Ok(value)
    }
    fn binary(
        &mut self,
        op: Op,
        left: TrainingValueId,
        right: TrainingValueId,
    ) -> Result<TrainingValueId> {
        let a = self.desc(left);
        let b = self.desc(right);
        if a.dtype != DType::F32
            || b.dtype != DType::F32
            || a.ne
                .into_iter()
                .zip(b.ne)
                .any(|(x, y)| y == 0 || !x.is_multiple_of(y))
        {
            return Err(invalid("training broadcast shape or dtype"));
        }
        self.compute(
            op,
            &[left, right],
            contiguous(DType::F32, a.ne)?,
            TrainingStorage::Fresh,
        )
    }
    fn matmul(&mut self, left: TrainingValueId, right: TrainingValueId) -> Result<TrainingValueId> {
        let a = self.desc(left);
        let b = self.desc(right);
        if a.dtype != DType::F32
            || b.dtype != DType::F32
            || a.ne[0] != b.ne[0]
            || a.ne[2] == 0
            || a.ne[3] == 0
            || !b.ne[2].is_multiple_of(a.ne[2])
            || !b.ne[3].is_multiple_of(a.ne[3])
            || b.nb[0] != 4
        {
            return Err(invalid("training native matrix multiplication layout"));
        }
        self.compute(
            Op::MatMul,
            &[left, right],
            contiguous(DType::F32, [a.ne[1], b.ne[1], b.ne[2], b.ne[3]])?,
            TrainingStorage::Fresh,
        )
    }
    fn reshape(&mut self, source: TrainingValueId, shape: [usize; 4]) -> Result<TrainingValueId> {
        let old = self.desc(source);
        let desc = contiguous(old.dtype, shape)?;
        if !old.is_contiguous() || checked(old.elements())? != checked(desc.elements())? {
            return Err(invalid(
                "training reshape requires contiguous equal elements",
            ));
        }
        self.compute(
            Op::Reshape { shape },
            &[source],
            desc,
            self.alias(source, 0)?,
        )
    }
    fn view(
        &mut self,
        source: TrainingValueId,
        shape: [usize; 4],
        strides: [usize; 4],
    ) -> Result<TrainingValueId> {
        let desc = checked(TensorDesc::with_strides(
            self.desc(source).dtype,
            shape,
            strides,
        ))?;
        self.compute(
            Op::View {
                shape,
                strides,
                offset: 0,
            },
            &[source],
            desc,
            self.alias(source, 0)?,
        )
    }
    fn permute(&mut self, source: TrainingValueId, axes: [usize; 4]) -> Result<TrainingValueId> {
        let old = self.desc(source);
        let mut shape = [0; 4];
        let mut strides = [0; 4];
        for (i, axis) in axes.into_iter().enumerate() {
            shape[axis] = old.ne[i];
            strides[axis] = old.nb[i];
        }
        self.compute(
            Op::Permute { axes },
            &[source],
            checked(TensorDesc::with_strides(old.dtype, shape, strides))?,
            self.alias(source, 0)?,
        )
    }
    fn rows(&mut self, source: TrainingValueId, ids: TrainingValueId) -> Result<TrainingValueId> {
        let a = self.desc(source);
        let b = self.desc(ids);
        self.compute(
            Op::GetRows,
            &[source, ids],
            contiguous(DType::F32, [a.ne[0], b.ne[0], 1, 1])?,
            TrainingStorage::Fresh,
        )
    }
    fn norm(
        &mut self,
        input: TrainingValueId,
        weight: usize,
        name: &str,
        width: usize,
        epsilon: f32,
        layer: Option<usize>,
    ) -> Result<TrainingValueId> {
        let desc = self.desc(input);
        let norm = self.compute(
            Op::RmsNorm { epsilon },
            &[input],
            contiguous(DType::F32, desc.ne)?,
            TrainingStorage::Fresh,
        )?;
        self.name(norm, "norm", layer);
        let weight = self.weight(weight, &[name], [width, 1, 1, 1])?;
        self.binary(Op::Mul, norm, weight)
    }
    #[allow(clippy::too_many_arguments)] // Explicit source projection role, order and callback metadata.
    fn projection(
        &mut self,
        input: TrainingValueId,
        role: TrainingProjection,
        stem: &str,
        input_width: usize,
        output_width: usize,
        scale_before_bias: bool,
        label: &str,
        layer: Option<usize>,
    ) -> Result<TrainingValueId> {
        let weight_name = format!("{stem}.weight");
        let weight = self.weight(
            role.weight,
            &[&weight_name],
            [input_width, output_width, 1, 1],
        )?;
        let mut value = self.matmul(weight, input)?;
        if scale_before_bias && let Some(index) = role.scale {
            let name = format!("{stem}.scale");
            let scale = self.weight(index, &[&name], [1; 4])?;
            value = self.binary(Op::Mul, value, scale)?;
        }
        if !label.is_empty() && (label != "ffn_down" || role.bias.is_some()) {
            self.name(value, label, layer);
        }
        if let Some(index) = role.bias {
            let name = format!("{stem}.bias");
            let bias = self.weight(index, &[&name], [output_width, 1, 1, 1])?;
            value = self.binary(Op::Add, value, bias)?;
            if !label.is_empty() && label != "ffn_down" {
                if scale_before_bias {
                    self.name(value, label, layer);
                } else {
                    self.name(value, &format!("{label}_b"), layer);
                }
            }
        }
        if !scale_before_bias && let Some(index) = role.scale {
            let name = format!("{stem}.scale");
            let scale = self.weight(index, &[&name], [1; 4])?;
            value = self.binary(Op::Mul, value, scale)?;
            if !label.is_empty() {
                self.name(value, &format!("{label}_s"), layer);
            }
        }
        Ok(value)
    }
    fn cache_write(
        &mut self,
        destination: TrainingValueId,
        current: TrainingValueId,
        indices: TrainingValueId,
    ) -> Result<TrainingValueId> {
        let output = self.desc(destination);
        let values = self.desc(current);
        let ids = self.desc(indices);
        if output.dtype != DType::F32
            || values.dtype != DType::F32
            || ids.dtype != DType::I64
            || output.ne[0] != values.ne[0]
            || output.ne[2..] != values.ne[2..]
            || ids.ne != [values.ne[1], 1, 1, 1]
            || !output.is_contiguous()
            || !values.is_contiguous()
        {
            return Err(invalid("training cache SetRows layout"));
        }
        // Core role order is destination/values/indices; the raw GGML adapter
        // publishes the literal native slots values/indices/destination.
        let value = self.compute(
            Op::SetRows,
            &[destination, current, indices],
            output,
            self.alias(destination, 0)?,
        )?;
        self.writes
            .try_reserve(1)
            .map_err(|_| invalid("training cache-write allocation"))?;
        self.writes.push(value);
        self.root(value)?;
        Ok(value)
    }
    #[allow(clippy::too_many_arguments)] // Literal source attention operands and geometry.
    fn attention(
        &mut self,
        q: TrainingValueId,
        k: TrainingValueId,
        v: TrainingValueId,
        mask: TrainingValueId,
        scale: f32,
        width: usize,
        layer: usize,
    ) -> Result<TrainingValueId> {
        let qd = self.desc(q);
        let v_transposed = self.desc(v).nb[1] > self.desc(v).nb[2];
        let q = self.view(
            q,
            qd.ne,
            [qd.nb[0], qd.nb[1], qd.nb[2], mul(qd.nb[2], qd.ne[2])?],
        )?;
        let q = self.permute(q, [0, 2, 1, 3])?;
        let k = self.permute(k, [0, 2, 1, 3])?;
        let mut v = self.permute(v, [0, 2, 1, 3])?;
        let scores = self.matmul(k, q)?;
        self.name(scores, "kq", Some(layer));
        // GGML_PREC_BF16 is a source accumulator hint, not a data conversion.
        self.values[scores.0].matmul_acc_precision = Some(15);
        let scores = self.compute(
            Op::SoftmaxExt {
                scale,
                max_bias: 0.0,
                with_mask: true,
                with_sinks: false,
            },
            &[scores, mask],
            contiguous(DType::F32, self.desc(scores).ne)?,
            TrainingStorage::Fresh,
        )?;
        self.name(scores, "kq_soft_max", Some(layer));
        if !v_transposed {
            let old = self.desc(v);
            let desc = checked(TensorDesc::with_strides(
                old.dtype,
                [old.ne[1], old.ne[0], old.ne[2], old.ne[3]],
                [old.nb[1], old.nb[0], old.nb[2], old.nb[3]],
            ))?;
            v = self.compute(Op::Transpose, &[v], desc, self.alias(v, 0)?)?;
            v = self.compute(
                Op::Contiguous,
                &[v],
                contiguous(desc.dtype, desc.ne)?,
                TrainingStorage::Fresh,
            )?;
            self.name(v, "v_cont", Some(layer));
        }
        let attended = self.matmul(v, scores)?;
        self.name(attended, "kqv", Some(layer));
        let attended = self.permute(attended, [0, 2, 1, 3])?;
        let shape = [width, qd.ne[2], 1, 1];
        let attended = self.compute(
            Op::ContiguousShape { shape },
            &[attended],
            contiguous(DType::F32, shape)?,
            TrainingStorage::Fresh,
        )?;
        self.root(attended)?;
        self.name(attended, "kqv_out", Some(layer));
        Ok(attended)
    }
}

/// Construct the token-input, single-stream, dense F32 Llama training graph.
///
/// The adapter supplies explicit source roles and performs architecture/adapter
/// admission before calling this function. Normal full-head RoPE and optional
/// real bias/scalar/factor tensors are supported. Fused QKV, MoE, active adapters,
/// control vectors, flash attention and non-F32 caches are separate domains.
/// A failed build publishes no plan and cannot mutate caller-owned state.
#[allow(clippy::too_many_arguments)] // Independent caller-owned source bindings and execution metadata.
pub fn build_llama_training_plan(
    config: &LlamaConfig,
    weights: &LlamaTrainingWeights,
    bindings: &[TrainingWeightBinding],
    cache: &[TrainingCacheDescriptors],
    batch: LlamaTrainingBatch,
    rope: &RopeExtOptions,
    features: &LlamaTrainingFeatures,
    limits: TrainingLimits,
) -> Result<TrainingPlan> {
    features.validate()?;
    validate_training_rope(config, rope)?;
    let head = config.head_dim()?;
    let kv = config.kv_width()?;
    if config.vocabulary == 0
        || config.feed_forward == 0
        || !head.is_multiple_of(2)
        || weights.layers.is_empty()
        || weights.layers.len() > 512
        || cache.len() != weights.layers.len()
        || !config.rms_epsilon.is_finite()
        || config.rms_epsilon <= 0.0
        || batch.context == 0
        || batch.tokens == 0
        || batch.outputs == 0
        || batch.outputs > batch.tokens
        || add(batch.position, batch.tokens)? > batch.context
        || batch.context > i32::MAX as usize
        || batch.cache_capacity < batch.context
        || batch.cache_rows == 0
        || batch.cache_rows > batch.cache_capacity
        || batch.cache_rows < add(batch.position, batch.tokens)?
        || (batch.full_training
            && (batch.tokens != batch.context
                || batch.position != 0
                || batch.cache_rows != batch.tokens))
        || weights.output.bias.is_some()
    {
        return Err(invalid(
            "unsupported or invalid dense Llama training metadata",
        ));
    }
    let scale = config.attention_scale.unwrap_or(1.0 / (head as f32).sqrt());
    if !scale.is_finite() || scale == 0.0 {
        return Err(invalid("training attention scale"));
    }
    let expected_cache = contiguous(DType::F32, [kv, batch.cache_capacity, 1, 1])?;
    if cache
        .iter()
        .any(|entry| entry.keys != expected_cache || entry.values != expected_cache)
    {
        return Err(invalid(
            "training requires exact real contiguous F32 cache leaves",
        ));
    }
    let mut b = Builder::new(bindings, limits)?;
    let table = b.weight(
        weights.token_embedding,
        &["token_embd.weight"],
        [config.width, config.vocabulary, 1, 1],
    )?;
    let tokens = b.input(
        TrainingInput::Tokens,
        contiguous(DType::I32, [batch.tokens, 1, 1, 1])?,
        "inp_tokens",
        true,
    )?;
    let mut current = b.rows(table, tokens)?;
    b.name(current, "embd", None);
    // For the token-only branch, native order/select/expand materializes this
    // same GET_ROWS root before every later operation; unused embedding inputs
    // are outside the active forward graph.
    b.root(current)?;
    let positions = b.input(
        TrainingInput::Positions,
        contiguous(DType::I32, [batch.tokens, 1, 1, 1])?,
        "inp_pos",
        true,
    )?;
    let key_indices = b.input(
        TrainingInput::KeyIndices,
        contiguous(DType::I64, [batch.tokens, 1, 1, 1])?,
        "attn_inp_k_idxs",
        true,
    )?;
    let value_index_count = if batch.value_cache_transposed {
        mul(batch.tokens, kv)?
    } else {
        batch.tokens
    };
    let value_indices = b.input(
        TrainingInput::ValueIndices,
        contiguous(DType::I64, [value_index_count, 1, 1, 1])?,
        "attn_inp_v_idxs",
        true,
    )?;
    let mask = b.input(
        TrainingInput::AttentionMask,
        contiguous(DType::F32, [batch.cache_rows, batch.tokens, 1, 1])?,
        "attn_inp_kq_mask",
        true,
    )?;
    // Frozen build_inp_out_ids deliberately retains GET_ROWS even when every
    // token is output, preserving topology and parameter update order.
    let outputs = b.input(
        TrainingInput::OutputIds,
        contiguous(DType::I32, [batch.outputs, 1, 1, 1])?,
        "out_ids",
        true,
    )?;
    for (layer_index, layer) in weights.layers.iter().copied().enumerate() {
        let stem = |name: &str| format!("blk.{layer_index}.{name}");
        let mut residual = current;
        let normalized = b.norm(
            current,
            layer.attention_norm,
            &stem("attn_norm.weight"),
            config.width,
            config.rms_epsilon,
            Some(layer_index),
        )?;
        b.name(normalized, "attn_norm", Some(layer_index));
        let q = b.projection(
            normalized,
            layer.query,
            &stem("attn_q"),
            config.width,
            config.width,
            true,
            "Qcur",
            Some(layer_index),
        )?;
        let k = b.projection(
            normalized,
            layer.key,
            &stem("attn_k"),
            config.width,
            kv,
            true,
            "Kcur",
            Some(layer_index),
        )?;
        let v = b.projection(
            normalized,
            layer.value,
            &stem("attn_v"),
            config.width,
            kv,
            true,
            "Vcur",
            Some(layer_index),
        )?;
        let q = b.reshape(q, [head, config.heads, batch.tokens, 1])?;
        let k = b.reshape(k, [head, config.kv_heads, batch.tokens, 1])?;
        let v = b.reshape(v, [head, config.kv_heads, batch.tokens, 1])?;
        b.name(q, "Qcur", Some(layer_index));
        b.name(k, "Kcur", Some(layer_index));
        b.name(v, "Vcur", Some(layer_index));
        let factors = if let Some(index) = layer.rope_factors {
            Some(b.weight(index, &["rope_freqs.weight"], [head / 2, 1, 1, 1])?)
        } else {
            None
        };
        let mut rope_sources = vec![q, positions];
        if let Some(factors) = factors {
            rope_sources.push(factors);
        }
        let q = b.compute(
            Op::RopeExt {
                options: rope.clone(),
                with_factors: factors.is_some(),
            },
            &rope_sources,
            contiguous(DType::F32, b.desc(q).ne)?,
            TrainingStorage::Fresh,
        )?;
        rope_sources[0] = k;
        let k = b.compute(
            Op::RopeExt {
                options: rope.clone(),
                with_factors: factors.is_some(),
            },
            &rope_sources,
            contiguous(DType::F32, b.desc(k).ne)?,
            TrainingStorage::Fresh,
        )?;
        b.name(q, "Qcur", Some(layer_index));
        b.name(k, "Kcur", Some(layer_index));
        // models/llama.cpp builds graph<false>, so BOTH training modes select
        // the KV overload. Its full-training branch bypasses cache writes but
        // retains this q/v/k order, the KV mask name, and no PAD operations.
        // q/k/v plus PAD belongs to graph<true>'s no-cache overload instead.
        b.root(q)?;
        b.root(v)?;
        b.root(k)?;
        let (attention_k, attention_v) = if batch.full_training {
            (k, v)
        } else {
            let keys = b.input(
                TrainingInput::CacheKeys { layer: layer_index },
                cache[layer_index].keys,
                &format!("cache_k_l{layer_index}"),
                false,
            )?;
            let values = b.input(
                TrainingInput::CacheValues { layer: layer_index },
                cache[layer_index].values,
                &format!("cache_v_l{layer_index}"),
                false,
            )?;
            let kd = b.desc(k);
            let flat_k = b.view(
                k,
                [kv, batch.tokens, 1, 1],
                [
                    4,
                    kd.nb[2],
                    mul(kd.nb[2], batch.tokens)?,
                    mul(kd.nb[2], batch.tokens)?,
                ],
            )?;
            b.cache_write(keys, flat_k, key_indices)?;
            if batch.value_cache_transposed {
                let vd = b.desc(v);
                let shape = [kv, batch.tokens, 1, 1];
                let v = if vd.nb[2] == mul(4, kv)? {
                    b.reshape(v, shape)?
                } else {
                    b.compute(
                        Op::ContiguousShape { shape },
                        &[v],
                        contiguous(DType::F32, shape)?,
                        TrainingStorage::Fresh,
                    )?
                };
                let destination = b.reshape(values, [1, mul(kv, batch.cache_capacity)?, 1, 1])?;
                let v = b.reshape(v, [1, mul(kv, batch.tokens)?, 1, 1])?;
                b.cache_write(destination, v, value_indices)?;
            } else {
                let vd = b.desc(v);
                let flat_v = b.view(
                    v,
                    [kv, batch.tokens, 1, 1],
                    [
                        4,
                        vd.nb[2],
                        mul(vd.nb[2], batch.tokens)?,
                        mul(vd.nb[2], batch.tokens)?,
                    ],
                )?;
                b.cache_write(values, flat_v, value_indices)?;
            }
            // Read from independent cache leaves, never from SetRows outputs.
            // The adapter applies alias writes in expansion order for numerical
            // execution while preserving these detached public graph edges.
            let keys = b.view(
                keys,
                [head, config.kv_heads, batch.cache_rows, 1],
                [
                    4,
                    mul(4, head)?,
                    mul(4, kv)?,
                    mul(mul(4, kv)?, batch.cache_capacity)?,
                ],
            )?;
            let values = if batch.value_cache_transposed {
                b.view(
                    values,
                    [batch.cache_rows, config.kv_heads, head, 1],
                    [
                        4,
                        mul(mul(4, batch.cache_capacity)?, head)?,
                        mul(4, batch.cache_capacity)?,
                        mul(mul(4, kv)?, batch.cache_capacity)?,
                    ],
                )?
            } else {
                b.view(
                    values,
                    [head, config.kv_heads, batch.cache_rows, 1],
                    [
                        4,
                        mul(4, head)?,
                        mul(4, kv)?,
                        mul(mul(4, kv)?, batch.cache_capacity)?,
                    ],
                )?
            };
            (keys, values)
        };
        current = b.attention(
            q,
            attention_k,
            attention_v,
            mask,
            scale,
            config.width,
            layer_index,
        )?;
        current = b.projection(
            current,
            layer.attention_output,
            &stem("attn_output"),
            config.width,
            config.width,
            true,
            "",
            Some(layer_index),
        )?;
        b.name(current, "attn_out", Some(layer_index));
        if layer_index + 1 == weights.layers.len() {
            current = b.rows(current, outputs)?;
            residual = b.rows(residual, outputs)?;
        }
        let ffn_input = b.binary(Op::Add, current, residual)?;
        b.name(ffn_input, "ffn_inp", Some(layer_index));
        let normalized = b.norm(
            ffn_input,
            layer.feed_forward_norm,
            &stem("ffn_norm.weight"),
            config.width,
            config.rms_epsilon,
            Some(layer_index),
        )?;
        b.name(normalized, "ffn_norm", Some(layer_index));
        let up = b.projection(
            normalized,
            layer.up,
            &stem("ffn_up"),
            config.width,
            config.feed_forward,
            false,
            "ffn_up",
            Some(layer_index),
        )?;
        let gate = b.projection(
            normalized,
            layer.gate,
            &stem("ffn_gate"),
            config.width,
            config.feed_forward,
            false,
            "ffn_gate",
            Some(layer_index),
        )?;
        current = b.binary(
            Op::Glu {
                kind: GluOp::SWIGLU,
                swap: false,
            },
            gate,
            up,
        )?;
        b.name(current, "ffn_swiglu", Some(layer_index));
        current = b.projection(
            current,
            layer.down,
            &stem("ffn_down"),
            config.feed_forward,
            config.width,
            false,
            "ffn_down",
            Some(layer_index),
        )?;
        b.name(current, "ffn_out", Some(layer_index));
        current = b.binary(Op::Add, current, ffn_input)?;
        b.name(current, "l_out", Some(layer_index));
    }
    current = b.norm(
        current,
        weights.output_norm,
        "output_norm.weight",
        config.width,
        config.rms_epsilon,
        None,
    )?;
    b.name(current, "result_norm", None);
    let output = b.weight(
        weights.output.weight,
        &["output.weight", "token_embd.weight"],
        [config.width, config.vocabulary, 1, 1],
    )?;
    let mut logits = b.matmul(output, current)?;
    if let Some(index) = weights.output.scale {
        let scale = b.weight(index, &["output.scale"], [1; 4])?;
        logits = b.binary(Op::Mul, logits, scale)?;
    }
    b.name(logits, "result_output", None);
    b.root(logits)?;
    Ok(TrainingPlan {
        values: b.values,
        expand: b.expand,
        expansion_events: b.expansion_events,
        tokens,
        logits,
        cache_writes: b.writes,
    })
}

pub(crate) fn validate_training_rope(config: &LlamaConfig, rope: &RopeExtOptions) -> Result<()> {
    let head = config.head_dim()?;
    if rope.mode != RopeExtMode::Normal
        || rope.dimensions != head
        || rope.offset != 0
        || rope.sections != [0; 4]
        || !rope.frequency_base.is_finite()
        || rope.frequency_base <= 0.0
        || !rope.frequency_scale.is_finite()
        || !rope.extension_factor.is_finite()
        || !rope.attention_factor.is_finite()
        || (rope.extension_factor != 0.0
            && (rope.context_original == 0
                || rope.frequency_scale <= 0.0
                || !rope.beta_fast.is_finite()
                || rope.beta_fast <= 0.0
                || !rope.beta_slow.is_finite()
                || rope.beta_slow <= 0.0))
    {
        return Err(Error::Unsupported(
            "dense Llama training requires valid Normal full-head RoPE".into(),
        ));
    }
    Ok(())
}
