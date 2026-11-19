//! Qwen2-MoE from the frozen `src/models/qwen2moe.cpp` and `build_moe_ffn`.
//!
//! Attention reuses the dense Qwen2 projection, bias and cache contracts.
//! Selected expert probabilities remain unnormalized. The independent shared
//! expert branch preserves the source expression SiLU(x)/x, including zero.
//! Routing and expert arithmetic use the maintained tensor DAG,
//! including full descending argsort prefix selection and indexed activation conversion.
//! This first slice has uniform layer dimensions, unscaled NeoX RoPE, no
//! grouped routing, expert offload/cache, or expert LoRA tensors.
use crate::llama::{KvLayer, LayerProjection};
use crate::{AdapterSet, Error, Fingerprint, Matrix, Qwen2Config, Qwen2Qkv, Result, math};
use llama_tensor::{DType, GluOp, Graph, NodeId, Op, SortOrder, Tensor, TensorDesc, TensorError};

#[derive(Debug, Clone)]
pub struct Qwen2MoeConfig {
    /// `feed_forward` is the effective width of each expert, after the source's
    /// explicit expert-length / ordinary-length divided by used-count rule.
    pub attention: Qwen2Config,
    pub experts: usize,
    pub experts_used: usize,
    /// Effective shared-expert width, with its independent metadata fallback.
    pub shared_feed_forward: usize,
}
impl Qwen2MoeConfig {
    pub fn validate(&self) -> Result<()> {
        self.attention.validate()?;
        crate::check_positive(&[("shared_feed_forward", self.shared_feed_forward)])?;
        self.attention
            .width
            .checked_mul(self.shared_feed_forward)
            .and_then(|n| n.checked_mul(4))
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or_else(|| {
                Error::InvalidConfig("Qwen2-MoE shared expert storage size overflow".into())
            })?;
        if self.experts == 0
            || self.experts > 1024
            || self.experts_used == 0
            || self.experts_used > self.experts
        {
            return Err(Error::InvalidConfig(
                "Qwen2-MoE requires 1..=1024 experts and 1..=experts selected slots".into(),
            ));
        }
        self.attention
            .width
            .checked_mul(self.attention.feed_forward)
            .and_then(|n| n.checked_mul(self.experts))
            .and_then(|n| n.checked_mul(4))
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or_else(|| Error::InvalidConfig("Qwen2-MoE expert storage size overflow".into()))?;
        Ok(())
    }
    pub fn kv_width(&self) -> Result<usize> {
        self.attention.kv_width()
    }
}

#[derive(Debug, Clone)]
pub struct Qwen2MoeLayer {
    pub attention_norm: Vec<f32>,
    pub qkv: Qwen2Qkv,
    pub attention_output: Matrix,
    pub feed_forward_norm: Vec<f32>,
    pub router: Matrix,
    /// Immutable GGML-shaped `[input, output, expert, 1]` weight banks.
    pub gate: Tensor,
    pub up: Tensor,
    pub down: Tensor,
    /// The source stores this rank-one tensor as a one-row matrix.
    pub shared_router: Matrix,
    pub shared_gate: Matrix,
    pub shared_up: Matrix,
    pub shared_down: Matrix,
}
impl Qwen2MoeLayer {
    fn validate(&self, config: &Qwen2MoeConfig) -> Result<()> {
        let c = &config.attention;
        math::vector(
            &self.attention_norm,
            c.width,
            "Qwen2-MoE attention RMS weights",
        )?;
        math::vector(
            &self.feed_forward_norm,
            c.width,
            "Qwen2-MoE FFN RMS weights",
        )?;
        self.qkv.validate(c)?;
        self.attention_output
            .shape(c.width, c.width, "Qwen2-MoE attention output")?;
        self.shared_router
            .shape(1, c.width, "Qwen2-MoE shared router")?;
        self.shared_gate
            .shape(config.shared_feed_forward, c.width, "Qwen2-MoE shared gate")?;
        self.shared_up
            .shape(config.shared_feed_forward, c.width, "Qwen2-MoE shared up")?;
        self.shared_down
            .shape(c.width, config.shared_feed_forward, "Qwen2-MoE shared down")?;
        self.router
            .shape(config.experts, c.width, "Qwen2-MoE router")?;
        for (tensor, input, output, name) in [
            (&self.gate, c.width, c.feed_forward, "gate"),
            (&self.up, c.width, c.feed_forward, "up"),
            (&self.down, c.feed_forward, c.width, "down"),
        ] {
            if tensor.shape() != [input, output, config.experts, 1]
                || !tensor.desc().is_contiguous()
                || tensor.desc().nb[0] != tensor.dtype().type_size()
            {
                return Err(Error::Shape(format!("Qwen2-MoE {name} expert bank layout")));
            }
            llama_quant::matvec_activation_dtype(tensor.dtype())
                .map_err(|e| Error::Unsupported(format!("Qwen2-MoE {name} expert storage: {e}")))?;
            // Loader budgets account for every expert's logical decoded bytes.
            // Validation does not retain this temporary decoded copy.
            math::finite(
                &tensor.to_f32().map_err(tensor_error)?,
                "Qwen2-MoE expert weights",
            )?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct Qwen2MoeWeights {
    pub token_embedding: Matrix,
    pub layers: Vec<Qwen2MoeLayer>,
    pub output_norm: Vec<f32>,
    /// The frozen Qwen2-MoE loader requires a distinct output tensor.
    pub output: Matrix,
}

/// Observable source graph stages for independent routing/rounding fixtures.
/// Expert slots are the prefix of the native full descending argsort order.
#[derive(Debug, Clone)]
pub struct Qwen2MoeTrace {
    pub router_logits: Vec<f32>,
    pub probabilities: Vec<f32>,
    pub selected_experts: Vec<i32>,
    pub selected_weights: Vec<f32>,
    pub weighted_experts: Vec<f32>,
    pub routed_output: Vec<f32>,
    pub shared_router_logits: Vec<f32>,
    /// Literal SiLU(x)/x. A zero input is NaN, as in the frozen graph.
    pub shared_gate: Vec<f32>,
    pub shared_output: Vec<f32>,
    pub weighted_shared_output: Vec<f32>,
    pub output: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct Qwen2MoeModel {
    config: Qwen2MoeConfig,
    weights: Qwen2MoeWeights,
    fingerprint: u64,
}
impl Qwen2MoeModel {
    pub fn new(config: Qwen2MoeConfig, weights: Qwen2MoeWeights) -> Result<Self> {
        config.validate()?;
        if weights.layers.is_empty() || weights.layers.len() > 512 {
            return Err(Error::InvalidConfig(
                "Qwen2-MoE layer count must be 1..=512".into(),
            ));
        }
        let c = &config.attention;
        weights
            .token_embedding
            .shape(c.vocabulary, c.width, "Qwen2-MoE token embedding")?;
        math::vector(&weights.output_norm, c.width, "Qwen2-MoE output norm")?;
        weights
            .output
            .shape(c.vocabulary, c.width, "Qwen2-MoE output")?;
        for layer in &weights.layers {
            layer.validate(&config)?;
        }
        let mut result = Self {
            config,
            weights,
            fingerprint: 0,
        };
        result.fingerprint = result.calculate_fingerprint()?;
        Ok(result)
    }
    pub fn config(&self) -> &Qwen2MoeConfig {
        &self.config
    }
    pub fn weights(&self) -> &Qwen2MoeWeights {
        &self.weights
    }
    pub fn layer_count(&self) -> usize {
        self.weights.layers.len()
    }
    pub fn fingerprint(&self) -> u64 {
        self.fingerprint
    }
    pub fn weight(&self, name: &str) -> Option<&Matrix> {
        if name == "output.weight" {
            return Some(&self.weights.output);
        }
        let (index, field) = name.strip_prefix("blk.")?.split_once('.')?;
        let parsed = index.parse::<usize>().ok()?;
        if parsed.to_string() != index {
            return None;
        }
        let layer = self.weights.layers.get(parsed)?;
        // Three-dimensional expert LoRAs need indexed adapter semantics and are
        // not exposed as ordinary two-dimensional adapter destinations.
        layer.qkv.weight(field).or(match field {
            "attn_output.weight" => Some(&layer.attention_output),
            "ffn_gate_inp.weight" => Some(&layer.router),
            "ffn_gate_inp_shexp.weight" => Some(&layer.shared_router),
            "ffn_gate_shexp.weight" => Some(&layer.shared_gate),
            "ffn_up_shexp.weight" => Some(&layer.shared_up),
            "ffn_down_shexp.weight" => Some(&layer.shared_down),
            _ => None,
        })
    }
    pub(crate) fn embedding(&self, token: u32) -> Result<Vec<f32>> {
        if token as usize >= self.config.attention.vocabulary {
            return Err(Error::InvalidToken {
                token,
                vocabulary: self.config.attention.vocabulary,
            });
        }
        self.weights.token_embedding.row_owned(token as usize)
    }
    pub(crate) fn step(
        &self,
        mut hidden: Vec<f32>,
        position: usize,
        cache: &mut [KvLayer],
        adapters: &AdapterSet,
        cancel: &mut impl FnMut() -> bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let c = &self.config.attention;
        let head_dim = c.head_dim()?;
        let scale = (head_dim as f32).sqrt().recip();
        for (index, kv) in cache.iter_mut().enumerate().take(self.layer_count()) {
            if cancel() {
                return Err(Error::Cancelled);
            }
            let projected = self.project_layer(index, &hidden, position, adapters)?;
            kv.keys.extend(projected.key);
            kv.values.extend(projected.value);
            let attention = math::attention(
                &projected.query,
                &kv.keys,
                &kv.values,
                c.heads,
                c.kv_heads,
                head_dim,
                scale,
            )?;
            if cancel() {
                return Err(Error::Cancelled);
            }
            hidden = self.finish_layer(index, hidden, &attention, adapters)?;
        }
        if cancel() {
            return Err(Error::Cancelled);
        }
        self.finish_hidden(&hidden, adapters)
    }
    pub(crate) fn project_layer(
        &self,
        index: usize,
        hidden: &[f32],
        position: usize,
        adapters: &AdapterSet,
    ) -> Result<LayerProjection> {
        let c = &self.config.attention;
        let layer = self.layer(index)?;
        let head_dim = c.head_dim()?;
        let normalized = math::rms_norm(hidden, &layer.attention_norm, c.rms_epsilon)?;
        let (mut query, mut key, value) = layer.qkv.project(c, index, &normalized, adapters)?;
        math::rope_neox(&mut query, head_dim, position, c.rope_base);
        math::rope_neox(&mut key, head_dim, position, c.rope_base);
        Ok(LayerProjection { query, key, value })
    }
    pub(crate) fn finish_layer(
        &self,
        index: usize,
        mut hidden: Vec<f32>,
        attention: &[f32],
        adapters: &AdapterSet,
    ) -> Result<Vec<f32>> {
        let c = &self.config.attention;
        let layer = self.layer(index)?;
        let projected = adapters.multiply(
            &format!("blk.{index}.attn_output.weight"),
            &layer.attention_output,
            attention,
        )?;
        math::add(&mut hidden, &projected);
        let normalized = math::rms_norm(&hidden, &layer.feed_forward_norm, c.rms_epsilon)?;
        let logits = adapters.multiply(
            &format!("blk.{index}.ffn_gate_inp.weight"),
            &layer.router,
            &normalized,
        )?;
        let (graph, outputs) = self.expert_graph(layer, &normalized, &logits)?;
        let mut output = graph
            .evaluate(outputs.output)
            .map_err(tensor_error)?
            .to_f32()
            .map_err(tensor_error)?;
        let shared = self.shared_expert(index, &normalized, adapters)?;
        // Source order is routed experts + gated shared expert, then residual.
        math::add(&mut output, &shared.weighted);
        math::add(&mut hidden, &output);
        adapters.control(index, &mut hidden);
        math::finite(&hidden, "Qwen2-MoE layer output")?;
        Ok(hidden)
    }
    pub(crate) fn finish_hidden(
        &self,
        hidden: &[f32],
        adapters: &AdapterSet,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let c = &self.config.attention;
        let embedding = math::rms_norm(hidden, &self.weights.output_norm, c.rms_epsilon)?;
        let output = &self.weights.output;
        let logits = adapters.multiply("output.weight", output, &embedding)?;
        math::finite(&logits, "Qwen2-MoE logits")?;
        Ok((embedding, logits))
    }
    /// Execute one already-normalized expert input without adapters. This is
    /// the same maintained DAG used by decoder execution, with extra targets
    /// retained for independent native graph-stage comparisons.
    pub fn trace_experts(&self, index: usize, normalized_input: &[f32]) -> Result<Qwen2MoeTrace> {
        let layer = self.layer(index)?;
        math::vector(
            normalized_input,
            self.config.attention.width,
            "Qwen2-MoE expert input",
        )?;
        let logits = layer.router.multiply(normalized_input)?;
        let (graph, outputs) = self.expert_graph(layer, normalized_input, &logits)?;
        let tensors = graph
            .evaluate_many(&[
                outputs.probabilities,
                outputs.ids,
                outputs.weights,
                outputs.weighted,
                outputs.output,
            ])
            .map_err(tensor_error)?;
        let routed_output = tensors[4].to_f32().map_err(tensor_error)?;
        let shared = self.shared_expert(index, normalized_input, &AdapterSet::default())?;
        let mut output = routed_output.clone();
        math::add(&mut output, &shared.weighted);
        // Trace retains IEEE values for independent zero/nonfinite observations.
        // Strict Context decoding rejects nonfinite layer results transactionally.
        Ok(Qwen2MoeTrace {
            router_logits: logits,
            probabilities: tensors[0].to_f32().map_err(tensor_error)?,
            selected_experts: tensors[1].to_i32().map_err(tensor_error)?,
            selected_weights: tensors[2].to_f32().map_err(tensor_error)?,
            weighted_experts: tensors[3].to_f32().map_err(tensor_error)?,
            routed_output,
            shared_router_logits: shared.router,
            shared_gate: shared.gate,
            shared_output: shared.output,
            weighted_shared_output: shared.weighted,
            output,
        })
    }
    fn shared_expert(
        &self,
        index: usize,
        input: &[f32],
        adapters: &AdapterSet,
    ) -> Result<SharedTrace> {
        let layer = self.layer(index)?;
        let router = adapters.multiply(
            &format!("blk.{index}.ffn_gate_inp_shexp.weight"),
            &layer.shared_router,
            input,
        )?;
        let mut gate = router.clone();
        math::native_rows::silu_f32_in_place(&mut gate);
        for (value, &denominator) in gate.iter_mut().zip(&router) {
            // Do not replace this by sigmoid: the original explicitly divides
            // SiLU by its input and therefore produces NaN for +/- zero.
            *value /= denominator;
        }
        let gate_values = adapters.multiply(
            &format!("blk.{index}.ffn_gate_shexp.weight"),
            &layer.shared_gate,
            input,
        )?;
        let up = adapters.multiply(
            &format!("blk.{index}.ffn_up_shexp.weight"),
            &layer.shared_up,
            input,
        )?;
        // build_ffn(SILU, PAR) emits the same fused SwiGLU operation as the
        // routed branch. Retain its lane/tail arithmetic through the tensor DAG.
        let mut graph = Graph::new();
        let shape = [self.config.shared_feed_forward, 1, 1, 1];
        let gate_input = graph.input(Tensor::from_f32(shape, &gate_values).map_err(tensor_error)?);
        let up_input = graph.input(Tensor::from_f32(shape, &up).map_err(tensor_error)?);
        let activated = graph
            .op(
                Op::Glu {
                    kind: GluOp::SWIGLU,
                    swap: false,
                },
                &[gate_input, up_input],
            )
            .map_err(tensor_error)?;
        let activated = graph
            .evaluate(activated)
            .map_err(tensor_error)?
            .to_f32()
            .map_err(tensor_error)?;
        let output = adapters.multiply(
            &format!("blk.{index}.ffn_down_shexp.weight"),
            &layer.shared_down,
            &activated,
        )?;
        let weighted = output.iter().map(|value| *value * gate[0]).collect();
        Ok(SharedTrace {
            router,
            gate,
            output,
            weighted,
        })
    }
    fn layer(&self, index: usize) -> Result<&Qwen2MoeLayer> {
        self.weights
            .layers
            .get(index)
            .ok_or_else(|| Error::InvalidState("Qwen2-MoE layer index is outside the model".into()))
    }
    fn expert_graph(
        &self,
        layer: &Qwen2MoeLayer,
        input: &[f32],
        logits: &[f32],
    ) -> Result<(Graph, ExpertOutputs)> {
        let c = &self.config.attention;
        let used = self.config.experts_used;
        let mut graph = Graph::new();
        let router = graph
            .input(Tensor::from_f32([self.config.experts, 1, 1, 1], logits).map_err(tensor_error)?);
        let probabilities = graph
            .op(
                Op::SoftmaxExt {
                    scale: 1.0,
                    max_bias: 0.0,
                    with_mask: false,
                    with_sinks: false,
                },
                &[router],
            )
            .map_err(tensor_error)?;
        // build_moe_ffn uses ggml_argsort_top_k: full descending argsort
        // followed by a prefix view with the full result's row strides.
        // GGML_OP_TOP_K is a distinct operation with different slot ordering.
        let sorted = graph
            .op(
                Op::Argsort {
                    order: SortOrder::Descending,
                },
                &[probabilities],
            )
            .map_err(tensor_error)?;
        let sorted_desc = TensorDesc::contiguous(DType::I32, [self.config.experts, 1, 1, 1])
            .map_err(tensor_error)?;
        let ids = graph
            .op(
                Op::View {
                    shape: [used, 1, 1, 1],
                    strides: sorted_desc.nb,
                    offset: 0,
                },
                &[sorted],
            )
            .map_err(tensor_error)?;
        let rows = graph
            .op(
                Op::Reshape {
                    shape: [1, self.config.experts, 1, 1],
                },
                &[probabilities],
            )
            .map_err(tensor_error)?;
        let weights = graph.op(Op::GetRows, &[rows, ids]).map_err(tensor_error)?;
        let weights = graph
            .op(
                Op::Reshape {
                    shape: [used, 1, 1, 1],
                },
                &[weights],
            )
            .map_err(tensor_error)?;
        // Qwen2-MoE passes norm_w=false: selected softmax probabilities
        // retain their original mass. Its loader leaves expert_weights_scale
        // and SwiGLU-clamp at zero rather than reading unknown GGUF overrides.
        let weights = graph
            .op(
                Op::Reshape {
                    shape: [1, used, 1, 1],
                },
                &[weights],
            )
            .map_err(tensor_error)?;
        let input = graph.input(Tensor::from_f32([c.width, 1, 1, 1], input).map_err(tensor_error)?);
        let gate = graph.input(layer.gate.clone());
        let up = graph.input(layer.up.clone());
        let down = graph.input(layer.down.clone());
        let gate = graph
            .op(Op::MatMulId, &[gate, input, ids])
            .map_err(tensor_error)?;
        let up = graph
            .op(Op::MatMulId, &[up, input, ids])
            .map_err(tensor_error)?;
        let activated = graph
            .op(
                Op::Glu {
                    kind: GluOp::SWIGLU,
                    swap: false,
                },
                &[gate, up],
            )
            .map_err(tensor_error)?;
        let experts = graph
            .op(Op::MatMulId, &[down, activated, ids])
            .map_err(tensor_error)?;
        let weighted = graph
            .op(Op::Mul, &[experts, weights])
            .map_err(tensor_error)?;
        let desc = TensorDesc::contiguous(DType::F32, [c.width, 1, 1, 1]).map_err(tensor_error)?;
        let mut slots = Vec::new();
        slots
            .try_reserve_exact(used)
            .map_err(|_| Error::InvalidState("expert view allocation".into()))?;
        for slot in 0..used {
            slots.push(
                graph
                    .op(
                        Op::View {
                            shape: desc.ne,
                            strides: desc.nb,
                            offset: slot * c.width * 4,
                        },
                        &[weighted],
                    )
                    .map_err(tensor_error)?,
            );
        }
        // Start with slot zero, preserving signed-zero behavior and the source's
        // ordered chain of F32 additions. A scalar sum or ID sort changes it.
        let mut output = slots[0];
        for &slot in &slots[1..] {
            output = graph.op(Op::Add, &[output, slot]).map_err(tensor_error)?;
        }
        if used == 1 {
            output = graph.op(Op::Contiguous, &[output]).map_err(tensor_error)?;
        }
        Ok((
            graph,
            ExpertOutputs {
                probabilities,
                ids,
                weights,
                weighted,
                output,
            },
        ))
    }
    fn calculate_fingerprint(&self) -> Result<u64> {
        let mut hash = Fingerprint::new();
        hash.bytes(b"qwen2-moe-shared-silu-div-argsort-prefix-v1");
        let c = &self.config.attention;
        for value in [
            c.vocabulary,
            c.width,
            c.feed_forward,
            c.heads,
            c.kv_heads,
            c.max_context,
            self.config.experts,
            self.config.experts_used,
            self.config.shared_feed_forward,
            self.layer_count(),
        ] {
            hash.usize(value);
        }
        hash.floats(&[c.rms_epsilon, c.rope_base]);
        hash.try_matrix(&self.weights.token_embedding)?;
        hash.floats(&self.weights.output_norm);
        hash.try_matrix(&self.weights.output)?;
        for layer in &self.weights.layers {
            hash.floats(&layer.attention_norm);
            layer.qkv.try_fingerprint(&mut hash)?;
            hash.floats(&layer.feed_forward_norm);
            hash.try_matrix(&layer.attention_output)?;
            hash.try_matrix(&layer.router)?;
            for matrix in [
                &layer.shared_router,
                &layer.shared_gate,
                &layer.shared_up,
                &layer.shared_down,
            ] {
                hash.try_matrix(matrix)?;
            }
            for tensor in [&layer.gate, &layer.up, &layer.down] {
                hash.bytes(&tensor.dtype().id().to_le_bytes());
                for extent in tensor.shape() {
                    hash.usize(extent);
                }
                let bytes = tensor.to_bytes().map_err(tensor_error)?;
                hash.usize(bytes.len());
                hash.bytes(&bytes);
            }
        }
        Ok(hash.finish())
    }
}

struct SharedTrace {
    router: Vec<f32>,
    gate: Vec<f32>,
    output: Vec<f32>,
    weighted: Vec<f32>,
}

struct ExpertOutputs {
    probabilities: NodeId,
    ids: NodeId,
    weights: NodeId,
    weighted: NodeId,
    output: NodeId,
}
fn tensor_error(error: TensorError) -> Error {
    match error {
        TensorError::Cancelled => Error::Cancelled,
        TensorError::Unsupported(message) => Error::Unsupported(message.into()),
        other => Error::InvalidState(format!("Qwen2-MoE tensor graph: {other}")),
    }
}
