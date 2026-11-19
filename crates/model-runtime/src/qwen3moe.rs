//! Qwen3-MoE from the frozen `src/models/qwen3moe.cpp` and `build_moe_ffn`.
//!
//! Attention reuses the dense Qwen3 projection, head normalization and cache
//! contracts. Routing and expert arithmetic use the maintained tensor DAG,
//! including full descending argsort prefix selection and indexed activation conversion.
//! This first slice has uniform layer dimensions, unscaled NeoX RoPE, no
//! grouped routing, expert offload/cache, or expert LoRA tensors.
use crate::llama::{KvLayer, LayerProjection};
use crate::qwen3::normalize_heads;
use crate::{AdapterSet, Error, Fingerprint, Matrix, Qwen3Config, Qwen3Qkv, Result, math};
use llama_tensor::{DType, GluOp, Graph, NodeId, Op, SortOrder, Tensor, TensorDesc, TensorError};

#[derive(Debug, Clone)]
pub struct Qwen3MoeConfig {
    /// `feed_forward` is the effective width of each expert, after the source's
    /// explicit expert-length / ordinary-length divided by used-count rule.
    pub attention: Qwen3Config,
    pub experts: usize,
    pub experts_used: usize,
}
impl Qwen3MoeConfig {
    pub fn validate(&self) -> Result<()> {
        self.attention.validate()?;
        if self.experts == 0
            || self.experts > 1024
            || self.experts_used == 0
            || self.experts_used > self.experts
        {
            return Err(Error::InvalidConfig(
                "Qwen3-MoE requires 1..=1024 experts and 1..=experts selected slots".into(),
            ));
        }
        self.attention
            .width
            .checked_mul(self.attention.feed_forward)
            .and_then(|n| n.checked_mul(self.experts))
            .and_then(|n| n.checked_mul(4))
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or_else(|| Error::InvalidConfig("Qwen3-MoE expert storage size overflow".into()))?;
        Ok(())
    }
    pub fn kv_width(&self) -> Result<usize> {
        self.attention.kv_width()
    }
}

#[derive(Debug, Clone)]
pub struct Qwen3MoeLayer {
    pub attention_norm: Vec<f32>,
    pub qkv: Qwen3Qkv,
    pub attention_output: Matrix,
    pub query_norm: Vec<f32>,
    pub key_norm: Vec<f32>,
    pub feed_forward_norm: Vec<f32>,
    pub router: Matrix,
    /// Immutable GGML-shaped `[input, output, expert, 1]` weight banks.
    pub gate: Tensor,
    pub up: Tensor,
    pub down: Tensor,
}
impl Qwen3MoeLayer {
    fn validate(&self, config: &Qwen3MoeConfig) -> Result<()> {
        let c = &config.attention;
        math::vector(
            &self.attention_norm,
            c.width,
            "Qwen3-MoE attention RMS weights",
        )?;
        math::vector(
            &self.feed_forward_norm,
            c.width,
            "Qwen3-MoE FFN RMS weights",
        )?;
        self.qkv.validate(c)?;
        self.attention_output
            .shape(c.width, c.query_width()?, "Qwen3-MoE attention output")?;
        math::vector(
            &self.query_norm,
            c.head_dim()?,
            "Qwen3-MoE query RMS weights",
        )?;
        math::vector(&self.key_norm, c.head_dim()?, "Qwen3-MoE key RMS weights")?;
        self.router
            .shape(config.experts, c.width, "Qwen3-MoE router")?;
        for (tensor, input, output, name) in [
            (&self.gate, c.width, c.feed_forward, "gate"),
            (&self.up, c.width, c.feed_forward, "up"),
            (&self.down, c.feed_forward, c.width, "down"),
        ] {
            if tensor.shape() != [input, output, config.experts, 1]
                || !tensor.desc().is_contiguous()
                || tensor.desc().nb[0] != tensor.dtype().type_size()
            {
                return Err(Error::Shape(format!("Qwen3-MoE {name} expert bank layout")));
            }
            llama_quant::matvec_activation_dtype(tensor.dtype())
                .map_err(|e| Error::Unsupported(format!("Qwen3-MoE {name} expert storage: {e}")))?;
            // Loader budgets account for every expert's logical decoded bytes.
            // Validation does not retain this temporary decoded copy.
            math::finite(
                &tensor.to_f32().map_err(tensor_error)?,
                "Qwen3-MoE expert weights",
            )?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct Qwen3MoeWeights {
    pub token_embedding: Matrix,
    pub layers: Vec<Qwen3MoeLayer>,
    pub output_norm: Vec<f32>,
    pub output: Option<Matrix>,
}

/// Observable source graph stages for independent routing/rounding fixtures.
/// Expert slots are the prefix of the native full descending argsort order.
#[derive(Debug, Clone)]
pub struct Qwen3MoeTrace {
    pub router_logits: Vec<f32>,
    pub probabilities: Vec<f32>,
    pub selected_experts: Vec<i32>,
    pub selected_weights: Vec<f32>,
    pub weighted_experts: Vec<f32>,
    pub output: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct Qwen3MoeModel {
    config: Qwen3MoeConfig,
    weights: Qwen3MoeWeights,
    fingerprint: u64,
}
impl Qwen3MoeModel {
    pub fn new(config: Qwen3MoeConfig, weights: Qwen3MoeWeights) -> Result<Self> {
        config.validate()?;
        if weights.layers.is_empty() || weights.layers.len() > 512 {
            return Err(Error::InvalidConfig(
                "Qwen3-MoE layer count must be 1..=512".into(),
            ));
        }
        let c = &config.attention;
        weights
            .token_embedding
            .shape(c.vocabulary, c.width, "Qwen3-MoE token embedding")?;
        math::vector(&weights.output_norm, c.width, "Qwen3-MoE output norm")?;
        if let Some(output) = &weights.output {
            output.shape(c.vocabulary, c.width, "Qwen3-MoE output")?;
        }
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
    pub fn config(&self) -> &Qwen3MoeConfig {
        &self.config
    }
    pub fn weights(&self) -> &Qwen3MoeWeights {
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
            return Some(
                self.weights
                    .output
                    .as_ref()
                    .unwrap_or(&self.weights.token_embedding),
            );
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
        normalize_heads(&mut query, &layer.query_norm, head_dim, c.rms_epsilon)?;
        normalize_heads(&mut key, &layer.key_norm, head_dim, c.rms_epsilon)?;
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
        let output = graph
            .evaluate(outputs.output)
            .map_err(tensor_error)?
            .to_f32()
            .map_err(tensor_error)?;
        math::add(&mut hidden, &output);
        adapters.control(index, &mut hidden);
        math::finite(&hidden, "Qwen3-MoE layer output")?;
        Ok(hidden)
    }
    pub(crate) fn finish_hidden(
        &self,
        hidden: &[f32],
        adapters: &AdapterSet,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let c = &self.config.attention;
        let embedding = math::rms_norm(hidden, &self.weights.output_norm, c.rms_epsilon)?;
        let output = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embedding);
        let logits = adapters.multiply("output.weight", output, &embedding)?;
        math::finite(&logits, "Qwen3-MoE logits")?;
        Ok((embedding, logits))
    }
    /// Execute one already-normalized expert input without adapters. This is
    /// the same maintained DAG used by decoder execution, with extra targets
    /// retained for independent native graph-stage comparisons.
    pub fn trace_experts(&self, index: usize, normalized_input: &[f32]) -> Result<Qwen3MoeTrace> {
        let layer = self.layer(index)?;
        math::vector(
            normalized_input,
            self.config.attention.width,
            "Qwen3-MoE expert input",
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
        let output = tensors[4].to_f32().map_err(tensor_error)?;
        math::finite(&output, "Qwen3-MoE expert output")?;
        Ok(Qwen3MoeTrace {
            router_logits: logits,
            probabilities: tensors[0].to_f32().map_err(tensor_error)?,
            selected_experts: tensors[1].to_i32().map_err(tensor_error)?,
            selected_weights: tensors[2].to_f32().map_err(tensor_error)?,
            weighted_experts: tensors[3].to_f32().map_err(tensor_error)?,
            output,
        })
    }
    fn layer(&self, index: usize) -> Result<&Qwen3MoeLayer> {
        self.weights
            .layers
            .get(index)
            .ok_or_else(|| Error::InvalidState("Qwen3-MoE layer index is outside the model".into()))
    }
    fn expert_graph(
        &self,
        layer: &Qwen3MoeLayer,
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
        let sum = graph.op(Op::SumRows, &[weights]).map_err(tensor_error)?;
        let sum = graph
            .op(
                Op::Clamp {
                    min: 6.103_515_6e-5,
                    max: f32::INFINITY,
                },
                &[sum],
            )
            .map_err(tensor_error)?;
        let weights = graph.op(Op::Div, &[weights, sum]).map_err(tensor_error)?;
        // Qwen3-MoE leaves expert_weights_scale at its frozen zero default.
        // Its loader never consumes a GGUF scale or SwiGLU-clamp override.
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
        hash.bytes(b"qwen3-moe-argsort-prefix-v1");
        let c = &self.config.attention;
        for value in [
            c.vocabulary,
            c.width,
            c.feed_forward,
            c.heads,
            c.head_dim,
            c.kv_heads,
            c.max_context,
            self.config.experts,
            self.config.experts_used,
            self.layer_count(),
        ] {
            hash.usize(value);
        }
        hash.floats(&[c.rms_epsilon, c.rope_base]);
        hash.matrix(&self.weights.token_embedding);
        hash.floats(&self.weights.output_norm);
        hash.usize(usize::from(self.weights.output.is_some()));
        if let Some(output) = &self.weights.output {
            hash.matrix(output);
        }
        for layer in &self.weights.layers {
            hash.floats(&layer.attention_norm);
            layer.qkv.fingerprint(&mut hash);
            hash.floats(&layer.query_norm);
            hash.floats(&layer.key_norm);
            hash.floats(&layer.feed_forward_norm);
            hash.matrix(&layer.attention_output);
            hash.matrix(&layer.router);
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
        other => Error::InvalidState(format!("Qwen3-MoE tensor graph: {other}")),
    }
}
