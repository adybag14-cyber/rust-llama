//! Metadata-only reverse expansion of the frozen GGML graph rules.
//!
//! Numerical work remains in the existing immutable CPU graph. Public tensor
//! aliases and transactional publication of retained storage belong to callers.
use crate::{DType, GluOp, Graph, NodeId, Op, Result, Tensor, TensorDesc, TensorError, UnaryOp};

#[derive(Clone, Debug)]
pub struct ForwardTensor {
    pub desc: TensorDesc,
    pub op: Option<Op>,
    pub sources: Vec<usize>,
    /// Raw CPY src[1], pruned from numerical inputs but retained for its
    /// reverse-time gradient-shape check. A direct GGML cast points this at
    /// itself; a numerical cast without raw metadata can use None.
    pub copy_destination: Option<usize>,
    pub parameter: bool,
    pub loss: bool,
    pub has_view_source: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct AccumulatorSpec {
    pub tensor: usize,
    pub desc: TensorDesc,
}

#[derive(Clone, Copy, Debug)]
pub struct BackwardLimits {
    pub max_plan_nodes: usize,
    pub max_storage_bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanNodeId(usize);

impl PlanNodeId {
    pub fn index(self) -> usize {
        self.0
    }
}

#[derive(Clone, Debug)]
pub enum PlannedValue {
    ForwardInput { tensor: usize },
    AccumulatorInput { accumulator: usize },
    Compute { op: Op, sources: Vec<PlanNodeId> },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlannedStorage {
    Forward {
        tensor: usize,
    },
    Fresh,
    View {
        source: PlanNodeId,
        byte_offset: usize,
    },
    Accumulator {
        accumulator: usize,
    },
}

#[derive(Clone, Debug)]
pub struct PlannedTensor {
    pub desc: TensorDesc,
    pub value: PlannedValue,
    pub storage: PlannedStorage,
    pub gradient_for: Option<usize>,
}

#[derive(Clone, Copy, Debug)]
pub struct GradientEvent {
    pub tensor: usize,
    pub gradient: PlanNodeId,
    pub accumulator: Option<usize>,
    /// Allocate through this exclusive plan index, then apply this rename and
    /// forward-expansion event before creating any later descriptor.
    pub after_nodes: usize,
}

#[derive(Debug)]
pub struct BackwardPlan {
    nodes: Vec<PlannedTensor>,
    gradients: Vec<Option<PlanNodeId>>,
    accumulator_outputs: Vec<Option<PlanNodeId>>,
    gradient_events: Vec<GradientEvent>,
    input_slots: Vec<(usize, TensorDesc)>,
    accumulator_descs: Vec<TensorDesc>,
    forward_len: usize,
}

#[derive(Debug)]
pub struct BackwardGraph {
    pub graph: Graph,
    pub nodes: Vec<NodeId>,
    pub gradients: Vec<Option<NodeId>>,
    pub accumulator_outputs: Vec<Option<NodeId>>,
}

fn require(value: bool, reason: &'static str) -> Result<()> {
    if value {
        Ok(())
    } else {
        Err(TensorError::Parameters(reason))
    }
}

fn filled<T: Clone>(len: usize, value: T) -> Result<Vec<T>> {
    let mut result = crate::reserved(len)?;
    result.resize(len, value);
    Ok(result)
}

impl BackwardPlan {
    pub fn build(
        forward: &[ForwardTensor],
        accumulators: &[AccumulatorSpec],
        limits: BackwardLimits,
    ) -> Result<Self> {
        require(
            !forward.is_empty(),
            "backward expansion requires a forward graph",
        )?;
        require(
            forward
                .len()
                .checked_add(accumulators.len())
                .ok_or(TensorError::Overflow)?
                <= limits.max_plan_nodes,
            "backward graph exceeds the configured node limit",
        )?;
        require(
            forward.iter().any(|node| node.parameter),
            "backward graph has no trainable parameters",
        )?;
        require(
            forward.iter().any(|node| node.loss),
            "backward graph has no training loss",
        )?;
        let forward_metadata = std::mem::size_of::<bool>()
            + std::mem::size_of::<Option<usize>>()
            + std::mem::size_of::<Option<PlanNodeId>>()
            + std::mem::size_of::<(usize, TensorDesc)>();
        let accumulator_metadata =
            std::mem::size_of::<Option<PlanNodeId>>() + std::mem::size_of::<TensorDesc>();
        let metadata = forward
            .len()
            .checked_mul(forward_metadata)
            .and_then(|bytes| {
                accumulators
                    .len()
                    .checked_mul(accumulator_metadata)
                    .and_then(|extra| bytes.checked_add(extra))
            })
            .ok_or(TensorError::Overflow)?;
        require(
            metadata <= limits.max_storage_bytes,
            "backward metadata exceeds the configured storage limit",
        )?;
        let mut needed = filled(forward.len(), false)?;
        let mut slots = filled(forward.len(), None)?;
        let mut builder = Builder {
            forward,
            needed: Vec::new(),
            slots: Vec::new(),
            limits,
            charged: metadata,
            plan: Self {
                nodes: Vec::new(),
                gradients: filled(forward.len(), None)?,
                accumulator_outputs: filled(accumulators.len(), None)?,
                gradient_events: Vec::new(),
                input_slots: Vec::new(),
                accumulator_descs: Vec::new(),
                forward_len: forward.len(),
            },
        };
        for (index, node) in forward.iter().enumerate() {
            node.desc.validate()?;
            require(
                !node.desc.ne.contains(&0),
                "backward tensors require positive dimensions",
            )?;
            require(
                node.sources.iter().all(|&source| source < index),
                "forward sources must precede their consumer",
            )?;
            let arity = node.op.as_ref().map_or(0, Op::arity);
            require(
                arity <= 10,
                "forward operation exceeds the frozen source-slot bound",
            )?;
            if node.sources.len() != arity {
                return Err(TensorError::InvalidArity {
                    expected: arity,
                    actual: node.sources.len(),
                });
            }
            require(
                !node.parameter || node.op.is_none(),
                "only input tensors can be parameters",
            )?;
            require(
                !node.loss || (node.desc.dtype == DType::F32 && node.desc.elements()? == 1),
                "loss tensors must be F32 scalars",
            )?;
            if let Some(destination) = node.copy_destination {
                require(
                    matches!(node.op, Some(Op::Copy { .. } | Op::Cast { .. }))
                        && destination <= index,
                    "raw copy destination must precede the copy or be the cast itself",
                )?;
            }
            validate_forward_geometry(node, forward, &builder.plan.nodes)?;
            // ggml_build_backward_expand skips I32 before flag propagation.
            if node.desc.dtype != DType::I32 {
                needed[index] = node.parameter || node.loss;
                for (role, &source) in node.sources.iter().enumerate() {
                    if ignore_source(node.op.as_ref(), role) || !needed[source] {
                        continue;
                    }
                    require(
                        matches!(forward[source].desc.dtype, DType::F32 | DType::F16),
                        "active backward source requires F32 or F16",
                    )?;
                    needed[index] = true;
                    // The source stops after the first active relevant source.
                    break;
                }
                require(
                    !needed[index] || !node.has_view_source || permitted_view(node.op.as_ref()),
                    "active in-place forward operation has no defined backward contract",
                )?;
            }
            let value = if let Some(op) = &node.op {
                builder.preflight_node(node.desc, node.sources.len(), Some(op))?;
                let mut sources = crate::reserved(node.sources.len())?;
                sources.extend(node.sources.iter().map(|&source| PlanNodeId(source)));
                PlannedValue::Compute {
                    op: op.clone(),
                    sources,
                }
            } else {
                builder
                    .plan
                    .input_slots
                    .try_reserve(1)
                    .map_err(|_| TensorError::AllocationFailed)?;
                builder.plan.input_slots.push((index, node.desc));
                PlannedValue::ForwardInput { tensor: index }
            };
            builder.push(node.desc, value, PlannedStorage::Forward { tensor: index })?;
        }
        for (slot, spec) in accumulators.iter().enumerate() {
            require(
                spec.tensor < forward.len() && slots[spec.tensor].is_none(),
                "unique valid accumulator target required",
            )?;
            spec.desc.validate()?;
            require(
                spec.desc == TensorDesc::contiguous(DType::F32, forward[spec.tensor].desc.ne)?,
                "accumulator requires the target shape and canonical contiguous F32 storage",
            )?;
            slots[spec.tensor] = Some(slot);
            builder
                .plan
                .accumulator_descs
                .try_reserve(1)
                .map_err(|_| TensorError::AllocationFailed)?;
            builder.plan.accumulator_descs.push(spec.desc);
            let id = builder.push(
                spec.desc,
                PlannedValue::AccumulatorInput { accumulator: slot },
                PlannedStorage::Accumulator { accumulator: slot },
            )?;
            if needed[spec.tensor] {
                builder.plan.gradients[spec.tensor] = Some(id);
                builder.plan.accumulator_outputs[slot] = Some(id);
            }
        }
        for (index, node) in forward.iter().enumerate() {
            require(
                !node.loss || slots[index].is_some(),
                "loss requires an explicit accumulator input",
            )?;
        }
        builder.needed = needed;
        builder.slots = slots;
        for index in (0..forward.len()).rev() {
            builder.backward(index)?;
        }
        Ok(builder.plan)
    }

    pub fn nodes(&self) -> &[PlannedTensor] {
        &self.nodes
    }
    pub fn gradients(&self) -> &[Option<PlanNodeId>] {
        &self.gradients
    }
    pub fn accumulator_outputs(&self) -> &[Option<PlanNodeId>] {
        &self.accumulator_outputs
    }
    pub fn gradient_events(&self) -> &[GradientEvent] {
        &self.gradient_events
    }

    pub fn instantiate(
        &self,
        forward_inputs: &[(usize, Tensor)],
        accumulators: &[Tensor],
    ) -> Result<BackwardGraph> {
        require(
            forward_inputs.len() == self.input_slots.len()
                && accumulators.len() == self.accumulator_descs.len(),
            "exact forward-input and accumulator snapshot census required",
        )?;
        let mut inputs = filled(self.forward_len, None)?;
        for (index, tensor) in forward_inputs {
            require(
                *index < self.forward_len && inputs[*index].is_none(),
                "unique valid forward snapshot index required",
            )?;
            let expected = self
                .input_slots
                .iter()
                .find(|(slot, _)| slot == index)
                .ok_or(TensorError::Parameters(
                    "snapshot supplied for a non-input tensor",
                ))?
                .1;
            require(
                *tensor.desc() == expected,
                "forward snapshot descriptor differs from the plan",
            )?;
            inputs[*index] = Some(tensor);
        }
        for (tensor, expected) in accumulators.iter().zip(&self.accumulator_descs) {
            require(
                tensor.desc() == expected,
                "accumulator snapshot descriptor differs from the plan",
            )?;
        }
        let mut graph = Graph::new();
        let mut nodes = crate::reserved(self.nodes.len())?;
        for planned in &self.nodes {
            let id = match &planned.value {
                PlannedValue::ForwardInput { tensor } => graph.input(
                    inputs[*tensor]
                        .ok_or(TensorError::Parameters("missing forward input snapshot"))?
                        .clone(),
                ),
                PlannedValue::AccumulatorInput { accumulator } => {
                    graph.input(accumulators[*accumulator].clone())
                }
                PlannedValue::Compute { op, sources } => {
                    let mut actual = crate::reserved(sources.len())?;
                    for source in sources {
                        actual.push(
                            *nodes
                                .get(source.0)
                                .ok_or(TensorError::InvalidNode(source.0))?,
                        );
                    }
                    let operation = match (op, planned.storage) {
                        // Retained native gradient accumulators make ACC
                        // in-place. Preserve that numerical ordering without
                        // mutating any caller-owned accumulator snapshot.
                        (Op::Acc { strides, offset }, PlannedStorage::Accumulator { .. }) => {
                            Op::AccInplace {
                                strides: *strides,
                                offset: *offset,
                            }
                        }
                        _ => op.clone(),
                    };
                    graph.op(operation, &actual)?
                }
            };
            nodes.push(id);
        }
        let mut gradients = crate::reserved(self.gradients.len())?;
        for id in &self.gradients {
            gradients.push(id.map(|id| nodes[id.0]));
        }
        let mut accumulator_outputs = crate::reserved(self.accumulator_outputs.len())?;
        for id in &self.accumulator_outputs {
            accumulator_outputs.push(id.map(|id| nodes[id.0]));
        }
        Ok(BackwardGraph {
            graph,
            nodes,
            gradients,
            accumulator_outputs,
        })
    }
}

fn ignore_source(op: Option<&Op>, role: usize) -> bool {
    matches!(
        (op, role),
        (Some(Op::Im2col { .. } | Op::Im2colBack { .. }), 0)
            | (Some(Op::Unary(UnaryOp::SGN | UnaryOp::STEP)), 0)
            | (
                Some(Op::GetRows | Op::GetRowsBack { .. } | Op::RopeExt { .. }),
                1
            )
    )
}

fn permitted_view(op: Option<&Op>) -> bool {
    matches!(
        op,
        Some(
            Op::Cast { .. }
                | Op::Copy { .. }
                | Op::SetRows
                | Op::View { .. }
                | Op::Reshape { .. }
                | Op::Permute { .. }
                | Op::Transpose
        )
    )
}

struct Builder<'a> {
    forward: &'a [ForwardTensor],
    needed: Vec<bool>,
    slots: Vec<Option<usize>>,
    limits: BackwardLimits,
    charged: usize,
    plan: BackwardPlan,
}

impl Builder<'_> {
    fn preflight_node(
        &self,
        desc: TensorDesc,
        source_count: usize,
        op: Option<&Op>,
    ) -> Result<usize> {
        desc.validate()?;
        require(
            self.plan.nodes.len() < self.limits.max_plan_nodes,
            "backward graph exceeds the configured node limit",
        )?;
        let embedded = match op {
            Some(Op::Rope { positions, .. }) => positions
                .len()
                .checked_mul(std::mem::size_of::<i32>())
                .ok_or(TensorError::Overflow)?,
            _ => 0,
        };
        let bytes = desc
            .byte_span()?
            .checked_add(std::mem::size_of::<PlannedTensor>())
            .and_then(|bytes| {
                source_count
                    .checked_mul(std::mem::size_of::<PlanNodeId>())
                    .and_then(|extra| bytes.checked_add(extra))
            })
            .and_then(|bytes| bytes.checked_add(embedded))
            .ok_or(TensorError::Overflow)?;
        let charged = self
            .charged
            .checked_add(bytes)
            .ok_or(TensorError::Overflow)?;
        require(
            charged <= self.limits.max_storage_bytes,
            "backward graph exceeds the configured storage limit",
        )?;
        Ok(charged)
    }

    fn push(
        &mut self,
        desc: TensorDesc,
        value: PlannedValue,
        storage: PlannedStorage,
    ) -> Result<PlanNodeId> {
        let (source_count, op) = match &value {
            PlannedValue::Compute { op, sources } => (sources.len(), Some(op)),
            _ => (0, None),
        };
        let charged = self.preflight_node(desc, source_count, op)?;
        self.plan
            .nodes
            .try_reserve(1)
            .map_err(|_| TensorError::AllocationFailed)?;
        let id = PlanNodeId(self.plan.nodes.len());
        self.plan.nodes.push(PlannedTensor {
            desc,
            value,
            storage,
            gradient_for: None,
        });
        self.charged = charged;
        Ok(id)
    }

    fn desc(&self, id: PlanNodeId) -> TensorDesc {
        self.plan.nodes[id.0].desc
    }

    fn emit(&mut self, op: Op, sources: &[PlanNodeId]) -> Result<PlanNodeId> {
        if sources.len() != op.arity() {
            return Err(TensorError::InvalidArity {
                expected: op.arity(),
                actual: sources.len(),
            });
        }
        require(
            sources.iter().all(|id| id.0 < self.plan.nodes.len()),
            "generated source must already exist",
        )?;
        let (desc, storage) = generated_geometry(&op, sources, &self.plan.nodes)?;
        self.preflight_node(desc, sources.len(), Some(&op))?;
        let mut owned = crate::reserved(sources.len())?;
        owned.extend_from_slice(sources);
        self.push(desc, PlannedValue::Compute { op, sources: owned }, storage)
    }

    fn publish(&mut self, tensor: usize, gradient: PlanNodeId, alias: bool) -> Result<()> {
        let charged = self
            .charged
            .checked_add(std::mem::size_of::<GradientEvent>())
            .ok_or(TensorError::Overflow)?;
        require(
            charged <= self.limits.max_storage_bytes,
            "gradient events exceed the configured storage limit",
        )?;
        self.plan
            .gradient_events
            .try_reserve(1)
            .map_err(|_| TensorError::AllocationFailed)?;
        let slot = self.slots[tensor];
        if alias && let Some(accumulator) = slot {
            self.plan.nodes[gradient.0].storage = PlannedStorage::Accumulator { accumulator };
        }
        self.plan.nodes[gradient.0].gradient_for = Some(tensor);
        self.plan.gradients[tensor] = Some(gradient);
        if let Some(accumulator) = slot {
            self.plan.accumulator_outputs[accumulator] = Some(gradient);
        }
        self.plan.gradient_events.push(GradientEvent {
            tensor,
            gradient,
            accumulator: slot,
            after_nodes: self.plan.nodes.len(),
        });
        self.charged = charged;
        Ok(())
    }

    fn add(&mut self, tensor: usize, contribution: PlanNodeId) -> Result<()> {
        let old = self.plan.gradients[tensor];
        let gradient = if let Some(old) = old {
            self.emit(Op::Add, &[old, contribution])?
        } else {
            contribution
        };
        self.publish(tensor, gradient, old.is_some())
    }

    fn sub(&mut self, tensor: usize, contribution: PlanNodeId) -> Result<()> {
        let old = self.plan.gradients[tensor];
        let gradient = if let Some(old) = old {
            self.emit(Op::Sub, &[old, contribution])?
        } else {
            self.emit(Op::Unary(UnaryOp::NEG), &[contribution])?
        };
        self.publish(tensor, gradient, old.is_some())
    }

    fn add1(&mut self, tensor: usize, contribution: PlanNodeId) -> Result<()> {
        let old = self.plan.gradients[tensor];
        let gradient = if let Some(old) = old {
            self.emit(Op::AddScalar, &[old, contribution])?
        } else {
            self.emit(
                Op::Repeat {
                    shape: self.forward[tensor].desc.ne,
                },
                &[contribution],
            )?
        };
        self.publish(tensor, gradient, old.is_some())
    }

    fn acc(
        &mut self,
        tensor: usize,
        contribution: PlanNodeId,
        strides: [usize; 3],
        offset: usize,
    ) -> Result<()> {
        let old = self.plan.gradients[tensor];
        let base = if let Some(old) = old {
            old
        } else {
            self.emit(
                Op::Scale {
                    scale: 0.0,
                    bias: 0.0,
                },
                &[PlanNodeId(tensor)],
            )?
        };
        let gradient = self.emit(Op::Acc { strides, offset }, &[base, contribution])?;
        self.publish(tensor, gradient, old.is_some())
    }

    fn shaped_view(
        &mut self,
        source: PlanNodeId,
        shape: [usize; 4],
        strides: [usize; 3],
        offset: usize,
    ) -> Result<PlanNodeId> {
        self.emit(
            Op::View {
                shape,
                strides: [
                    self.desc(source).dtype.type_size(),
                    strides[0],
                    strides[1],
                    strides[2],
                ],
                offset,
            },
            &[source],
        )
    }

    fn reshape(&mut self, source: PlanNodeId, shape: [usize; 4]) -> Result<PlanNodeId> {
        self.emit(Op::Reshape { shape }, &[source])
    }

    fn contiguous(&mut self, source: PlanNodeId) -> Result<PlanNodeId> {
        self.emit(Op::Contiguous, &[source])
    }
    fn mul(&mut self, a: PlanNodeId, b: PlanNodeId) -> Result<PlanNodeId> {
        self.emit(Op::Mul, &[a, b])
    }
    fn scale(&mut self, source: PlanNodeId, scale: f32) -> Result<PlanNodeId> {
        self.emit(Op::Scale { scale, bias: 0.0 }, &[source])
    }

    fn backward(&mut self, index: usize) -> Result<()> {
        let Some(grad) = self.plan.gradients[index] else {
            return Ok(());
        };
        let forward = self.forward;
        let node = &forward[index];
        let Some(op) = node.op.as_ref() else {
            return Ok(());
        };
        let mut source = [0; 3];
        let mut needs = [false; 3];
        for (role, &tensor) in node.sources.iter().take(3).enumerate() {
            source[role] = tensor;
            needs[role] = self.needed[tensor];
        }
        let [i0, i1, _] = source;
        let [n0, n1, n2] = needs;
        let [s0, s1, s2] = source.map(PlanNodeId);
        let current = PlanNodeId(index);
        match op {
            Op::Dup => {
                if n0 {
                    self.add(i0, grad)?;
                }
            }
            Op::Add | Op::Sub | Op::AddScalar => {
                if n0 {
                    self.add(i0, grad)?;
                }
                if n1 {
                    if matches!(op, Op::Sub) {
                        self.sub(i1, grad)?;
                    } else {
                        let contribution = if matches!(op, Op::AddScalar) {
                            self.emit(Op::Mean, &[grad])?
                        } else if forward[i0].desc.ne != forward[i1].desc.ne {
                            self.emit(
                                Op::RepeatBack {
                                    shape: forward[i1].desc.ne,
                                },
                                &[grad],
                            )?
                        } else {
                            grad
                        };
                        self.add(i1, contribution)?;
                    }
                }
            }
            Op::Acc { strides, offset } => {
                if n0 {
                    self.add(i0, grad)?;
                }
                if n1 {
                    let view = self.shaped_view(grad, forward[i1].desc.ne, *strides, *offset)?;
                    let contiguous = self.contiguous(view)?;
                    let contribution = self.reshape(contiguous, forward[i1].desc.ne)?;
                    self.add(i1, contribution)?;
                }
            }
            Op::Mul => {
                if n0 {
                    let contribution = self.mul(grad, s1)?;
                    self.add(i0, contribution)?;
                }
                if n1 {
                    let mut contribution = self.mul(s0, grad)?;
                    if forward[i0].desc.ne != forward[i1].desc.ne {
                        contribution = self.emit(
                            Op::RepeatBack {
                                shape: forward[i1].desc.ne,
                            },
                            &[contribution],
                        )?;
                    }
                    self.add(i1, contribution)?;
                }
            }
            Op::Div => {
                if n0 {
                    let contribution = self.emit(Op::Div, &[grad, s1])?;
                    self.add(i0, contribution)?;
                }
                if n1 {
                    let ratio = self.emit(Op::Div, &[current, s1])?;
                    let contribution = self.mul(grad, ratio)?;
                    self.sub(i1, contribution)?;
                }
            }
            Op::Square => {
                if n0 {
                    let product = self.mul(s0, grad)?;
                    let contribution = self.scale(product, 2.0)?;
                    self.add(i0, contribution)?;
                }
            }
            Op::Sqrt => {
                if n0 {
                    let ratio = self.emit(Op::Div, &[grad, current])?;
                    let contribution = self.scale(ratio, 0.5)?;
                    self.add(i0, contribution)?;
                }
            }
            Op::Log => {
                if n0 {
                    let contribution = self.emit(Op::Div, &[grad, s0])?;
                    self.add(i0, contribution)?;
                }
            }
            Op::Sin | Op::Cos => {
                if n0 {
                    let trigonometric = self.emit(
                        if matches!(op, Op::Sin) {
                            Op::Cos
                        } else {
                            Op::Sin
                        },
                        &[s0],
                    )?;
                    let contribution = self.mul(grad, trigonometric)?;
                    if matches!(op, Op::Sin) {
                        self.add(i0, contribution)?;
                    } else {
                        self.sub(i0, contribution)?;
                    }
                }
            }
            Op::Sum => {
                if n0 {
                    self.add1(i0, grad)?;
                }
            }
            Op::SumRows | Op::RepeatBack { .. } => {
                if n0 {
                    let contribution = self.emit(
                        Op::Repeat {
                            shape: forward[i0].desc.ne,
                        },
                        &[grad],
                    )?;
                    self.add(i0, contribution)?;
                }
            }
            Op::Mean => {
                if n0 {
                    let contribution = self.scale(grad, 1.0 / forward[i0].desc.ne[0] as f32)?;
                    self.add1(i0, contribution)?;
                }
            }
            Op::Repeat { .. } => {
                if n0 {
                    let contribution = self.emit(
                        Op::RepeatBack {
                            shape: forward[i0].desc.ne,
                        },
                        &[grad],
                    )?;
                    self.add(i0, contribution)?;
                }
            }
            Op::RmsNorm { epsilon } => {
                if n0 {
                    let contribution =
                        self.emit(Op::RmsNormBack { epsilon: *epsilon }, &[grad, s0])?;
                    self.add(i0, contribution)?;
                }
            }
            Op::MatMul => {
                if n0 {
                    let g = self.desc(grad);
                    let left = forward[i0].desc;
                    let right = forward[i1].desc;
                    require(
                        g.ne[2..] == right.ne[2..],
                        "matrix gradient must retain the right operand batches",
                    )?;
                    let mut contribution = self.emit(Op::OutProd, &[s1, grad])?;
                    let temporary = self.desc(contribution);
                    if temporary.ne != left.ne {
                        require(
                            temporary.ne[..2] == left.ne[..2] && temporary.ne[3] == 1,
                            "matrix left gradient cannot reduce the fourth axis",
                        )?;
                        require(
                            temporary.ne[2].is_multiple_of(left.ne[2]),
                            "matrix left gradient batch repetition differs",
                        )?;
                        let repetitions = temporary.ne[2] / left.ne[2];
                        let stride = temporary.nb[2]
                            .checked_mul(repetitions)
                            .ok_or(TensorError::Overflow)?;
                        contribution = self.shaped_view(
                            contribution,
                            [left.ne[0], left.ne[1], left.ne[2], repetitions],
                            [temporary.nb[1], stride, temporary.nb[2]],
                            0,
                        )?;
                        contribution =
                            self.emit(Op::RepeatBack { shape: left.ne }, &[contribution])?;
                    }
                    self.add(i0, contribution)?;
                }
                if n1 {
                    let transposed = self.emit(Op::Transpose, &[grad])?;
                    let contribution = self.emit(Op::OutProd, &[s0, transposed])?;
                    self.add(i1, contribution)?;
                }
            }
            Op::Scale { scale, .. } => {
                if n0 {
                    let contribution = self.scale(grad, *scale)?;
                    self.add(i0, contribution)?;
                }
            }
            Op::Set { strides, offset } => {
                if n0 || n1 {
                    require(
                        forward[i0].desc.dtype == node.desc.dtype,
                        "SET must retain the destination dtype",
                    )?;
                    require(
                        self.plan.gradients[i0]
                            .is_none_or(|id| self.desc(id).dtype == self.desc(grad).dtype),
                        "SET destination gradient dtype differs",
                    )?;
                    require(
                        !n1 || self.plan.gradients[i1]
                            .is_none_or(|id| self.desc(id).dtype == self.desc(grad).dtype),
                        "SET source gradient dtype differs",
                    )?;
                    let view = self.shaped_view(grad, forward[i1].desc.ne, *strides, *offset)?;
                    if n0 {
                        let negated = self.emit(Op::Unary(UnaryOp::NEG), &[view])?;
                        let contribution = self.emit(
                            Op::Acc {
                                strides: *strides,
                                offset: *offset,
                            },
                            &[grad, negated],
                        )?;
                        self.add(i0, contribution)?;
                    }
                    if n1 {
                        let contiguous = self.contiguous(view)?;
                        let contribution = self.reshape(contiguous, forward[i1].desc.ne)?;
                        self.add(i1, contribution)?;
                    }
                }
            }
            Op::Cast { .. } | Op::Copy { .. } => {
                if n0 {
                    let contribution = self.reshape(grad, forward[i0].desc.ne)?;
                    self.add(i0, contribution)?;
                }
            }
            Op::Contiguous | Op::ContiguousShape { .. } => {
                if n0 {
                    require(
                        self.plan.gradients[i0].is_none_or(|id| self.desc(id).is_contiguous())
                            && self.desc(grad).is_contiguous(),
                        "CONT backward requires contiguous gradients",
                    )?;
                    require(
                        node.desc.elements()? == forward[i0].desc.elements()?,
                        "CONT changed its element count",
                    )?;
                    let contribution = if node.desc.ne == forward[i0].desc.ne {
                        grad
                    } else {
                        self.reshape(grad, forward[i0].desc.ne)?
                    };
                    self.add(i0, contribution)?;
                }
            }
            Op::Reshape { .. } => {
                if n0 {
                    let contiguous = if self.desc(grad).is_contiguous() {
                        grad
                    } else {
                        self.contiguous(grad)?
                    };
                    let contribution = self.reshape(contiguous, forward[i0].desc.ne)?;
                    self.add(i0, contribution)?;
                }
            }
            Op::View { offset, .. } => {
                if n0 {
                    let mut offset = *offset;
                    let mut strides = [node.desc.nb[1], node.desc.nb[2], node.desc.nb[3]];
                    if let Some(old) = self.plan.gradients[i0]
                        && forward[i0].desc.dtype != self.desc(old).dtype
                    {
                        let before = forward[i0].desc.dtype.type_size();
                        let after = self.desc(old).dtype.type_size();
                        let convert = |value: usize| -> Result<usize> {
                            require(
                                value.is_multiple_of(before),
                                "VIEW gradient stride must contain complete source elements",
                            )?;
                            (value / before)
                                .checked_mul(after)
                                .ok_or(TensorError::Overflow)
                        };
                        offset = convert(offset)?;
                        for stride in &mut strides {
                            *stride = convert(*stride)?;
                        }
                    }
                    self.acc(i0, grad, strides, offset)?;
                }
            }
            Op::Permute { axes } => {
                if n0 {
                    let mut seen = [false; 4];
                    let mut inverse = [0; 4];
                    for (old, &new) in axes.iter().enumerate() {
                        require(new < 4 && !seen[new], "PERMUTE axes must be a permutation")?;
                        seen[new] = true;
                        inverse[new] = old;
                    }
                    let contribution = self.emit(Op::Permute { axes: inverse }, &[grad])?;
                    self.add(i0, contribution)?;
                }
            }
            Op::Transpose => {
                if n0 {
                    let contribution = self.emit(Op::Transpose, &[grad])?;
                    self.add(i0, contribution)?;
                }
            }
            Op::GetRows => {
                if n0 {
                    require(
                        forward[i0].desc.ne[2..] == [1, 1],
                        "GET_ROWS backward requires a matrix source",
                    )?;
                    let contribution = self.emit(
                        Op::GetRowsBack {
                            rows: forward[i0].desc.ne[1],
                        },
                        &[grad, s1],
                    )?;
                    self.add(i0, contribution)?;
                }
            }
            Op::DiagMask { past, .. } => {
                if n0 {
                    let contribution = self.emit(
                        Op::DiagMask {
                            past: *past,
                            zero: true,
                        },
                        &[grad],
                    )?;
                    self.add(i0, contribution)?;
                }
            }
            Op::Softmax { scale } => {
                if n0 {
                    let contribution =
                        self.emit(Op::SoftmaxBack { scale: *scale }, &[grad, current])?;
                    self.add(i0, contribution)?;
                }
            }
            Op::SoftmaxExt {
                scale,
                max_bias,
                with_mask,
                ..
            } => {
                if n0 {
                    let contribution = self.emit(
                        Op::SoftmaxBackExt {
                            scale: *scale,
                            max_bias: *max_bias,
                        },
                        &[grad, current],
                    )?;
                    self.add(i0, contribution)?;
                }
                require(
                    !*with_mask || !n1,
                    "backward pass for softmax masks is not defined",
                )?;
            }
            Op::RopeExt {
                options,
                with_factors,
            } => {
                if n0 {
                    let mut options = options.clone();
                    options.offset = 0;
                    if self.desc(grad).ne[2] == forward[i1].desc.ne[0] {
                        options.sections = [0; 4];
                    }
                    let contribution = if *with_factors {
                        self.emit(
                            Op::RopeBack {
                                options,
                                with_factors: true,
                            },
                            &[grad, s1, s2],
                        )?
                    } else {
                        self.emit(
                            Op::RopeBack {
                                options,
                                with_factors: false,
                            },
                            &[grad, s1],
                        )?
                    };
                    self.add(i0, contribution)?;
                }
                require(
                    !*with_factors || !n2,
                    "backward pass for rotary frequency factors is not defined",
                )?;
            }
            Op::Im2col { params, is_2d, .. } => {
                if n1 {
                    let contribution = self.emit(
                        Op::Im2colBack {
                            params: *params,
                            is_2d: *is_2d,
                            shape: forward[i1].desc.ne,
                        },
                        &[grad, s0],
                    )?;
                    self.add(i1, contribution)?;
                }
            }
            Op::Pool2d {
                mode,
                kernel,
                stride,
                padding,
            } => {
                if n0 {
                    let mut padding = *padding;
                    for value in &mut padding {
                        require(
                            value.is_finite()
                                && (*value as f64) >= i32::MIN as f64
                                && (*value as f64) <= i32::MAX as f64,
                            "pool padding must fit the frozen signed parameter",
                        )?;
                        *value = (*value as i32) as f32;
                    }
                    let contribution = self.emit(
                        Op::Pool2dBack {
                            mode: *mode,
                            kernel: *kernel,
                            stride: *stride,
                            padding,
                        },
                        &[grad, s0],
                    )?;
                    self.add(i0, contribution)?;
                }
            }
            Op::Unary(kind) => match *kind {
                UnaryOp::ABS | UnaryOp::RELU => {
                    if n0 {
                        let derivative = self.emit(
                            Op::Unary(if *kind == UnaryOp::ABS {
                                UnaryOp::SGN
                            } else {
                                UnaryOp::STEP
                            }),
                            &[s0],
                        )?;
                        let contribution = self.mul(derivative, grad)?;
                        self.add(i0, contribution)?;
                    }
                }
                UnaryOp::SGN | UnaryOp::STEP => {}
                UnaryOp::NEG => {
                    if n0 {
                        self.sub(i0, grad)?;
                    }
                }
                UnaryOp::SILU => {
                    if n0 {
                        let contribution = self.emit(Op::SiluBack, &[grad, s0])?;
                        self.add(i0, contribution)?;
                    }
                }
                UnaryOp::EXP => {
                    if n0 {
                        let contribution = self.mul(current, grad)?;
                        self.add(i0, contribution)?;
                    }
                }
                UnaryOp::EXPM1 | UnaryOp::SOFTPLUS => {
                    if n0 {
                        let derivative = self.emit(
                            Op::Unary(if *kind == UnaryOp::EXPM1 {
                                UnaryOp::EXP
                            } else {
                                UnaryOp::SIGMOID
                            }),
                            &[s0],
                        )?;
                        let contribution = self.mul(grad, derivative)?;
                        self.add(i0, contribution)?;
                    }
                }
                _ => {
                    return Err(TensorError::Unsupported(
                        "unary operation has no frozen backward rule",
                    ));
                }
            },
            Op::CrossEntropyLoss => {
                if n0 {
                    let contribution = self.emit(Op::CrossEntropyLossBack, &[grad, s0, s1])?;
                    self.add(i0, contribution)?;
                }
                require(!n1, "backward pass for cross-entropy labels is not defined")?;
            }
            Op::Glu { kind, .. } if *kind == GluOp::SWIGLU => {
                if n0 {
                    let product = self.mul(grad, s1)?;
                    let contribution = self.emit(Op::SiluBack, &[product, s0])?;
                    self.add(i0, contribution)?;
                }
                if n1 {
                    let activated = self.emit(Op::Unary(UnaryOp::SILU), &[s0])?;
                    let contribution = self.mul(activated, grad)?;
                    self.add(i1, contribution)?;
                }
            }
            Op::GluPacked { kind, .. } if *kind == GluOp::SWIGLU => {
                require(!n0, "backward pass requires split SwiGLU inputs")?;
            }
            _ => {
                return Err(TensorError::Unsupported(
                    "operation has no frozen backward rule",
                ));
            }
        }
        for &tensor in node
            .sources
            .iter()
            .take(3)
            .chain(node.copy_destination.iter())
        {
            if self.needed[tensor] {
                let gradient = self.plan.gradients[tensor].ok_or(TensorError::Parameters(
                    "active backward input has no defined gradient",
                ))?;
                require(
                    self.desc(gradient).ne == forward[tensor].desc.ne,
                    "backward contribution shape differs from its original input",
                )?;
            }
        }
        Ok(())
    }
}

fn repeats(small: [usize; 4], big: [usize; 4]) -> bool {
    small
        .into_iter()
        .zip(big)
        .all(|(small, big)| small != 0 && big != 0 && big.is_multiple_of(small))
}

/// Validate descriptors for the operations used by the frozen differentiation
/// rules, including operations that may be pruned on constant branches. Other
/// forward-only operations retain their caller-checked descriptors; they still
/// execute through the checked core kernel and have no invented derivative.
fn validate_forward_geometry(
    node: &ForwardTensor,
    forward: &[ForwardTensor],
    nodes: &[PlannedTensor],
) -> Result<()> {
    let Some(op) = &node.op else {
        return Ok(());
    };
    let mut ids = [PlanNodeId(0); 10];
    for (slot, &index) in ids.iter_mut().zip(&node.sources) {
        *slot = PlanNodeId(index);
    }
    let Some((mut expected, storage)) = known_geometry(op, &ids[..node.sources.len()], nodes)?
    else {
        return Ok(());
    };
    if let Some(destination) = node.copy_destination {
        let destination = forward[destination].desc;
        require(
            destination.is_contiguous()
                && destination.dtype == expected.dtype
                && destination.ne == expected.ne,
            "copy destination disagrees with its declared contiguous type and shape",
        )?;
        // Raw CPY preserves the destination strides, including irrelevant
        // singleton-axis strides; the core copy preserves its logical values.
        expected = destination;
    } else if node.has_view_source
        && !matches!(storage, PlannedStorage::View { .. })
        && !matches!(op, Op::Cast { .. } | Op::Copy { .. })
    {
        let original = nodes[ids[0].0].desc;
        require(
            original.dtype == expected.dtype && original.ne == expected.ne,
            "in-place forward operation changed its source type or shape",
        )?;
        expected = original;
    }
    require(
        node.desc == expected,
        "forward descriptor disagrees with the operation and its sources",
    )
}

fn generated_geometry(
    op: &Op,
    sources: &[PlanNodeId],
    nodes: &[PlannedTensor],
) -> Result<(TensorDesc, PlannedStorage)> {
    known_geometry(op, sources, nodes)?.ok_or(TensorError::Unsupported(
        "generated backward operation lacks checked descriptor geometry",
    ))
}

fn contiguous_after_row(desc: TensorDesc) -> Result<bool> {
    if desc.ne[0] != desc.dtype.block_size() && desc.nb[0] != desc.dtype.type_size() {
        return Ok(false);
    }
    let mut stride = desc.nb[1]
        .checked_mul(desc.ne[1])
        .ok_or(TensorError::Overflow)?;
    for axis in 2..4 {
        if desc.ne[axis] != 1 && desc.nb[axis] != stride {
            return Ok(false);
        }
        stride = stride
            .checked_mul(desc.ne[axis])
            .ok_or(TensorError::Overflow)?;
    }
    Ok(true)
}

fn convolution_axis(
    input: usize,
    kernel: usize,
    stride: i32,
    padding: i32,
    dilation: i32,
) -> Result<usize> {
    require(stride != 0, "convolution stride cannot be zero")?;
    let output =
        (input as i128 + 2 * i128::from(padding) - i128::from(dilation) * (kernel as i128 - 1) - 1)
            / i128::from(stride)
            + 1;
    require(
        output > 0 && output <= usize::MAX as i128,
        "convolution output dimension is invalid",
    )?;
    Ok(output as usize)
}

fn pool_axis(input: usize, kernel: usize, stride: usize, padding: f32) -> Result<usize> {
    require(
        kernel != 0 && stride != 0,
        "pool kernel and stride must be positive",
    )?;
    require(
        padding.is_finite() && padding > i32::MIN as f32 && padding < 2_147_483_648.0_f32,
        "pool padding must fit the frozen signed parameter",
    )?;
    // Preserve the frozen constructor's F32 expression before truncation.
    let output = (input as f32 + 2.0 * padding - kernel as f32) / stride as f32 + 1.0;
    require(
        output.is_finite() && (1.0..2_147_483_648.0_f32).contains(&output),
        "pool output dimension is invalid",
    )?;
    Ok(output as usize)
}

fn known_geometry(
    op: &Op,
    sources: &[PlanNodeId],
    nodes: &[PlannedTensor],
) -> Result<Option<(TensorDesc, PlannedStorage)>> {
    if sources.is_empty() {
        return Ok(None);
    }
    let a = nodes[sources[0].0].desc;
    let source = |role: usize| nodes[sources[role].0].desc;
    let fresh = |dtype, shape| {
        Ok(Some((
            TensorDesc::contiguous(dtype, shape)?,
            PlannedStorage::Fresh,
        )))
    };
    let view = |desc, offset| {
        Ok(Some((
            desc,
            PlannedStorage::View {
                source: sources[0],
                byte_offset: offset,
            },
        )))
    };
    match op {
        Op::Add | Op::Sub | Op::Mul | Op::Div => {
            require(
                repeats(source(1).ne, a.ne),
                "binary gradient operand cannot repeat into its destination",
            )?;
            fresh(a.dtype, a.ne)
        }
        Op::AddScalar => {
            require(
                source(1).elements()? == 1,
                "ADD1 gradient requires a scalar contribution",
            )?;
            require(
                a.nb[0] == a.dtype.type_size()
                    && a.nb[2] == a.nb[1].checked_mul(a.ne[1]).ok_or(TensorError::Overflow)?
                    && a.nb[3] == a.nb[2].checked_mul(a.ne[2]).ok_or(TensorError::Overflow)?,
                "ADD1 gradient requires padded one-dimensional rows",
            )?;
            fresh(a.dtype, a.ne)
        }
        Op::Scale { .. } => {
            require(
                a.ne[0] == a.dtype.block_size() || a.nb[0] == a.dtype.type_size(),
                "SCALE gradient requires contiguous scalar rows",
            )?;
            fresh(a.dtype, a.ne)
        }
        Op::Mean => fresh(DType::F32, [1, a.ne[1], a.ne[2], a.ne[3]]),
        Op::Sum => fresh(a.dtype, [1; 4]),
        Op::SumRows => fresh(a.dtype, [1, a.ne[1], a.ne[2], a.ne[3]]),
        Op::Repeat { shape } => {
            require(
                repeats(a.ne, *shape),
                "REPEAT gradient shape is not a repetition",
            )?;
            fresh(a.dtype, *shape)
        }
        Op::RepeatBack { shape } => {
            require(
                repeats(*shape, a.ne),
                "REPEAT_BACK gradient shape is not a divisor",
            )?;
            fresh(a.dtype, *shape)
        }
        Op::ContiguousShape { shape } | Op::Copy { dtype: _, shape } => {
            let dtype = if let Op::Copy { dtype, .. } = op {
                *dtype
            } else {
                a.dtype
            };
            let result = TensorDesc::contiguous(dtype, *shape)?;
            require(
                result.elements()? == a.elements()?,
                "copy or contiguous reshape changed element count",
            )?;
            Ok(Some((result, PlannedStorage::Fresh)))
        }
        Op::Cast { dtype } => fresh(*dtype, a.ne),
        Op::Reshape { shape } => {
            require(
                a.is_contiguous(),
                "RESHAPE gradient requires contiguous storage",
            )?;
            let desc = TensorDesc::contiguous(a.dtype, *shape)?;
            require(
                desc.elements()? == a.elements()?,
                "RESHAPE gradient changed element count",
            )?;
            view(desc, 0)
        }
        Op::Permute { axes } => {
            let mut seen = [false; 4];
            let mut ne = [0; 4];
            let mut nb = [0; 4];
            for (old, &new) in axes.iter().enumerate() {
                require(
                    new < 4 && !seen[new],
                    "PERMUTE gradient axes must be a permutation",
                )?;
                seen[new] = true;
                ne[new] = a.ne[old];
                nb[new] = a.nb[old];
            }
            view(TensorDesc::with_strides(a.dtype, ne, nb)?, 0)
        }
        Op::Transpose => view(
            TensorDesc::with_strides(
                a.dtype,
                [a.ne[1], a.ne[0], a.ne[2], a.ne[3]],
                [a.nb[1], a.nb[0], a.nb[2], a.nb[3]],
            )?,
            0,
        ),
        Op::View {
            shape,
            strides,
            offset,
        } => {
            let desc = TensorDesc::with_strides(a.dtype, *shape, *strides)?;
            require(
                offset.is_multiple_of(a.dtype.type_size()),
                "VIEW gradient offset must address a complete scalar",
            )?;
            require(
                offset
                    .checked_add(desc.byte_span()?)
                    .ok_or(TensorError::Overflow)?
                    <= a.byte_span()?,
                "VIEW gradient exceeds its source span",
            )?;
            view(desc, *offset)
        }
        Op::Acc { strides, offset }
        | Op::AccInplace { strides, offset }
        | Op::AccInplaceAliased {
            strides, offset, ..
        }
        | Op::Set { strides, offset }
        | Op::SetInplaceAliased {
            strides, offset, ..
        } => {
            let b = source(1);
            require(
                b.elements()? <= a.elements()?,
                "updated gradient has more elements than its destination",
            )?;
            require(
                *offset < 1 << 30 && strides.iter().all(|&stride| stride <= i32::MAX as usize),
                "gradient update byte parameters exceed the frozen signed representation",
            )?;
            if matches!(
                op,
                Op::Acc { .. } | Op::AccInplace { .. } | Op::AccInplaceAliased { .. }
            ) {
                require(
                    a.dtype == DType::F32 && b.dtype == DType::F32 && a.is_contiguous(),
                    "ACC gradient requires contiguous F32 destination and F32 contribution",
                )?;
            }
            let slice = TensorDesc::with_strides(
                a.dtype,
                b.ne,
                [a.dtype.type_size(), strides[0], strides[1], strides[2]],
            )?;
            require(
                offset
                    .checked_add(slice.byte_span()?)
                    .ok_or(TensorError::Overflow)?
                    <= a.byte_span()?,
                "gradient byte update exceeds its destination",
            )?;
            fresh(a.dtype, a.ne)
        }
        Op::MatMul | Op::OutProd => {
            let b = source(1);
            let outer = matches!(op, Op::OutProd);
            let contracted = usize::from(outer);
            require(
                a.ne[contracted] == b.ne[contracted]
                    && b.ne[2].is_multiple_of(a.ne[2])
                    && b.ne[3].is_multiple_of(a.ne[3]),
                "matrix operation dimensions cannot broadcast",
            )?;
            require(
                a.nb[0] <= a.nb[1],
                "matrix operation does not accept a transposed first operand",
            )?;
            // The constructor accepts a transposed second operand; some CPU
            // kernels reject it only when evaluated. Preserve that phase.
            fresh(
                DType::F32,
                if outer {
                    [a.ne[0], b.ne[0], b.ne[2], b.ne[3]]
                } else {
                    [a.ne[1], b.ne[1], b.ne[2], b.ne[3]]
                },
            )
        }
        Op::GetRows => {
            let indices = source(1);
            require(
                indices.dtype == DType::I32
                    && indices.ne[3] == 1
                    && a.ne[2] == indices.ne[1]
                    && a.ne[3] == indices.ne[2],
                "GET_ROWS indices do not match the source batch dimensions",
            )?;
            fresh(
                if a.dtype == DType::I32 {
                    DType::I32
                } else {
                    DType::F32
                },
                [a.ne[0], indices.ne[0], indices.ne[1], indices.ne[2]],
            )
        }
        Op::GetRowsBack { rows } => {
            let indices = source(1);
            require(
                a.ne[2..] == [1, 1] && indices.ne[1..] == [1, 1, 1] && indices.dtype == DType::I32,
                "GET_ROWS_BACK requires a matrix gradient and I32 vector indices",
            )?;
            require(
                *rows != 0,
                "GET_ROWS_BACK requires positive destination rows",
            )?;
            fresh(DType::F32, [a.ne[0], *rows, 1, 1])
        }
        Op::Im2col {
            params,
            is_2d,
            dtype,
        } => {
            let image = source(1);
            require(
                if *is_2d {
                    a.ne[2] == image.ne[2]
                } else {
                    a.ne[1] == image.ne[1] && image.ne[3] == 1
                },
                "IM2COL kernel and image channels disagree",
            )?;
            let width = convolution_axis(
                image.ne[0],
                a.ne[0],
                params.stride[0],
                params.padding[0],
                params.dilation[0],
            )?;
            let (channels, height, batches) = if *is_2d {
                (
                    a.ne[1].checked_mul(a.ne[2]).ok_or(TensorError::Overflow)?,
                    convolution_axis(
                        image.ne[1],
                        a.ne[1],
                        params.stride[1],
                        params.padding[1],
                        params.dilation[1],
                    )?,
                    image.ne[3],
                )
            } else {
                (a.ne[1], image.ne[2], 1)
            };
            fresh(
                *dtype,
                [
                    a.ne[0].checked_mul(channels).ok_or(TensorError::Overflow)?,
                    width,
                    height,
                    batches,
                ],
            )
        }
        Op::Im2colBack { shape, .. } => fresh(DType::F32, *shape),
        Op::Pool2d {
            kernel,
            stride,
            padding,
            ..
        } => fresh(
            DType::F32,
            [
                pool_axis(a.ne[0], kernel[0], stride[0], padding[0])?,
                pool_axis(a.ne[1], kernel[1], stride[1], padding[1])?,
                a.ne[2],
                a.ne[3],
            ],
        ),
        Op::Pool2dBack { .. } => fresh(DType::F32, source(1).ne),
        Op::CrossEntropyLoss => {
            require(
                a.ne == source(1).ne,
                "cross-entropy logits and labels must have the same shape",
            )?;
            fresh(a.dtype, [1; 4])
        }
        Op::CrossEntropyLossBack => {
            require(
                a.elements()? == 1 && source(1).ne == source(2).ne,
                "cross-entropy backward requires a scalar seed and matching logits/labels",
            )?;
            fresh(source(1).dtype, source(1).ne)
        }
        Op::Softmax { .. } | Op::SoftmaxExt { .. } => {
            require(a.is_contiguous(), "softmax requires a contiguous source")?;
            if let Op::SoftmaxExt {
                max_bias,
                with_mask,
                with_sinks,
                ..
            } = op
            {
                require(
                    *max_bias <= 0.0 || max_bias.is_nan() || *with_mask,
                    "positive softmax bias requires a mask",
                )?;
                if *with_mask {
                    let mask = source(1);
                    require(
                        matches!(mask.dtype, DType::F16 | DType::F32)
                            && mask.is_contiguous()
                            && mask.ne[0] == a.ne[0]
                            && mask.ne[1] >= a.ne[1]
                            && a.ne[2].is_multiple_of(mask.ne[2])
                            && a.ne[3].is_multiple_of(mask.ne[3]),
                        "softmax mask type, layout or dimensions disagree",
                    )?;
                }
                if *with_sinks {
                    let sinks = source(1 + usize::from(*with_mask));
                    require(
                        sinks.dtype == DType::F32 && sinks.ne[0] == a.ne[2],
                        "softmax sinks must contain one F32 value per head",
                    )?;
                }
            }
            fresh(a.dtype, a.ne)
        }
        Op::RopeExt {
            options,
            with_factors,
        } => {
            let positions = source(1);
            let multiple = if options.mode as u32 & 8 == 0 { 1 } else { 4 };
            require(
                positions.dtype == DType::I32
                    && positions.ne[1..] == [1, 1, 1]
                    && positions.ne[0]
                        == a.ne[2].checked_mul(multiple).ok_or(TensorError::Overflow)?,
                "rotary positions do not match the source token dimension",
            )?;
            if *with_factors {
                let factors = source(2);
                require(
                    factors.dtype == DType::F32 && factors.ne[0] >= options.dimensions / 2,
                    "rotary frequency factors do not cover the rotated dimensions",
                )?;
            }
            fresh(a.dtype, a.ne)
        }
        Op::Glu { .. } | Op::GluPacked { .. } => {
            require(
                contiguous_after_row(a)?,
                "GLU requires contiguous higher dimensions",
            )?;
            let mut shape = a.ne;
            if matches!(op, Op::Glu { .. }) {
                let b = source(1);
                require(
                    b.dtype == a.dtype && b.ne == a.ne && contiguous_after_row(b)?,
                    "split GLU inputs must have the same type, shape and higher-dimensional layout",
                )?;
            } else {
                shape[0] /= 2;
                require(shape[0] != 0, "packed GLU requires a nonempty half row")?;
            }
            fresh(a.dtype, shape)
        }
        Op::Dup
        | Op::Contiguous
        | Op::Square
        | Op::Sqrt
        | Op::Log
        | Op::Sin
        | Op::Cos
        | Op::Unary(_)
        | Op::RmsNorm { .. }
        | Op::Norm { .. }
        | Op::SiluBack
        | Op::RmsNormBack { .. }
        | Op::SoftmaxBack { .. }
        | Op::SoftmaxBackExt { .. }
        | Op::RopeBack { .. }
        | Op::DiagMask { .. } => fresh(a.dtype, a.ne),
        _ => Ok(None),
    }
}
