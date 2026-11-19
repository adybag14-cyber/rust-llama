//! RPC admission and publication for the fixed contiguous F32 cohort.
//!
//! All arithmetic is performed by the shared tensor engine. The RPC graph is
//! still cached as wire descriptors: replay imports the current session bytes.
//! In particular, F32 MUL_MAT follows the shared scalar profile (F32 products,
//! F64 accumulation), not a claim of every upstream SIMD reduction profile.
use super::{Graph, RpcTensor, ServerSession};
use crate::{Error, Result};
use llama_tensor::{DType, Graph as TensorGraph, Op, Tensor, TensorDesc, TensorError};
use std::collections::{HashMap, HashSet};
use std::ops::Range;

struct PlannedTensor<'a> {
    wire: &'a RpcTensor,
    desc: TensorDesc,
    buffer: u64,
    range: Range<usize>,
}
impl PlannedTensor<'_> {
    fn bytes(&self) -> usize {
        self.range.len()
    }
    fn active(&self) -> bool {
        self.wire.op != 0 && self.wire.flags & 16 != 0
    }
}
struct PlannedNode {
    id: u64,
    operation: Option<Op>,
    inputs: Vec<u64>,
}
struct Plan<'a> {
    tensors: HashMap<u64, PlannedTensor<'a>>,
    nodes: Vec<PlannedNode>,
}

fn tensor_error(error: TensorError) -> Error {
    Error::Protocol(format!("shared tensor execution: {error}"))
}
fn payload_add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .ok_or(Error::Bounds("graph tensor workspace overflow"))
}
fn payload_mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or(Error::Bounds("graph tensor workspace overflow"))
}

impl ServerSession {
    fn prepare<'a>(&self, graph: &'a Graph) -> Result<Plan<'a>> {
        let mut tensors = HashMap::new();
        let mut retained_bytes = 0usize;
        let mut temporary_bytes = 0usize;
        for tensor in &graph.tensors {
            if tensor.id == 0 || tensors.contains_key(&tensor.id) {
                return Err(Error::Protocol("zero/duplicate graph tensor ID".into()));
            }
            let (buffer, range) = self.region(tensor, 0, tensor.byte_len()?)?;
            if tensor.ne.contains(&0) {
                return Err(Error::Bounds("graph tensors must have positive dimensions"));
            }
            if !tensor.is_contiguous_f32() {
                return Err(Error::Unsupported("RPC graph supports contiguous F32 only"));
            }
            if tensor.view_src != 0 || tensor.view_offs != 0 {
                return Err(Error::Unsupported("RPC graph view aliases"));
            }
            let desc = TensorDesc::contiguous(DType::F32, tensor.ne.map(|n| n as usize))
                .map_err(tensor_error)?;
            if desc.byte_span().map_err(tensor_error)? != range.len() {
                return Err(Error::Bounds("graph descriptor payload size mismatch"));
            }
            retained_bytes = payload_add(retained_bytes, range.len())?;
            if retained_bytes > self.limits.max_total_buffer_bytes {
                return Err(Error::Bounds("graph descriptor workspace limit"));
            }
            // Import moves a Vec into an Arc slice. The Arc payload is charged
            // in retained_bytes; its still-live source Vec needs this extra.
            temporary_bytes = temporary_bytes.max(range.len());
            tensors.insert(
                tensor.id,
                PlannedTensor {
                    wire: tensor,
                    desc,
                    buffer,
                    range,
                },
            );
        }

        let mut node_ids = HashSet::new();
        for id in &graph.nodes {
            if !node_ids.insert(*id) {
                return Err(Error::Protocol("duplicate graph execution node".into()));
            }
            let tensor = tensors
                .get(id)
                .ok_or_else(|| Error::Protocol("missing graph node descriptor".into()))?;
            if tensor.active() {
                for other in tensors.values() {
                    if other.wire.id != *id
                        && other.buffer == tensor.buffer
                        && tensor.range.start < other.range.end
                        && other.range.start < tensor.range.end
                    {
                        return Err(Error::Unsupported("RPC graph overlapping tensor storage"));
                    }
                }
            }
        }

        let mut seen = HashSet::new();
        let mut nodes = Vec::new();
        let mut staged_bytes = 0usize;
        let mut work = 0u64;
        for id in &graph.nodes {
            let tensor = &tensors[id];
            // Keep metadata-source validation as well as numerical dependencies.
            // In particular CPY's optional self metadata edge is still excluded;
            // this integration does not weaken the existing cycle boundary.
            for source in tensor.wire.src.iter().filter(|&&id| id != 0) {
                let input = tensors
                    .get(source)
                    .ok_or_else(|| Error::Protocol("missing graph source descriptor".into()))?;
                if input.active() && !seen.contains(source) {
                    return Err(Error::Protocol(
                        "graph sources must precede consumer; cycle or missing execution node"
                            .into(),
                    ));
                }
            }
            let (operation, inputs) = if tensor.active() {
                let (operation, inputs, scratch) = lower(tensor, &tensors)?;
                temporary_bytes = temporary_bytes.max(scratch);
                staged_bytes = payload_add(staged_bytes, tensor.bytes())?;
                let elements = u64::try_from(tensor.desc.elements().map_err(tensor_error)?)
                    .map_err(|_| Error::Bounds("graph work overflow"))?;
                work = work
                    .checked_add(elements)
                    .ok_or(Error::Bounds("graph work overflow"))?;
                if tensor.wire.op == 29 {
                    let k = u64::from(tensors[&inputs[0]].wire.ne[0]);
                    work = work
                        .checked_add(
                            elements
                                .checked_mul(k)
                                .ok_or(Error::Bounds("matmul work overflow"))?,
                        )
                        .ok_or(Error::Bounds("graph work overflow"))?;
                }
                if work > self.limits.max_graph_operations {
                    return Err(Error::Bounds("graph work limit"));
                }
                (Some(operation), inputs)
            } else {
                (None, Vec::new())
            };
            seen.insert(*id);
            nodes.push(PlannedNode {
                id: *id,
                operation,
                inputs,
            });
        }

        // Payload proof for this exact cohort, with A/B/O in F32 bytes:
        // retained <= sum(all descriptor spans); staged <= sum(active outputs).
        // Extra kernel payload, excluding the final Arc already in retained:
        // COPY O; typed unary 2O; SCALE A+2O; binary A+B+2O;
        // MUL_MAT 2A+B+2O (contiguous left, decoded left/right, F32 output
        // and output encoding). Vec-to-Arc overlap is included. Shared Graph
        // input/output clones only clone Arcs. Imports need one extra span.
        // Adding the largest extra even to the entire staging phase is a
        // conservative bound. The 3-node per-operation DAG, wire descriptors,
        // hash tables and allocator overhead are metadata, separately bounded
        // by the node/tensor/frame limits, and are not claimed as payload/RSS.
        let workspace = payload_add(payload_add(retained_bytes, staged_bytes)?, temporary_bytes)?;
        if workspace > self.limits.max_graph_workspace_bytes {
            return Err(Error::Bounds("graph tensor workspace limit"));
        }
        Ok(Plan { tensors, nodes })
    }

    fn import(&self, tensor: &PlannedTensor<'_>) -> Result<Tensor> {
        let source = &self.allocation(tensor.buffer)?.bytes[tensor.range.clone()];
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(source.len())
            .map_err(|_| Error::Bounds("graph tensor import allocation failed"))?;
        bytes.extend_from_slice(source);
        Tensor::from_bytes(tensor.desc, bytes).map_err(tensor_error)
    }

    pub(super) fn execute(&mut self, graph: &Graph) -> Result<()> {
        // All descriptors, source roles, order, output ranges and resource
        // charges are checked before importing or computing any tensor data.
        let plan = self.prepare(graph)?;
        let mut values: HashMap<u64, Tensor> = HashMap::new();
        for node in &plan.nodes {
            let destination = &plan.tensors[&node.id];
            let result = if let Some(operation) = &node.operation {
                let mut engine = TensorGraph::new();
                let mut inputs = Vec::new();
                for id in &node.inputs {
                    if let std::collections::hash_map::Entry::Vacant(entry) = values.entry(*id) {
                        entry.insert(self.import(&plan.tensors[id])?);
                    }
                    inputs.push(engine.input(values[id].clone()));
                }
                let target = engine
                    .op(operation.clone(), &inputs)
                    .map_err(tensor_error)?;
                engine.evaluate(target).map_err(tensor_error)?
            } else if let Some(value) = values.get(&node.id) {
                value.clone()
            } else {
                self.import(destination)?
            };
            if result.dtype() != DType::F32
                || result.shape() != destination.desc.ne
                || result.desc() != &destination.desc
            {
                return Err(Error::Bounds("shared graph output descriptor mismatch"));
            }
            values.insert(node.id, result);
        }

        let mut staged = Vec::new();
        for node in &plan.nodes {
            if node.operation.is_some() {
                let destination = &plan.tensors[&node.id];
                let bytes = values[&node.id].to_bytes().map_err(tensor_error)?;
                if bytes.len() != destination.range.len() {
                    return Err(Error::Bounds("shared graph output payload size mismatch"));
                }
                staged.push((destination.buffer, destination.range.clone(), bytes));
            }
        }
        // All payload materialization and range validation precede the first
        // write. No fallible lookup, conversion or allocation remains here.
        for (buffer, range, bytes) in staged {
            self.allocations
                .get_mut(&buffer)
                .expect("preflighted allocation remains owned by this session")
                .bytes[range]
                .copy_from_slice(&bytes);
        }
        Ok(())
    }
}

fn lower(
    destination: &PlannedTensor<'_>,
    tensors: &HashMap<u64, PlannedTensor<'_>>,
) -> Result<(Op, Vec<u64>, usize)> {
    let wire = destination.wire;
    let a = tensors
        .get(&wire.src[0])
        .ok_or_else(|| Error::Protocol("operation requires src0".into()))?;
    let output = destination.bytes();
    let mut inputs = vec![wire.src[0]];
    let (operation, scratch) = match wire.op {
        1 | 34 | 35 => {
            if a.bytes() != output {
                return Err(Error::Bounds("copy graph shape mismatch"));
            }
            (
                Op::Copy {
                    dtype: DType::F32,
                    shape: destination.desc.ne,
                },
                output,
            )
        }
        2 | 4 | 6 | 7 | 8 => {
            let b = tensors
                .get(&wire.src[1])
                .ok_or_else(|| Error::Protocol("binary operation requires src1".into()))?;
            if a.desc.ne != destination.desc.ne
                || (wire.op == 4 && b.bytes() != 4)
                || (0..4).any(|d| !wire.ne[d].is_multiple_of(b.wire.ne[d]))
            {
                return Err(Error::Bounds("binary broadcast shape mismatch"));
            }
            inputs.push(wire.src[1]);
            let operation = match wire.op {
                2 => Op::Add,
                4 => Op::AddScalar,
                6 => Op::Sub,
                7 => Op::Mul,
                8 => Op::Div,
                _ => unreachable!(),
            };
            (
                operation,
                payload_add(payload_add(a.bytes(), b.bytes())?, payload_mul(2, output)?)?,
            )
        }
        9 | 10 | 11 | 12 | 13 | 32 => {
            if a.desc.ne != destination.desc.ne {
                return Err(Error::Bounds("unary shape mismatch"));
            }
            if wire.op == 32 && wire.op_params[2..].iter().any(|&word| word != 0) {
                return Err(Error::Unsupported("SCALE extra parameters"));
            }
            let operation = match wire.op {
                9 => Op::Square,
                10 => Op::Sqrt,
                11 => Op::Log,
                12 => Op::Sin,
                13 => Op::Cos,
                32 => Op::Scale {
                    scale: f32::from_bits(wire.op_params[0] as u32),
                    bias: f32::from_bits(wire.op_params[1] as u32),
                },
                _ => unreachable!(),
            };
            let scratch = payload_mul(2, output)?;
            (
                operation,
                if wire.op == 32 {
                    payload_add(a.bytes(), scratch)?
                } else {
                    scratch
                },
            )
        }
        29 => {
            let b = tensors
                .get(&wire.src[1])
                .ok_or_else(|| Error::Protocol("MUL_MAT requires src1".into()))?;
            if a.wire.ne[0] != b.wire.ne[0]
                || !b.wire.ne[2].is_multiple_of(a.wire.ne[2])
                || !b.wire.ne[3].is_multiple_of(a.wire.ne[3])
                || wire.ne != [a.wire.ne[1], b.wire.ne[1], b.wire.ne[2], b.wire.ne[3]]
            {
                return Err(Error::Bounds("MUL_MAT dimensions/broadcast mismatch"));
            }
            if wire.op_params.iter().any(|&word| word != 0) {
                return Err(Error::Unsupported("MUL_MAT precision/hint parameters"));
            }
            inputs.push(wire.src[1]);
            (
                Op::MatMul,
                payload_add(
                    payload_add(payload_mul(2, a.bytes())?, b.bytes())?,
                    payload_mul(2, output)?,
                )?,
            )
        }
        _ => {
            return Err(Error::Unsupported(
                "RPC graph operation outside shared F32 cohort",
            ));
        }
    };
    Ok((operation, inputs, scratch))
}

#[cfg(test)]
#[path = "shared_tests.rs"]
mod tests;
