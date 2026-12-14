use crate::{DType, GluOp, OpCode, Result, RopeBackOptions, Tensor, TensorError, UnaryOp};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
static NEXT_GRAPH: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NodeId {
    index: usize,
    graph: u64,
}
impl NodeId {
    pub fn index(self) -> usize {
        self.index
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopeMode {
    Normal,
    NeoX,
}

/// Numeric values match the frozen ggml_tri_type enum.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Triangle {
    UpperDiagonal = 0,
    Upper = 1,
    LowerDiagonal = 2,
    Lower = 3,
}

/// Numeric values match ggml_sort_order.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SortOrder {
    Ascending = 0,
    Descending = 1,
}

/// Signed frozen convolution parameters, in width/height order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Conv2dParams {
    pub stride: [i32; 2],
    pub padding: [i32; 2],
    pub dilation: [i32; 2],
}
/// Signed frozen convolution parameters, in width/height/depth order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Conv3dParams {
    pub stride: [i32; 3],
    pub padding: [i32; 3],
    pub dilation: [i32; 3],
}
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolMode {
    Max = 0,
    Average = 1,
}
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResizeMode {
    Nearest = 0,
    Bilinear = 1,
    Bicubic = 2,
}

/// Only these explicitly modeled operations can be submitted to this executor.
/// Registry entries without a variant remain pending implementation.
#[derive(Clone, Debug)]
pub enum Op {
    /// Out-of-place Rust callback with the first input's type and shape.
    MapCustom1 {
        kernel: crate::CustomKernel,
        options: crate::CustomOptions,
    },
    MapCustom2 {
        kernel: crate::CustomKernel,
        options: crate::CustomOptions,
    },
    MapCustom3 {
        kernel: crate::CustomKernel,
        options: crate::CustomOptions,
    },
    /// Explicit output and zero through nine immutable input tensors.
    Custom {
        kernel: crate::CustomKernel,
        options: crate::CustomOptions,
        dtype: DType,
        shape: [usize; 4],
        input_count: usize,
    },
    /// F32 source AdamW step. Primary output is weights; use Graph::adamw_step
    /// to retain the two updated moment outputs from the same execution.
    OptStepAdamW {
        limits: crate::OptimizerLimits,
    },
    /// F32 source SGD step; returns a new owned parameter snapshot.
    OptStepSgd {
        limits: crate::OptimizerLimits,
    },
    /// Original extended forward rotation: values, I32 positions, optional F32 factors.
    RopeExt {
        options: crate::RopeExtOptions,
        with_factors: bool,
    },
    /// F32 logits, optional F32/F16 mask, optional F32 sinks.
    SoftmaxExt {
        scale: f32,
        max_bias: f32,
        with_mask: bool,
        with_sinks: bool,
    },
    /// Original backward rotation: values, I32 positions, optional F32 factors.
    RopeBack {
        options: RopeBackOptions,
        with_factors: bool,
    },
    /// Inputs: F32 query, native-decoder keys, F32 weights and F16 mask.
    /// Scalar original Lightning Indexer; returns [keys,tokens,1,streams].
    LightningIndexer,
    /// Inputs: Q, K, V, scalar/vector gate, beta and initial state.
    /// Returns attention scores followed by reverse-time state snapshots.
    GatedDeltaNet {
        snapshots: usize,
    },
    /// Inputs: 24 mix channels, scales and base. Four-stream normalization.
    Dsv4HcComb {
        epsilon: f32,
        iterations: usize,
    },
    /// Reduce hyper-connection streams with per-stream weights.
    Dsv4HcPre,
    /// Reduce hyper-connection streams with per-channel sigmoid gates.
    Dsv4HcPreGated {
        scale: f32,
    },
    /// Inputs: X, residual streams, post weights and optional mixing matrix.
    Dsv4HcPost {
        with_comb: bool,
    },
    /// Source flat-layout partition into padded square windows, F32.
    WindowPartition {
        window: usize,
    },
    /// Source flat-layout assembly; crop to the explicit original image size.
    WindowUnpartition {
        width: usize,
        height: usize,
        window: usize,
    },
    /// Copy source F16/BF16 raw words into the original constructor's F16 output.
    GetRelativePosition {
        query: usize,
        key: usize,
    },
    /// Inputs: attention scores, width and height relative positions, all F32.
    AddRelativePosition,
    /// Inputs: lower-triangular A, RHS B. Left solve with non-unit diagonal.
    SolveTriangular,
    /// F32 logits and labels; preserve one native worker's reduction order.
    CrossEntropyLoss,
    /// Inputs: scalar output gradient, F32 logits, F32 labels.
    CrossEntropyLossBack,
    /// Inputs: sliding convolution window, per-channel weights. F32 output.
    /// Preserves the original one-worker flattened weight row addressing.
    SsmConv,
    /// Inputs: state, X, delta, A, B, C, I32 state sequence IDs.
    /// Returns flattened Y followed by final state, then reverse-time snapshots.
    SsmScan {
        snapshots: usize,
    },
    /// Inputs: K, V, receptance, time-first, time-decay, initial state.
    /// Returns token output followed by final head-matrix states.
    RwkvWkv6,
    /// Inputs: K, V, Q, gate, initial state; returns output and final state.
    GatedLinearAttn {
        scale: f32,
    },
    /// Inputs: R, W, K, V, A, B, initial state; returns output and final state.
    RwkvWkv7,
    /// Inputs: Q, K, V, then enabled mask, sinks and I32 row map.
    /// Calls the shared native-profile kernel with actual scoped workers.
    FlashAttnExt {
        options: crate::FlashAttentionOptions,
        with_mask: bool,
        with_sinks: bool,
        with_rows: bool,
    },
    /// Inputs: kernel metadata, image. Preserves the frozen CPU address policy.
    Im2col {
        params: Conv2dParams,
        is_2d: bool,
        dtype: DType,
    },
    /// Inputs: gradient, kernel metadata, matching the actual frozen CPU kernel.
    Im2colBack {
        params: Conv2dParams,
        is_2d: bool,
        shape: [usize; 4],
    },
    Im2col3d {
        params: Conv3dParams,
        input_channels: usize,
        dtype: DType,
    },
    Col2im1d {
        stride: usize,
        output_channels: usize,
        padding: usize,
    },
    /// Source supports zero padding and unit dilation only.
    ConvTranspose1d {
        stride: usize,
    },
    /// Direct CONV_2D operation, distinct from the im2col/matmul graph helper.
    Conv2d {
        params: Conv2dParams,
    },
    /// Batch and output-channel counts are derived from the packed axis 3.
    Conv3d {
        params: Conv3dParams,
        input_channels: usize,
    },
    Conv2dDepthwise {
        params: Conv2dParams,
    },
    /// Source transpose-2D constructor supports zero padding only.
    ConvTranspose2d {
        stride: usize,
    },
    Pool1d {
        mode: PoolMode,
        kernel: usize,
        stride: usize,
        padding: i32,
    },
    /// Fractional pads affect constructor geometry, then truncate for addressing.
    Pool2d {
        mode: PoolMode,
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [f32; 2],
    },
    /// Inputs: output gradient, original forward input. F32 result.
    Pool2dBack {
        mode: PoolMode,
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [f32; 2],
    },
    Resize {
        shape: [usize; 4],
        mode: ResizeMode,
        align_corners: bool,
        antialias: bool,
    },
    Dup,
    /// Inputs: values, expert bias rows, I32 expert indices. -1 copies a row.
    AddId,
    /// Inputs: expert matrices, activation rows, I32 expert indices.
    MatMulId,
    /// As MatMulId, with a fourth F32 input scaling the weight tensor
    /// globally, per expert, or per (output channel, expert).
    MatMulIdScaled,
    /// Inputs: destination, replacement rows, I32/I64 row indices.
    /// Returns independent storage with the destination's byte layout.
    SetRows,
    Argsort {
        order: SortOrder,
    },
    /// Native TOP_K intentionally swaps its first two selected indices.
    TopK {
        count: usize,
    },
    /// Inputs: mask, top-k indices, then enabled score/blocks/extra tensors.
    TopKMask {
        with_scores: bool,
        with_blocks: bool,
        with_extra: bool,
    },
    /// Byte-strided update into a contiguous base. Axis 0 has scalar stride 4.
    /// Overlapping updates read the original base, matching out-of-place ACC.
    Acc {
        strides: [usize; 3],
        offset: usize,
    },
    Set {
        strides: [usize; 3],
        offset: usize,
    },
    /// CPY with a new dtype and the same shape. Only source CPU conversions.
    Cast {
        dtype: DType,
    },
    /// Checked immutable view, with a byte offset relative to the input.
    View {
        shape: [usize; 4],
        strides: [usize; 4],
        offset: usize,
    },
    CumSum,
    ArgMax,
    CountEqual,
    RepeatBack {
        shape: [usize; 4],
    },
    GroupNorm {
        groups: usize,
        epsilon: f32,
    },
    L2Norm {
        epsilon: f32,
    },
    OutProd,
    Diag,
    /// Signed padding permits cropping. Circular padding wraps every axis.
    Pad {
        left: [i32; 4],
        right: [i32; 4],
        circular: bool,
    },
    PadReflect1d {
        left: usize,
        right: usize,
    },
    Roll {
        shifts: [i32; 4],
    },
    /// A zero-input graph operation; stop must exceed start and step be positive.
    Arange {
        start: f32,
        stop: f32,
        step: f32,
    },
    TimestepEmbedding {
        dimensions: usize,
        max_period: usize,
    },
    LeakyRelu {
        negative_slope: f32,
    },
    Tri {
        triangle: Triangle,
    },
    Fill {
        value: f32,
    },
    /// Inputs are output gradient, then the original forward input.
    SiluBack,
    /// Current GGML order: upstream gradient, then *pre-sigmoid* input.
    SigmoidBack,
    /// Timed identity view. A negative duration is rejected, not wrapped.
    Sleep {
        microseconds: i32,
    },
    RmsNormBack {
        epsilon: f32,
    },
    /// Inputs are output gradient, then the softmax output. ALiBi backward is
    /// not defined by the frozen CPU and is not accepted here.
    SoftmaxBack {
        scale: f32,
    },
    GetRowsBack {
        rows: usize,
    },
    /// Constructor parameters, before the source's softplus transform.
    Xielu {
        alpha_n: f32,
        alpha_p: f32,
        beta: f32,
        epsilon: f32,
    },
    GluPacked {
        kind: GluOp,
        swap: bool,
    },
    SwiGluOai {
        alpha: f32,
        limit: f32,
    },
    SwiGluClamp {
        limit: f32,
    },
    SwiGluOaiPacked {
        alpha: f32,
        limit: f32,
        swap: bool,
    },
    SwiGluClampPacked {
        limit: f32,
        swap: bool,
    },
    Add,
    Sub,
    Mul,
    Div,
    AddScalar,
    Scale {
        scale: f32,
        bias: f32,
    },
    Square,
    Sqrt,
    Log,
    Sin,
    Cos,
    Sum,
    SumRows,
    Mean,
    Repeat {
        shape: [usize; 4],
    },
    Concat {
        axis: usize,
    },
    MatMul,
    /// As MatMul, with a third F32 input scaling the weights globally
    /// or per output channel. Scaling follows the result-type rounding.
    MatMulScaled,
    Contiguous,
    Reshape {
        shape: [usize; 4],
    },
    Permute {
        axes: [usize; 4],
    },
    Transpose,
    GetRows,
    Softmax {
        scale: f32,
    },
    RmsNorm {
        epsilon: f32,
    },
    Norm {
        epsilon: f32,
    },
    Unary(UnaryOp),
    Glu {
        kind: GluOp,
        swap: bool,
    },
    Clamp {
        min: f32,
        max: f32,
    },
    DiagMask {
        past: usize,
        zero: bool,
    },
    /// Positions correspond to ne[2]. Basic normal/NeoX RoPE only:
    /// no YaRN, LongRoPE, attention scaling or frequency-factor tensor.
    Rope {
        dimensions: usize,
        positions: Vec<i32>,
        mode: RopeMode,
        freq_base: f32,
        freq_scale: f32,
    },
}
impl Op {
    pub fn code(&self) -> OpCode {
        use Op::*;
        match self {
            MapCustom1 { .. } => OpCode::MAP_CUSTOM1,
            MapCustom2 { .. } => OpCode::MAP_CUSTOM2,
            MapCustom3 { .. } => OpCode::MAP_CUSTOM3,
            Custom { .. } => OpCode::CUSTOM,
            OptStepAdamW { .. } => OpCode::OPT_STEP_ADAMW,
            OptStepSgd { .. } => OpCode::OPT_STEP_SGD,
            RopeExt { .. } => OpCode::ROPE,
            SoftmaxExt { .. } => OpCode::SOFT_MAX,
            RopeBack { .. } => OpCode::ROPE_BACK,
            LightningIndexer => OpCode::LIGHTNING_INDEXER,
            GatedDeltaNet { .. } => OpCode::GATED_DELTA_NET,
            Dsv4HcComb { .. } => OpCode::DSV4_HC_COMB,
            Dsv4HcPre | Dsv4HcPreGated { .. } => OpCode::DSV4_HC_PRE,
            Dsv4HcPost { .. } => OpCode::DSV4_HC_POST,
            WindowPartition { .. } => OpCode::WIN_PART,
            WindowUnpartition { .. } => OpCode::WIN_UNPART,
            GetRelativePosition { .. } => OpCode::GET_REL_POS,
            AddRelativePosition => OpCode::ADD_REL_POS,
            SolveTriangular => OpCode::SOLVE_TRI,
            CrossEntropyLoss => OpCode::CROSS_ENTROPY_LOSS,
            CrossEntropyLossBack => OpCode::CROSS_ENTROPY_LOSS_BACK,
            SsmConv => OpCode::SSM_CONV,
            SsmScan { .. } => OpCode::SSM_SCAN,
            RwkvWkv6 => OpCode::RWKV_WKV6,
            GatedLinearAttn { .. } => OpCode::GATED_LINEAR_ATTN,
            RwkvWkv7 => OpCode::RWKV_WKV7,
            Dup => OpCode::DUP,
            FlashAttnExt { .. } => OpCode::FLASH_ATTN_EXT,

            Im2col { .. } => OpCode::IM2COL,
            Im2colBack { .. } => OpCode::IM2COL_BACK,
            Im2col3d { .. } => OpCode::IM2COL_3D,
            Col2im1d { .. } => OpCode::COL2IM_1D,
            ConvTranspose1d { .. } => OpCode::CONV_TRANSPOSE_1D,
            Conv2d { .. } => OpCode::CONV_2D,
            Conv3d { .. } => OpCode::CONV_3D,
            Conv2dDepthwise { .. } => OpCode::CONV_2D_DW,
            ConvTranspose2d { .. } => OpCode::CONV_TRANSPOSE_2D,
            Pool1d { .. } => OpCode::POOL_1D,
            Pool2d { .. } => OpCode::POOL_2D,
            Pool2dBack { .. } => OpCode::POOL_2D_BACK,
            Resize { .. } => OpCode::UPSCALE,
            AddId => OpCode::ADD_ID,
            MatMulId | MatMulIdScaled => OpCode::MUL_MAT_ID,
            SetRows => OpCode::SET_ROWS,
            Argsort { .. } => OpCode::ARGSORT,
            TopK { .. } => OpCode::TOP_K,
            TopKMask { .. } => OpCode::TOP_K_MASK,
            Acc { .. } => OpCode::ACC,
            Set { .. } => OpCode::SET,
            Cast { .. } => OpCode::CPY,
            View { .. } => OpCode::VIEW,
            CumSum => OpCode::CUMSUM,
            ArgMax => OpCode::ARGMAX,
            CountEqual => OpCode::COUNT_EQUAL,
            RepeatBack { .. } => OpCode::REPEAT_BACK,
            GroupNorm { .. } => OpCode::GROUP_NORM,
            L2Norm { .. } => OpCode::L2_NORM,
            OutProd => OpCode::OUT_PROD,
            Diag => OpCode::DIAG,
            Pad { .. } => OpCode::PAD,
            PadReflect1d { .. } => OpCode::PAD_REFLECT_1D,
            Roll { .. } => OpCode::ROLL,
            Arange { .. } => OpCode::ARANGE,
            TimestepEmbedding { .. } => OpCode::TIMESTEP_EMBEDDING,
            LeakyRelu { .. } => OpCode::LEAKY_RELU,
            Tri { .. } => OpCode::TRI,
            Fill { .. } => OpCode::FILL,
            SiluBack => OpCode::SILU_BACK,
            SigmoidBack => OpCode::SIGMOID_BACK,
            Sleep { .. } => OpCode::SLEEP,
            RmsNormBack { .. } => OpCode::RMS_NORM_BACK,
            SoftmaxBack { .. } => OpCode::SOFT_MAX_BACK,
            GetRowsBack { .. } => OpCode::GET_ROWS_BACK,
            Xielu { .. } => OpCode::UNARY,
            GluPacked { .. }
            | SwiGluOai { .. }
            | SwiGluClamp { .. }
            | SwiGluOaiPacked { .. }
            | SwiGluClampPacked { .. } => OpCode::GLU,
            Add => OpCode::ADD,
            Sub => OpCode::SUB,
            Mul => OpCode::MUL,
            Div => OpCode::DIV,
            AddScalar => OpCode::ADD1,
            Scale { .. } => OpCode::SCALE,
            Square => OpCode::SQR,
            Sqrt => OpCode::SQRT,
            Log => OpCode::LOG,
            Sin => OpCode::SIN,
            Cos => OpCode::COS,
            Sum => OpCode::SUM,
            SumRows => OpCode::SUM_ROWS,
            Mean => OpCode::MEAN,
            Repeat { .. } => OpCode::REPEAT,
            Concat { .. } => OpCode::CONCAT,
            MatMul | MatMulScaled => OpCode::MUL_MAT,
            Contiguous => OpCode::CONT,
            Reshape { .. } => OpCode::RESHAPE,
            Permute { .. } => OpCode::PERMUTE,
            Transpose => OpCode::TRANSPOSE,
            GetRows => OpCode::GET_ROWS,
            Softmax { .. } => OpCode::SOFT_MAX,
            RmsNorm { .. } => OpCode::RMS_NORM,
            Norm { .. } => OpCode::NORM,
            Unary(_) => OpCode::UNARY,
            Glu { .. } => OpCode::GLU,
            Clamp { .. } => OpCode::CLAMP,
            DiagMask { zero: true, .. } => OpCode::DIAG_MASK_ZERO,
            DiagMask { zero: false, .. } => OpCode::DIAG_MASK_INF,
            Rope { .. } => OpCode::ROPE,
        }
    }
    fn arity(&self) -> usize {
        match self {
            Self::MapCustom1 { .. } => 1,
            Self::MapCustom2 { .. } => 2,
            Self::MapCustom3 { .. } => 3,
            Self::Custom { input_count, .. } => *input_count,
            Self::OptStepAdamW { .. } => 5,
            Self::OptStepSgd { .. } => 3,
            Self::SoftmaxExt {
                with_mask,
                with_sinks,
                ..
            } => 1 + usize::from(*with_mask) + usize::from(*with_sinks),
            Self::RopeExt { with_factors, .. } | Self::RopeBack { with_factors, .. } => {
                if *with_factors {
                    3
                } else {
                    2
                }
            }
            Self::LightningIndexer => 4,
            Self::GatedDeltaNet { .. } => 6,
            Self::Dsv4HcComb { .. } => 3,
            Self::Dsv4HcPre | Self::Dsv4HcPreGated { .. } => 2,
            Self::Dsv4HcPost { with_comb } => 3 + usize::from(*with_comb),
            Self::Arange { .. } => 0,
            Self::AddRelativePosition | Self::CrossEntropyLossBack => 3,
            Self::SolveTriangular | Self::CrossEntropyLoss => 2,
            Self::SsmConv => 2,
            Self::SsmScan { .. } | Self::RwkvWkv7 => 7,
            Self::RwkvWkv6 => 6,
            Self::GatedLinearAttn { .. } => 5,
            Self::FlashAttnExt {
                with_mask,
                with_sinks,
                with_rows,
                ..
            } => 3 + usize::from(*with_mask) + usize::from(*with_sinks) + usize::from(*with_rows),
            Self::AddId | Self::MatMulId | Self::MatMulScaled | Self::SetRows => 3,
            Self::MatMulIdScaled => 4,
            Self::TopKMask {
                with_scores,
                with_blocks,
                with_extra,
            } => {
                2 + usize::from(*with_scores) + usize::from(*with_blocks) + usize::from(*with_extra)
            }
            Self::Acc { .. }
            | Self::Set { .. }
            | Self::Im2col { .. }
            | Self::Im2colBack { .. }
            | Self::Im2col3d { .. }
            | Self::ConvTranspose1d { .. }
            | Self::Conv2d { .. }
            | Self::Conv3d { .. }
            | Self::Conv2dDepthwise { .. }
            | Self::ConvTranspose2d { .. }
            | Self::Pool2dBack { .. } => 2,
            Self::CountEqual
            | Self::OutProd
            | Self::SiluBack
            | Self::SigmoidBack
            | Self::RmsNormBack { .. }
            | Self::SoftmaxBack { .. }
            | Self::GetRowsBack { .. }
            | Self::SwiGluOai { .. }
            | Self::SwiGluClamp { .. }
            | Self::Add
            | Self::Sub
            | Self::Mul
            | Self::Div
            | Self::AddScalar
            | Self::Concat { .. }
            | Self::MatMul
            | Self::GetRows
            | Self::Glu { .. } => 2,
            _ => 1,
        }
    }
}
#[derive(Clone, Debug)]
enum Node {
    Input(Tensor),
    Compute {
        op: Op,
        inputs: Vec<NodeId>,
        compute_type: DType,
    },
    AdamWMoment {
        step: NodeId,
        second: bool,
    },
}
/// Three values from a single AdamW operation. Projecting either moment keeps
/// the step alive and does not recompute it during evaluate_many.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdamWNodes {
    pub weights: NodeId,
    pub first_moment: NodeId,
    pub second_moment: NodeId,
}
impl AdamWNodes {
    pub fn as_array(self) -> [NodeId; 3] {
        [self.weights, self.first_moment, self.second_moment]
    }
}
struct NodeValue {
    tensor: Tensor,
    moments: Option<[Tensor; 2]>,
}
#[derive(Debug)]
pub struct Graph {
    id: u64,
    nodes: Vec<Node>,
    compute_type: DType,
}
impl Default for Graph {
    fn default() -> Self {
        Self::new()
    }
}
impl Graph {
    pub fn new() -> Self {
        Self {
            id: NEXT_GRAPH.fetch_add(1, Ordering::Relaxed),
            nodes: Vec::new(),
            compute_type: DType::F32,
        }
    }
    /// Destination type captured by subsequent matrix products. This does
    /// not change the activation packing type or the accumulator precision.
    pub fn compute_type(&self) -> DType {
        self.compute_type
    }

    /// Choose the result type for new MUL_MAT / MUL_MAT_ID nodes, including
    /// their scaled forms. Existing nodes retain their original types.
    pub fn set_compute_type(&mut self, dtype: DType) -> Result<()> {
        validate_compute_type(dtype)?;
        self.compute_type = dtype;
        Ok(())
    }

    /// Override one matrix product before wiring any consumers. The graph
    /// owns no evaluated buffers: a previously returned Tensor is immutable.
    pub fn set_type(&mut self, id: NodeId, dtype: DType) -> Result<()> {
        validate_compute_type(dtype)?;
        if id.graph != self.id || id.index >= self.nodes.len() {
            return Err(TensorError::InvalidNode(id.index));
        }
        if self.nodes[id.index + 1..]
            .iter()
            .any(|node| matches!(node, Node::Compute { inputs, .. } if inputs.contains(&id)))
        {
            return Err(TensorError::Parameters(
                "matrix result already has a consumer",
            ));
        }
        match &mut self.nodes[id.index] {
            Node::Compute {
                op, compute_type, ..
            } if matches!(op.code(), OpCode::MUL_MAT | OpCode::MUL_MAT_ID) => {
                *compute_type = dtype;
                Ok(())
            }
            _ => Err(TensorError::Parameters(
                "only a matrix product can change type",
            )),
        }
    }

    pub fn input(&mut self, tensor: Tensor) -> NodeId {
        let id = NodeId {
            index: self.nodes.len(),
            graph: self.id,
        };
        self.nodes.push(Node::Input(tensor));
        id
    }
    /// Dependencies must already belong to this graph's node range.
    /// Appending only backward edges makes cycles unrepresentable.
    pub fn op(&mut self, op: Op, inputs: &[NodeId]) -> Result<NodeId> {
        if inputs.len() != op.arity() {
            return Err(TensorError::InvalidArity {
                expected: op.arity(),
                actual: inputs.len(),
            });
        }
        for id in inputs {
            if id.graph != self.id || id.index >= self.nodes.len() {
                return Err(TensorError::InvalidNode(id.index));
            }
        }
        let id = NodeId {
            index: self.nodes.len(),
            graph: self.id,
        };
        self.nodes
            .try_reserve(1)
            .map_err(|_| TensorError::AllocationFailed)?;
        self.nodes.push(Node::Compute {
            op,
            inputs: inputs.to_vec(),
            compute_type: self.compute_type,
        });
        Ok(id)
    }
    /// Construct one AdamW step with typed moment projections. All input edges
    /// are immutable snapshots; returned values can feed a later optimizer step.
    pub fn adamw_step(
        &mut self,
        inputs: [NodeId; 5],
        limits: crate::OptimizerLimits,
    ) -> Result<AdamWNodes> {
        self.nodes
            .try_reserve(3)
            .map_err(|_| TensorError::AllocationFailed)?;
        let weights = self.op(Op::OptStepAdamW { limits }, &inputs)?;
        let first_moment = NodeId {
            index: self.nodes.len(),
            graph: self.id,
        };
        self.nodes.push(Node::AdamWMoment {
            step: weights,
            second: false,
        });
        let second_moment = NodeId {
            index: self.nodes.len(),
            graph: self.id,
        };
        self.nodes.push(Node::AdamWMoment {
            step: weights,
            second: true,
        });
        Ok(AdamWNodes {
            weights,
            first_moment,
            second_moment,
        })
    }
    pub fn len(&self) -> usize {
        self.nodes.len()
    }
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }
    pub fn evaluate(&self, target: NodeId) -> Result<Tensor> {
        self.evaluate_with_cancel(target, &AtomicBool::new(false))
    }
    /// Only target dependencies execute. Cancellation never modifies input storage.
    pub fn evaluate_with_cancel(&self, target: NodeId, cancel: &AtomicBool) -> Result<Tensor> {
        Ok(self.evaluate_many_with_cancel(&[target], cancel)?.remove(0))
    }
    /// Evaluate the union of dependencies once, in insertion order. Output order
    /// matches target order, including repeated targets.
    pub fn evaluate_many(&self, targets: &[NodeId]) -> Result<Vec<Tensor>> {
        self.evaluate_many_with_cancel(targets, &AtomicBool::new(false))
    }
    /// No output is published until every requested target succeeds. This also
    /// makes the parameter and both optimizer moments a single transaction.
    pub fn evaluate_many_with_cancel(
        &self,
        targets: &[NodeId],
        cancel: &AtomicBool,
    ) -> Result<Vec<Tensor>> {
        check_cancel(cancel)?;
        for target in targets {
            if target.graph != self.id || target.index >= self.nodes.len() {
                return Err(TensorError::InvalidNode(target.index));
            }
        }
        let Some(last) = targets.iter().map(|id| id.index).max() else {
            return Ok(Vec::new());
        };
        let mut needed = crate::reserved(last + 1)?;
        needed.resize(last + 1, false);
        let mut stack = crate::reserved(targets.len())?;
        stack.extend_from_slice(targets);
        while let Some(id) = stack.pop() {
            check_cancel(cancel)?;
            if needed[id.index] {
                continue;
            }
            needed[id.index] = true;
            match &self.nodes[id.index] {
                Node::Compute { inputs, .. } => {
                    stack
                        .try_reserve(inputs.len())
                        .map_err(|_| TensorError::AllocationFailed)?;
                    stack.extend(inputs);
                }
                Node::AdamWMoment { step, .. } => {
                    stack
                        .try_reserve(1)
                        .map_err(|_| TensorError::AllocationFailed)?;
                    stack.push(*step);
                }
                Node::Input(_) => {}
            }
        }
        let mut values: Vec<Option<NodeValue>> = crate::reserved(last + 1)?;
        values.resize_with(last + 1, || None);
        for (index, node) in self.nodes.iter().enumerate().take(last + 1) {
            if !needed[index] {
                continue;
            }
            check_cancel(cancel)?;
            let value = match node {
                Node::Input(t) => NodeValue {
                    tensor: t.clone(),
                    moments: None,
                },
                Node::AdamWMoment { step, second } => {
                    let source = values[step.index]
                        .as_ref()
                        .expect("earlier optimizer dependency");
                    let moments = source
                        .moments
                        .as_ref()
                        .expect("optimizer projection source");
                    NodeValue {
                        tensor: moments[usize::from(*second)].clone(),
                        moments: None,
                    }
                }
                Node::Compute {
                    op,
                    inputs,
                    compute_type,
                } => {
                    let mut args = crate::reserved(inputs.len())?;
                    args.extend(inputs.iter().map(|id| {
                        &values[id.index]
                            .as_ref()
                            .expect("earlier graph dependency")
                            .tensor
                    }));
                    if let Op::OptStepAdamW { limits } = op {
                        let state = crate::adamw_step(
                            args[0], args[1], args[2], args[3], args[4], *limits, cancel,
                        )?;
                        NodeValue {
                            tensor: state.weights,
                            moments: Some([state.first_moment, state.second_moment]),
                        }
                    } else {
                        NodeValue {
                            tensor: crate::cpu::evaluate(op, &args, *compute_type, cancel)?,
                            moments: None,
                        }
                    }
                }
            };
            values[index] = Some(value);
        }
        check_cancel(cancel)?;
        let mut outputs = crate::reserved(targets.len())?;
        outputs.extend(targets.iter().map(|id| {
            values[id.index]
                .as_ref()
                .expect("evaluated target")
                .tensor
                .clone()
        }));
        Ok(outputs)
    }
}
fn validate_compute_type(dtype: DType) -> Result<()> {
    if matches!(dtype, DType::F32 | DType::BF16) {
        Ok(())
    } else {
        Err(TensorError::Parameters("matrix result must be F32 or BF16"))
    }
}

pub(crate) fn check_cancel(cancel: &AtomicBool) -> Result<()> {
    if cancel.load(Ordering::Relaxed) {
        Err(TensorError::Cancelled)
    } else {
        Ok(())
    }
}
