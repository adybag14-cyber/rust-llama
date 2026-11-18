//! Lossless C descriptor lowering for the checked tensor executor.
//!
//! Public source slots retain their original meanings. Numeric core input order
//! is explicit, including SET_ROWS' legacy source-slot ordering.

use crate::ggml_context::GgmlContext;
use crate::ggml_memory::descriptor;
use crate::{GgmlTensor, Result, reference, reference_mut};
use llama_tensor::{
    Conv2dParams, DType, GluOp, Op, OpCode, OptimizerLimits, PoolMode, RopeBackMode,
    RopeBackOptions, TensorDesc, UnaryOp,
};
use std::ptr;

pub(crate) fn name(tensor: &GgmlTensor) -> Result<Vec<u8>> {
    let end = tensor
        .name
        .iter()
        .position(|&value| value == 0)
        .ok_or("unterminated GGML tensor name")?;
    let bytes: Vec<u8> = tensor.name[..end]
        .iter()
        .map(|&value| value as u8)
        .collect();
    Ok(bytes)
}

pub(crate) fn set_name(tensor: &mut GgmlTensor, name: &[u8]) {
    let n = name
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(name.len())
        .min(63);
    for (out, &value) in tensor.name[..n].iter_mut().zip(&name[..n]) {
        *out = value as _;
    }
    tensor.name[n] = 0;
}

fn unsigned(value: i32) -> Result<usize> {
    usize::try_from(value).map_err(|_| "negative operation index or size".into())
}
fn parameter(value: usize) -> Result<i32> {
    i32::try_from(value).map_err(|_| "operation parameter exceeds INT32_MAX".into())
}
fn f32_param(tensor: &GgmlTensor, index: usize) -> f32 {
    f32::from_bits(tensor.op_params[index] as u32)
}
fn usize_param(tensor: &GgmlTensor) -> Result<usize> {
    usize::try_from(
        u64::from(tensor.op_params[0] as u32) | u64::from(tensor.op_params[1] as u32) << 32,
    )
    .map_err(|_| "view offset exceeds native size_t".into())
}

fn pool_mode(value: i32) -> Result<PoolMode> {
    match value {
        0 => Ok(PoolMode::Max),
        1 => Ok(PoolMode::Average),
        _ => Err("unknown pool operation".into()),
    }
}

fn rope_options(tensor: &GgmlTensor) -> Result<RopeBackOptions> {
    let p = tensor.op_params;
    Ok(RopeBackOptions {
        dimensions: unsigned(p[1])?,
        mode: match p[2] {
            0 => RopeBackMode::Normal,
            2 => RopeBackMode::NeoX,
            8 => RopeBackMode::Multi,
            24 => RopeBackMode::Vision,
            40 => RopeBackMode::Interleaved,
            _ => return Err("unsupported rotary mode".into()),
        },
        context_original: unsigned(p[4])?,
        frequency_base: f32_param(tensor, 5),
        frequency_scale: f32_param(tensor, 6),
        extension_factor: f32_param(tensor, 7),
        attention_factor: f32_param(tensor, 8),
        beta_fast: f32_param(tensor, 9),
        beta_slow: f32_param(tensor, 10),
        sections: [
            unsigned(p[11])?,
            unsigned(p[12])?,
            unsigned(p[13])?,
            unsigned(p[14])?,
        ],
        offset: unsigned(p[15])?,
        truncate: p[3] == 0,
    })
}

pub(crate) struct LoweredOp {
    pub(crate) op: Op,
    pub(crate) sources: Vec<*mut GgmlTensor>,
}

/// # Safety
/// All non-null source pointers reference live descriptors. This function reads
/// metadata only; it never constructs a fake tensor payload.
pub(crate) unsafe fn lower(tensor: &GgmlTensor) -> Result<LoweredOp> {
    let code = OpCode::from_id(u32::try_from(tensor.op).map_err(|_| "negative tensor operation")?)
        .ok_or("unknown tensor operation")?;
    let shape = descriptor(tensor)?.ne;
    let p = tensor.op_params;
    let mut roles: Vec<usize> = vec![0];
    let op = match code {
        OpCode::DUP => Op::Dup,
        OpCode::ADD => {
            roles.push(1);
            Op::Add
        }
        OpCode::ADD_ID | OpCode::MUL_MAT_ID => {
            roles = vec![0, 1, 2];
            crate::ggml_moe::lower(tensor)?
        }
        OpCode::ADD1 => {
            roles.push(1);
            Op::AddScalar
        }
        OpCode::SUB => {
            roles.push(1);
            Op::Sub
        }
        OpCode::MUL => {
            roles.push(1);
            Op::Mul
        }
        OpCode::DIV => {
            roles.push(1);
            Op::Div
        }
        OpCode::ACC | OpCode::SET => {
            roles.push(1);
            // The frozen kernels assign each signed I32 parameter to size_t.
            // Empty contributions still evaluate that unsigned bound, even
            // when no address will use a negative or unaligned raw stride.
            // The indexed kernel retains its stronger checks for actual writes.
            let strides = if unsafe { reference(tensor.src[1])? }.ne.contains(&0) {
                [p[0] as usize, p[1] as usize, p[2] as usize]
            } else {
                [unsigned(p[0])?, unsigned(p[1])?, unsigned(p[2])?]
            };
            let offset = unsigned(p[3])?;
            if code == OpCode::ACC {
                if p[4] != 0 {
                    Op::AccInplace { strides, offset }
                } else {
                    Op::Acc { strides, offset }
                }
            } else {
                Op::Set { strides, offset }
            }
        }
        OpCode::SQR => Op::Square,
        OpCode::SQRT => Op::Sqrt,
        OpCode::LOG => Op::Log,
        OpCode::SIN => Op::Sin,
        OpCode::COS => Op::Cos,
        OpCode::SUM => Op::Sum,
        OpCode::SUM_ROWS => Op::SumRows,
        OpCode::MEAN => Op::Mean,
        OpCode::CUMSUM => Op::CumSum,
        OpCode::ARGMAX => Op::ArgMax,
        OpCode::COUNT_EQUAL => {
            roles.push(1);
            Op::CountEqual
        }
        OpCode::ARANGE => {
            roles.clear();
            Op::Arange {
                start: f32_param(tensor, 0),
                stop: f32_param(tensor, 1),
                step: f32_param(tensor, 2),
            }
        }
        OpCode::REPEAT => Op::Repeat { shape },
        OpCode::REPEAT_BACK => Op::RepeatBack { shape },
        OpCode::CONCAT => {
            roles.push(1);
            Op::Concat {
                axis: unsigned(p[0])?,
            }
        }
        OpCode::SILU_BACK => {
            roles.push(1);
            Op::SiluBack
        }
        OpCode::NORM => Op::Norm {
            epsilon: f32_param(tensor, 0),
        },
        OpCode::RMS_NORM => Op::RmsNorm {
            epsilon: f32_param(tensor, 0),
        },
        OpCode::RMS_NORM_BACK => {
            roles.push(1);
            Op::RmsNormBack {
                epsilon: f32_param(tensor, 0),
            }
        }
        OpCode::GROUP_NORM => Op::GroupNorm {
            groups: unsigned(p[0])?,
            epsilon: f32_param(tensor, 1),
        },
        OpCode::L2_NORM => Op::L2Norm {
            epsilon: f32_param(tensor, 0),
        },
        OpCode::MUL_MAT => {
            // Only hint 1 selects a different CPU kernel. Other hint values,
            // accumulator precision and source precision are ignored by the
            // frozen ordinary CPU path; preserve their raw metadata words.
            if p[1] == 1 {
                return Err("Hadamard matrix hint uses its dedicated CPU helper and has no ordinary MatMul gradient".into());
            }
            roles.push(1);
            Op::MatMul
        }
        OpCode::TIMESTEP_EMBEDDING => Op::TimestepEmbedding {
            dimensions: unsigned(p[0])?,
            max_period: unsigned(p[1])?,
        },
        OpCode::OUT_PROD => {
            roles.push(1);
            Op::OutProd
        }
        OpCode::SCALE => Op::Scale {
            scale: f32_param(tensor, 0),
            bias: f32_param(tensor, 1),
        },
        OpCode::CPY => {
            // The destination is a metadata/alias dependency, never a numeric
            // input. A checked Copy preserves its explicit logical shape.
            Op::Copy {
                dtype: descriptor(tensor)?.dtype,
                shape,
            }
        }
        OpCode::CONT => Op::ContiguousShape { shape },
        OpCode::RESHAPE => Op::Reshape { shape },
        OpCode::VIEW => Op::View {
            shape,
            strides: tensor.nb,
            offset: usize_param(tensor)?,
        },
        OpCode::PERMUTE => Op::Permute {
            axes: [
                unsigned(p[0])?,
                unsigned(p[1])?,
                unsigned(p[2])?,
                unsigned(p[3])?,
            ],
        },
        OpCode::TRANSPOSE => Op::Transpose,
        OpCode::GET_ROWS => {
            roles.push(1);
            Op::GetRows
        }
        OpCode::GET_ROWS_BACK => {
            roles.push(1);
            Op::GetRowsBack { rows: shape[1] }
        }
        OpCode::SET_ROWS => {
            roles = vec![2, 0, 1];
            Op::SetRows
        }
        OpCode::DIAG => Op::Diag,
        OpCode::DIAG_MASK_INF | OpCode::DIAG_MASK_ZERO => Op::DiagMask {
            past: unsigned(p[0])?,
            zero: code == OpCode::DIAG_MASK_ZERO,
        },
        OpCode::SOFT_MAX => {
            let with_mask = !tensor.src[1].is_null();
            let with_sinks = !tensor.src[2].is_null();
            if with_mask {
                roles.push(1);
            }
            if with_sinks {
                roles.push(2);
            }
            Op::SoftmaxExt {
                scale: f32_param(tensor, 0),
                max_bias: f32_param(tensor, 1),
                with_mask,
                with_sinks,
            }
        }
        OpCode::SOFT_MAX_BACK => {
            // The frozen constructor retains max_bias. Its CPU kernel rejects
            // nonzero values only when this node is executed.
            roles.push(1);
            Op::SoftmaxBackExt {
                scale: f32_param(tensor, 0),
                max_bias: f32_param(tensor, 1),
            }
        }
        OpCode::ROPE | OpCode::ROPE_BACK => {
            roles.push(1);
            let with_factors = !tensor.src[2].is_null();
            if with_factors {
                roles.push(2);
            }
            let options = rope_options(tensor)?;
            if code == OpCode::ROPE {
                Op::RopeExt {
                    options,
                    with_factors,
                }
            } else {
                Op::RopeBack {
                    options,
                    with_factors,
                }
            }
        }
        OpCode::FLASH_ATTN_EXT => {
            return unsafe { crate::ggml_flash_constructors::lower(tensor) };
        }
        OpCode::ADD_REL_POS | OpCode::SOLVE_TRI | OpCode::LIGHTNING_INDEXER => {
            return unsafe { crate::ggml_attention_aux::lower(tensor) };
        }
        OpCode::DSV4_HC_COMB | OpCode::DSV4_HC_PRE | OpCode::DSV4_HC_POST => {
            return unsafe { crate::ggml_hyperconnection::lower(tensor) };
        }
        OpCode::SSM_CONV
        | OpCode::SSM_SCAN
        | OpCode::RWKV_WKV6
        | OpCode::GATED_LINEAR_ATTN
        | OpCode::RWKV_WKV7
        | OpCode::GATED_DELTA_NET => {
            return unsafe { crate::ggml_recurrent_constructors::lower(tensor) };
        }
        OpCode::CLAMP => Op::Clamp {
            min: f32_param(tensor, 0),
            max: f32_param(tensor, 1),
        },
        OpCode::CONV_TRANSPOSE_1D
        | OpCode::CONV_TRANSPOSE_2D
        | OpCode::CONV_2D
        | OpCode::CONV_2D_DW
        | OpCode::CONV_3D
        | OpCode::POOL_1D
        | OpCode::UPSCALE => {
            if !matches!(code, OpCode::POOL_1D | OpCode::UPSCALE) {
                roles.push(1);
            }
            unsafe { crate::ggml_conv_constructors::lower(tensor)? }
        }
        OpCode::IM2COL_3D | OpCode::COL2IM_1D => {
            if code == OpCode::IM2COL_3D {
                roles.push(1);
            }
            crate::ggml_conv_composites::lower(tensor)?
        }
        OpCode::IM2COL | OpCode::IM2COL_BACK => {
            let params = Conv2dParams {
                stride: [p[0], p[1]],
                padding: [p[2], p[3]],
                dilation: [p[4], p[5]],
            };
            if !matches!(p[6], 0 | 1) {
                return Err("invalid IM2COL dimension flag".into());
            }
            if code == OpCode::IM2COL {
                roles.push(1);
                Op::Im2col {
                    params,
                    is_2d: p[6] != 0,
                    dtype: descriptor(tensor)?.dtype,
                }
            } else {
                // The frozen constructor and CPU kernel both use gradient,
                // then kernel metadata, despite an older misleading comment.
                roles.push(1);
                Op::Im2colBack {
                    params,
                    is_2d: p[6] != 0,
                    shape,
                }
            }
        }
        OpCode::POOL_2D | OpCode::POOL_2D_BACK => {
            let mode = pool_mode(p[0])?;
            let kernel = [unsigned(p[1])?, unsigned(p[2])?];
            let stride = [unsigned(p[3])?, unsigned(p[4])?];
            let padding = [p[5] as f32, p[6] as f32];
            if code == OpCode::POOL_2D {
                Op::Pool2d {
                    mode,
                    kernel,
                    stride,
                    padding,
                }
            } else {
                roles.push(1);
                Op::Pool2dBack {
                    mode,
                    kernel,
                    stride,
                    padding,
                }
            }
        }
        OpCode::PAD | OpCode::PAD_REFLECT_1D | OpCode::ROLL | OpCode::TRI => unsafe {
            crate::ggml_spatial::lower(tensor)?
        },
        OpCode::ARGSORT | OpCode::TOP_K | OpCode::TOP_K_MASK => {
            if code == OpCode::TOP_K_MASK {
                roles.push(1);
                for role in 2..5 {
                    if !tensor.src[role].is_null() {
                        roles.push(role);
                    }
                }
            }
            unsafe { crate::ggml_indexing::lower(tensor)? }
        }
        OpCode::WIN_PART | OpCode::WIN_UNPART | OpCode::GET_REL_POS => {
            crate::ggml_window::lower(tensor)?
        }
        OpCode::FILL => Op::Fill {
            value: f32_param(tensor, 0),
        },
        OpCode::UNARY => Op::Unary(
            UnaryOp::from_id(u32::try_from(p[0]).map_err(|_| "negative unary operation")?)
                .ok_or("unknown unary operation")?,
        ),
        OpCode::CROSS_ENTROPY_LOSS => {
            roles.push(1);
            Op::CrossEntropyLoss
        }
        OpCode::CROSS_ENTROPY_LOSS_BACK => {
            roles = vec![0, 1, 2];
            Op::CrossEntropyLossBack
        }
        OpCode::OPT_STEP_ADAMW => {
            roles = vec![0, 1, 2, 3, 4];
            Op::OptStepAdamW {
                limits: OptimizerLimits::default(),
            }
        }
        OpCode::OPT_STEP_SGD => {
            roles = vec![0, 1, 2];
            Op::OptStepSgd {
                limits: OptimizerLimits::default(),
            }
        }
        OpCode::GLU => {
            let kind = GluOp::from_id(u32::try_from(p[0]).map_err(|_| "negative GLU operation")?)
                .ok_or("unknown GLU operation")?;
            let packed = tensor.src[1].is_null();
            // Frozen CPU kernels consult the swapped word only for packed inputs.
            let swap = packed && p[1] != 0;
            if !packed {
                roles.push(1);
            }
            match (kind, packed) {
                (GluOp::SWIGLU_OAI, true) => Op::SwiGluOaiPacked {
                    alpha: f32_param(tensor, 2),
                    limit: f32_param(tensor, 3),
                    swap,
                },
                (GluOp::SWIGLU_CLAMP, true) => Op::SwiGluClampPacked {
                    limit: f32_param(tensor, 3),
                    swap,
                },
                (GluOp::SWIGLU_OAI, false) => Op::SwiGluOai {
                    alpha: f32_param(tensor, 2),
                    limit: f32_param(tensor, 3),
                },
                (GluOp::SWIGLU_CLAMP, false) => Op::SwiGluClamp {
                    limit: f32_param(tensor, 3),
                },
                (_, true) => Op::GluPacked { kind, swap },
                (_, false) => Op::Glu { kind, swap },
            }
        }
        _ => return Err(format!("C graph lowering for {code:?} is not implemented")),
    };
    let mut sources = Vec::with_capacity(roles.len());
    for role in roles {
        let pointer = tensor.src[role];
        unsafe { reference(pointer)? };
        sources.push(pointer);
    }
    Ok(LoweredOp { op, sources })
}

/// Create the public metadata corresponding to an existing checked core op.
/// The optional alias carries the original source storage relation; computation
/// remains immutable until graph results are committed.
/// # Safety
/// Context and all source/alias descriptors are live and exclusively accessible.
pub(crate) unsafe fn from_core(
    context: &mut GgmlContext,
    op: &Op,
    desc: TensorDesc,
    sources: &[*mut GgmlTensor],
    alias: Option<(*mut GgmlTensor, usize)>,
) -> Result<*mut GgmlTensor> {
    desc.validate().map_err(|error| error.to_string())?;
    if sources.len() > 10 {
        return Err("GGML operation has too many source roles".into());
    }
    let mut ne = [0; 4];
    for (out, value) in ne.iter_mut().zip(desc.ne) {
        *out = i64::try_from(value).map_err(|_| "tensor extent exceeds INT64_MAX")?;
    }
    let (base, offset) = alias.unwrap_or((ptr::null_mut(), 0));
    let pointer =
        unsafe { context.tensor(desc.dtype.id() as i32, ne, Some(desc.nb), base, offset)? };
    let tensor = unsafe { reference_mut(pointer)? };
    tensor.op = op.code().id() as i32;
    tensor.src[..sources.len()].copy_from_slice(sources);
    if alias.is_some() {
        // Public names follow the immediate constructor operand, while the
        // storage owner may already have been flattened to a wider base view.
        set_name(
            tensor,
            &[
                name(unsafe { reference(sources[0])? })?.as_slice(),
                b" (view)",
            ]
            .concat(),
        );
    }
    match op {
        Op::Scale { scale, bias } => {
            tensor.op_params[0] = scale.to_bits() as i32;
            tensor.op_params[1] = bias.to_bits() as i32;
        }
        Op::Acc { strides, offset } | Op::Set { strides, offset } => {
            for (out, value) in tensor.op_params[..3].iter_mut().zip(strides) {
                *out = parameter(*value)?;
            }
            tensor.op_params[3] = parameter(*offset)?;
            tensor.op_params[4] = i32::from(alias.is_some());
        }
        Op::GroupNorm { groups, epsilon } => {
            tensor.op_params[0] = parameter(*groups)?;
            tensor.op_params[1] = epsilon.to_bits() as i32;
        }
        Op::Norm { epsilon }
        | Op::RmsNorm { epsilon }
        | Op::RmsNormBack { epsilon }
        | Op::L2Norm { epsilon } => {
            tensor.op_params[0] = epsilon.to_bits() as i32;
        }
        Op::Softmax { scale } | Op::SoftmaxBack { scale } => {
            tensor.op_params[0] = scale.to_bits() as i32;
        }
        Op::SoftmaxBackExt { scale, max_bias } => {
            tensor.op_params[0] = scale.to_bits() as i32;
            tensor.op_params[1] = max_bias.to_bits() as i32;
        }
        Op::SoftmaxExt {
            scale,
            max_bias,
            with_mask,
            with_sinks,
        } => {
            tensor.op_params[0] = scale.to_bits() as i32;
            tensor.op_params[1] = max_bias.to_bits() as i32;
            tensor.src = [ptr::null_mut(); 10];
            tensor.src[0] = sources[0];
            let mut index = 1;
            if *with_mask {
                tensor.src[1] = sources[index];
                index += 1;
            }
            if *with_sinks {
                tensor.src[2] = sources[index];
            }
        }
        Op::TimestepEmbedding {
            dimensions,
            max_period,
        } => {
            tensor.op_params[0] = parameter(*dimensions)?;
            tensor.op_params[1] = parameter(*max_period)?;
        }
        Op::FlashAttnExt { .. } => {
            crate::ggml_flash_constructors::encode(tensor, op, sources)?;
        }
        Op::AddRelativePosition => {
            tensor.op_params[0] = i32::from(alias.is_some());
        }
        Op::Dsv4HcComb {
            epsilon,
            iterations,
        } => {
            tensor.op_params[0] = epsilon.to_bits() as i32;
            tensor.op_params[1] = parameter(*iterations)?;
        }
        Op::Dsv4HcPre => {
            tensor.op_params[0] = 1.0_f32.to_bits() as i32;
            tensor.op_params[1] = 0;
        }
        Op::Dsv4HcPreGated { scale } => {
            tensor.op_params[0] = scale.to_bits() as i32;
            tensor.op_params[1] = 1;
        }
        Op::SsmScan { snapshots } | Op::GatedDeltaNet { snapshots } => {
            tensor.op_params[0] = parameter(*snapshots)?;
        }
        Op::GatedLinearAttn { scale } => {
            tensor.op_params[0] = scale.to_bits() as i32;
        }
        Op::View { offset, .. } => {
            let bytes = (*offset as u64).to_le_bytes();
            tensor.op_params[0] = i32::from_le_bytes(bytes[..4].try_into().expect("word"));
            tensor.op_params[1] = i32::from_le_bytes(bytes[4..].try_into().expect("word"));
        }
        Op::Reshape { .. } => set_name(
            tensor,
            &[
                name(unsafe { reference(sources[0])? })?.as_slice(),
                b" (reshaped)",
            ]
            .concat(),
        ),
        Op::Contiguous | Op::ContiguousShape { .. } => set_name(
            tensor,
            &[
                name(unsafe { reference(sources[0])? })?.as_slice(),
                b" (cont)",
            ]
            .concat(),
        ),
        Op::Cast { .. } | Op::Copy { .. } => {
            let source_name = name(unsafe { reference(sources[0])? })?;
            if let Some((destination, _)) = alias {
                let destination_name = name(unsafe { reference(destination)? })?;
                tensor.src[1] = destination;
                let label = if destination_name.is_empty() {
                    [source_name.as_slice(), b" (copy)"].concat()
                } else {
                    [
                        destination_name.as_slice(),
                        b" (copy of ",
                        source_name.as_slice(),
                        b")",
                    ]
                    .concat()
                };
                set_name(tensor, &label);
            } else {
                // ggml_cast keeps its own descriptor as the raw destination;
                // lowering excludes that metadata edge from numerical inputs.
                tensor.src[1] = pointer;
                set_name(tensor, &[source_name.as_slice(), b" (copy)"].concat());
            }
        }
        Op::Permute { axes } => {
            for (out, value) in tensor.op_params[..4].iter_mut().zip(axes) {
                *out = parameter(*value)?;
            }
            set_name(
                tensor,
                &[
                    name(unsafe { reference(sources[0])? })?.as_slice(),
                    b" (permuted)",
                ]
                .concat(),
            );
        }
        Op::Transpose => set_name(
            tensor,
            &[
                name(unsafe { reference(sources[0])? })?.as_slice(),
                b" (transposed)",
            ]
            .concat(),
        ),
        Op::DiagMask { past, .. } => tensor.op_params[0] = parameter(*past)?,
        Op::Unary(unary) => tensor.op_params[0] = unary.id() as i32,
        Op::Glu { kind, swap } | Op::GluPacked { kind, swap } => {
            tensor.op_params[0] = kind.id() as i32;
            tensor.op_params[1] = i32::from(*swap);
        }
        Op::SwiGluOai { alpha, limit } => {
            tensor.op_params[0] = GluOp::SWIGLU_OAI.id() as i32;
            tensor.op_params[2] = alpha.to_bits() as i32;
            tensor.op_params[3] = limit.to_bits() as i32;
        }
        Op::SwiGluClamp { limit } => {
            tensor.op_params[0] = GluOp::SWIGLU_CLAMP.id() as i32;
            tensor.op_params[3] = limit.to_bits() as i32;
        }
        Op::SwiGluOaiPacked { alpha, limit, swap } => {
            tensor.op_params[0] = GluOp::SWIGLU_OAI.id() as i32;
            tensor.op_params[1] = i32::from(*swap);
            tensor.op_params[2] = alpha.to_bits() as i32;
            tensor.op_params[3] = limit.to_bits() as i32;
        }
        Op::SwiGluClampPacked { limit, swap } => {
            tensor.op_params[0] = GluOp::SWIGLU_CLAMP.id() as i32;
            tensor.op_params[1] = i32::from(*swap);
            tensor.op_params[3] = limit.to_bits() as i32;
        }
        Op::RopeExt { options, .. } | Op::RopeBack { options, .. } => {
            tensor.op_params[1] = parameter(options.dimensions)?;
            tensor.op_params[2] = options.mode as i32;
            tensor.op_params[3] = i32::from(!options.truncate);
            tensor.op_params[4] = parameter(options.context_original)?;
            for (out, value) in tensor.op_params[5..11].iter_mut().zip([
                options.frequency_base,
                options.frequency_scale,
                options.extension_factor,
                options.attention_factor,
                options.beta_fast,
                options.beta_slow,
            ]) {
                *out = value.to_bits() as i32;
            }
            for (out, value) in tensor.op_params[11..15].iter_mut().zip(options.sections) {
                *out = parameter(value)?;
            }
            tensor.op_params[15] = parameter(options.offset)?;
        }
        Op::ConvTranspose1d { .. }
        | Op::ConvTranspose2d { .. }
        | Op::Conv2d { .. }
        | Op::Conv2dDepthwise { .. }
        | Op::Conv3d { .. }
        | Op::Pool1d { .. }
        | Op::Resize { .. } => {
            unsafe { crate::ggml_conv_constructors::encode(tensor, op, sources)? };
        }
        Op::Im2col3d { .. } | Op::Col2im1d { .. } => {
            crate::ggml_conv_composites::encode(tensor, op)?;
        }
        Op::Im2col { params, is_2d, .. } | Op::Im2colBack { params, is_2d, .. } => {
            tensor.op_params[..7].copy_from_slice(&[
                params.stride[0],
                params.stride[1],
                params.padding[0],
                params.padding[1],
                params.dilation[0],
                params.dilation[1],
                i32::from(*is_2d),
            ]);
        }
        Op::Pool2d {
            mode,
            kernel,
            stride,
            padding,
        }
        | Op::Pool2dBack {
            mode,
            kernel,
            stride,
            padding,
        } => {
            tensor.op_params[..7].copy_from_slice(&[
                *mode as i32,
                parameter(kernel[0])?,
                parameter(kernel[1])?,
                parameter(stride[0])?,
                parameter(stride[1])?,
                padding[0] as i32,
                padding[1] as i32,
            ]);
        }
        Op::Clamp { min, max } => {
            tensor.op_params[0] = min.to_bits() as i32;
            tensor.op_params[1] = max.to_bits() as i32;
        }
        Op::Fill { value } => tensor.op_params[0] = value.to_bits() as i32,
        Op::Concat { axis } => tensor.op_params[0] = parameter(*axis)?,
        Op::Arange { start, stop, step } => {
            tensor.op_params[..3].copy_from_slice(&[
                start.to_bits() as i32,
                stop.to_bits() as i32,
                step.to_bits() as i32,
            ]);
        }
        Op::Dup
        | Op::Add
        | Op::AddScalar
        | Op::Sub
        | Op::Mul
        | Op::Div
        | Op::Square
        | Op::Sqrt
        | Op::Log
        | Op::Sin
        | Op::Cos
        | Op::Sum
        | Op::SumRows
        | Op::Mean
        | Op::CumSum
        | Op::ArgMax
        | Op::CountEqual
        | Op::Repeat { .. }
        | Op::RepeatBack { .. }
        | Op::MatMul
        | Op::AddId
        | Op::MatMulId
        | Op::SsmConv
        | Op::RwkvWkv6
        | Op::RwkvWkv7
        | Op::OutProd
        | Op::GetRows
        | Op::GetRowsBack { .. }
        | Op::SetRows
        | Op::Diag
        | Op::CrossEntropyLoss
        | Op::CrossEntropyLossBack
        | Op::OptStepAdamW { .. }
        | Op::OptStepSgd { .. }
        | Op::SiluBack
        | Op::Dsv4HcPost { .. }
        | Op::SolveTriangular
        | Op::LightningIndexer => {}
        _ => {
            return Err(format!(
                "public metadata construction for {:?} is unavailable",
                op.code()
            ));
        }
    }
    // SET_ROWS alone uses the legacy raw [values, indices, destination] order.
    if matches!(op, Op::SetRows) {
        tensor.src[0] = sources[1];
        tensor.src[1] = sources[2];
        tensor.src[2] = sources[0];
    }
    Ok(pointer)
}

/// Metadata constructors shared by public functions and optimizer loss setup.
/// # Safety
/// All inputs and the destination context are live and exclusive for construction.
pub(crate) unsafe fn simple(
    context: &mut GgmlContext,
    op: Op,
    sources: &[*mut GgmlTensor],
    inplace: bool,
) -> Result<*mut GgmlTensor> {
    let a = unsafe { reference(*sources.first().ok_or("operation needs an input")?)? };
    let a_desc = descriptor(a)?;
    let mut dtype = a_desc.dtype;
    let mut shape = a_desc.ne;
    let mut alias = if inplace { Some((sources[0], 0)) } else { None };
    let mut strides = None;
    match &op {
        Op::Add | Op::Sub | Op::Mul | Op::Div => {
            let b = descriptor(unsafe { reference(sources[1])? })?;
            // Frozen ggml_can_repeat handles an empty source before any
            // modulo and accepts it exactly when the target is also empty.
            let can_repeat = if b.ne.contains(&0) {
                shape.contains(&0)
            } else {
                b.ne.iter()
                    .zip(shape)
                    .all(|(&small, large)| large.is_multiple_of(small))
            };
            if !can_repeat {
                return Err("binary operand cannot repeat to the first operand".into());
            }
        }
        Op::Unary(_) | Op::Scale { .. } => {
            // The frozen constructors require contiguous individual rows, but
            // permit row padding and the single-block nb[0] exception.
            if a_desc.ne[0] != a_desc.dtype.block_size() && a.nb[0] != a_desc.dtype.type_size() {
                return Err("pointwise constructor requires contiguous rows".into());
            }
        }
        Op::AddScalar => {
            // ADD1's legacy constructor also constrains the higher strides.
            // Size_t products in the source are unsigned and wrap.
            if a.nb[0] != a_desc.dtype.type_size()
                || a.nb[2] != a.nb[1].wrapping_mul(a_desc.ne[1])
                || a.nb[3] != a.nb[2].wrapping_mul(a_desc.ne[2])
            {
                return Err("ADD1 constructor requires a padded one-dimensional layout".into());
            }
            if descriptor(unsafe { reference(sources[1])? })?
                .elements()
                .map_err(|error| error.to_string())?
                != 1
            {
                return Err("ADD1 requires a scalar second operand".into());
            }
        }
        Op::Sum => shape = [1; 4],
        Op::SumRows => shape[0] = 1,
        Op::Mean => {
            shape[0] = 1;
            dtype = DType::F32;
        }
        Op::ArgMax => {
            if shape[2..] != [1, 1] || shape[0] > i32::MAX as usize {
                return Err("ARGMAX requires a matrix with an I32 row index".into());
            }
            shape = [shape[1], 1, 1, 1];
            dtype = DType::I32;
        }
        Op::TimestepEmbedding { dimensions, .. } => {
            shape = [*dimensions, shape[0], 1, 1];
            dtype = DType::F32;
        }
        Op::CountEqual => {
            if descriptor(unsafe { reference(sources[1])? })?.ne != shape {
                return Err("COUNT_EQUAL shapes differ".into());
            }
            shape = [1; 4];
            dtype = DType::I64;
        }
        Op::MatMul | Op::OutProd => {
            let b = descriptor(unsafe { reference(sources[1])? })?;
            let axis = usize::from(matches!(op, Op::OutProd));
            if a_desc.ne[axis] != b.ne[axis]
                || shape[2] == 0
                || shape[3] == 0
                || !b.ne[2].is_multiple_of(shape[2])
                || !b.ne[3].is_multiple_of(shape[3])
                || a.nb[0] > a.nb[1]
            {
                return Err("matrix input shape or first-operand transpose is invalid".into());
            }
            shape = if axis == 0 {
                [shape[1], b.ne[1], b.ne[2], b.ne[3]]
            } else {
                [shape[0], b.ne[0], b.ne[2], b.ne[3]]
            };
            dtype = DType::F32;
        }
        Op::CrossEntropyLoss => {
            if descriptor(unsafe { reference(sources[1])? })?.ne != shape {
                return Err("cross entropy labels and logits shapes differ".into());
            }
            shape = [1; 4];
        }
        Op::Repeat { shape: target } | Op::RepeatBack { shape: target } => {
            let (small, large) = if matches!(op, Op::Repeat { .. }) {
                (shape, *target)
            } else {
                (*target, shape)
            };
            if small
                .iter()
                .zip(large)
                .any(|(&a, b)| a == 0 || !b.is_multiple_of(a))
            {
                return Err("repeat tensor shapes are incompatible".into());
            }
            shape = *target;
        }
        Op::Reshape { shape: target } => {
            let target_desc =
                TensorDesc::contiguous(dtype, *target).map_err(|error| error.to_string())?;
            if !a_desc.is_contiguous()
                || a_desc.elements().map_err(|error| error.to_string())?
                    != target_desc.elements().map_err(|error| error.to_string())?
            {
                return Err("reshape requires contiguous storage and equal element count".into());
            }
            shape = *target;
            alias = Some((sources[0], 0));
        }
        Op::View {
            shape: target,
            strides: nb,
            offset,
        } => {
            shape = *target;
            strides = Some(*nb);
            alias = Some((sources[0], *offset));
        }
        Op::Transpose => {
            shape.swap(0, 1);
            let mut nb = a.nb;
            nb.swap(0, 1);
            strides = Some(nb);
            alias = Some((sources[0], 0));
        }
        Op::Permute { axes } => {
            let mut seen = [false; 4];
            let mut nb = [0; 4];
            for (old, &new) in axes.iter().enumerate() {
                if new >= 4 || seen[new] {
                    return Err("invalid tensor permutation".into());
                }
                seen[new] = true;
                shape[new] = a_desc.ne[old];
                nb[new] = a.nb[old];
            }
            strides = Some(nb);
            alias = Some((sources[0], 0));
        }
        Op::Cast { dtype: target } => dtype = *target,
        Op::Copy {
            dtype: target,
            shape: target_shape,
        } => {
            dtype = *target;
            shape = *target_shape;
        }
        Op::ContiguousShape { shape: target } => {
            let elements = target
                .iter()
                .try_fold(1usize, |n, &d| n.checked_mul(d))
                .ok_or("contiguous shape element count overflow")?;
            if elements != a_desc.elements().map_err(|error| error.to_string())? {
                return Err("CONT changes the element count".into());
            }
            shape = *target;
        }
        Op::OptStepAdamW { .. } | Op::OptStepSgd { .. } => {
            alias = Some((sources[0], 0));
            strides = Some(a.nb);
        }
        _ => {}
    }
    if inplace {
        strides = Some(a.nb);
    }
    let desc = match strides {
        Some(nb) => TensorDesc::with_strides(dtype, shape, nb),
        None => TensorDesc::contiguous(dtype, shape),
    }
    .map_err(|error| error.to_string())?;
    unsafe { from_core(context, &op, desc, sources, alias) }
}
