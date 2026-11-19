//! Frozen direct convolution, one-dimensional pooling and resize constructors.
//!
//! Construction preserves source metadata and raw parameter words. Execution
//! reuses the existing checked one-worker tensor kernels; no numeric fallback
//! is provided here. Composite im2col/matmul convenience graphs are separate.

use crate::ggml_context::{GgmlContext, dtype};
use crate::ggml_memory::{GraphMemory, descriptor};
use crate::{GgmlTensor, Result, ffi, reference, reference_mut};
use llama_tensor::{
    Conv2dParams, Conv3dParams, DType, Op, OpCode, PoolMode, ResizeMode, TensorDesc,
};
use std::ptr;

fn conv_size(input: i64, kernel: i64, stride: i32, padding: i32, dilation: i32) -> Result<i64> {
    // In the frozen expression 2*padding is an int operation, whereas the
    // kernel/dilation product and the remaining expression use signed int64.
    let twice_padding = padding
        .checked_mul(2)
        .ok_or("convolution padding overflows I32")?;
    let extent = kernel
        .checked_sub(1)
        .and_then(|n| n.checked_mul(i64::from(dilation)))
        .ok_or("convolution kernel extent overflows I64")?;
    input
        .checked_add(i64::from(twice_padding))
        .and_then(|n| n.checked_sub(extent))
        .and_then(|n| n.checked_sub(1))
        .and_then(|n| n.checked_div(i64::from(stride)))
        .and_then(|n| n.checked_add(1))
        .ok_or_else(|| "convolution output geometry has undefined signed arithmetic".into())
}

fn transpose_size(input: i64, kernel: i64, stride: i32) -> Result<i64> {
    input
        .checked_sub(1)
        .and_then(|n| n.checked_mul(i64::from(stride)))
        .and_then(|n| n.checked_add(kernel))
        .ok_or_else(|| "transpose-convolution output geometry overflows I64".into())
}

fn transpose1d_size(input: i64, kernel: i64, stride: i32) -> Result<i64> {
    // The 1D helper evaluates (kernel - 1) and adds one back only after
    // combining terms. Preserve its defined signed intermediates too.
    let extent = kernel
        .checked_sub(1)
        .ok_or("transpose-1D kernel extent overflows I64")?;
    input
        .checked_sub(1)
        .and_then(|n| n.checked_mul(i64::from(stride)))
        .and_then(|n| n.checked_add(extent))
        .and_then(|n| n.checked_add(1))
        .ok_or_else(|| "transpose-1D output geometry overflows I64".into())
}

fn pool_size(input: i64, kernel: i32, stride: i32, padding: i32) -> Result<i64> {
    // ggml_calc_pool_output_size takes float padding, so the whole expression
    // is evaluated in F32 before its final truncating conversion to int64_t.
    let size = ((input as f32 + 2.0 * padding as f32 - kernel as f32) / stride as f32) + 1.0;
    if !size.is_finite()
        || !(-9_223_372_036_854_775_808.0_f32..9_223_372_036_854_775_808.0_f32).contains(&size)
    {
        return Err("pool output geometry has no defined I64 conversion".into());
    }
    let size = size as i64;
    if size <= 0 {
        return Err("POOL_1D construction requires a positive first output extent".into());
    }
    Ok(size)
}

fn channel_contiguous(tensor: &GgmlTensor) -> Result<bool> {
    Ok(tensor.nb[0] > tensor.nb[2]
        && tensor.nb[1] > tensor.nb[0]
        && tensor.nb[2] == dtype(tensor.type_)?.type_size())
}

/// # Safety
/// The context and supplied source descriptors remain live and exclusively
/// available. This helper copies metadata and never accesses source payloads.
unsafe fn create(
    context: *mut GgmlContext,
    kind: i32,
    shape: [i64; 4],
    code: OpCode,
    sources: &[*mut GgmlTensor],
    parameters: &[i32],
) -> Result<*mut GgmlTensor> {
    let mut metadata = GgmlTensor {
        type_: kind,
        ne: shape,
        ..GgmlTensor::default()
    };
    let result = unsafe { reference_mut(context)?.tensor_metadata_duplicate(&mut metadata)? };
    let output = unsafe { reference_mut(result)? };
    output.op = code.id() as i32;
    output.src[..sources.len()].copy_from_slice(sources);
    output.op_params[..parameters.len()].copy_from_slice(parameters);
    Ok(result)
}

ffi!(
    ggml_conv_transpose_1d(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
        s0: i32,
        p0: i32,
        d0: i32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let kernel = unsafe { reference(a)? };
        let input = unsafe { reference(b)? };
        if input.ne[2..] != [1, 1]
            || kernel.ne[2] != input.ne[1]
            || kernel.ne[3] != 1
            || p0 != 0
            || d0 != 1
        {
            return Err("CONV_TRANSPOSE_1D construction requires compatible channels, a matrix input, zero padding and unit dilation".into());
        }
        let shape = [
            transpose1d_size(input.ne[0], kernel.ne[0], s0)?,
            kernel.ne[1],
            input.ne[2],
            1,
        ];
        unsafe {
            create(
                context,
                0,
                shape,
                OpCode::CONV_TRANSPOSE_1D,
                &[a, b],
                &[s0, p0, d0],
            )
        }
    }
);

ffi!(
    ggml_conv_transpose_2d_p0(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
        stride: i32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let kernel = unsafe { reference(a)? };
        let input = unsafe { reference(b)? };
        if kernel.ne[3] != input.ne[2] {
            return Err("CONV_TRANSPOSE_2D construction requires compatible channels".into());
        }
        let shape = [
            transpose_size(input.ne[0], kernel.ne[0], stride)?,
            transpose_size(input.ne[1], kernel.ne[1], stride)?,
            kernel.ne[2],
            input.ne[3],
        ];
        unsafe {
            create(
                context,
                0,
                shape,
                OpCode::CONV_TRANSPOSE_2D,
                &[a, b],
                &[stride],
            )
        }
    }
);

/// # Safety
/// Context and both source descriptors are live; this is metadata-only work.
unsafe fn direct2d(
    context: *mut GgmlContext,
    a: *mut GgmlTensor,
    b: *mut GgmlTensor,
    parameters: [i32; 6],
    depthwise: bool,
) -> Result<*mut GgmlTensor> {
    let kernel = unsafe { reference(a)? };
    let input = unsafe { reference(b)? };
    if if depthwise {
        kernel.ne[2] != 1 || kernel.ne[3] != input.ne[2]
    } else {
        kernel.ne[2] != input.ne[2]
    } {
        return Err("direct convolution construction requires compatible channels".into());
    }
    let [s0, s1, p0, p1, d0, d1] = parameters;
    let shape = [
        conv_size(input.ne[0], kernel.ne[0], s0, p0, d0)?,
        conv_size(input.ne[1], kernel.ne[1], s1, p1, d1)?,
        if depthwise { input.ne[2] } else { kernel.ne[3] },
        input.ne[3],
    ];
    let channel_strides = if depthwise && channel_contiguous(input)? {
        let kind = dtype(input.type_)?;
        if kind.block_size() != 1 {
            return Err(
                "channel-contiguous convolution construction requires scalar storage".into(),
            );
        }
        let nb0 = shape[2]
            .checked_mul(kind.type_size() as i64)
            .ok_or("channel-contiguous convolution stride overflows I64")?
            as usize;
        Some([nb0, (shape[0] as usize).wrapping_mul(nb0), kind.type_size()])
    } else {
        None
    };
    let code = if depthwise {
        OpCode::CONV_2D_DW
    } else {
        OpCode::CONV_2D
    };
    let result = unsafe { create(context, input.type_, shape, code, &[a, b], &parameters)? };
    if let Some(strides) = channel_strides {
        // The frozen helper changes only nb[0..3]; nb[3] retains dense extent.
        unsafe { reference_mut(result)? }.nb[..3].copy_from_slice(&strides);
    }
    Ok(result)
}

ffi!(
    ggml_conv_2d_direct(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
        s0: i32,
        s1: i32,
        p0: i32,
        p1: i32,
        d0: i32,
        d1: i32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { direct2d(context, a, b, [s0, s1, p0, p1, d0, d1], false) } }
);

ffi!(
    ggml_conv_2d_dw_direct(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
        s0: i32,
        s1: i32,
        p0: i32,
        p1: i32,
        d0: i32,
        d1: i32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { direct2d(context, a, b, [s0, s1, p0, p1, d0, d1], true) } }
);

ffi!(
    ggml_conv_3d_direct(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
        s0: i32,
        s1: i32,
        s2: i32,
        p0: i32,
        p1: i32,
        p2: i32,
        d0: i32,
        d1: i32,
        d2: i32,
        channels: i32,
        batches: i32,
        outputs: i32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let kernel = unsafe { reference(a)? };
        let input = unsafe { reference(b)? };
        if kernel.ne[3] != i64::from(channels) * i64::from(outputs)
            || input.ne[3] != i64::from(channels) * i64::from(batches)
        {
            return Err(
                "CONV_3D construction requires matching packed channel and batch dimensions".into(),
            );
        }
        let shape = [
            conv_size(input.ne[0], kernel.ne[0], s0, p0, d0)?,
            conv_size(input.ne[1], kernel.ne[1], s1, p1, d1)?,
            conv_size(input.ne[2], kernel.ne[2], s2, p2, d2)?,
            i64::from(outputs) * i64::from(batches),
        ];
        unsafe {
            create(
                context,
                0,
                shape,
                OpCode::CONV_3D,
                &[a, b],
                &[
                    s0, s1, s2, p0, p1, p2, d0, d1, d2, channels, batches, outputs,
                ],
            )
        }
    }
);

ffi!(
    ggml_pool_1d(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        mode: i32,
        kernel: i32,
        stride: i32,
        padding: i32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let input = unsafe { reference(a)? };
        let shape = [
            pool_size(input.ne[0], kernel, stride, padding)?,
            input.ne[1],
            input.ne[2],
            input.ne[3],
        ];
        unsafe {
            create(
                context,
                0,
                shape,
                OpCode::POOL_1D,
                &[a],
                &[mode, kernel, stride, padding],
            )
        }
    }
);

fn resize_mode(flags: u32) -> Result<ResizeMode> {
    let mode = match flags & 0xff {
        0 => ResizeMode::Nearest,
        1 => ResizeMode::Bilinear,
        2 => ResizeMode::Bicubic,
        _ => return Err("unknown interpolation mode".into()),
    };
    if flags & (1 << 9) != 0 && mode != ResizeMode::Bilinear {
        return Err("interpolation antialiasing requires bilinear mode".into());
    }
    Ok(mode)
}

/// # Safety
/// Context and input are live; no source payload is inspected.
unsafe fn interpolate(
    context: *mut GgmlContext,
    a: *mut GgmlTensor,
    shape: [i64; 4],
    flags: u32,
) -> Result<*mut GgmlTensor> {
    resize_mode(flags)?;
    if unsafe { reference(a)? }.type_ != 0 {
        return Err("interpolation construction requires F32 input".into());
    }
    unsafe { create(context, 0, shape, OpCode::UPSCALE, &[a], &[flags as i32]) }
}

ffi!(
    ggml_upscale(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        factor: i32,
        mode: i32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        if factor <= 1 {
            return Err("UPSCALE construction requires a scale factor greater than one".into());
        }
        let input = unsafe { reference(a)? };
        let shape = [
            input.ne[0]
                .checked_mul(i64::from(factor))
                .ok_or("UPSCALE width overflows I64")?,
            input.ne[1]
                .checked_mul(i64::from(factor))
                .ok_or("UPSCALE height overflows I64")?,
            input.ne[2],
            input.ne[3],
        ];
        unsafe { interpolate(context, a, shape, mode as u32) }
    }
);

ffi!(
    ggml_upscale_ext(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        ne0: i32,
        ne1: i32,
        ne2: i32,
        ne3: i32,
        mode: i32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        unsafe {
            interpolate(
                context,
                a,
                [
                    i64::from(ne0),
                    i64::from(ne1),
                    i64::from(ne2),
                    i64::from(ne3),
                ],
                mode as u32,
            )
        }
    }
);

ffi!(
    ggml_interpolate(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        ne0: i64,
        ne1: i64,
        ne2: i64,
        ne3: i64,
        mode: u32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { interpolate(context, a, [ne0, ne1, ne2, ne3], mode) } }
);

fn positive(value: i32) -> Result<usize> {
    if value <= 0 {
        return Err("spatial execution requires positive size parameters".into());
    }
    Ok(value as usize)
}

fn independent_elements(desc: &TensorDesc) -> Result<()> {
    // Native direct/resize kernels use scalar byte addresses. Sort active axes
    // so both WHCN and CWHN orders are admitted; ignore unused singleton axes.
    let mut axes: Vec<_> = desc
        .ne
        .into_iter()
        .zip(desc.nb)
        .filter(|(n, _)| *n > 1)
        .collect();
    axes.sort_unstable_by_key(|(_, stride)| *stride);
    let mut span = 4usize;
    for (extent, stride) in axes {
        if !stride.is_multiple_of(4) || stride < span {
            return Err("spatial output has overlapping or unaligned scalar addresses".into());
        }
        span = (extent - 1)
            .checked_mul(stride)
            .and_then(|extra| span.checked_add(extra))
            .ok_or("spatial destination span overflow")?;
    }
    Ok(())
}

/// # Safety
/// The descriptor's required source pointers are live. This checks metadata
/// only; the shared tensor kernels validate input payloads and numeric bounds.
pub(crate) unsafe fn lower(tensor: &GgmlTensor) -> Result<Op> {
    let desc = descriptor(tensor)?;
    if desc.dtype != DType::F32 {
        return Err("spatial CPU execution requires an F32 destination".into());
    }
    let code = OpCode::from_id(tensor.op as u32).ok_or("unknown spatial operation")?;
    let p = tensor.op_params;
    independent_elements(&desc)?;
    let canonical =
        TensorDesc::contiguous(DType::F32, desc.ne).map_err(|error| error.to_string())?;
    if matches!(
        code,
        OpCode::CONV_TRANSPOSE_1D | OpCode::CONV_TRANSPOSE_2D | OpCode::POOL_1D
    ) && desc.nb != canonical.nb
    {
        return Err("spatial flat-write execution requires canonical output strides".into());
    }
    let params = Conv2dParams {
        stride: [p[0], p[1]],
        padding: [p[2], p[3]],
        dilation: [p[4], p[5]],
    };
    Ok(match code {
        // The CPU transpose-1D kernel reads only the stride word; raw padding
        // and dilation words are retained but do not change this execution.
        OpCode::CONV_TRANSPOSE_1D => Op::ConvTranspose1d {
            stride: positive(p[0])?,
        },
        OpCode::CONV_TRANSPOSE_2D => Op::ConvTranspose2d {
            stride: positive(p[0])?,
        },
        OpCode::CONV_2D => Op::Conv2d { params },
        OpCode::CONV_2D_DW => {
            let input = unsafe { reference(tensor.src[1])? };
            let mut expected = canonical;
            if channel_contiguous(input)? {
                expected.nb[0] = desc.ne[2]
                    .checked_mul(4)
                    .ok_or("channel output stride overflow")?;
                expected.nb[1] = desc.ne[0]
                    .checked_mul(expected.nb[0])
                    .ok_or("channel output stride overflow")?;
                expected.nb[2] = 4;
            }
            if desc.nb != expected.nb {
                return Err(
                    "depthwise execution requires the source-selected output layout".into(),
                );
            }
            Op::Conv2dDepthwise { params }
        }
        OpCode::CONV_3D => {
            let channels = positive(p[9])?;
            positive(p[10])?;
            positive(p[11])?;
            let kernel = unsafe { reference(tensor.src[0])? };
            let input = unsafe { reference(tensor.src[1])? };
            if kernel.ne[3] != i64::from(p[9]) * i64::from(p[11])
                || input.ne[3] != i64::from(p[9]) * i64::from(p[10])
                || tensor.ne[3] != i64::from(p[10]) * i64::from(p[11])
            {
                return Err(
                    "CONV_3D raw channel/batch parameters disagree with descriptor extents".into(),
                );
            }
            Op::Conv3d {
                params: Conv3dParams {
                    stride: [p[0], p[1], p[2]],
                    padding: [p[3], p[4], p[5]],
                    dilation: [p[6], p[7], p[8]],
                },
                input_channels: channels,
            }
        }
        OpCode::POOL_1D => Op::Pool1d {
            mode: match p[0] {
                0 => PoolMode::Max,
                1 => PoolMode::Average,
                _ => return Err("unknown pool operation".into()),
            },
            kernel: positive(p[1])?,
            stride: positive(p[2])?,
            padding: p[3],
        },
        OpCode::UPSCALE => Op::Resize {
            shape: desc.ne,
            mode: resize_mode(p[0] as u32)?,
            align_corners: p[0] & (1 << 8) != 0,
            antialias: p[0] & (1 << 9) != 0,
        },
        _ => return Err("operation is outside the direct spatial constructor cohort".into()),
    })
}

pub(crate) fn require_disjoint_output(
    memory: &GraphMemory,
    output: *mut GgmlTensor,
    sources: &[*mut GgmlTensor],
) -> Result<()> {
    for &source in sources {
        if memory.overlap_offset(output, source)?.is_some() {
            return Err("spatial output/input overlap requires native live-write execution".into());
        }
    }
    Ok(())
}

fn parameter(value: usize) -> Result<i32> {
    i32::try_from(value).map_err(|_| "spatial parameter exceeds INT32_MAX".into())
}

/// # Safety
/// Required source pointers are live. The caller has allocated the descriptor.
pub(crate) unsafe fn encode(
    tensor: &mut GgmlTensor,
    op: &Op,
    sources: &[*mut GgmlTensor],
) -> Result<()> {
    match op {
        Op::ConvTranspose1d { stride } => {
            tensor.op_params[..3].copy_from_slice(&[parameter(*stride)?, 0, 1])
        }
        Op::ConvTranspose2d { stride } => tensor.op_params[0] = parameter(*stride)?,
        Op::Conv2d { params } | Op::Conv2dDepthwise { params } => tensor.op_params[..6]
            .copy_from_slice(&[
                params.stride[0],
                params.stride[1],
                params.padding[0],
                params.padding[1],
                params.dilation[0],
                params.dilation[1],
            ]),
        Op::Conv3d {
            params,
            input_channels,
        } => {
            let channels = parameter(*input_channels)?;
            if channels <= 0 {
                return Err("CONV_3D encoding requires positive channels".into());
            }
            let kernel =
                unsafe { reference(*sources.first().ok_or("CONV_3D encoding requires kernel")?)? };
            let input =
                unsafe { reference(*sources.get(1).ok_or("CONV_3D encoding requires image")?)? };
            if kernel.ne[3].checked_rem(i64::from(channels)) != Some(0)
                || input.ne[3].checked_rem(i64::from(channels)) != Some(0)
            {
                return Err("CONV_3D encoding requires exact packed channel counts".into());
            }
            let batches = i32::try_from(input.ne[3] / i64::from(channels))
                .map_err(|_| "CONV_3D batch count exceeds I32")?;
            let outputs = i32::try_from(kernel.ne[3] / i64::from(channels))
                .map_err(|_| "CONV_3D output count exceeds I32")?;
            tensor.op_params[..12].copy_from_slice(&[
                params.stride[0],
                params.stride[1],
                params.stride[2],
                params.padding[0],
                params.padding[1],
                params.padding[2],
                params.dilation[0],
                params.dilation[1],
                params.dilation[2],
                channels,
                batches,
                outputs,
            ]);
        }
        Op::Pool1d {
            mode,
            kernel,
            stride,
            padding,
        } => tensor.op_params[..4].copy_from_slice(&[
            *mode as i32,
            parameter(*kernel)?,
            parameter(*stride)?,
            *padding,
        ]),
        Op::Resize {
            mode,
            align_corners,
            antialias,
            ..
        } => {
            tensor.op_params[0] =
                *mode as i32 | (i32::from(*align_corners) << 8) | (i32::from(*antialias) << 9)
        }
        _ => return Err("operation is outside the spatial parameter encoder".into()),
    }
    Ok(())
}

#[cfg(test)]
#[path = "ggml_conv_constructors_tests.rs"]
mod tests;
