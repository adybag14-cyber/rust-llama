//! Frozen composite convolution graphs and their extraction constructors.
//!
//! The convenience functions build the original extraction, matrix product,
//! reshape, permutation and copy nodes. Their order and intermediate dtypes
//! are observable; replacing the chain with a direct convolution changes it.
//! Numerical execution remains in the existing shared Rust tensor kernels.

use crate::ggml_context::GgmlContext;
use crate::ggml_memory::{GraphMemory, descriptor};
use crate::ggml_ops::simple;
use crate::{GgmlTensor, Result, boolean, ffi, input_slice, reference, reference_mut};
use llama_tensor::{Conv3dParams, Op, OpCode};
use std::ptr;

fn product(values: &[i64]) -> Result<i64> {
    values.iter().try_fold(1_i64, |out, &value| {
        out.checked_mul(value)
            .ok_or_else(|| "composite convolution dimension product overflows I64".into())
    })
}

fn quotient(value: i64, divisor: i64) -> Result<i64> {
    value
        .checked_div(divisor)
        .ok_or_else(|| "composite convolution has undefined signed division".into())
}

fn conv_size(input: i64, kernel: i64, stride: i32, padding: i32, dilation: i32) -> Result<i64> {
    // The source evaluates 2*padding in int and the remaining expression in
    // int64_t; preserve each defined intermediate and truncating division.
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

fn extraction_type(kind: i32) -> i32 {
    if kind == 30 { 0 } else { 1 }
}

/// # Safety
/// Context and supplied descriptors remain live and exclusively available.
/// This helper copies metadata and never reads source payloads.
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

/// # Safety
/// Context and source descriptor are live; the shared primitive preserves its
/// metadata name and canonical view owner without inspecting the payload.
unsafe fn reshape(
    context: *mut GgmlContext,
    source: *mut GgmlTensor,
    shape: [i64; 4],
) -> Result<*mut GgmlTensor> {
    let mut target = [0; 4];
    for (out, value) in target.iter_mut().zip(shape) {
        *out =
            usize::try_from(value).map_err(|_| "reshape extent is negative or exceeds size_t")?;
    }
    unsafe {
        simple(
            reference_mut(context)?,
            Op::Reshape { shape: target },
            &[source],
            false,
        )
    }
}

/// # Safety
/// Context and source descriptors are live and exclusively available.
unsafe fn matmul(
    context: *mut GgmlContext,
    a: *mut GgmlTensor,
    b: *mut GgmlTensor,
) -> Result<*mut GgmlTensor> {
    unsafe { simple(reference_mut(context)?, Op::MatMul, &[a, b], false) }
}

/// # Safety
/// Context and source descriptor are live and exclusively available.
unsafe fn permute_copy(
    context: *mut GgmlContext,
    source: *mut GgmlTensor,
    axes: [usize; 4],
) -> Result<*mut GgmlTensor> {
    let view = unsafe {
        simple(
            reference_mut(context)?,
            Op::Permute { axes },
            &[source],
            false,
        )?
    };
    unsafe { simple(reference_mut(context)?, Op::Contiguous, &[view], false) }
}

/// Metadata-only counterpart of frozen ggml_im2col for the composite graphs.
/// Numerical dtype, stride and positive-dilation checks belong to execution.
/// # Safety
/// Context and both descriptors are live and exclusively available.
unsafe fn extract2d(
    context: *mut GgmlContext,
    a: *mut GgmlTensor,
    b: *mut GgmlTensor,
    parameters: [i32; 6],
    is_2d: bool,
    kind: i32,
) -> Result<*mut GgmlTensor> {
    let k = unsafe { reference(a)? }.ne;
    let n = unsafe { reference(b)? }.ne;
    if if is_2d {
        k[2] != n[2]
    } else {
        k[1] != n[1] || n[3] != 1
    } {
        return Err("IM2COL construction requires compatible channel counts".into());
    }
    let [s0, s1, p0, p1, d0, d1] = parameters;
    let height = if is_2d {
        conv_size(n[1], k[1], s1, p1, d1)?
    } else {
        0
    };
    let width = conv_size(n[0], k[0], s0, p0, d0)?;
    if width <= 0 || (is_2d && height <= 0) {
        return Err("IM2COL construction requires positive spatial output extents".into());
    }
    let shape = if is_2d {
        [product(&[k[2], k[1], k[0]])?, width, height, n[3]]
    } else {
        [product(&[k[1], k[0]])?, width, n[2], 1]
    };
    unsafe {
        create(
            context,
            kind,
            shape,
            OpCode::IM2COL,
            &[a, b],
            &[s0, s1, p0, p1, d0, d1, i32::from(is_2d)],
        )
    }
}

/// # Safety
/// Context and both descriptors remain live and exclusively available.
unsafe fn ordinary2d(
    context: *mut GgmlContext,
    a: *mut GgmlTensor,
    b: *mut GgmlTensor,
    parameters: [i32; 6],
    is_2d: bool,
) -> Result<*mut GgmlTensor> {
    let kernel = unsafe { *reference(a)? };
    let col = unsafe {
        extract2d(
            context,
            a,
            b,
            parameters,
            is_2d,
            extraction_type(kernel.type_),
        )?
    };
    let n = unsafe { reference(col)? }.ne;
    let k = kernel.ne;
    // Both pinned MSVC and GNU originals evaluate the second reshape argument
    // first. Keep that measured arena order, while preserving MUL_MAT roles.
    let weights = unsafe {
        reshape(
            context,
            a,
            if is_2d {
                [product(&[k[0], k[1], k[2]])?, k[3], 1, 1]
            } else {
                [product(&[k[0], k[1]])?, k[2], 1, 1]
            },
        )?
    };
    let columns = unsafe {
        reshape(
            context,
            col,
            [
                n[0],
                if is_2d {
                    product(&[n[3], n[2], n[1]])?
                } else {
                    product(&[n[2], n[1]])?
                },
                1,
                1,
            ],
        )?
    };
    let result = unsafe { matmul(context, columns, weights)? };
    let result = unsafe {
        reshape(
            context,
            result,
            if is_2d {
                [n[1], n[2], n[3], k[3]]
            } else {
                [n[1], n[2], k[2], 1]
            },
        )?
    };
    unsafe {
        permute_copy(
            context,
            result,
            if is_2d { [0, 1, 3, 2] } else { [0, 2, 1, 3] },
        )
    }
}

ffi!(
    ggml_conv_1d(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
        s0: i32,
        p0: i32,
        d0: i32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { ordinary2d(context, a, b, [s0, 0, p0, 0, d0, 0], false) } }
);
ffi!(
    ggml_conv_1d_ph(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
        stride: i32,
        dilation: i32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let padding = (unsafe { reference(a)? }.ne[0] / 2) as i32;
        unsafe { ordinary2d(context, a, b, [stride, 0, padding, 0, dilation, 0], false) }
    }
);

/// # Safety
/// Context and both source descriptors are live and exclusively available.
unsafe fn depthwise1d(
    context: *mut GgmlContext,
    a: *mut GgmlTensor,
    b: *mut GgmlTensor,
    stride: i32,
    padding: i32,
    dilation: i32,
) -> Result<*mut GgmlTensor> {
    let n = unsafe { reference(b)? }.ne;
    let kind = extraction_type(unsafe { reference(a)? }.type_);
    let image = unsafe { reshape(context, b, [n[0], 1, n[1], n[2]])? };
    let col = unsafe {
        extract2d(
            context,
            a,
            image,
            [stride, 0, padding, 0, dilation, 0],
            false,
            kind,
        )?
    };
    let result = unsafe { matmul(context, col, a)? };
    let shape = unsafe { reference(result)? }.ne;
    unsafe { reshape(context, result, [shape[0], shape[2], 1, 1]) }
}

ffi!(
    ggml_conv_1d_dw(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
        s0: i32,
        p0: i32,
        d0: i32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { depthwise1d(context, a, b, s0, p0, d0) } }
);
ffi!(
    ggml_conv_1d_dw_ph(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
        s0: i32,
        d0: i32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let padding = (unsafe { reference(a)? }.ne[0] / 2) as i32;
        unsafe { depthwise1d(context, a, b, s0, padding, d0) }
    }
);

ffi!(
    ggml_conv_2d(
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
    { unsafe { ordinary2d(context, a, b, [s0, s1, p0, p1, d0, d1], true) } }
);
ffi!(
    ggml_conv_2d_sk_p0(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let k = unsafe { reference(a)? }.ne;
        unsafe { ordinary2d(context, a, b, [k[0] as i32, k[1] as i32, 0, 0, 1, 1], true) }
    }
);
ffi!(
    ggml_conv_2d_s1_ph(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let k = unsafe { reference(a)? }.ne;
        unsafe {
            ordinary2d(
                context,
                a,
                b,
                [1, 1, (k[0] / 2) as i32, (k[1] / 2) as i32, 1, 1],
                true,
            )
        }
    }
);
ffi!(
    ggml_conv_2d_dw(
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
    {
        let kernel = unsafe { *reference(a)? };
        let k = kernel.ne;
        let n = unsafe { reference(b)? }.ne;
        let weights = unsafe { reshape(context, a, [k[0], k[1], 1, product(&[k[2], k[3]])?])? };
        let image = unsafe { reshape(context, b, [n[0], n[1], 1, product(&[n[2], n[3]])?])? };
        let col = unsafe {
            extract2d(
                context,
                weights,
                image,
                [s0, s1, p0, p1, d0, d1],
                true,
                extraction_type(kernel.type_),
            )?
        };
        let c = unsafe { reference(col)? }.ne;
        let columns =
            unsafe { reshape(context, col, [c[0], product(&[c[2], c[1]])?, n[2], n[3]])? };
        let w = unsafe { reference(weights)? }.ne;
        let weights =
            unsafe { reshape(context, weights, [product(&[w[0], w[1]])?, w[2], w[3], 1])? };
        let result = unsafe { matmul(context, weights, columns)? };
        unsafe { reshape(context, result, [c[1], c[2], n[2], n[3]]) }
    }
);

/// # Safety
/// Context and both descriptors are live and exclusively available.
unsafe fn extract3d(
    context: *mut GgmlContext,
    a: *mut GgmlTensor,
    b: *mut GgmlTensor,
    channels: i64,
    parameters: [i32; 9],
    kind: i32,
) -> Result<*mut GgmlTensor> {
    let k = unsafe { reference(a)? }.ne;
    let n = unsafe { reference(b)? }.ne;
    let batches = quotient(n[3], channels)?;
    // The constructor evaluates this quotient even though OC is unused.
    let _outputs = quotient(k[3], channels)?;
    let [s0, s1, s2, p0, p1, p2, d0, d1, d2] = parameters;
    let depth = conv_size(n[2], k[2], s2, p2, d2)?;
    let height = conv_size(n[1], k[1], s1, p1, d1)?;
    let width = conv_size(n[0], k[0], s0, p0, d0)?;
    if [depth, height, width].into_iter().any(|n| n <= 0) {
        return Err("IM2COL_3D construction requires positive spatial output extents".into());
    }
    let shape = [
        product(&[k[0], k[1], k[2], channels])?,
        width,
        height,
        product(&[depth, batches])?,
    ];
    // int64_t IC is deliberately narrowed into the frozen I32 parameter slot.
    // Execution rejects nonpositive/truncated incompatible channel metadata.
    unsafe {
        create(
            context,
            kind,
            shape,
            OpCode::IM2COL_3D,
            &[a, b],
            &[s0, s1, s2, p0, p1, p2, d0, d1, d2, channels as i32],
        )
    }
}

ffi!(
    ggml_im2col_3d(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
        channels: i64,
        s0: i32,
        s1: i32,
        s2: i32,
        p0: i32,
        p1: i32,
        p2: i32,
        d0: i32,
        d1: i32,
        d2: i32,
        dst_type: i32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        unsafe {
            extract3d(
                context,
                a,
                b,
                channels,
                [s0, s1, s2, p0, p1, p2, d0, d1, d2],
                dst_type,
            )
        }
    }
);

ffi!(
    ggml_conv_3d(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
        channels: i64,
        s0: i32,
        s1: i32,
        s2: i32,
        p0: i32,
        p1: i32,
        p2: i32,
        d0: i32,
        d1: i32,
        d2: i32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let kernel = unsafe { *reference(a)? };
        let k = kernel.ne;
        let n = unsafe { reference(b)? }.ne;
        let col = unsafe {
            extract3d(
                context,
                a,
                b,
                channels,
                [s0, s1, s2, p0, p1, p2, d0, d1, d2],
                extraction_type(kernel.type_),
            )?
        };
        let c = unsafe { reference(col)? }.ne;
        let outputs = quotient(k[3], channels)?;
        let batches = quotient(n[3], channels)?;
        let weights = unsafe {
            reshape(
                context,
                a,
                [product(&[k[0], k[1], k[2], channels])?, outputs, 1, 1],
            )?
        };
        let columns =
            unsafe { reshape(context, col, [c[0], product(&[c[3], c[2], c[1]])?, 1, 1])? };
        let result = unsafe { matmul(context, columns, weights)? };
        let depth = quotient(c[3], batches)?;
        let result = unsafe {
            reshape(
                context,
                result,
                [product(&[c[1], c[2]])?, depth, batches, outputs],
            )?
        };
        let result = unsafe { permute_copy(context, result, [0, 1, 3, 2])? };
        unsafe {
            reshape(
                context,
                result,
                [c[1], c[2], depth, product(&[outputs, batches])?],
            )
        }
    }
);

ffi!(
    ggml_im2col_back(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
        ne: *const i64,
        s0: i32,
        s1: i32,
        p0: i32,
        p1: i32,
        d0: i32,
        d1: i32,
        is_2d: u8,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let shape: [i64; 4] = unsafe { input_slice(ne, 4)? }
            .try_into()
            .expect("four extents");
        let is_2d = boolean(is_2d)?;
        // The frozen constructor stores src pointers without dereferencing them.
        // The output is F32 even when either source execution dtype is unsupported.
        unsafe {
            create(
                context,
                0,
                shape,
                OpCode::IM2COL_BACK,
                &[a, b],
                &[s0, s1, p0, p1, d0, d1, i32::from(is_2d)],
            )
        }
    }
);

ffi!(
    ggml_col2im_1d(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        s0: i32,
        oc: i32,
        p0: i32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let source = unsafe { reference(a)? };
        if source.ne[2..] != [1, 1]
            || !crate::ggml_layout::contiguous(source, 0, 4)?
            || !matches!(source.type_, 0 | 1 | 30)
            || s0 <= 0
            || oc <= 0
            || p0 < 0
        {
            return Err("COL2IM_1D construction requires a contiguous F32/F16/BF16 matrix and positive stride/channels with nonnegative padding".into());
        }
        let kernel = quotient(source.ne[0], i64::from(oc))?;
        let padding = p0.checked_mul(2).ok_or("COL2IM_1D padding overflows I32")?;
        let width = source.ne[1]
            .checked_sub(1)
            .and_then(|n| n.checked_mul(i64::from(s0)))
            .and_then(|n| n.checked_add(kernel))
            .and_then(|n| n.checked_sub(i64::from(padding)))
            .ok_or("COL2IM_1D output geometry overflows I64")?;
        if product(&[kernel, i64::from(oc)])? != source.ne[0] || kernel <= 0 || width <= 0 {
            return Err("COL2IM_1D construction requires complete channel blocks and positive kernel/output width".into());
        }
        unsafe {
            create(
                context,
                source.type_,
                [width, i64::from(oc), 1, 1],
                OpCode::COL2IM_1D,
                &[a],
                &[s0, oc, p0],
            )
        }
    }
);

fn nonnegative(value: i32) -> Result<usize> {
    usize::try_from(value).map_err(|_| "extraction parameter is negative".into())
}

pub(crate) fn lower(tensor: &GgmlTensor) -> Result<Op> {
    let p = tensor.op_params;
    if tensor.op == OpCode::IM2COL_3D.id() as i32 {
        Ok(Op::Im2col3d {
            params: Conv3dParams {
                stride: [p[0], p[1], p[2]],
                padding: [p[3], p[4], p[5]],
                dilation: [p[6], p[7], p[8]],
            },
            input_channels: nonnegative(p[9])?,
            dtype: descriptor(tensor)?.dtype,
        })
    } else if tensor.op == OpCode::COL2IM_1D.id() as i32 {
        Ok(Op::Col2im1d {
            stride: nonnegative(p[0])?,
            output_channels: nonnegative(p[1])?,
            padding: nonnegative(p[2])?,
        })
    } else {
        Err("operation is outside the composite extraction constructor cohort".into())
    }
}

/// # Safety
/// Every source descriptor was admitted by the live graph memory table.
pub(crate) unsafe fn require_output(
    memory: &GraphMemory,
    pointer: *mut GgmlTensor,
    tensor: &GgmlTensor,
    sources: &[*mut GgmlTensor],
) -> Result<()> {
    if tensor.op == OpCode::COL2IM_1D.id() as i32 {
        let source = unsafe { reference(*sources.first().ok_or("COL2IM_1D needs a source")?)? };
        // The frozen assertion still checks an empty column matrix. The core
        // descriptor's empty-span contiguity shortcut is deliberately broader.
        if !crate::ggml_layout::contiguous(source, 0, 4)? {
            return Err("COL2IM_1D source requires frozen GGML contiguous storage".into());
        }
    }
    // Shared kernels return dense logical values. The native extraction and
    // fold kernels write a flat destination; BACK additionally asserts nb0.
    // Preserve harmless singleton strides, reject padded/overlapping layouts.
    if !crate::ggml_layout::contiguous(tensor, 0, 4)?
        || (tensor.op == OpCode::IM2COL_BACK.id() as i32 && tensor.nb[0] != 4)
    {
        return Err("extraction output requires contiguous active axes".into());
    }
    for &source in sources {
        if memory.overlap_offset(pointer, source)?.is_some() {
            return Err(
                "extraction output/input overlap requires native live-write execution".into(),
            );
        }
    }
    Ok(())
}

fn parameter(value: usize) -> Result<i32> {
    i32::try_from(value).map_err(|_| "extraction parameter exceeds INT32_MAX".into())
}

pub(crate) fn encode(tensor: &mut GgmlTensor, op: &Op) -> Result<()> {
    match op {
        Op::Im2col3d {
            params,
            input_channels,
            ..
        } => {
            tensor.op_params[..10].copy_from_slice(&[
                params.stride[0],
                params.stride[1],
                params.stride[2],
                params.padding[0],
                params.padding[1],
                params.padding[2],
                params.dilation[0],
                params.dilation[1],
                params.dilation[2],
                parameter(*input_channels)?,
            ]);
        }
        Op::Col2im1d {
            stride,
            output_channels,
            padding,
        } => {
            tensor.op_params[..3].copy_from_slice(&[
                parameter(*stride)?,
                parameter(*output_channels)?,
                parameter(*padding)?,
            ]);
        }
        _ => return Err("operation is outside composite extraction metadata encoding".into()),
    }
    Ok(())
}

#[cfg(test)]
#[path = "ggml_conv_composites_tests.rs"]
mod tests;
