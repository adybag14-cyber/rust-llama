//! Public GGML tensor/context/graph ABI for the native CPU training runtime.

pub use crate::ggml_backend::{GgmlBackend, GgmlBufferType, GgmlScheduler};
pub use crate::ggml_context::GgmlContext;
use crate::ggml_context::dtype;
#[cfg(test)]
pub(crate) use crate::ggml_context_views::{ggml_view_2d, ggml_view_3d};
pub use crate::ggml_graph::GgmlGraph;
use crate::ggml_graph::{graph_nbytes, graph_overhead, zero};
use crate::ggml_memory::descriptor;
use crate::ggml_ops::{from_core, set_name, simple};
use crate::ggml_types::{FLAG_INPUT, FLAG_LOSS, FLAG_OUTPUT, FLAG_PARAM, GgmlInitParams};
use crate::{GgmlTensor, Result, boolean, ffi, input_slice, reference, reference_mut};
use llama_tensor::{Conv2dParams, DType, GluOp, Op, OpCode, PoolMode, TensorDesc, UnaryOp};
use std::ffi::{CStr, c_char, c_void};
use std::ptr;

#[cfg(test)]
#[path = "ggml_rope_constructors_tests.rs"]
mod ggml_rope_constructor_tests;

ffi!(
    ggml_init(params: GgmlInitParams) -> *mut GgmlContext,
    ptr::null_mut(),
    { Ok(Box::into_raw(unsafe { GgmlContext::new(params)? })) }
);
ffi!(ggml_free(context: *mut GgmlContext) -> (), (), {
    if !context.is_null() {
        unsafe {
            reference(context)?;
            drop(Box::from_raw(context));
        }
    }
    Ok(())
});
ffi!(ggml_reset(context: *mut GgmlContext) -> (), (), {
    unsafe { reference_mut(context)? }.reset();
    Ok(())
});
ffi!(ggml_used_mem(context: *const GgmlContext) -> usize, 0, {
    Ok(unsafe { reference(context)? }.used())
});
ffi!(
    ggml_get_mem_size(context: *const GgmlContext) -> usize,
    0,
    { Ok(unsafe { reference(context)? }.memory_size()) }
);
ffi!(
    ggml_get_mem_buffer(context: *const GgmlContext) -> *mut c_void,
    ptr::null_mut(),
    { Ok(unsafe { reference(context)? }.memory()) }
);
ffi!(
    ggml_get_no_alloc(context: *const GgmlContext) -> bool,
    false,
    { Ok(unsafe { reference(context)? }.no_alloc()) }
);
ffi!(
    ggml_set_no_alloc(context: *mut GgmlContext, value: u8) -> (),
    (),
    {
        unsafe { reference_mut(context)? }.set_no_alloc(boolean(value)?);
        Ok(())
    }
);
ffi!(ggml_tensor_overhead() -> usize, 0, { Ok(368) });
ffi!(
    ggml_graph_overhead_custom(size: usize, gradients: u8) -> usize,
    0,
    { graph_overhead(size, boolean(gradients)?) }
);
ffi!(ggml_graph_overhead() -> usize, 0, { graph_overhead(2048, false) });
ffi!(ggml_type_size(kind: i32) -> usize, 0, {
    Ok(crate::ggml_metadata::type_layout(kind)?.0)
});
ffi!(ggml_blck_size(kind: i32) -> i64, 0, {
    Ok(crate::ggml_metadata::type_layout(kind)?.1)
});
ffi!(ggml_nbytes(tensor: *const GgmlTensor) -> usize, 0, {
    crate::ggml_geometry::bytes(unsafe { reference(tensor)? })
});
ffi!(ggml_nelements(tensor: *const GgmlTensor) -> i64, 0, {
    crate::ggml_geometry::elements(&unsafe { reference(tensor)? }.ne)
});
ffi!(
    ggml_is_contiguous(tensor: *const GgmlTensor) -> bool,
    false,
    { crate::ggml_layout::contiguous(unsafe { reference(tensor)? }, 0, 4) }
);

unsafe fn tensor(context: *mut GgmlContext, kind: i32, ne: [i64; 4]) -> Result<*mut GgmlTensor> {
    unsafe { reference_mut(context)?.tensor(kind, ne, None, ptr::null_mut(), 0) }
}
ffi!(
    ggml_new_tensor(
        context: *mut GgmlContext,
        kind: i32,
        dimensions: i32,
        extents: *const i64,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        if !(1..=4).contains(&dimensions) {
            return Err("GGML tensor rank must be between one and four".into());
        }
        let mut shape = [1; 4];
        shape[..dimensions as usize]
            .copy_from_slice(unsafe { input_slice(extents, dimensions as usize)? });
        unsafe { tensor(context, kind, shape) }
    }
);
ffi!(
    ggml_new_tensor_1d(context: *mut GgmlContext, kind: i32, n0: i64) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { tensor(context, kind, [n0, 1, 1, 1]) } }
);
ffi!(
    ggml_new_tensor_2d(context: *mut GgmlContext, kind: i32, n0: i64, n1: i64) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { tensor(context, kind, [n0, n1, 1, 1]) } }
);
ffi!(
    ggml_new_tensor_3d(
        context: *mut GgmlContext,
        kind: i32,
        n0: i64,
        n1: i64,
        n2: i64,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { tensor(context, kind, [n0, n1, n2, 1]) } }
);
ffi!(
    ggml_new_tensor_4d(
        context: *mut GgmlContext,
        kind: i32,
        n0: i64,
        n1: i64,
        n2: i64,
        n3: i64,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { tensor(context, kind, [n0, n1, n2, n3]) } }
);
ffi!(
    ggml_dup_tensor(context: *mut GgmlContext, source: *const GgmlTensor) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let source = unsafe { reference(source)? };
        unsafe { tensor(context, source.type_, source.ne) }
    }
);
ffi!(
    ggml_get_first_tensor(context: *const GgmlContext) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        Ok(unsafe { reference(context)? }
            .tensors()
            .first()
            .copied()
            .unwrap_or(ptr::null_mut()))
    }
);
ffi!(
    ggml_get_next_tensor(context: *const GgmlContext, current: *mut GgmlTensor) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let values = unsafe { reference(context)? }.tensors();
        let index = values
            .iter()
            .position(|&value| value == current)
            .ok_or("tensor does not belong to this context")?;
        Ok(values.get(index + 1).copied().unwrap_or(ptr::null_mut()))
    }
);
ffi!(
    ggml_get_tensor(context: *const GgmlContext, wanted: *const c_char) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        unsafe {
            reference(wanted)?;
        }
        let wanted = unsafe { CStr::from_ptr(wanted) }.to_bytes();
        for &pointer in unsafe { reference(context)? }.tensors() {
            let tensor = unsafe { reference(pointer)? };
            let n = tensor
                .name
                .iter()
                .position(|&v| v == 0)
                .ok_or("unterminated tensor name")?;
            if tensor.name[..n]
                .iter()
                .map(|&v| v as u8)
                .eq(wanted.iter().copied())
            {
                return Ok(pointer);
            }
        }
        Ok(ptr::null_mut())
    }
);
ffi!(
    ggml_set_name(tensor: *mut GgmlTensor, name: *const c_char) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        unsafe {
            reference(name)?;
            set_name(reference_mut(tensor)?, CStr::from_ptr(name).to_bytes());
        }
        Ok(tensor)
    }
);
ffi!(
    ggml_get_name(tensor: *const GgmlTensor) -> *const c_char,
    ptr::null(),
    { Ok(unsafe { reference(tensor)? }.name.as_ptr()) }
);
ffi!(
    ggml_get_data(tensor: *const GgmlTensor) -> *mut c_void,
    ptr::null_mut(),
    { Ok(unsafe { reference(tensor)? }.data) }
);
ffi!(
    ggml_get_data_f32(tensor: *const GgmlTensor) -> *mut f32,
    ptr::null_mut(),
    {
        let tensor = unsafe { reference(tensor)? };
        if tensor.type_ != 0 {
            return Err("tensor data is not F32".into());
        }
        Ok(tensor.data.cast())
    }
);
ffi!(ggml_set_param(tensor: *mut GgmlTensor) -> (), (), {
    let tensor = unsafe { reference_mut(tensor)? };
    if tensor.op != 0 {
        return Err("only a leaf tensor may be a trainable parameter".into());
    }
    tensor.flags |= FLAG_PARAM;
    Ok(())
});
ffi!(ggml_set_input(tensor: *mut GgmlTensor) -> (), (), {
    unsafe { reference_mut(tensor)? }.flags |= FLAG_INPUT;
    Ok(())
});
ffi!(ggml_set_output(tensor: *mut GgmlTensor) -> (), (), {
    unsafe { reference_mut(tensor)? }.flags |= FLAG_OUTPUT;
    Ok(())
});
ffi!(ggml_set_loss(tensor: *mut GgmlTensor) -> (), (), {
    let tensor = unsafe { reference_mut(tensor)? };
    if tensor.type_ != 0
        || descriptor(tensor)?
            .elements()
            .map_err(|error| error.to_string())?
            != 1
    {
        return Err("training loss must be a scalar F32 tensor".into());
    }
    tensor.flags |= FLAG_LOSS;
    Ok(())
});
ffi!(
    ggml_set_zero(tensor: *mut GgmlTensor) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        unsafe { zero(tensor)? };
        Ok(tensor)
    }
);

ffi!(
    ggml_new_graph_custom(context: *mut GgmlContext, size: usize, gradients: u8) -> *mut GgmlGraph,
    ptr::null_mut(),
    {
        let gradients = boolean(gradients)?;
        unsafe { reference_mut(context)? }.graph(
            GgmlGraph::new(size, gradients)?,
            graph_nbytes(size, gradients)?,
        )
    }
);
ffi!(
    ggml_new_graph(context: *mut GgmlContext) -> *mut GgmlGraph,
    ptr::null_mut(),
    {
        unsafe { reference_mut(context)? }
            .graph(GgmlGraph::new(2048, false)?, graph_nbytes(2048, false)?)
    }
);
ffi!(
    ggml_build_forward_expand(graph: *mut GgmlGraph, tensor: *mut GgmlTensor) -> (),
    (),
    { unsafe { reference_mut(graph)?.expand(tensor) } }
);
ffi!(
    ggml_build_backward_expand(
        context: *mut GgmlContext,
        graph: *mut GgmlGraph,
        accumulators: *const *mut GgmlTensor,
    ) -> (),
    (),
    {
        let graph = unsafe { reference_mut(graph)? };
        let values = if accumulators.is_null() {
            None
        } else {
            Some(unsafe { input_slice(accumulators, graph.nodes.len())? })
        };
        unsafe { graph.backward(reference_mut(context)?, values) }
    }
);
ffi!(
    ggml_graph_dup(
        context: *mut GgmlContext,
        graph: *mut GgmlGraph,
        force_gradients: u8,
    ) -> *mut GgmlGraph,
    ptr::null_mut(),
    {
        let copy = unsafe { reference(graph)? }.duplicate(boolean(force_gradients)?)?;
        let bytes = graph_nbytes(copy.capacity, copy.with_gradients)?;
        unsafe { reference_mut(context)? }.graph(copy, bytes)
    }
);
ffi!(ggml_graph_size(graph: *mut GgmlGraph) -> i32, 0, {
    Ok(unsafe { reference(graph)? }.capacity as i32)
});
ffi!(ggml_graph_n_nodes(graph: *mut GgmlGraph) -> i32, 0, {
    Ok(unsafe { reference(graph)? }.nodes.len() as i32)
});
ffi!(
    ggml_graph_node(graph: *mut GgmlGraph, index: i32) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let graph = unsafe { reference(graph)? };
        let index = if index < 0 {
            graph.nodes.len() as i64 + i64::from(index)
        } else {
            i64::from(index)
        };
        graph
            .nodes
            .get(usize::try_from(index).map_err(|_| "negative graph node index")?)
            .copied()
            .ok_or_else(|| "graph node index exceeds its node count".into())
    }
);
ffi!(
    ggml_graph_nodes(graph: *mut GgmlGraph) -> *mut *mut GgmlTensor,
    ptr::null_mut(),
    { Ok(unsafe { reference_mut(graph)? }.nodes.as_mut_ptr()) }
);
ffi!(
    ggml_graph_get_grad(graph: *const GgmlGraph, tensor: *const GgmlTensor) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let graph = unsafe { reference(graph)? };
        if !graph.with_gradients {
            return Err("graph has no gradient table".into());
        }
        Ok(graph
            .gradients
            .get(&(tensor as usize))
            .copied()
            .unwrap_or(ptr::null_mut()))
    }
);
ffi!(
    ggml_graph_get_grad_acc(graph: *const GgmlGraph, tensor: *const GgmlTensor) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let graph = unsafe { reference(graph)? };
        if !graph.with_gradients {
            return Err("graph has no gradient table".into());
        }
        Ok(graph
            .accumulators
            .get(&(tensor as usize))
            .copied()
            .unwrap_or(ptr::null_mut()))
    }
);
ffi!(ggml_graph_reset(graph: *mut GgmlGraph) -> (), (), {
    if !graph.is_null() {
        unsafe { reference(graph)?.reset()? };
    }
    Ok(())
});
ffi!(ggml_graph_clear(graph: *mut GgmlGraph) -> (), (), {
    unsafe { reference_mut(graph)? }.clear();
    Ok(())
});
ffi!(
    ggml_graph_compute_with_ctx(
        context: *mut GgmlContext,
        graph: *mut GgmlGraph,
        threads: i32,
    ) -> i32,
    -1,
    {
        unsafe {
            reference(context)?;
        }
        if threads != 1 {
            return Err("native C graph execution currently requires one CPU worker".into());
        }
        // The frozen context wrapper always creates a work-buffer object, even
        // when its source planner requests no payload. Account for that object
        // only in the explicitly source-qualified zero-workspace domain; this
        // does not pretend that other operations have zero native workspace.
        if unsafe { reference(graph)?.has_qualified_zero_workspace()? } {
            unsafe { reference_mut(context)?.work_buffer(0)? };
        }
        unsafe { reference(graph)?.compute()? };
        Ok(0)
    }
);
ffi!(ggml_cpu_init() -> (), (), { Ok(()) });

macro_rules! unary {
    ($name:ident, $op:expr) => {
        ffi!(
            $name(context: *mut GgmlContext, a: *mut GgmlTensor) -> *mut GgmlTensor,
            ptr::null_mut(),
            { unsafe { simple(reference_mut(context)?, $op, &[a], false) } }
        );
    };
}
macro_rules! binary {
    ($name:ident, $op:expr) => {
        ffi!(
            $name(
                context: *mut GgmlContext,
                a: *mut GgmlTensor,
                b: *mut GgmlTensor,
            ) -> *mut GgmlTensor,
            ptr::null_mut(),
            { unsafe { simple(reference_mut(context)?, $op, &[a, b], false) } }
        );
    };
}
unary!(ggml_dup, Op::Dup);
unary!(ggml_sqr, Op::Square);
unary!(ggml_sqrt, Op::Sqrt);
unary!(ggml_log, Op::Log);
unary!(ggml_sin, Op::Sin);
unary!(ggml_cos, Op::Cos);
unary!(ggml_sum, Op::Sum);
unary!(ggml_sum_rows, Op::SumRows);
unary!(ggml_mean, Op::Mean);
unary!(ggml_argmax, Op::ArgMax);
unary!(ggml_cont, Op::Contiguous);
unary!(ggml_abs, Op::Unary(UnaryOp::ABS));
unary!(ggml_sgn, Op::Unary(UnaryOp::SGN));
unary!(ggml_neg, Op::Unary(UnaryOp::NEG));
unary!(ggml_step, Op::Unary(UnaryOp::STEP));
unary!(ggml_relu, Op::Unary(UnaryOp::RELU));
unary!(ggml_silu, Op::Unary(UnaryOp::SILU));
unary!(ggml_exp, Op::Unary(UnaryOp::EXP));
unary!(ggml_expm1, Op::Unary(UnaryOp::EXPM1));
unary!(ggml_softplus, Op::Unary(UnaryOp::SOFTPLUS));
unary!(ggml_tanh, Op::Unary(UnaryOp::TANH));
unary!(ggml_gelu, Op::Unary(UnaryOp::GELU));
binary!(ggml_add, Op::Add);
binary!(ggml_add1, Op::AddScalar);
binary!(ggml_sub, Op::Sub);
binary!(ggml_mul, Op::Mul);
binary!(ggml_div, Op::Div);
binary!(ggml_mul_mat, Op::MatMul);
binary!(ggml_out_prod, Op::OutProd);
binary!(ggml_count_equal, Op::CountEqual);
binary!(ggml_cross_entropy_loss, Op::CrossEntropyLoss);
ffi!(
    ggml_scale(context: *mut GgmlContext, a: *mut GgmlTensor, scale: f32) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        unsafe {
            simple(
                reference_mut(context)?,
                Op::Scale { scale, bias: 0.0 },
                &[a],
                false,
            )
        }
    }
);
ffi!(
    ggml_scale_bias(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        scale: f32,
        bias: f32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        unsafe {
            simple(
                reference_mut(context)?,
                Op::Scale { scale, bias },
                &[a],
                false,
            )
        }
    }
);
ffi!(
    ggml_scale_inplace(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        scale: f32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        unsafe {
            simple(
                reference_mut(context)?,
                Op::Scale { scale, bias: 0.0 },
                &[a],
                true,
            )
        }
    }
);

fn shape(extents: [i64; 4]) -> Result<[usize; 4]> {
    let mut shape = [0; 4];
    for (out, value) in shape.iter_mut().zip(extents) {
        *out = usize::try_from(value).map_err(|_| "negative tensor extent")?;
    }
    Ok(shape)
}
ffi!(
    ggml_repeat_4d(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        n0: i64,
        n1: i64,
        n2: i64,
        n3: i64,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        unsafe {
            simple(
                reference_mut(context)?,
                Op::Repeat {
                    shape: shape([n0, n1, n2, n3])?,
                },
                &[a],
                false,
            )
        }
    }
);
ffi!(
    ggml_repeat_back(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        unsafe {
            simple(
                reference_mut(context)?,
                Op::RepeatBack {
                    shape: descriptor(reference(b)?)?.ne,
                },
                &[a],
                false,
            )
        }
    }
);
ffi!(
    ggml_reshape_4d(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        n0: i64,
        n1: i64,
        n2: i64,
        n3: i64,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        unsafe {
            simple(
                reference_mut(context)?,
                Op::Reshape {
                    shape: shape([n0, n1, n2, n3])?,
                },
                &[a],
                false,
            )
        }
    }
);
ffi!(
    ggml_view_1d(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        n0: i64,
        offset: usize,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let desc = TensorDesc::contiguous(
            dtype(unsafe { reference(a)? }.type_)?,
            shape([n0, 1, 1, 1])?,
        )
        .map_err(|error| error.to_string())?;
        unsafe {
            simple(
                reference_mut(context)?,
                Op::View {
                    shape: desc.ne,
                    strides: desc.nb,
                    offset,
                },
                &[a],
                false,
            )
        }
    }
);
ffi!(
    ggml_view_4d(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        n0: i64,
        n1: i64,
        n2: i64,
        n3: i64,
        nb1: usize,
        nb2: usize,
        nb3: usize,
        offset: usize,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let source = unsafe { reference(a)? };
        let width = dtype(source.type_)?.type_size();
        if source.nb[0] != width {
            return Err("strided view requires contiguous source blocks on axis zero".into());
        }
        unsafe {
            simple(
                reference_mut(context)?,
                Op::View {
                    shape: shape([n0, n1, n2, n3])?,
                    strides: [width, nb1, nb2, nb3],
                    offset,
                },
                &[a],
                false,
            )
        }
    }
);
ffi!(
    ggml_permute(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        axis0: i32,
        axis1: i32,
        axis2: i32,
        axis3: i32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let mut axes = [0; 4];
        for (out, value) in axes.iter_mut().zip([axis0, axis1, axis2, axis3]) {
            *out = usize::try_from(value).map_err(|_| "negative permutation axis")?;
        }
        unsafe { simple(reference_mut(context)?, Op::Permute { axes }, &[a], false) }
    }
);
unary!(ggml_transpose, Op::Transpose);
ffi!(
    ggml_acc(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
        nb1: usize,
        nb2: usize,
        nb3: usize,
        offset: usize,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        unsafe {
            simple(
                reference_mut(context)?,
                Op::Acc {
                    strides: [nb1, nb2, nb3],
                    offset,
                },
                &[a, b],
                false,
            )
        }
    }
);
ffi!(
    ggml_set(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
        nb1: usize,
        nb2: usize,
        nb3: usize,
        offset: usize,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        unsafe {
            simple(
                reference_mut(context)?,
                Op::Set {
                    strides: [nb1, nb2, nb3],
                    offset,
                },
                &[a, b],
                false,
            )
        }
    }
);
ffi!(
    ggml_cast(context: *mut GgmlContext, a: *mut GgmlTensor, target: i32) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        unsafe {
            simple(
                reference_mut(context)?,
                Op::Cast {
                    dtype: dtype(target)?,
                },
                &[a],
                false,
            )
        }
    }
);
ffi!(
    ggml_cpy(context: *mut GgmlContext, a: *mut GgmlTensor, b: *mut GgmlTensor) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let source = descriptor(unsafe { reference(a)? })?;
        let dest = descriptor(unsafe { reference(b)? })?;
        if source.elements().map_err(|error| error.to_string())?
            != dest.elements().map_err(|error| error.to_string())?
        {
            return Err("CPY changes the element count".into());
        }
        let result = unsafe {
            from_core(
                reference_mut(context)?,
                &Op::Copy {
                    dtype: dest.dtype,
                    shape: dest.ne,
                },
                dest,
                &[a],
                Some((b, 0)),
            )?
        };
        unsafe { reference_mut(result)? }.src[1] = b;
        let a_name = crate::ggml_ops::name(unsafe { reference(a)? })?;
        let b_name = crate::ggml_ops::name(unsafe { reference(b)? })?;
        let label = if b_name.is_empty() {
            [a_name.as_slice(), b" (copy)"].concat()
        } else {
            [b_name.as_slice(), b" (copy of ", a_name.as_slice(), b")"].concat()
        };
        set_name(unsafe { reference_mut(result)? }, &label);
        Ok(result)
    }
);
ffi!(
    ggml_rms_norm(context: *mut GgmlContext, a: *mut GgmlTensor, epsilon: f32) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        unsafe { crate::ggml_activation::normalization(context, a, Op::RmsNorm { epsilon }, false) }
    }
);
ffi!(
    ggml_norm(context: *mut GgmlContext, a: *mut GgmlTensor, epsilon: f32) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { crate::ggml_activation::normalization(context, a, Op::Norm { epsilon }, false) } }
);
ffi!(
    ggml_diag_mask_inf(context: *mut GgmlContext, a: *mut GgmlTensor, past: i32) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        unsafe {
            simple(
                reference_mut(context)?,
                Op::DiagMask {
                    past: usize::try_from(past).map_err(|_| "negative mask prefix")?,
                    zero: false,
                },
                &[a],
                false,
            )
        }
    }
);
ffi!(
    ggml_diag_mask_zero(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        past: i32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        unsafe {
            simple(
                reference_mut(context)?,
                Op::DiagMask {
                    past: usize::try_from(past).map_err(|_| "negative mask prefix")?,
                    zero: true,
                },
                &[a],
                false,
            )
        }
    }
);
ffi!(
    ggml_swiglu_split(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { crate::ggml_activation::glu(context, a, b, GluOp::SWIGLU.id() as i32, false) } }
);
ffi!(
    ggml_geglu_split(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        b: *mut GgmlTensor,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { crate::ggml_activation::glu(context, a, b, GluOp::GEGLU.id() as i32, false) } }
);
ffi!(
    ggml_swiglu(context: *mut GgmlContext, a: *mut GgmlTensor) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        unsafe {
            crate::ggml_activation::glu(
                context,
                a,
                ptr::null_mut(),
                GluOp::SWIGLU.id() as i32,
                false,
            )
        }
    }
);
ffi!(
    ggml_get_rows(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        indices: *mut GgmlTensor,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let a_desc = descriptor(unsafe { reference(a)? })?;
        let b_desc = descriptor(unsafe { reference(indices)? })?;
        if b_desc.dtype != DType::I32
            || a_desc.ne[2] != b_desc.ne[1]
            || a_desc.ne[3] != b_desc.ne[2]
            || b_desc.ne[3] != 1
        {
            return Err("gather index shape or type is invalid".into());
        }
        let kind = if a_desc.dtype == DType::I32 {
            DType::I32
        } else {
            DType::F32
        };
        let desc = TensorDesc::contiguous(
            kind,
            [a_desc.ne[0], b_desc.ne[0], b_desc.ne[1], b_desc.ne[2]],
        )
        .map_err(|error| error.to_string())?;
        unsafe {
            from_core(
                reference_mut(context)?,
                &Op::GetRows,
                desc,
                &[a, indices],
                None,
            )
        }
    }
);

ffi!(
    ggml_cont_2d(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        n0: i64,
        n1: i64,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        unsafe {
            simple(
                reference_mut(context)?,
                Op::ContiguousShape {
                    shape: shape([n0, n1, 1, 1])?,
                },
                &[a],
                false,
            )
        }
    }
);
ffi!(
    ggml_cont_4d(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        n0: i64,
        n1: i64,
        n2: i64,
        n3: i64,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        unsafe {
            simple(
                reference_mut(context)?,
                Op::ContiguousShape {
                    shape: shape([n0, n1, n2, n3])?,
                },
                &[a],
                false,
            )
        }
    }
);
ffi!(
    ggml_reshape_2d(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        n0: i64,
        n1: i64,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        unsafe {
            simple(
                reference_mut(context)?,
                Op::Reshape {
                    shape: shape([n0, n1, 1, 1])?,
                },
                &[a],
                false,
            )
        }
    }
);
ffi!(
    ggml_reshape_3d(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        n0: i64,
        n1: i64,
        n2: i64,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        unsafe {
            simple(
                reference_mut(context)?,
                Op::Reshape {
                    shape: shape([n0, n1, n2, 1])?,
                },
                &[a],
                false,
            )
        }
    }
);

unsafe fn softmax(
    context: *mut GgmlContext,
    a: *mut GgmlTensor,
    mask: *mut GgmlTensor,
    scale: f32,
    max_bias: f32,
    inplace: bool,
) -> Result<*mut GgmlTensor> {
    let desc = descriptor(unsafe { reference(a)? })?;
    if !desc.is_contiguous() {
        return Err("SOFT_MAX requires contiguous input".into());
    }
    let mut sources = vec![a];
    if mask.is_null() {
        if max_bias > 0.0 {
            return Err("positive softmax maximum bias requires a mask".into());
        }
    } else {
        let mask_desc = descriptor(unsafe { reference(mask)? })?;
        if !matches!(mask_desc.dtype, DType::F16 | DType::F32)
            || !mask_desc.is_contiguous()
            || mask_desc.ne[0] != desc.ne[0]
            || mask_desc.ne[1] < desc.ne[1]
            || mask_desc.ne[2] == 0
            || mask_desc.ne[3] == 0
            || !desc.ne[2].is_multiple_of(mask_desc.ne[2])
            || !desc.ne[3].is_multiple_of(mask_desc.ne[3])
        {
            return Err("SOFT_MAX mask has incompatible type, layout or shape".into());
        }
        sources.push(mask);
    }
    unsafe {
        simple(
            reference_mut(context)?,
            Op::SoftmaxExt {
                scale,
                max_bias,
                with_mask: !mask.is_null(),
                with_sinks: false,
            },
            &sources,
            inplace,
        )
    }
}
ffi!(
    ggml_soft_max(context: *mut GgmlContext, a: *mut GgmlTensor) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { softmax(context, a, ptr::null_mut(), 1.0, 0.0, false) } }
);
ffi!(
    ggml_soft_max_ext(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        mask: *mut GgmlTensor,
        scale: f32,
        max_bias: f32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { softmax(context, a, mask, scale, max_bias, false) } }
);
ffi!(
    ggml_soft_max_ext_inplace(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        mask: *mut GgmlTensor,
        scale: f32,
        max_bias: f32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    { unsafe { softmax(context, a, mask, scale, max_bias, true) } }
);
ffi!(
    ggml_soft_max_add_sinks(tensor: *mut GgmlTensor, sinks: *mut GgmlTensor) -> (),
    (),
    {
        let value = unsafe { reference_mut(tensor)? };
        if sinks.is_null() {
            value.src[2] = ptr::null_mut();
            return Ok(());
        }
        let sink = unsafe { reference(sinks)? };
        if value.op != OpCode::SOFT_MAX.id() as i32
            || !value.src[2].is_null()
            || sink.type_ != 0
            || unsafe { reference(value.src[0])? }.ne[2] != sink.ne[0]
        {
            return Err("invalid SOFT_MAX sinks attachment".into());
        }
        value.src[2] = sinks;
        Ok(())
    }
);

#[allow(clippy::too_many_arguments)]
unsafe fn rope(
    context: *mut GgmlContext,
    a: *mut GgmlTensor,
    positions: *mut GgmlTensor,
    factors: *mut GgmlTensor,
    dimensions: i32,
    sections: *const i32,
    mode: i32,
    original_context: i32,
    frequency_base: f32,
    frequency_scale: f32,
    extension_factor: f32,
    attention_factor: f32,
    beta_fast: f32,
    beta_slow: f32,
    inplace: bool,
    backward: bool,
) -> Result<*mut GgmlTensor> {
    // The frozen constructor admits raw signed metadata and parameter bits.
    // Executable modes, dimensions, layouts and numerical boundaries are
    // checked separately by the unchanged graph lowerer and rotary kernel.
    if mode & 1 != 0 {
        return Err("rotary construction requires mode & 1 == 0".into());
    }
    let pos = unsafe { reference(positions)? };
    if pos.type_ != 26 || pos.ne[1..] != [1, 1, 1] {
        return Err("rotary positions require an I32 vector".into());
    }
    let source = unsafe { reference(a)? };
    let multi = mode & 8 != 0;
    let position_count = source.ne[2]
        .checked_mul(if multi { 4 } else { 1 })
        .ok_or("rotary position count overflow")?;
    if pos.ne[0] != position_count {
        return Err("rotary positions require the source mode's count".into());
    }
    if !factors.is_null() {
        let factor = unsafe { reference(factors)? };
        if factor.type_ != 0 || factor.ne[0] < i64::from(dimensions / 2) {
            return Err("rotary frequency factors have invalid type or length".into());
        }
    }
    let mut parameters = [0; 16];
    parameters[1] = dimensions;
    parameters[2] = mode;
    parameters[4] = original_context;
    for (word, value) in parameters[5..11].iter_mut().zip([
        frequency_base,
        frequency_scale,
        extension_factor,
        attention_factor,
        beta_fast,
        beta_slow,
    ]) {
        *word = value.to_bits() as i32;
    }
    if multi && !sections.is_null() {
        parameters[11..15].copy_from_slice(unsafe { input_slice(sections, 4)? });
    }
    let context = unsafe { reference_mut(context)? };
    let result = if inplace {
        unsafe { context.tensor_metadata_view(a)? }
    } else {
        unsafe { context.tensor_metadata_duplicate(a)? }
    };
    let output = unsafe { reference_mut(result)? };
    output.op = if backward {
        OpCode::ROPE_BACK
    } else {
        OpCode::ROPE
    }
    .id() as i32;
    output.op_params = parameters;
    output.src[..3].copy_from_slice(&[a, positions, factors]);
    Ok(result)
}
ffi!(
    ggml_rope(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        positions: *mut GgmlTensor,
        dimensions: i32,
        mode: i32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        unsafe {
            rope(
                context,
                a,
                positions,
                ptr::null_mut(),
                dimensions,
                ptr::null(),
                mode,
                0,
                10_000.0,
                1.0,
                0.0,
                1.0,
                0.0,
                0.0,
                false,
                false,
            )
        }
    }
);
ffi!(
    ggml_rope_inplace(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        positions: *mut GgmlTensor,
        dimensions: i32,
        mode: i32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        unsafe {
            rope(
                context,
                a,
                positions,
                ptr::null_mut(),
                dimensions,
                ptr::null(),
                mode,
                0,
                10_000.0,
                1.0,
                0.0,
                1.0,
                0.0,
                0.0,
                true,
                false,
            )
        }
    }
);
ffi!(
    ggml_rope_custom(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        positions: *mut GgmlTensor,
        dimensions: i32,
        mode: i32,
        original_context: i32,
        frequency_base: f32,
        frequency_scale: f32,
        extension_factor: f32,
        attention_factor: f32,
        beta_fast: f32,
        beta_slow: f32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        unsafe {
            rope(
                context,
                a,
                positions,
                ptr::null_mut(),
                dimensions,
                ptr::null(),
                mode,
                original_context,
                frequency_base,
                frequency_scale,
                extension_factor,
                attention_factor,
                beta_fast,
                beta_slow,
                false,
                false,
            )
        }
    }
);
ffi!(
    ggml_rope_custom_inplace(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        positions: *mut GgmlTensor,
        dimensions: i32,
        mode: i32,
        original_context: i32,
        frequency_base: f32,
        frequency_scale: f32,
        extension_factor: f32,
        attention_factor: f32,
        beta_fast: f32,
        beta_slow: f32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        unsafe {
            rope(
                context,
                a,
                positions,
                ptr::null_mut(),
                dimensions,
                ptr::null(),
                mode,
                original_context,
                frequency_base,
                frequency_scale,
                extension_factor,
                attention_factor,
                beta_fast,
                beta_slow,
                true,
                false,
            )
        }
    }
);
ffi!(
    ggml_rope_ext_inplace(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        positions: *mut GgmlTensor,
        factors: *mut GgmlTensor,
        dimensions: i32,
        mode: i32,
        original_context: i32,
        frequency_base: f32,
        frequency_scale: f32,
        extension_factor: f32,
        attention_factor: f32,
        beta_fast: f32,
        beta_slow: f32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        unsafe {
            rope(
                context,
                a,
                positions,
                factors,
                dimensions,
                ptr::null(),
                mode,
                original_context,
                frequency_base,
                frequency_scale,
                extension_factor,
                attention_factor,
                beta_fast,
                beta_slow,
                true,
                false,
            )
        }
    }
);
ffi!(
    ggml_rope_multi_inplace(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        positions: *mut GgmlTensor,
        factors: *mut GgmlTensor,
        dimensions: i32,
        sections: *const i32,
        mode: i32,
        original_context: i32,
        frequency_base: f32,
        frequency_scale: f32,
        extension_factor: f32,
        attention_factor: f32,
        beta_fast: f32,
        beta_slow: f32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        unsafe {
            rope(
                context,
                a,
                positions,
                factors,
                dimensions,
                sections,
                mode,
                original_context,
                frequency_base,
                frequency_scale,
                extension_factor,
                attention_factor,
                beta_fast,
                beta_slow,
                true,
                false,
            )
        }
    }
);
ffi!(
    ggml_rope_multi_back(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        positions: *mut GgmlTensor,
        factors: *mut GgmlTensor,
        dimensions: i32,
        sections: *const i32,
        mode: i32,
        original_context: i32,
        frequency_base: f32,
        frequency_scale: f32,
        extension_factor: f32,
        attention_factor: f32,
        beta_fast: f32,
        beta_slow: f32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        unsafe {
            rope(
                context,
                a,
                positions,
                factors,
                dimensions,
                sections,
                mode,
                original_context,
                frequency_base,
                frequency_scale,
                extension_factor,
                attention_factor,
                beta_fast,
                beta_slow,
                false,
                true,
            )
        }
    }
);
ffi!(
    ggml_rope_ext(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        positions: *mut GgmlTensor,
        factors: *mut GgmlTensor,
        dimensions: i32,
        mode: i32,
        original_context: i32,
        frequency_base: f32,
        frequency_scale: f32,
        extension_factor: f32,
        attention_factor: f32,
        beta_fast: f32,
        beta_slow: f32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        unsafe {
            rope(
                context,
                a,
                positions,
                factors,
                dimensions,
                ptr::null(),
                mode,
                original_context,
                frequency_base,
                frequency_scale,
                extension_factor,
                attention_factor,
                beta_fast,
                beta_slow,
                false,
                false,
            )
        }
    }
);
ffi!(
    ggml_rope_multi(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        positions: *mut GgmlTensor,
        factors: *mut GgmlTensor,
        dimensions: i32,
        sections: *const i32,
        mode: i32,
        original_context: i32,
        frequency_base: f32,
        frequency_scale: f32,
        extension_factor: f32,
        attention_factor: f32,
        beta_fast: f32,
        beta_slow: f32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        unsafe {
            rope(
                context,
                a,
                positions,
                factors,
                dimensions,
                sections,
                mode,
                original_context,
                frequency_base,
                frequency_scale,
                extension_factor,
                attention_factor,
                beta_fast,
                beta_slow,
                false,
                false,
            )
        }
    }
);
ffi!(
    ggml_rope_ext_back(
        context: *mut GgmlContext,
        a: *mut GgmlTensor,
        positions: *mut GgmlTensor,
        factors: *mut GgmlTensor,
        dimensions: i32,
        mode: i32,
        original_context: i32,
        frequency_base: f32,
        frequency_scale: f32,
        extension_factor: f32,
        attention_factor: f32,
        beta_fast: f32,
        beta_slow: f32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        unsafe {
            rope(
                context,
                a,
                positions,
                factors,
                dimensions,
                ptr::null(),
                mode,
                original_context,
                frequency_base,
                frequency_scale,
                extension_factor,
                attention_factor,
                beta_fast,
                beta_slow,
                false,
                true,
            )
        }
    }
);
ffi!(
    ggml_rope_set_truncate(tensor: *mut GgmlTensor, truncate: u8) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let value = unsafe { reference_mut(tensor)? };
        if !matches!(
            OpCode::from_id(value.op as u32),
            Some(OpCode::ROPE | OpCode::ROPE_BACK)
        ) {
            return Err("truncate option requires a rotary tensor".into());
        }
        value.op_params[3] = i32::from(!boolean(truncate)?);
        Ok(tensor)
    }
);
ffi!(
    ggml_rope_set_offset(tensor: *mut GgmlTensor, offset: i32) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let value = unsafe { reference_mut(tensor)? };
        if !matches!(
            OpCode::from_id(value.op as u32),
            Some(OpCode::ROPE | OpCode::ROPE_BACK)
        ) || offset < 0
            || value.op_params[2] == 24
        {
            return Err("invalid rotary offset".into());
        }
        value.op_params[15] = offset;
        Ok(tensor)
    }
);
ffi!(
    ggml_rope_get_truncate(tensor: *const GgmlTensor) -> bool,
    false,
    {
        let value = unsafe { reference(tensor)? };
        if !matches!(
            OpCode::from_id(value.op as u32),
            Some(OpCode::ROPE | OpCode::ROPE_BACK)
        ) {
            return Err("truncate query requires a rotary tensor".into());
        }
        Ok(value.op_params[3] == 0)
    }
);

fn convolution_extent(
    input: usize,
    kernel: usize,
    stride: i32,
    padding: i32,
    dilation: i32,
) -> Result<usize> {
    if stride <= 0 || dilation <= 0 {
        return Err("convolution stride and dilation must be positive".into());
    }
    let input = i128::try_from(input).map_err(|_| "convolution input exceeds integer range")?;
    let kernel = i128::try_from(kernel).map_err(|_| "convolution kernel exceeds integer range")?;
    let result = (input + 2 * i128::from(padding) - i128::from(dilation) * (kernel - 1) - 1)
        / i128::from(stride)
        + 1;
    usize::try_from(result)
        .ok()
        .filter(|&n| n > 0)
        .ok_or_else(|| "convolution input is too small for its kernel".into())
}
ffi!(
    ggml_im2col(
        context: *mut GgmlContext,
        kernel: *mut GgmlTensor,
        input: *mut GgmlTensor,
        s0: i32,
        s1: i32,
        p0: i32,
        p1: i32,
        d0: i32,
        d1: i32,
        is_2d: u8,
        target_type: i32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let two = boolean(is_2d)?;
        let a = descriptor(unsafe { reference(kernel)? })?;
        let b = descriptor(unsafe { reference(input)? })?;
        if if two {
            a.ne[2] != b.ne[2]
        } else {
            a.ne[1] != b.ne[1] || b.ne[3] != 1
        } {
            return Err("IM2COL channel or rank mismatch".into());
        }
        let width = convolution_extent(b.ne[0], a.ne[0], s0, p0, d0)?;
        let height = if two {
            convolution_extent(b.ne[1], a.ne[1], s1, p1, d1)?
        } else {
            b.ne[2]
        };
        let columns = a.ne[0]
            .checked_mul(a.ne[1])
            .and_then(|n| n.checked_mul(if two { a.ne[2] } else { 1 }))
            .ok_or("IM2COL column size overflow")?;
        let desc = TensorDesc::contiguous(
            dtype(target_type)?,
            [columns, width, height, if two { b.ne[3] } else { 1 }],
        )
        .map_err(|error| error.to_string())?;
        let params = Conv2dParams {
            stride: [s0, s1],
            padding: [p0, p1],
            dilation: [d0, d1],
        };
        unsafe {
            from_core(
                reference_mut(context)?,
                &Op::Im2col {
                    params,
                    is_2d: two,
                    dtype: desc.dtype,
                },
                desc,
                &[kernel, input],
                None,
            )
        }
    }
);
ffi!(
    ggml_pool_2d(
        context: *mut GgmlContext,
        input: *mut GgmlTensor,
        mode: i32,
        k0: i32,
        k1: i32,
        s0: i32,
        s1: i32,
        p0: f32,
        p1: f32,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let source = descriptor(unsafe { reference(input)? })?;
        let mode = match mode {
            0 => PoolMode::Max,
            1 => PoolMode::Average,
            _ => return Err("unsupported pooling operation".into()),
        };
        if k0 <= 0
            || k1 <= 0
            || s0 <= 0
            || s1 <= 0
            || !p0.is_finite()
            || !p1.is_finite()
            || p0 != p0.trunc()
            || p1 != p1.trunc()
            || p0 < i32::MIN as f32
            || p0 >= i32::MAX as f32
            || p1 < i32::MIN as f32
            || p1 >= i32::MAX as f32
        {
            return Err(
                "CPU pooling requires positive kernel/stride and representable integer padding"
                    .into(),
            );
        }
        let mut shape = source.ne;
        for (dimension, (kernel, stride, padding)) in
            shape[..2].iter_mut().zip([(k0, s0, p0), (k1, s1, p1)])
        {
            let count =
                ((*dimension as f32 + 2.0 * padding - kernel as f32) / stride as f32 + 1.0).trunc();
            if !count.is_finite() || count < 1.0 || count >= usize::MAX as f32 {
                return Err("pooling input is too small or output size overflows".into());
            }
            *dimension = count as usize;
        }
        let desc = TensorDesc::contiguous(DType::F32, shape).map_err(|error| error.to_string())?;
        unsafe {
            from_core(
                reference_mut(context)?,
                &Op::Pool2d {
                    mode,
                    kernel: [k0 as usize, k1 as usize],
                    stride: [s0 as usize, s1 as usize],
                    padding: [p0, p1],
                },
                desc,
                &[input],
                None,
            )
        }
    }
);
ffi!(
    ggml_set_rows(
        context: *mut GgmlContext,
        destination: *mut GgmlTensor,
        values: *mut GgmlTensor,
        indices: *mut GgmlTensor,
    ) -> *mut GgmlTensor,
    ptr::null_mut(),
    {
        let a = descriptor(unsafe { reference(destination)? })?;
        let b = descriptor(unsafe { reference(values)? })?;
        let c = descriptor(unsafe { reference(indices)? })?;
        if a.ne[0] != b.ne[0]
            || a.ne[2] != b.ne[2]
            || a.ne[3] != b.ne[3]
            || b.ne[1] != c.ne[0]
            || c.ne[1] == 0
            || c.ne[2] == 0
            || !b.ne[2].is_multiple_of(c.ne[1])
            || !b.ne[3].is_multiple_of(c.ne[2])
            || c.ne[3] != 1
            || !matches!(c.dtype, DType::I64 | DType::I32)
            || !matches!(b.dtype, DType::F32 | DType::F16)
            || a.nb[0] != a.dtype.type_size()
            || b.nb[0] != b.dtype.type_size()
        {
            return Err("SET_ROWS has incompatible values, row layout or integer indices".into());
        }
        unsafe {
            from_core(
                reference_mut(context)?,
                &Op::SetRows,
                a,
                &[destination, values, indices],
                Some((destination, 0)),
            )
        }
    }
);
ffi!(
    ggml_prec_set_acc(tensor: *mut GgmlTensor, precision: i32) -> bool,
    false,
    {
        let tensor = unsafe { reference_mut(tensor)? };
        match OpCode::from_id(tensor.op as u32) {
            Some(OpCode::MUL_MAT | OpCode::MUL_MAT_ID) => tensor.op_params[0] = precision,
            Some(OpCode::FLASH_ATTN_EXT) => tensor.op_params[3] = precision,
            _ => return Ok(false),
        }
        Ok(true)
    }
);
