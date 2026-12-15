//! Frozen GGML reflection and raw precision metadata.
//!
//! Names and flags describe public enum slots, including removed types; they
//! do not advertise codec, graph, or backend execution support. Descriptor
//! queries read only their operation and parameter fields. Precision words are
//! copied without interpreting or validating an enum discriminant.
//!
//! Source: frozen ggml/src/ggml.c and ggml/include/ggml.h (MIT licensed).
//! Copyright (c) 2023-2026 The ggml authors.

use crate::{GgmlTensor, Result, ffi, reference, reference_mut};
use llama_quant::DType;
use std::ffi::{CStr, c_char};
use std::ptr;

const OP_MUL_MAT: i32 = 29;
const OP_MUL_MAT_ID: i32 = 30;
const OP_FLASH_ATTN_EXT: i32 = 74;
const OP_UNARY: i32 = 92;
const OP_GLU: i32 = 101;
const MAX_SRC: i32 = 10;

// Removed slots have a name, false is_quantized, and zero size/block metadata.
// Active sizes reuse the already ported block layouts, not an execution check.
static TYPES: [(&CStr, Option<DType>, bool); 44] = [
    (c"f32", Some(DType::F32), false),        // 0
    (c"f16", Some(DType::F16), false),        // 1
    (c"q4_0", Some(DType::Q4_0), true),       // 2
    (c"q4_1", Some(DType::Q4_1), true),       // 3
    (c"DEPRECATED", None, false),             // 4
    (c"DEPRECATED", None, false),             // 5
    (c"q5_0", Some(DType::Q5_0), true),       // 6
    (c"q5_1", Some(DType::Q5_1), true),       // 7
    (c"q8_0", Some(DType::Q8_0), true),       // 8
    (c"q8_1", Some(DType::Q8_1), true),       // 9
    (c"q2_K", Some(DType::Q2_K), true),       // 10
    (c"q3_K", Some(DType::Q3_K), true),       // 11
    (c"q4_K", Some(DType::Q4_K), true),       // 12
    (c"q5_K", Some(DType::Q5_K), true),       // 13
    (c"q6_K", Some(DType::Q6_K), true),       // 14
    (c"q8_K", Some(DType::Q8_K), true),       // 15
    (c"iq2_xxs", Some(DType::IQ2_XXS), true), // 16
    (c"iq2_xs", Some(DType::IQ2_XS), true),   // 17
    (c"iq3_xxs", Some(DType::IQ3_XXS), true), // 18
    (c"iq1_s", Some(DType::IQ1_S), true),     // 19
    (c"iq4_nl", Some(DType::IQ4_NL), true),   // 20
    (c"iq3_s", Some(DType::IQ3_S), true),     // 21
    (c"iq2_s", Some(DType::IQ2_S), true),     // 22
    (c"iq4_xs", Some(DType::IQ4_XS), true),   // 23
    (c"i8", Some(DType::I8), false),          // 24
    (c"i16", Some(DType::I16), false),        // 25
    (c"i32", Some(DType::I32), false),        // 26
    (c"i64", Some(DType::I64), false),        // 27
    (c"f64", Some(DType::F64), false),        // 28
    (c"iq1_m", Some(DType::IQ1_M), true),     // 29
    (c"bf16", Some(DType::BF16), false),      // 30
    (
        c"TYPE_Q4_0_4_4 REMOVED, use Q4_0 with runtime repacking",
        None,
        false,
    ), // 31
    (
        c"TYPE_Q4_0_4_8 REMOVED, use Q4_0 with runtime repacking",
        None,
        false,
    ), // 32
    (
        c"TYPE_Q4_0_8_8 REMOVED, use Q4_0 with runtime repacking",
        None,
        false,
    ), // 33
    (c"tq1_0", Some(DType::TQ1_0), true),     // 34
    (c"tq2_0", Some(DType::TQ2_0), true),     // 35
    (
        c"TYPE_IQ4_NL_4_4 REMOVED, use IQ4_NL with runtime repacking",
        None,
        false,
    ), // 36
    (
        c"TYPE_IQ4_NL_4_8 REMOVED, use IQ4_NL with runtime repacking",
        None,
        false,
    ), // 37
    (
        c"TYPE_IQ4_NL_8_8 REMOVED, use IQ4_NL with runtime repacking",
        None,
        false,
    ), // 38
    (c"mxfp4", Some(DType::MXFP4), true),     // 39
    (c"nvfp4", Some(DType::NVFP4), true),     // 40
    (c"q1_0", Some(DType::Q1_0), true),       // 41
    (c"q2_0", Some(DType::Q2_0), true),       // 42
    (c"f8_e4m3", Some(DType::F8_E4M3), false), // 43
];

static OP_SYMBOLS: [&CStr; 102] = [
    c"none",
    c"x",
    c"x+y",
    c"x[i]+y",
    c"x+y",
    c"view(x,nb,offset)+=y->x",
    c"x-y",
    c"x*y",
    c"x/y",
    c"x^2",
    c"√x",
    c"log(x)",
    c"sin(x)",
    c"cos(x)",
    c"Σx",
    c"Σx_k",
    c"cumsum(x)",
    c"Σx/n",
    c"argmax(x)",
    c"count_equal(x)",
    c"repeat(x)",
    c"repeat_back(x)",
    c"concat(x, y)",
    c"silu_back(x)",
    c"norm(x)",
    c"rms_norm(x)",
    c"rms_norm_back(x)",
    c"group_norm(x)",
    c"l2_norm(x)",
    c"X*Y",
    c"X[i]*Y",
    c"X*Y",
    c"x*v",
    c"y-\\>view(x)",
    c"x-\\>y",
    c"cont(x)",
    c"reshape(x)",
    c"view(x)",
    c"permute(x)",
    c"transpose(x)",
    c"get_rows(x)",
    c"get_rows_back(x)",
    c"set_rows(x)",
    c"diag(x)",
    c"diag_mask_inf(x)",
    c"diag_mask_zero(x)",
    c"soft_max(x)",
    c"soft_max_back(x)",
    c"rope(x)",
    c"rope_back(x)",
    c"clamp(x)",
    c"conv_transpose_1d(x)",
    c"im2col(x)",
    c"im2col_back(x)",
    c"im2col_3d(x)",
    c"col2im_1d(x)",
    c"conv_2d(x)",
    c"conv_3d(x)",
    c"conv_2d_dw(x)",
    c"conv_transpose_2d(x)",
    c"pool_1d(x)",
    c"pool_2d(x)",
    c"pool_2d_back(x)",
    c"upscale(x)",
    c"pad(x)",
    c"pad_reflect_1d(x)",
    c"roll(x)",
    c"arange(start, stop, step)",
    c"timestep_embedding(timesteps, dim, max_period)",
    c"argsort(x)",
    c"top_k(x)",
    c"leaky_relu(x)",
    c"tri(x)",
    c"fill(x, c)",
    c"flash_attn_ext(x)",
    c"flash_attn_back(x)",
    c"ssm_conv(x)",
    c"ssm_scan(x)",
    c"win_part(x)",
    c"win_unpart(x)",
    c"get_rel_pos(x)",
    c"add_rel_pos(x)",
    c"rwkv_wkv6(k, v, r, tf, td, s)",
    c"gated_linear_attn(k, v, q, gate, s)",
    c"rwkv_wkv7(r, w, k, v, a, b, s)",
    c"A X = B, A triangular, solve X",
    c"gated_delta_net(q, k, v, g, beta, s)",
    c"lightning_indexer(q, k, weights, mask)",
    c"dsv4_hc_comb(mixes, scale, base)",
    c"dsv4_hc_pre(x, weights)",
    c"dsv4_hc_post(x, residual, post, comb)",
    c"top_k_mask(mask, top_k, score, blocks, extra)",
    c"unary(x)",
    c"map_custom(x)",
    c"map_custom(x,y)",
    c"map_custom(x,y,z)",
    c"custom(x)",
    c"cross_entropy_loss(x,y)",
    c"cross_entropy_loss_back(x,y)",
    c"adamw(x)",
    c"sgd(x)",
    c"glu(x)",
];

static UNARY_NAMES: [&CStr; 22] = [
    c"ABS",
    c"SGN",
    c"NEG",
    c"STEP",
    c"TANH",
    c"ELU",
    c"RELU",
    c"SIGMOID",
    c"GELU",
    c"GELU_QUICK",
    c"SILU",
    c"HARDSWISH",
    c"HARDSIGMOID",
    c"EXP",
    c"EXPM1",
    c"SOFTPLUS",
    c"GELU_ERF",
    c"XIELU",
    c"FLOOR",
    c"CEIL",
    c"ROUND",
    c"TRUNC",
];

static GLU_NAMES: [&CStr; 7] = [
    c"REGLU",
    c"GEGLU",
    c"SWIGLU",
    c"SWIGLU_OAI",
    c"GEGLU_ERF",
    c"GEGLU_QUICK",
    c"SWIGLU_CLAMP",
];

fn type_metadata(kind: i32) -> Result<&'static (&'static CStr, Option<DType>, bool)> {
    usize::try_from(kind)
        .ok()
        .and_then(|index| TYPES.get(index))
        .ok_or_else(|| "unknown GGML tensor type metadata slot".to_string())
}

/// Public table metadata includes removed slots without admitting execution.
pub(crate) fn type_layout(kind: i32) -> Result<(usize, i64)> {
    Ok(match type_metadata(kind)?.1 {
        Some(kind) => (kind.type_size(), kind.block_size() as i64),
        None => (0, 0),
    })
}

fn name_at(table: &[&'static CStr], index: i32, description: &str) -> Result<*const c_char> {
    usize::try_from(index)
        .ok()
        .and_then(|index| table.get(index))
        .map(|name| name.as_ptr())
        .ok_or_else(|| format!("unknown GGML {description}"))
}

fn source_index(index: i32) -> Result<()> {
    if !(0..MAX_SRC).contains(&index) {
        return Err("GGML precision source index is outside 0..GGML_MAX_SRC".into());
    }
    Ok(())
}

// The admitted x86-64 originals execute DIVSD for the removed 0/0 slots.
// This side-effecting instruction preserves the default-environment invalid
// status instead of letting ordinary floating-point optimization fold it away.
// Other targets retain the NaN-class contract pending native status evidence.
#[cfg(target_arch = "x86_64")]
fn removed_type_sizef() -> f64 {
    let mut value = 0.0_f64;
    // SAFETY: SSE2 is part of the x86-64 baseline. This instruction touches no
    // memory or stack and changes no floating-point control mode. The ordinary
    // Rust default-environment requirement still applies. Its exception status
    // is intentional, so this assembly is neither pure nor preserves_flags.
    unsafe {
        core::arch::asm!(
            "divsd {value}, {value}",
            value = inout(xmm_reg) value,
            options(nostack),
        );
    }
    value
}

#[cfg(not(target_arch = "x86_64"))]
fn removed_type_sizef() -> f64 {
    // No floating-point status parity is claimed for unqualified targets.
    f64::NAN
}

ffi!(ggml_type_name(kind: i32) -> *const c_char, ptr::null(), {
    Ok(type_metadata(kind)?.0.as_ptr())
});
ffi!(ggml_type_sizef(kind: i32) -> f64, 0.0, {
    match type_metadata(kind)?.1 {
        Some(kind) => Ok(kind.type_size() as f64 / kind.block_size() as f64),
        // Removed slots are valid metadata: 0/0 produces NaN without a checked
        // diagnostic or executable dtype. Native x86-64 also preserves the
        // original default-environment invalid-operation status.
        None => Ok(removed_type_sizef()),
    }
});
ffi!(ggml_is_quantized(kind: i32) -> bool, false, {
    Ok(type_metadata(kind)?.2)
});
ffi!(ggml_unary_op_name(op: i32) -> *const c_char, ptr::null(), {
    name_at(&UNARY_NAMES, op, "unary operation")
});
ffi!(ggml_glu_op_name(op: i32) -> *const c_char, ptr::null(), {
    name_at(&GLU_NAMES, op, "GLU operation")
});
ffi!(ggml_op_symbol(op: i32) -> *const c_char, ptr::null(), {
    name_at(&OP_SYMBOLS, op, "operation")
});
ffi!(ggml_get_unary_op(tensor: *const GgmlTensor) -> i32, 0, {
    let tensor = unsafe { reference(tensor)? };
    if tensor.op != OP_UNARY {
        return Err("GGML unary query requires a UNARY operation".into());
    }
    Ok(tensor.op_params[0])
});
ffi!(ggml_get_glu_op(tensor: *const GgmlTensor) -> i32, 0, {
    let tensor = unsafe { reference(tensor)? };
    if tensor.op != OP_GLU {
        return Err("GGML GLU query requires a GLU operation".into());
    }
    Ok(tensor.op_params[0])
});
ffi!(
    ggml_op_desc(tensor: *const GgmlTensor) -> *const c_char,
    ptr::null(),
    {
        let tensor = unsafe { reference(tensor)? };
        match tensor.op {
            OP_UNARY => name_at(&UNARY_NAMES, tensor.op_params[0], "unary operation"),
            OP_GLU => name_at(&GLU_NAMES, tensor.op_params[0], "GLU operation"),
            op => {
                // Validate the frozen enum range without requiring the operation
                // to be executable. The existing name function owns that table.
                name_at(&OP_SYMBOLS, op, "operation")?;
                Ok(unsafe { crate::ggml_names::ggml_op_name(op) })
            }
        }
    }
);
ffi!(
    ggml_status_to_string(status: i32) -> *const c_char,
    ptr::null(),
    {
        let name = match status {
            -2 => c"GGML status: error (failed to allocate memory)",
            -1 => c"GGML status: error (operation failed)",
            0 => c"GGML status: success",
            1 => c"GGML status: warning (operation aborted)",
            _ => c"GGML status: unknown",
        };
        Ok(name.as_ptr())
    }
);
ffi!(
    ggml_prec_set_src(tensor: *mut GgmlTensor, precision: i32, index: i32) -> bool,
    false,
    {
        source_index(index)?;
        let tensor = unsafe { reference_mut(tensor)? };
        match tensor.op {
            OP_MUL_MAT | OP_MUL_MAT_ID if index == 1 => {
                tensor.op_params[3] = precision;
                Ok(true)
            }
            _ => Ok(false),
        }
    }
);
ffi!(
    ggml_prec_get_src(tensor: *const GgmlTensor, index: i32) -> i32,
    0,
    {
        source_index(index)?;
        let tensor = unsafe { reference(tensor)? };
        match tensor.op {
            OP_MUL_MAT | OP_MUL_MAT_ID if index == 1 => Ok(tensor.op_params[3]),
            _ => Ok(0),
        }
    }
);
ffi!(ggml_prec_get_acc(tensor: *const GgmlTensor) -> i32, 0, {
    let tensor = unsafe { reference(tensor)? };
    match tensor.op {
        OP_MUL_MAT | OP_MUL_MAT_ID => Ok(tensor.op_params[0]),
        OP_FLASH_ATTN_EXT => Ok(tensor.op_params[3]),
        _ => Ok(0),
    }
});

#[cfg(test)]
#[path = "ggml_metadata_tests.rs"]
mod tests;
