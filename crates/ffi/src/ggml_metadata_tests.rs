//! Literal frozen metadata cases; no tensor allocation or execution is needed.

use super::*;
use crate::ggml::ggml_prec_set_acc;

fn clear_error() {
    // SAFETY: diagnostics are local to this test's thread.
    unsafe { crate::llama_rust_clear_error() }
}

fn error() -> String {
    // SAFETY: copy the thread-local string before another call can replace it.
    unsafe { CStr::from_ptr(crate::llama_rust_last_error()) }
        .to_str()
        .unwrap()
        .to_owned()
}

fn text(pointer: *const c_char) -> &'static str {
    assert!(!pointer.is_null());
    // SAFETY: these tested metadata functions return immutable static strings.
    unsafe { CStr::from_ptr(pointer) }.to_str().unwrap()
}

fn descriptor(op: i32) -> GgmlTensor {
    GgmlTensor {
        dtype: i32::MIN,
        ne: [i64::MIN, -1, 0, i64::MAX],
        nb: [usize::MAX; 4],
        op,
        op_params: [0x1234_5678; 16],
        flags: i32::MAX,
        view_offs: usize::MAX,
        name: [0x7f; 64],
        padding: [0x21; 8],
        ..GgmlTensor::default()
    }
}

#[test]
fn active_type_names_flags_and_fractional_sizes_match_literal_layouts() {
    // Numerators/denominators are the frozen block layouts, independent of the
    // implementation's DType table lookup. All ratios are exactly binary.
    let cases = [
        (0, "f32", 4, 1, false),
        (1, "f16", 2, 1, false),
        (2, "q4_0", 18, 32, true),
        (3, "q4_1", 20, 32, true),
        (6, "q5_0", 22, 32, true),
        (7, "q5_1", 24, 32, true),
        (8, "q8_0", 34, 32, true),
        (9, "q8_1", 36, 32, true),
        (10, "q2_K", 84, 256, true),
        (11, "q3_K", 110, 256, true),
        (12, "q4_K", 144, 256, true),
        (13, "q5_K", 176, 256, true),
        (14, "q6_K", 210, 256, true),
        (15, "q8_K", 292, 256, true),
        (16, "iq2_xxs", 66, 256, true),
        (17, "iq2_xs", 74, 256, true),
        (18, "iq3_xxs", 98, 256, true),
        (19, "iq1_s", 50, 256, true),
        (20, "iq4_nl", 18, 32, true),
        (21, "iq3_s", 110, 256, true),
        (22, "iq2_s", 82, 256, true),
        (23, "iq4_xs", 136, 256, true),
        (24, "i8", 1, 1, false),
        (25, "i16", 2, 1, false),
        (26, "i32", 4, 1, false),
        (27, "i64", 8, 1, false),
        (28, "f64", 8, 1, false),
        (29, "iq1_m", 56, 256, true),
        (30, "bf16", 2, 1, false),
        (34, "tq1_0", 54, 256, true),
        (35, "tq2_0", 66, 256, true),
        (39, "mxfp4", 17, 32, true),
        (40, "nvfp4", 36, 64, true),
        (41, "q1_0", 18, 128, true),
        (42, "q2_0", 18, 64, true),
        (43, "f8_e4m3", 1, 1, false),
    ];
    clear_error();
    for (id, name, bytes, block, quantized) in cases {
        // SAFETY: scalar enum IDs are checked by the boundary.
        unsafe {
            assert_eq!(text(ggml_type_name(id)), name, "type {id}");
            assert_eq!(ggml_is_quantized(id), quantized, "type {id}");
            assert_eq!(
                ggml_type_sizef(id).to_bits(),
                (f64::from(bytes) / f64::from(block)).to_bits(),
                "type {id}"
            );
        }
    }
    assert_eq!(error(), "");
}

#[test]
fn removed_type_slots_retain_their_metadata_without_becoming_executable() {
    let cases = [
        (4, "DEPRECATED"),
        (5, "DEPRECATED"),
        (31, "TYPE_Q4_0_4_4 REMOVED, use Q4_0 with runtime repacking"),
        (32, "TYPE_Q4_0_4_8 REMOVED, use Q4_0 with runtime repacking"),
        (33, "TYPE_Q4_0_8_8 REMOVED, use Q4_0 with runtime repacking"),
        (
            36,
            "TYPE_IQ4_NL_4_4 REMOVED, use IQ4_NL with runtime repacking",
        ),
        (
            37,
            "TYPE_IQ4_NL_4_8 REMOVED, use IQ4_NL with runtime repacking",
        ),
        (
            38,
            "TYPE_IQ4_NL_8_8 REMOVED, use IQ4_NL with runtime repacking",
        ),
    ];
    clear_error();
    for (id, name) in cases {
        // SAFETY: these are valid frozen metadata slots, including removed IDs.
        unsafe {
            assert_eq!(text(ggml_type_name(id)), name);
            assert!(!ggml_is_quantized(id));
            assert!(ggml_type_sizef(id).is_nan());
        }
        assert!(DType::from_id(id as u32).is_err());
    }
    assert_eq!(error(), "");
}

#[test]
fn complete_unary_and_glu_name_ranges_and_selected_symbols_are_exact() {
    let unary = [
        "ABS",
        "SGN",
        "NEG",
        "STEP",
        "TANH",
        "ELU",
        "RELU",
        "SIGMOID",
        "GELU",
        "GELU_QUICK",
        "SILU",
        "HARDSWISH",
        "HARDSIGMOID",
        "EXP",
        "EXPM1",
        "SOFTPLUS",
        "GELU_ERF",
        "XIELU",
        "FLOOR",
        "CEIL",
        "ROUND",
        "TRUNC",
    ];
    let glu = [
        "REGLU",
        "GEGLU",
        "SWIGLU",
        "SWIGLU_OAI",
        "GEGLU_ERF",
        "GEGLU_QUICK",
        "SWIGLU_CLAMP",
    ];
    clear_error();
    for (op, expected) in unary.into_iter().enumerate() {
        assert_eq!(text(unsafe { ggml_unary_op_name(op as i32) }), expected);
    }
    for (op, expected) in glu.into_iter().enumerate() {
        assert_eq!(text(unsafe { ggml_glu_op_name(op as i32) }), expected);
    }
    for (op, expected) in [
        (0, "none"),
        (10, "√x"),
        (14, "Σx"),
        (15, "Σx_k"),
        (17, "Σx/n"),
        (29, "X*Y"),
        (30, "X[i]*Y"),
        (33, "y-\\>view(x)"),
        (34, "x-\\>y"),
        (85, "A X = B, A triangular, solve X"),
        (92, "unary(x)"),
        (101, "glu(x)"),
    ] {
        assert_eq!(text(unsafe { ggml_op_symbol(op) }), expected);
    }
    for op in 0..102 {
        assert!(!text(unsafe { ggml_op_symbol(op) }).is_empty());
    }
    assert_eq!(error(), "");
}

#[test]
fn invalid_table_discriminants_return_checked_fallbacks() {
    for id in [i32::MIN, -1, 44, i32::MAX] {
        clear_error();
        assert!(unsafe { ggml_type_name(id) }.is_null());
        assert!(error().contains("metadata slot"));
        clear_error();
        assert_eq!(unsafe { ggml_type_sizef(id) }, 0.0);
        assert!(error().contains("metadata slot"));
        clear_error();
        assert!(!unsafe { ggml_is_quantized(id) });
        assert!(error().contains("metadata slot"));
    }
    for (function, count) in [
        (
            ggml_unary_op_name as unsafe extern "C" fn(i32) -> *const c_char,
            22,
        ),
        (ggml_glu_op_name, 7),
        (ggml_op_symbol, 102),
    ] {
        for op in [i32::MIN, -1, count, i32::MAX] {
            clear_error();
            assert!(unsafe { function(op) }.is_null());
            assert!(error().contains("unknown GGML"));
        }
    }
}

#[test]
fn suboperation_getters_copy_raw_words_but_descriptions_check_table_bounds() {
    for (op, getter, invalid) in [
        (
            92,
            ggml_get_unary_op as unsafe extern "C" fn(*const GgmlTensor) -> i32,
            22,
        ),
        (101, ggml_get_glu_op, 7),
    ] {
        let mut tensor = descriptor(op);
        for value in [i32::MIN, -1, 0, invalid, i32::MAX] {
            tensor.op_params[0] = value;
            clear_error();
            assert_eq!(unsafe { getter(&tensor) }, value);
            assert_eq!(error(), "");
        }
        tensor.op_params[0] = invalid;
        clear_error();
        assert!(unsafe { ggml_op_desc(&tensor) }.is_null());
        assert!(error().contains("unknown GGML"));
        tensor.op = 0;
        clear_error();
        assert_eq!(unsafe { getter(&tensor) }, 0);
        assert!(error().contains("requires"));
    }
}

#[test]
fn descriptor_queries_ignore_unrelated_fields_and_self_aliases() {
    let mut tensor = descriptor(92);
    let pointer = &raw mut tensor;
    // All embedded pointers alias this live descriptor; none is dereferenced.
    tensor.buffer = pointer.cast();
    tensor.data = pointer.cast();
    tensor.extra = pointer.cast();
    tensor.view_src = pointer;
    tensor.src.fill(pointer);
    for (op, tag, description) in [
        (92, 16, "GELU_ERF"),
        (101, 6, "SWIGLU_CLAMP"),
        (100, i32::MIN, "OPT_STEP_SGD"),
    ] {
        tensor.op = op;
        tensor.op_params[0] = tag;
        let before = tensor;
        clear_error();
        assert_eq!(text(unsafe { ggml_op_desc(pointer) }), description);
        assert_eq!(unsafe { ggml_prec_get_acc(pointer) }, 0);
        assert_eq!(unsafe { ggml_prec_get_src(pointer, 1) }, 0);
        assert_eq!(tensor, before);
        assert_eq!(error(), "");
    }
    tensor.op = 102;
    let before = tensor;
    clear_error();
    assert!(unsafe { ggml_op_desc(pointer) }.is_null());
    assert!(error().contains("unknown GGML"));
    assert_eq!(tensor, before);
}

#[test]
fn precision_source_writes_only_one_word_and_preserves_every_raw_bit() {
    for op in [29, 30] {
        let mut tensor = descriptor(op);
        let pointer = &raw mut tensor;
        tensor.src.fill(pointer);
        tensor.view_src = pointer;
        for precision in [i32::MIN, -1, 0, 1, 10, 15, 20, 30, 40, 63, i32::MAX] {
            let mut expected = tensor;
            expected.op_params[3] = precision;
            clear_error();
            assert!(unsafe { ggml_prec_set_src(pointer, precision, 1) });
            assert_eq!(tensor, expected);
            assert_eq!(unsafe { ggml_prec_get_src(pointer, 1) }, precision);
            assert_eq!(unsafe { ggml_prec_get_acc(pointer) }, 0x1234_5678);
            assert_eq!(error(), "");
        }
        for index in [0, 2, 3, 4, 5, 6, 7, 8, 9] {
            let before = tensor;
            clear_error();
            assert!(!unsafe { ggml_prec_set_src(pointer, 10, index) });
            assert_eq!(unsafe { ggml_prec_get_src(pointer, index) }, 0);
            assert_eq!(tensor, before);
            assert_eq!(error(), "");
        }
    }
}

#[test]
fn precision_accumulator_slots_agree_with_the_existing_setter() {
    for (op, slot) in [(29, 0), (30, 0), (74, 3)] {
        let mut tensor = descriptor(op);
        for value in [i32::MIN, -1, 0, 10, 15, 20, 30, 40, i32::MAX] {
            let mut expected = tensor;
            expected.op_params[slot] = value;
            clear_error();
            assert!(unsafe { ggml_prec_set_acc(&mut tensor, value) });
            assert_eq!(unsafe { ggml_prec_get_acc(&tensor) }, value);
            assert_eq!(tensor, expected);
            assert_eq!(error(), "");
        }
    }
    for op in [i32::MIN, -1, 0, 28, 31, 73, 75, 92, 101, 102, i32::MAX] {
        let mut tensor = descriptor(op);
        let before = tensor;
        clear_error();
        assert_eq!(unsafe { ggml_prec_get_acc(&tensor) }, 0);
        for index in 0..10 {
            assert_eq!(unsafe { ggml_prec_get_src(&tensor, index) }, 0);
            assert!(!unsafe { ggml_prec_set_src(&mut tensor, 10, index) });
        }
        assert_eq!(tensor, before);
        assert_eq!(error(), "");
    }
}

#[test]
fn invalid_precision_indices_fail_even_for_unsupported_operations_without_writes() {
    for op in [0, 29, 30, 74, i32::MIN] {
        let mut tensor = descriptor(op);
        let before = tensor;
        for index in [i32::MIN, -1, 10, i32::MAX] {
            clear_error();
            assert!(!unsafe { ggml_prec_set_src(&mut tensor, i32::MAX, index) });
            assert!(error().contains("precision source index"));
            assert_eq!(tensor, before);
            clear_error();
            assert_eq!(unsafe { ggml_prec_get_src(&tensor, index) }, 0);
            assert!(error().contains("precision source index"));
            assert_eq!(tensor, before);
        }
    }
}

#[test]
fn statuses_include_the_source_defined_unknown_fallback() {
    clear_error();
    for (status, expected) in [
        (-2, "GGML status: error (failed to allocate memory)"),
        (-1, "GGML status: error (operation failed)"),
        (0, "GGML status: success"),
        (1, "GGML status: warning (operation aborted)"),
        (2, "GGML status: unknown"),
        (i32::MIN, "GGML status: unknown"),
        (i32::MAX, "GGML status: unknown"),
    ] {
        assert_eq!(text(unsafe { ggml_status_to_string(status) }), expected);
    }
    assert_eq!(error(), "");
}

#[test]
fn descriptor_pointer_failures_are_checked_before_field_access() {
    let tensor = descriptor(29);
    let base = (&raw const tensor).cast::<u8>();
    // SAFETY: forming an in-allocation unaligned pointer is allowed. The APIs
    // reject it without constructing a reference or accessing its fields.
    let unaligned = unsafe { base.add(1) }.cast::<GgmlTensor>();
    for pointer in [ptr::null(), unaligned] {
        clear_error();
        assert!(unsafe { ggml_op_desc(pointer) }.is_null());
        assert!(error().contains("foreign pointer"));
        clear_error();
        assert_eq!(unsafe { ggml_get_unary_op(pointer) }, 0);
        assert!(error().contains("foreign pointer"));
        clear_error();
        assert_eq!(unsafe { ggml_get_glu_op(pointer) }, 0);
        assert!(error().contains("foreign pointer"));
        clear_error();
        assert_eq!(unsafe { ggml_prec_get_acc(pointer) }, 0);
        assert!(error().contains("foreign pointer"));
        clear_error();
        assert_eq!(unsafe { ggml_prec_get_src(pointer, 1) }, 0);
        assert!(error().contains("foreign pointer"));
        clear_error();
        assert!(!unsafe { ggml_prec_set_src(pointer.cast_mut(), 10, 1) });
        assert!(error().contains("foreign pointer"));
    }
}
