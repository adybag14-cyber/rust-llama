//! Literal source-defined metadata domains, without payload or construction.
//!
//! Expectations follow frozen ggml.c arithmetic and short-circuit order. The
//! architecture-specific tests distinguish native size_t conversion rules.

use crate::GgmlTensor;
use crate::ggml::{ggml_blck_size, ggml_is_contiguous, ggml_nbytes, ggml_type_size};
use crate::ggml_layout::*;
use std::ffi::CStr;

type Query = unsafe extern "C" fn(*const GgmlTensor) -> bool;

const CONTIGUITY: [Query; 7] = [
    ggml_is_contiguous,
    ggml_is_contiguous_0,
    ggml_is_contiguous_1,
    ggml_is_contiguous_2,
    ggml_is_contiguous_to_1,
    ggml_is_contiguous_to_2,
    ggml_is_contiguous_to_3,
];
const REMOVED: [i32; 8] = [4, 5, 31, 32, 33, 36, 37, 38];

fn clear() {
    // SAFETY: no foreign objects are borrowed by this thread-local operation.
    unsafe { crate::llama_rust_clear_error() }
}

fn error() -> String {
    // SAFETY: copy this thread's live diagnostic before another FFI call.
    unsafe { CStr::from_ptr(crate::llama_rust_last_error()) }
        .to_str()
        .unwrap()
        .to_owned()
}

fn raw(kind: i32, ne: [i64; 4], nb: [usize; 4]) -> GgmlTensor {
    GgmlTensor {
        dtype: kind,
        ne,
        nb,
        ..GgmlTensor::default()
    }
}

fn query(function: Query, tensor: &GgmlTensor) -> bool {
    let before = *tensor;
    clear();
    // SAFETY: a complete live descriptor is borrowed; no payload is accessed.
    let result = unsafe { function(tensor) };
    assert_eq!(error(), "");
    assert_eq!(*tensor, before);
    result
}

fn repeat(source: &GgmlTensor, target: &GgmlTensor) -> bool {
    let before = (*source, *target);
    clear();
    // SAFETY: both complete live descriptors are borrowed without payloads.
    let result = unsafe { ggml_can_repeat(source, target) };
    assert_eq!(error(), "");
    assert_eq!((*source, *target), before);
    result
}

#[test]
fn removed_slots_return_zero_public_sizes_without_admitting_execution() {
    for kind in REMOVED {
        let tensor = raw(kind, [i64::MIN, 0, -1, i64::MAX], [usize::MAX; 4]);
        let before = tensor;
        clear();
        // SAFETY: the type is a valid frozen table index and the descriptor is live.
        unsafe {
            assert_eq!(ggml_type_size(kind), 0);
            assert_eq!(ggml_blck_size(kind), 0);
            assert_eq!(ggml_element_size(&tensor), 0);
        }
        assert_eq!(error(), "");
        assert_eq!(tensor, before);
        assert!(crate::ggml_geometry::dtype(kind).is_err());
    }
}

#[test]
fn public_type_sizes_keep_checked_out_of_table_errors() {
    for kind in [-1, 44, i32::MIN, i32::MAX] {
        let tensor = raw(kind, [0; 4], [0; 4]);
        clear();
        // SAFETY: invalid table words are a checked candidate extension.
        assert_eq!(unsafe { ggml_type_size(kind) }, 0);
        assert!(error().contains("metadata slot"));
        clear();
        // SAFETY: invalid table words are a checked candidate extension.
        assert_eq!(unsafe { ggml_blck_size(kind) }, 0);
        assert!(error().contains("metadata slot"));
        clear();
        // SAFETY: only the live descriptor's checked type word is read.
        assert_eq!(unsafe { ggml_element_size(&tensor) }, 0);
        assert!(error().contains("metadata slot"));
    }
}

#[test]
fn removed_slots_preserve_defined_short_circuit_layout_answers() {
    for kind in REMOVED {
        let mut tensor = raw(kind, [1, -7, 1, 1], [1, 2, 0, 0]);
        for function in CONTIGUITY {
            // ne0 != block0 and nb0 != size0 returns before zero division.
            assert!(!query(function, &tensor));
        }
        assert!(!query(ggml_is_contiguous_rows, &tensor));
        assert!(query(ggml_is_contiguous_channels, &tensor));
        tensor.ne[0] = 0;
        assert!(query(ggml_is_contiguous_rows, &tensor));
        tensor.ne[0] = -1;
        tensor.nb[0] = 0;
        assert!(query(ggml_is_contiguous_rows, &tensor));
        tensor.nb[1] = 0;
        assert!(!query(ggml_is_contiguous_channels, &tensor));
    }
}

#[test]
fn prefixes_and_false_branches_ignore_unread_descriptor_fields() {
    let tensor = raw(0, [3, i64::MIN, i64::MIN, i64::MIN], [4, 0, 0, 0]);
    assert!(query(ggml_is_contiguous_to_1, &tensor));
    assert!(!query(ggml_is_contiguous_to_2, &tensor));
    assert!(!query(ggml_is_contiguous, &tensor));

    // The first two channel comparisons can decide before the invalid type.
    for strides in [[0, 0, 1, 0], [2, 1, 0, 0]] {
        let tensor = raw(i32::MIN, [i64::MIN; 4], strides);
        assert!(!query(ggml_is_contiguous_channels, &tensor));
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn negative_extents_use_signed_division_then_unsigned_stride_products() {
    let cases = [
        // -1 scalar element produces next_nb = SIZE_MAX - 3.
        (0, [-1, 2, 1, 1], [4, usize::MAX - 3, 0, 0]),
        // C signed division truncates -33/32 to -1 and -31/32 to zero.
        (2, [-33, 2, 1, 1], [18, usize::MAX - 17, 0, 0]),
        (2, [-31, 2, 1, 1], [18, 0, 0, 0]),
        // All later products are size_t operations, including negative extents.
        (0, [1, -2, 3, -4], [0, 4, usize::MAX - 7, usize::MAX - 23]),
    ];
    for (kind, ne, nb) in cases {
        let tensor = raw(kind, ne, nb);
        for function in CONTIGUITY {
            assert!(query(function, &tensor), "{kind} {ne:?} {nb:?}");
        }
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn defined_size_t_wrap_remains_observable_without_any_allocation() {
    let huge = raw(0, [1_i64 << 62, 1, 1, 1], [4, 0, 0, 0]);
    assert!(query(ggml_is_contiguous, &huge));
    assert!(query(ggml_is_contiguously_allocated, &huge));
    clear();
    // SAFETY: metadata only; both nbytes and dense size wrap to zero.
    assert_eq!(unsafe { ggml_nbytes(&huge) }, 0);
    assert_eq!(error(), "");

    // Contiguity never computes the signed product of all dimensions.
    let count_overflow = raw(24, [i64::MAX, 2, 1, 1], [1, i64::MAX as usize, 0, 0]);
    assert!(query(ggml_is_contiguous, &count_overflow));

    // The relaxed row update (2 * nb1) wraps independently of the dense step.
    let padded = raw(0, [2, 2, 2, 1], [4, (1_usize << 63) + 4, 8, 16]);
    assert!(!query(ggml_is_contiguous, &padded));
    assert!(query(ggml_is_contiguous_1, &padded));
    assert!(query(ggml_is_contiguous_2, &padded));
}

#[test]
fn contiguous_allocation_compares_defined_signed_counts() {
    for (ne, expected) in [
        ([-1, 0, 1, 1], true),
        ([-1, 1, 1, 1], false),
        ([-2, -2, 1, 1], false),
        ([0, i64::MAX, 3, 1], true),
    ] {
        let tensor = raw(0, ne, [usize::MAX; 4]);
        assert_eq!(query(ggml_is_contiguously_allocated, &tensor), expected);
    }
}

#[test]
fn repeat_uses_signed_modulo_and_preserves_source_short_circuit_order() {
    let cases = [
        ([-2, 3, 1, 1], [4, -6, 2, -3], true),
        ([-2, -3, -1, -1], [-4, 9, -2, 3], true),
        ([-2, 3, 1, 1], [5, 6, 2, 3], false),
        ([0, -1, i64::MIN, 1], [-7, i64::MIN, 0, 1], true),
        ([0, -1, i64::MIN, 1], [-7, i64::MIN, 2, 1], false),
        // A false first modulo skips the later INT64_MIN % -1 expression.
        ([2, -1, 1, 1], [3, i64::MIN, 1, 1], false),
        // Any empty source axis chooses the empty rule before any modulo.
        ([2, -1, 3, 0], [4, i64::MIN, 1, 1], false),
    ];
    for (source_ne, target_ne, expected) in cases {
        let source = raw(i32::MIN, source_ne, [usize::MAX; 4]);
        let target = raw(i32::MAX, target_ne, [0; 4]);
        assert_eq!(repeat(&source, &target), expected);
    }
}

#[test]
fn source_undefined_arithmetic_is_rejected_without_descriptor_mutation() {
    for kind in REMOVED {
        let tensor = raw(kind, [0, 1, 1, 1], [0; 4]);
        let before = tensor;
        for function in CONTIGUITY {
            clear();
            // SAFETY: live metadata; the zero block divisor is checked.
            assert!(!unsafe { function(&tensor) });
            assert!(error().contains("zero block size"));
            assert_eq!(tensor, before);
        }
        clear();
        // SAFETY: nbytes returns zero, but the dense right side divides by zero.
        assert!(!unsafe { ggml_is_contiguously_allocated(&tensor) });
        assert!(error().contains("zero block size"));
        assert_eq!(tensor, before);
    }
    for ne in [[i64::MAX, 2, 0, 1], [i64::MIN, -1, 0, 1]] {
        let tensor = raw(0, ne, [4; 4]);
        let before = tensor;
        clear();
        // SAFETY: the signed product overflows before the later zero extent.
        assert!(!unsafe { ggml_is_contiguously_allocated(&tensor) });
        assert!(error().contains("INT64"));
        assert_eq!(tensor, before);
    }
    for source_ne in [[-1, 1, 1, 1], [2, -1, 1, 1]] {
        let source = raw(0, source_ne, [0; 4]);
        let target = raw(
            0,
            if source_ne[0] == -1 {
                [i64::MIN, 1, 1, 1]
            } else {
                [4, i64::MIN, 1, 1]
            },
            [0; 4],
        );
        let before = (source, target);
        clear();
        // SAFETY: evaluated INT64_MIN % -1 is a checked candidate error.
        assert!(!unsafe { ggml_can_repeat(&source, &target) });
        assert!(error().contains("division overflow"));
        assert_eq!((source, target), before);
    }
}

#[test]
#[cfg(target_pointer_width = "32")]
fn size_t_32_promotes_before_assignment_and_dense_comparison() {
    let overflow = raw(0, [1, i64::MAX, 1, 1], [4, 4, 0, 0]);
    assert!(query(ggml_is_contiguous_to_1, &overflow));
    clear();
    // SAFETY: multiplying i64::MAX by four is checked before size_t conversion.
    assert!(!unsafe { ggml_is_contiguous(&overflow) });
    assert!(error().contains("signed overflow"));
    for extent in [-(1_i64 << 32), 1_i64 << 32] {
        let tensor = raw(24, [extent, 1, 1, 1], [1, 0, 0, 0]);
        // nbytes is a size_t zero, while the dense int64_t side is +/-2^32.
        assert!(!query(ggml_is_contiguously_allocated, &tensor));
    }
}
