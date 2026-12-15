//! Literal metadata and signed-index regressions from the frozen C contract.
//! These descriptors carry no payload and never enter graph execution.

use crate::GgmlTensor;
use crate::ggml::{ggml_nbytes, ggml_nelements};
use crate::ggml_geometry::*;
use std::ffi::CStr;
use std::ptr;

const F32: i32 = 0;
const F16: i32 = 1;
const Q4_0: i32 = 2;
const I8: i32 = 24;

fn clear_error() {
    // SAFETY: this diagnostic is local to the current thread.
    unsafe { crate::llama_rust_clear_error() }
}

fn error() -> String {
    // SAFETY: the current thread copies its live diagnostic before another call.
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

fn index(tensor: &GgmlTensor, i: i64) -> [i64; 4] {
    let mut result = [i64::MAX; 4];
    let p = result.as_mut_ptr();
    // SAFETY: the descriptor and all four disjoint output slots are live.
    unsafe { ggml_unravel_index(tensor, i, p, p.add(1), p.add(2), p.add(3)) };
    result
}

#[test]
fn counts_read_dimensions_without_requiring_a_dtype_or_storage() {
    clear_error();
    let mut tensor = raw(i32::MIN, [6, 5, 4, 3], [usize::MAX; 4]);
    // SAFETY: both queries only borrow the live descriptor.
    unsafe {
        assert_eq!(ggml_nelements(&tensor), 360);
        assert_eq!(ggml_nrows(&tensor), 60);
        tensor.ne = [-2, 3, 4, 5];
        assert_eq!(ggml_nelements(&tensor), -120);
        assert_eq!(ggml_nrows(&tensor), 60);
        tensor.ne = [0, i64::MAX, 2, 1];
        assert_eq!(ggml_nelements(&tensor), 0);
    }
    assert_eq!(error(), "");
}

#[test]
fn counts_report_source_undefined_signed_overflow() {
    clear_error();
    let tensor = raw(i32::MAX, [i64::MAX, 2, 1, 1], [0; 4]);
    // SAFETY: the live descriptor has no payload requirements for this query.
    assert_eq!(unsafe { ggml_nelements(&tensor) }, 0);
    assert!(error().contains("dimension product"));
    clear_error();
    let tensor = raw(i32::MAX, [0, i64::MAX, 2, 1], [0; 4]);
    // SAFETY: the row query reads dimensions 1 through 3 only.
    assert_eq!(unsafe { ggml_nrows(&tensor) }, 0);
    assert!(error().contains("dimension product"));
}

#[test]
fn empty_byte_queries_return_before_type_and_stride_validation() {
    clear_error();
    for ne in [[0, 2, 3, 4], [2, -1, 3, 4], [2, 3, 4, i64::MIN]] {
        let tensor = raw(i32::MAX, ne, [usize::MAX; 4]);
        // SAFETY: the query reads the live descriptor, not a data buffer.
        unsafe {
            assert_eq!(ggml_nbytes(&tensor), 0);
            assert_eq!(ggml_nbytes_pad(&tensor), 0);
        }
        assert_eq!(error(), "");
    }
}

#[test]
fn byte_queries_preserve_noncanonical_and_partial_block_geometry() {
    clear_error();
    let scalar = raw(F32, [2, 3, 1, 1], [8, 40, usize::MAX, usize::MAX]);
    let packed = raw(Q4_0, [48, 2, 1, 1], [20, 100, usize::MAX, usize::MAX]);
    let short_stride = raw(Q4_0, [32, 1, 1, 1], [1, 0, 0, 0]);
    // SAFETY: no allocation, pointer traversal or payload access occurs.
    unsafe {
        assert_eq!(ggml_nbytes(&scalar), 92);
        assert_eq!(
            ggml_nbytes_pad(&scalar),
            if cfg!(target_pointer_width = "32") {
                92
            } else {
                96
            }
        );
        assert_eq!(ggml_nbytes(&packed), 130);
        assert_eq!(
            ggml_nbytes_pad(&packed),
            if cfg!(target_pointer_width = "32") {
                132
            } else if cfg!(target_os = "emscripten") {
                136
            } else {
                144
            }
        );
        assert_eq!(ggml_nbytes(&short_stride), 1);
    }
    assert_eq!(error(), "");
}

#[test]
fn row_queries_preserve_complete_block_sizes_and_report_partial_blocks() {
    clear_error();
    // SAFETY: these metadata functions accept only integer arguments.
    unsafe {
        assert_eq!(ggml_row_size(F32, 3), 12);
        assert_eq!(ggml_row_size(F16, 3), 6);
        assert_eq!(ggml_row_size(Q4_0, 64), 36);
        assert_eq!(ggml_row_size(I8, 7), 7);
        assert_eq!(ggml_row_size(Q4_0, 0), 0);
    }
    assert_eq!(error(), "");
    // SAFETY: a partial row is rejected before any multiplication or allocation.
    assert_eq!(unsafe { ggml_row_size(Q4_0, 33) }, 0);
    assert!(error().contains("complete quantization block"));
}

#[cfg(target_pointer_width = "64")]
#[test]
fn size_t_queries_preserve_defined_wrapping_without_allocating() {
    clear_error();
    let scalar = raw(F32, [2, 1, 1, 1], [usize::MAX, 0, 0, 0]);
    let maximum = raw(I8, [2, 1, 1, 1], [usize::MAX - 1, 0, 0, 0]);
    // SAFETY: the huge metadata values do not represent accessed allocations.
    unsafe {
        assert_eq!(ggml_nbytes(&scalar), 3);
        assert_eq!(ggml_nbytes(&maximum), usize::MAX);
        assert_eq!(ggml_nbytes_pad(&maximum), 0);
        assert_eq!(ggml_row_size(F32, -1), 0xffff_ffff_ffff_fffc);
        assert_eq!(ggml_row_size(Q4_0, -32), 0x07ff_ffff_ffff_ffee);
        assert_eq!(ggml_row_size(F16, i64::MAX), 0xffff_ffff_ffff_fffe);
    }
    assert_eq!(error(), "");
}

#[test]
fn signed_indices_ignore_type_strides_and_the_last_dimension() {
    clear_error();
    let tensor = raw(i32::MIN, [2, 3, 4, -99], [usize::MAX; 4]);
    assert_eq!(index(&tensor, 23), [1, 2, 3, 0]);
    assert_eq!(index(&tensor, 24), [0, 0, 0, 1]);
    assert_eq!(index(&tensor, 239), [1, 2, 3, 9]);
    assert_eq!(index(&tensor, -239), [-1, -2, -3, -9]);
    assert_eq!(error(), "");
}

#[test]
fn optional_coordinate_outputs_and_ordered_aliases_match_the_source() {
    clear_error();
    let tensor = raw(i32::MAX, [2, 3, 4, 5], [0; 4]);
    let mut shared = -77;
    let p = &raw mut shared;
    // SAFETY: the explicit unravel contract permits sequential output aliases.
    unsafe { ggml_unravel_index(&tensor, 239, p, p, p, p) };
    assert_eq!(shared, 9);
    // SAFETY: null optional outputs are omitted; the one live slot is writable.
    unsafe {
        ggml_unravel_index(
            &tensor,
            239,
            ptr::null_mut(),
            p,
            ptr::null_mut(),
            ptr::null_mut(),
        )
    };
    assert_eq!(shared, 2);
    // SAFETY: all outputs are optional, and the input descriptor remains live.
    unsafe {
        ggml_unravel_index(
            &tensor,
            239,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
        )
    };
    assert_eq!(error(), "");
}

#[test]
fn index_copies_dimensions_before_overwriting_aliased_descriptor_fields() {
    clear_error();
    let mut tensor = raw(i32::MAX, [2, 3, 4, 5], [0; 4]);
    let p = tensor.ne.as_mut_ptr();
    // SAFETY: the unravel contract explicitly permits descriptor/output overlap.
    // The raw descriptor pointer is created without a live overlapping borrow.
    unsafe { ggml_unravel_index(&raw const tensor, 239, p, p.add(1), p.add(2), p.add(3)) };
    assert_eq!(tensor.ne, [1, 2, 3, 9]);
    assert_eq!(error(), "");
}

#[test]
fn index_failures_preserve_all_outputs_before_the_first_write() {
    clear_error();
    let tensor = raw(F32, [2, 0, 4, 5], [0; 4]);
    assert_eq!(index(&tensor, 17), [i64::MAX; 4]);
    assert!(error().contains("divisor"));
    clear_error();
    let tensor = raw(F32, [-1, 1, 1, 1], [0; 4]);
    assert_eq!(index(&tensor, i64::MIN), [i64::MAX; 4]);
    assert!(error().contains("divisor"));
    clear_error();
    #[repr(align(8))]
    struct Aligned([u8; 16]);
    let mut storage = Aligned([0xa5; 16]);
    let tensor = raw(F32, [2, 3, 4, 5], [0; 4]);
    let mut first = -77;
    // SAFETY: the deliberately misaligned optional output is rejected before
    // dereference; the aligned first slot must therefore retain its sentinel.
    unsafe {
        ggml_unravel_index(
            &tensor,
            239,
            &raw mut first,
            storage.0.as_mut_ptr().add(1).cast(),
            ptr::null_mut(),
            ptr::null_mut(),
        );
    }
    assert_eq!(first, -77);
    assert_eq!(storage.0, [0xa5; 16]);
    assert!(error().contains("misaligned"));
}

#[test]
fn later_rust_codec_does_not_expand_the_frozen_c_table() {
    let supplemental = llama_quant::DType::PTQ1_0;
    assert_eq!(supplemental.id(), 143);
    assert_eq!(supplemental.block_size(), 128);
    clear_error();
    // SAFETY: row size is scalar and takes no foreign data.
    assert_eq!(unsafe { ggml_row_size(143, 128) }, 0);
    assert!(error().contains("metadata slot"));
    clear_error();
    let tensor = raw(143, [128, 1, 1, 1], [1; 4]);
    // SAFETY: a live local descriptor, no foreign payload.
    assert_eq!(unsafe { ggml_nbytes(&tensor) }, 0);
    assert!(error().contains("metadata slot"));
}
