//! Context/view literals observed from the exact frozen C functions.

use super::*;
use crate::GgmlInitParams;
use crate::ggml::{
    ggml_free, ggml_get_first_tensor, ggml_get_mem_buffer, ggml_get_next_tensor, ggml_init,
    ggml_nbytes, ggml_new_tensor_1d, ggml_reset, ggml_used_mem,
};
use crate::ggml_scalar::{ggml_get_f32_1d, ggml_set_f32_1d, ggml_set_f32_nd};
use std::ffi::CStr;

struct Context(*mut GgmlContext);
impl Context {
    fn new(no_alloc: bool, bytes: usize) -> Self {
        unsafe {
            crate::llama_rust_clear_error();
            let pointer = ggml_init(GgmlInitParams {
                mem_size: bytes,
                mem_buffer: ptr::null_mut(),
                no_alloc: u8::from(no_alloc),
            });
            assert!(!pointer.is_null());
            Self(pointer)
        }
    }
    fn tensor(&self, count: i64) -> *mut GgmlTensor {
        let pointer = unsafe { ggml_new_tensor_1d(self.0, 0, count) };
        assert!(!pointer.is_null());
        pointer
    }
    fn used(&self) -> usize {
        unsafe { ggml_used_mem(self.0) }
    }
}
impl Drop for Context {
    fn drop(&mut self) {
        unsafe { ggml_free(self.0) }
    }
}

unsafe fn parameter(pointer: *const GgmlTensor) -> usize {
    // The source stores size_t with memcpy into the four-byte parameter array.
    unsafe { ptr::read_unaligned((*pointer).op_params.as_ptr().cast::<usize>()) }
}

#[test]
fn context_work_buffers_have_frozen_offsets_and_skip_tensor_enumeration() {
    let context = Context::new(true, 32768);
    unsafe {
        let pool = ggml_get_mem_buffer(context.0) as usize;
        assert_eq!(ggml_get_max_tensor_size(context.0), 0);
        for (bytes, offset, used) in [(0, 32, 32), (1, 64, 80), (17, 112, 144)] {
            let pointer = ggml_new_buffer(context.0, bytes);
            assert_eq!(pointer as usize - pool, offset);
            assert_eq!(context.used(), used);
            assert!(ggml_get_first_tensor(context.0).is_null());
        }
        let tensor = context.tensor(12);
        assert!((*tensor).data.is_null());
        assert_eq!(context.used(), 512);
        assert_eq!(ggml_get_first_tensor(context.0), tensor);
        assert!(ggml_get_next_tensor(context.0, tensor).is_null());
        assert_eq!(ggml_get_max_tensor_size(context.0), 48);
        ggml_reset(context.0);
        assert_eq!(context.used(), 0);
        assert_eq!(ggml_get_max_tensor_size(context.0), 0);
        assert!(ggml_get_first_tensor(context.0).is_null());
        assert_eq!(ggml_new_buffer(context.0, 0) as usize - pool, 32);
        assert_eq!(context.used(), 32);
    }
}

#[test]
fn rejected_work_buffer_reservations_leave_the_pool_and_existing_bytes_unchanged() {
    let context = Context::new(true, 80);
    unsafe {
        let pointer = ggml_new_buffer(context.0, 17).cast::<u8>();
        assert!(!pointer.is_null());
        ptr::write_bytes(pointer, 0x5a, 17);
        assert_eq!(context.used(), 64);
        for size in [17, usize::MAX] {
            crate::llama_rust_clear_error();
            assert!(ggml_new_buffer(context.0, size).is_null());
            assert_eq!(context.used(), 64);
            assert_eq!(std::slice::from_raw_parts(pointer, 17), &[0x5a; 17]);
            assert!(!CStr::from_ptr(crate::llama_rust_last_error()).is_empty());
        }
    }
}

#[test]
fn two_and_three_dimensional_views_retain_source_metadata_and_aliases() {
    let context = Context::new(false, 32768);
    unsafe {
        let base = context.tensor(16);
        (&mut (*base).name)[..4].copy_from_slice(&[b'b' as _, b'a' as _, b's' as _, b'e' as _]);
        (*base).flags = 15;
        for i in 0..16 {
            ggml_set_f32_1d(base, i, (i + 1) as f32);
        }
        let first = ggml_view_2d(context.0, base, 3, 2, 20, 8);
        assert!(!first.is_null());
        assert_eq!((*first).type_, 0);
        assert_eq!((*first).op, 37);
        assert_eq!((*first).ne, [3, 2, 1, 1]);
        assert_eq!((*first).nb, [4, 20, 40, 40]);
        assert_eq!((*first).view_src, base);
        assert_eq!((*first).src[0], base);
        assert_eq!((*first).view_offs, 8);
        assert_eq!(parameter(first), 8);
        assert_eq!((*first).data, (*base).data.cast::<u8>().add(8).cast());
        assert_eq!(ggml_nbytes(first), 32);
        assert_eq!(context.used(), 800);
        assert_eq!((*first).flags, 0);
        assert!((*first).buffer.is_null());
        assert!((*first).extra.is_null());
        assert!((&(*first).src)[1..].iter().all(|pointer| pointer.is_null()));
        assert_eq!(
            CStr::from_ptr((*first).name.as_ptr()).to_bytes(),
            b"base (view)"
        );

        // The nested view can exceed the immediate source's declared span:
        // the frozen constructor validates against its one-level base instead.
        let nested = ggml_view_2d(context.0, first, 4, 2, 20, 4);
        assert!(!nested.is_null());
        assert_eq!((*nested).view_src, base);
        assert_eq!((*nested).src[0], first);
        assert_eq!((*nested).view_offs, 12);
        assert_eq!(parameter(nested), 4);
        assert_eq!((*nested).nb, [4, 20, 40, 40]);
        assert_eq!(ggml_nbytes(nested), 36);
        assert_eq!(context.used(), 1168);
        assert_eq!(
            CStr::from_ptr((*nested).name.as_ptr()).to_bytes(),
            b"base (view) (view)"
        );

        let third = ggml_view_3d(context.0, base, 2, 2, 2, 12, 32, 4);
        assert!(!third.is_null());
        assert_eq!((*third).ne, [2, 2, 2, 1]);
        assert_eq!((*third).nb, [4, 12, 32, 64]);
        assert_eq!((*third).view_src, base);
        assert_eq!((*third).view_offs, 4);
        assert_eq!(parameter(third), 4);
        assert_eq!(ggml_nbytes(third), 52);
        assert_eq!(context.used(), 1536);
        ggml_set_f32_nd(first, 1, 1, 0, 0, 99.5);
        assert_eq!(ggml_get_f32_1d(base, 8), 99.5);
    }
}

#[test]
fn maximum_tensor_size_reads_current_strided_views_and_ignores_work_buffers() {
    let context = Context::new(false, 32768);
    unsafe {
        let base = context.tensor(16);
        let first = ggml_view_2d(context.0, base, 3, 2, 20, 8);
        assert!(!first.is_null());
        assert!(!ggml_view_2d(context.0, first, 4, 2, 20, 4).is_null());
        assert!(!ggml_view_3d(context.0, base, 2, 2, 2, 12, 32, 4).is_null());
        assert!(!ggml_new_buffer(context.0, 1024).is_null());
        assert_eq!(ggml_get_max_tensor_size(context.0), 64);
        (*base).ne[0] = 0;
        assert_eq!(ggml_get_max_tensor_size(context.0), 52);
    }
}

#[test]
fn empty_and_signed_view_metadata_preserves_unsigned_stride_and_offset_words() {
    let context = Context::new(true, 32768);
    unsafe {
        let base = context.tensor(16);
        let empty = ggml_view_2d(context.0, base, 0, 5, usize::MAX - 3, usize::MAX);
        assert!(!empty.is_null());
        assert_eq!((*empty).ne, [0, 5, 1, 1]);
        assert_eq!(
            (*empty).nb,
            [4, usize::MAX - 3, usize::MAX - 19, usize::MAX - 19]
        );
        assert_eq!((*empty).view_offs, usize::MAX);
        assert_eq!(parameter(empty), usize::MAX);
        assert!((*empty).data.is_null());
        assert_eq!(ggml_nbytes(empty), 0);

        let offset = 0xfedc_ba98_7654_3210usize;
        let negative = ggml_view_3d(context.0, base, -1, 2, 1, 8, 16, offset);
        assert!(!negative.is_null());
        assert_eq!((*negative).ne, [-1, 2, 1, 1]);
        assert_eq!((*negative).nb, [4, 8, 16, 16]);
        assert_eq!((*negative).view_offs, offset);
        assert_eq!(parameter(negative), offset);
        assert!((*negative).data.is_null());
        assert_eq!(ggml_nbytes(negative), 0);
    }
}

#[test]
fn nested_view_offset_wrap_is_metadata_arithmetic_and_flattens_one_level() {
    let context = Context::new(true, 32768);
    unsafe {
        let base = context.tensor(16);
        let mut indirect = *base;
        indirect.view_src = base;
        indirect.view_offs = usize::MAX - 3;
        let pointer = ggml_view_2d(context.0, &mut indirect, 1, 1, 4, 8);
        assert!(!pointer.is_null());
        assert_eq!((*pointer).view_src, base);
        assert_eq!((*pointer).src[0], ptr::from_mut(&mut indirect));
        assert_eq!((*pointer).view_offs, 4);
        assert_eq!(parameter(pointer), 8);
        assert!((*pointer).data.is_null());
        let mut older_base = *base;
        (*base).view_src = &mut older_base;
        (*base).view_offs = 20;
        let pointer = ggml_view_2d(context.0, &mut indirect, 1, 1, 4, 8);
        assert!(!pointer.is_null());
        assert_eq!((*pointer).view_src, base);
        assert_eq!((*pointer).view_offs, 4);
    }
}

#[test]
fn view_name_is_truncated_and_does_not_read_source_payload() {
    let context = Context::new(true, 32768);
    unsafe {
        let base = context.tensor(16);
        (&mut (*base).name)[..61].fill(b'x' as _);
        let pointer = ggml_view_2d(context.0, base, 1, 1, 4, 0);
        assert!(!pointer.is_null());
        let name = CStr::from_ptr((*pointer).name.as_ptr()).to_bytes();
        assert_eq!(name.len(), 63);
        assert_eq!(&name[..61], &[b'x'; 61]);
        assert_eq!(&name[61..], b" (");
        assert!((*pointer).data.is_null());
    }
}

#[test]
fn view_failures_finish_before_context_publication() {
    let context = Context::new(true, 32768);
    unsafe {
        let base = context.tensor(16);
        let before = context.used();
        (*base).nb[0] = 8;
        assert!(ggml_view_2d(context.0, base, 1, 1, 4, 0).is_null());
        assert_eq!(context.used(), before);
        (*base).nb[0] = 4;
        assert!(ggml_view_3d(context.0, base, 2, 2, 2, 16, 64, 0).is_null());
        assert_eq!(context.used(), before);
        assert!(ggml_view_2d(context.0, base, i64::MAX / 2, 2, 4, 0).is_null());
        assert_eq!(context.used(), before);
        (*base).name.fill(b'x' as _);
        assert!(ggml_view_2d(context.0, base, 1, 1, 4, 0).is_null());
        assert_eq!(context.used(), before);
        assert!(ggml_get_next_tensor(context.0, base).is_null());
    }
}
