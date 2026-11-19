//! Constructor metadata and focused graph regressions; native parity is pending.
use super::*;
use crate::GgmlInitParams;
use crate::ggml::*;
use std::ffi::CStr;

fn error() -> String {
    // SAFETY: copy this thread's diagnostic while its pointer remains live.
    unsafe { CStr::from_ptr(crate::llama_rust_last_error()) }
        .to_string_lossy()
        .into_owned()
}

struct Context(*mut GgmlContext);

impl Context {
    fn new(no_alloc: bool) -> Self {
        // SAFETY: null caller storage requests a bounded owned context.
        let p = unsafe {
            crate::llama_rust_clear_error();
            ggml_init(GgmlInitParams {
                mem_size: 131_072,
                mem_buffer: ptr::null_mut(),
                no_alloc: u8::from(no_alloc),
            })
        };
        assert!(!p.is_null(), "{}", error());
        Self(p)
    }

    fn tensor(&self, kind: i32, shape: [i64; 4]) -> *mut GgmlTensor {
        // SAFETY: this context and all dimensions remain live through the call.
        let p = unsafe { ggml_new_tensor(self.0, kind, 4, shape.as_ptr()) };
        assert!(!p.is_null(), "{}", error());
        p
    }

    fn compute(&self, tensor: *mut GgmlTensor) {
        // SAFETY: this context owns every graph tensor and its backing storage.
        unsafe {
            let graph = ggml_new_graph_custom(self.0, 32, 0);
            assert!(!graph.is_null(), "{}", error());
            ggml_build_forward_expand(graph, tensor);
            assert!(error().is_empty(), "{}", error());
            assert_eq!(
                ggml_graph_compute_with_ctx(self.0, graph, 1),
                0,
                "{}",
                error()
            );
        }
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: no descriptor or payload is used after this owner is dropped.
        unsafe { ggml_free(self.0) }
    }
}

#[test]
fn duplicate_constructor_keeps_raw_bounds_and_accepts_original_metadata_types() {
    for no_alloc in [false, true] {
        let ctx = Context::new(no_alloc);
        for kind in [0, 1, 2, 26] {
            let mut source = GgmlTensor {
                type_: kind,
                ne: [32, 1, 1, 1],
                nb: [usize::MAX; 4],
                flags: 15,
                name: [b'x' as _; 64],
                ..GgmlTensor::default()
            };
            let before = source;
            // SAFETY: duplicate construction reads the live type/shape and no
            // source payload, name, strides or alias storage.
            unsafe {
                let result = ggml_clamp(
                    ctx.0,
                    &mut source,
                    f32::from_bits(0x7fc1_2345),
                    f32::NEG_INFINITY,
                );
                assert!(!result.is_null(), "{}", error());
                let output = &*result;
                assert_eq!((*result).type_, kind);
                assert_eq!((*result).ne, [32, 1, 1, 1]);
                assert_eq!((*result).op, 50);
                assert_eq!((*result).flags, 0);
                assert_eq!((*result).op_params[0] as u32, 0x7fc1_2345);
                assert_eq!((*result).op_params[1] as u32, 0xff80_0000);
                assert!(output.op_params[2..].iter().all(|&word| word == 0));
                assert_eq!((*result).src[0], ptr::from_mut(&mut source));
                assert!(output.src[1..].iter().all(|p| p.is_null()));
                assert!((*result).view_src.is_null());
                assert_eq!((*result).name[0], 0);
                assert_eq!((*result).data.is_null(), no_alloc);
            }
            assert_eq!(source, before);
        }
    }
}

#[test]
fn inplace_constructor_keeps_the_source_alias_without_writing_payloads() {
    for no_alloc in [false, true] {
        let ctx = Context::new(no_alloc);
        for kind in [0, 1, 26] {
            let source = ctx.tensor(kind, [4, 1, 1, 1]);
            // SAFETY: each descriptor is live and its allocation belongs to ctx.
            unsafe {
                let before = *source;
                let result = ggml_clamp_inplace(ctx.0, source, 1.0, -1.0);
                assert!(!result.is_null(), "{}", error());
                assert_eq!((*result).type_, kind);
                assert_eq!((*result).ne, before.ne);
                assert_eq!((*result).nb, before.nb);
                assert_eq!((*result).op, 50);
                assert_eq!((*result).op_params[0] as u32, 0x3f80_0000);
                assert_eq!((*result).op_params[1] as u32, 0xbf80_0000);
                assert_eq!((*result).src[0], source);
                assert_eq!((*result).view_src, source);
                assert_eq!((*result).view_offs, 0);
                assert_eq!((*result).data, before.data);
                assert_eq!(*source, before);
            }
        }
    }
}

#[test]
fn f32_and_f16_graphs_preserve_original_nan_results_and_alias_behavior() {
    let f32_input = [0x7fc1_2345_u32, 0xc000_0000, 0x8000_0000, 0x4000_0000];
    let f32_expected = [0x3f80_0000_u32, 0xbf80_0000, 0x8000_0000, 0x3f80_0000];
    let f16_input = [0x7e01_u16, 0xc000, 0x8000, 0x4000];
    let f16_expected = [0x3c00_u16, 0xbc00, 0x8000, 0x3c00];
    let cases: [(i32, Vec<u8>, Vec<u8>); 2] = [
        (
            0,
            f32_input.iter().flat_map(|v| v.to_le_bytes()).collect(),
            f32_expected.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ),
        (
            1,
            f16_input.iter().flat_map(|v| v.to_le_bytes()).collect(),
            f16_expected.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ),
    ];
    for (kind, input, expected) in cases {
        for inplace in [false, true] {
            let ctx = Context::new(false);
            let source = ctx.tensor(kind, [4, 1, 1, 1]);
            // SAFETY: all payload lengths match the context's exact typed
            // allocation; graph execution completes before payload inspection.
            unsafe {
                ptr::copy_nonoverlapping(input.as_ptr(), (*source).data.cast::<u8>(), input.len());
                let result = if inplace {
                    ggml_clamp_inplace(ctx.0, source, -1.0, 1.0)
                } else {
                    ggml_clamp(ctx.0, source, -1.0, 1.0)
                };
                assert!(!result.is_null(), "{}", error());
                assert_eq!((*result).data == (*source).data, inplace);
                ctx.compute(result);
                assert_eq!(
                    std::slice::from_raw_parts((*result).data.cast::<u8>(), expected.len()),
                    expected
                );
                let original = std::slice::from_raw_parts((*source).data.cast::<u8>(), input.len());
                assert_eq!(
                    original,
                    if inplace {
                        expected.as_slice()
                    } else {
                        input.as_slice()
                    }
                );
            }
        }
    }
}

#[test]
fn invalid_destination_row_stride_fails_before_any_payload_is_published() {
    for (kind, input) in [
        (0, 2.0_f32.to_le_bytes().to_vec()),
        (1, 0x4000_u16.to_le_bytes().to_vec()),
    ] {
        for inplace in [false, true] {
            let ctx = Context::new(false);
            let source = ctx.tensor(kind, [1, 1, 1, 1]);
            // SAFETY: both descriptors and their scalar payloads belong to this
            // context. The zero stride is unused for a one-element allocation,
            // but the original CLAMP CPU kernel still rejects it explicitly.
            unsafe {
                ptr::copy_nonoverlapping(input.as_ptr(), (*source).data.cast::<u8>(), input.len());
                let result = if inplace {
                    ggml_clamp_inplace(ctx.0, source, -1.0, 1.0)
                } else {
                    ggml_clamp(ctx.0, source, -1.0, 1.0)
                };
                assert!(!result.is_null(), "{}", error());
                if !inplace {
                    ptr::write_bytes((*result).data.cast::<u8>(), 0xa5, input.len());
                }
                let source_before =
                    std::slice::from_raw_parts((*source).data.cast::<u8>(), input.len()).to_vec();
                let output_before =
                    std::slice::from_raw_parts((*result).data.cast::<u8>(), input.len()).to_vec();
                (*result).nb[0] = 0;
                let graph = ggml_new_graph_custom(ctx.0, 32, 0);
                assert!(!graph.is_null(), "{}", error());
                ggml_build_forward_expand(graph, result);
                assert!(error().is_empty(), "{}", error());
                assert_ne!(ggml_graph_compute_with_ctx(ctx.0, graph, 1), 0);
                assert!(error().contains("contiguous rows"), "{}", error());
                assert_eq!(
                    std::slice::from_raw_parts((*source).data.cast::<u8>(), input.len()),
                    source_before
                );
                assert_eq!(
                    std::slice::from_raw_parts((*result).data.cast::<u8>(), input.len()),
                    output_before
                );
            }
        }
    }
}
