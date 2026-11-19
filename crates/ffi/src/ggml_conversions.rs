//! Public GGML FP16/BF16 conversions from the frozen scalar helpers.
//!
//! Source: ggml/src/ggml.c, ggml/src/ggml-impl.h and ggml/include/ggml.h
//! from the frozen MIT-licensed snapshot. Copyright (c) 2023-2026 ggml authors.
//! FP16 uses the original arithmetic sequence, including the caller's current
//! SSE rounding/status state on x86-64. Other architectures retain the scalar
//! source expressions; their floating-environment parity remains unqualified.
//! No initialization, tensor context, allocation or error-state update is needed.

use std::ptr;

/// The public C BF16 type is a two-byte struct, not an integer typedef.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GgmlBf16 {
    pub bits: u16,
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn fp32_mul(mut value: f32, scale: f32) -> f32 {
    // The operation's rounding and sticky exception effects are intentional.
    // Do not add pure, nomem, readonly or preserves_flags to this assembly.
    unsafe {
        core::arch::asm!(
            "mulss {value}, {scale}",
            value = inout(xmm_reg) value,
            scale = in(xmm_reg) scale,
            options(nostack),
        );
    }
    value
}

#[cfg(not(target_arch = "x86_64"))]
#[inline]
fn fp32_mul(value: f32, scale: f32) -> f32 {
    value * scale
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn fp32_sub(mut value: f32, bias: f32) -> f32 {
    unsafe {
        core::arch::asm!(
            "subss {value}, {bias}",
            value = inout(xmm_reg) value,
            bias = in(xmm_reg) bias,
            options(nostack),
        );
    }
    value
}

#[cfg(not(target_arch = "x86_64"))]
#[inline]
fn fp32_sub(value: f32, bias: f32) -> f32 {
    value - bias
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn fp16_encode_base(magnitude: f32, mut bias: f32) -> f32 {
    // Both retained x86-64 providers use two separately rounded multiplies and
    // then bias + base. One side-effecting block prevents contraction, constant
    // folding and deletion of the original status-producing operations.
    unsafe {
        core::arch::asm!(
            "mulss {base}, {scale_to_inf}",
            "mulss {base}, {scale_to_zero}",
            "addss {bias}, {base}",
            base = inout(xmm_reg) magnitude => _,
            bias = inout(xmm_reg) bias,
            scale_to_inf = in(xmm_reg) f32::from_bits(0x7780_0000),
            scale_to_zero = in(xmm_reg) f32::from_bits(0x0880_0000),
            options(nostack),
        );
    }
    bias
}

#[cfg(not(target_arch = "x86_64"))]
#[inline]
fn fp16_encode_base(magnitude: f32, bias: f32) -> f32 {
    let base = (magnitude * f32::from_bits(0x7780_0000)) * f32::from_bits(0x0880_0000);
    bias + base
}

#[inline]
fn fp16_decode(bits: u16) -> f32 {
    let word = u32::from(bits) << 16;
    let sign = word & 0x8000_0000;
    let two_word = word.wrapping_add(word);
    // Both retained providers execute only the selected arithmetic branch.
    // In particular 0.5 - 0.5 produces negative zero under round-downward.
    let value = if two_word < 0x0800_0000 {
        fp32_sub(
            f32::from_bits((two_word >> 17) | 0x3f00_0000),
            f32::from_bits(0x3f00_0000),
        )
    } else {
        fp32_mul(
            f32::from_bits((two_word >> 4).wrapping_add(0x7000_0000)),
            f32::from_bits(0x0780_0000),
        )
    };
    f32::from_bits(sign | value.to_bits())
}

#[inline]
fn fp16_encode(value: f32) -> u16 {
    let word = value.to_bits();
    let twice = word.wrapping_add(word);
    let sign = (word >> 16) & 0x8000;
    // The exact retained Linux GNU scalar and row binaries test NaN bits
    // before the arithmetic. The retained MSVC binaries evaluate it first.
    // Preserve this observed ABI-specific signaling-NaN status distinction.
    #[cfg(all(target_arch = "x86_64", target_os = "linux", target_env = "gnu"))]
    if twice > 0xff00_0000 {
        return (sign | 0x7e00) as u16;
    }
    let bias = (twice & 0xff00_0000).max(0x7100_0000);
    let base = fp16_encode_base(
        f32::from_bits(word & 0x7fff_ffff),
        f32::from_bits((bias >> 1).wrapping_add(0x0780_0000)),
    );
    let bits = base.to_bits();
    let exponent = (bits >> 13) & 0x7c00;
    let mantissa = bits & 0x0fff;
    let magnitude = if twice > 0xff00_0000 {
        0x7e00
    } else {
        exponent + mantissa
    };
    (sign | magnitude) as u16
}

#[unsafe(no_mangle)]
pub extern "C" fn ggml_fp16_to_fp32(value: u16) -> f32 {
    fp16_decode(value)
}

#[unsafe(no_mangle)]
pub extern "C" fn ggml_fp32_to_fp16(value: f32) -> u16 {
    fp16_encode(value)
}

#[unsafe(no_mangle)]
pub extern "C" fn ggml_bf16_to_fp32(value: GgmlBf16) -> f32 {
    llama_quant::bf16_to_f32(value.bits)
}

#[unsafe(no_mangle)]
pub extern "C" fn ggml_fp32_to_bf16(value: f32) -> GgmlBf16 {
    GgmlBf16 {
        bits: llama_quant::f32_to_bf16(value),
    }
}

/// # Safety
/// For positive `n`, each addressed input and output element must be valid and
/// aligned for its C type. Raw accesses preserve the source's forward order;
/// no Rust slices or nonoverlap requirement are introduced. For `n <= 0`, no
/// pointer is accessed, and null pointers are permitted.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ggml_fp16_to_fp32_row(input: *const u16, output: *mut f32, n: i64) {
    let mut i = 0;
    while i < n {
        let value = unsafe { ptr::read(input.offset(i as isize)) };
        unsafe { ptr::write(output.offset(i as isize), fp16_decode(value)) };
        i += 1;
    }
}

/// # Safety
/// The positive-length range must permit the source-ordered raw reads and
/// writes at the declared C alignments. Nonpositive lengths access no pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ggml_fp32_to_fp16_row(input: *const f32, output: *mut u16, n: i64) {
    let mut i = 0;
    while i < n {
        let value = unsafe { ptr::read(input.offset(i as isize)) };
        unsafe { ptr::write(output.offset(i as isize), fp16_encode(value)) };
        i += 1;
    }
}

/// # Safety
/// The positive-length range must permit the source-ordered raw reads and
/// writes at the declared C alignments. Nonpositive lengths access no pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ggml_bf16_to_fp32_row(input: *const GgmlBf16, output: *mut f32, n: i64) {
    let mut i = 0;
    while i < n {
        let value = unsafe { ptr::read(input.offset(i as isize)) };
        unsafe {
            ptr::write(
                output.offset(i as isize),
                llama_quant::bf16_to_f32(value.bits),
            )
        };
        i += 1;
    }
}

/// # Safety
/// The positive-length range must permit the source-ordered raw reads and
/// writes at the declared C alignments. Nonpositive lengths access no pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ggml_fp32_to_bf16_row_ref(
    input: *const f32,
    output: *mut GgmlBf16,
    n: i64,
) {
    let mut i = 0;
    while i < n {
        let value = unsafe { ptr::read(input.offset(i as isize)) };
        let result = GgmlBf16 {
            bits: llama_quant::f32_to_bf16(value),
        };
        unsafe { ptr::write(output.offset(i as isize), result) };
        i += 1;
    }
}

#[cfg(any(test, all(target_arch = "x86_64", target_feature = "avx512bf16")))]
#[inline]
pub(crate) fn bf16_block_bits(value: f32) -> u16 {
    // Integer transcription of VCVTNE2PS2BF16's specified value semantics:
    // signed zero for input denormals, otherwise the scalar BF16 bit formula.
    // This does not execute or claim qualification of AVX512 hardware.
    let bits = value.to_bits();
    if bits & 0x7f80_0000 == 0 {
        (bits >> 16) as u16 & 0x8000
    } else {
        llama_quant::f32_to_bf16(value)
    }
}

/// # Safety
/// Positive lengths require valid aligned C storage for the accesses performed.
/// Nonpositive lengths access neither pointer. With the frozen AVX512BF16
/// compile-time variant, every 32-input block is read before its output stores;
/// the scalar remainder keeps the source's forward element order.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ggml_fp32_to_bf16_row(input: *const f32, output: *mut GgmlBf16, n: i64) {
    let mut i = 0_i64;
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bf16"))]
    while n - i >= 32 {
        let mut block = [GgmlBf16 { bits: 0 }; 32];
        for (offset, item) in block.iter_mut().enumerate() {
            let value = unsafe { ptr::read(input.offset(i as isize).add(offset)) };
            item.bits = bf16_block_bits(value);
        }
        for (offset, item) in block.into_iter().enumerate() {
            unsafe { ptr::write(output.offset(i as isize).add(offset), item) };
        }
        i += 32;
    }
    while i < n {
        let value = unsafe { ptr::read(input.offset(i as isize)) };
        let result = GgmlBf16 {
            bits: llama_quant::f32_to_bf16(value),
        };
        unsafe { ptr::write(output.offset(i as isize), result) };
        i += 1;
    }
}
