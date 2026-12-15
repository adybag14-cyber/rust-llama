//! Literal public-conversion boundaries; no candidate-generated expectations.

use super::ggml_conversions::*;
use std::mem::{align_of, size_of};
use std::ptr;

#[test]
fn bf16_public_c_layout_is_a_two_byte_struct() {
    assert_eq!(size_of::<GgmlBf16>(), 2);
    assert_eq!(align_of::<GgmlBf16>(), 2);
    let value = GgmlBf16 { bits: 0x1234 };
    assert_eq!(
        ptr::addr_of!(value.bits).cast::<u8>(),
        ptr::addr_of!(value).cast()
    );
}

#[test]
fn bf16_integer_literals_preserve_payload_and_round_ties_even() {
    let encode = [
        (0x0000_0000, 0x0000),
        (0x8000_0000, 0x8000),
        (0x0000_8000, 0x0000),
        (0x0000_8001, 0x0001),
        (0x0001_8000, 0x0002),
        (0x8001_8000, 0x8002),
        (0x007f_8000, 0x0080),
        (0x3f80_8000, 0x3f80),
        (0x3f81_8000, 0x3f82),
        (0xbf80_8000, 0xbf80),
        (0x7f7f_ffff, 0x7f80),
        (0xff7f_ffff, 0xff80),
        (0x7f80_0000, 0x7f80),
        (0xff80_0000, 0xff80),
        (0x7f80_0001, 0x7fc0),
        (0xff80_0001, 0xffc0),
        (0x7fa1_2345, 0x7fe1),
        (0xffc1_2345, 0xffc1),
    ];
    for (input, expected) in encode {
        assert_eq!(ggml_fp32_to_bf16(f32::from_bits(input)).bits, expected);
    }
    for (input, expected) in [
        (0x0000, 0x0000_0000),
        (0x8000, 0x8000_0000),
        (0x0001, 0x0001_0000),
        (0x007f, 0x007f_0000),
        (0x0080, 0x0080_0000),
        (0x3f80, 0x3f80_0000),
        (0x7f81, 0x7f81_0000),
        (0xff81, 0xff81_0000),
        (0x7fc1, 0x7fc1_0000),
        (0xffff, 0xffff_0000),
    ] {
        assert_eq!(
            ggml_bf16_to_fp32(GgmlBf16 { bits: input }).to_bits(),
            expected
        );
    }
}

#[test]
fn all_rows_accept_nonpositive_lengths_without_touching_null() {
    for n in [i64::MIN, -1, 0] {
        unsafe {
            ggml_fp16_to_fp32_row(ptr::null(), ptr::null_mut(), n);
            ggml_fp32_to_fp16_row(ptr::null(), ptr::null_mut(), n);
            ggml_bf16_to_fp32_row(ptr::null(), ptr::null_mut(), n);
            ggml_fp32_to_bf16_row_ref(ptr::null(), ptr::null_mut(), n);
            ggml_fp32_to_bf16_row(ptr::null(), ptr::null_mut(), n);
        }
    }
}

#[test]
fn bf16_vector_value_rule_and_scalar_tail_are_distinct() {
    // These are value rules from VCVTNE2PS2BF16, not a hardware-execution test.
    for (input, vector, scalar) in [
        (0x0001_0000, 0x0000, 0x0001),
        (0x8001_0000, 0x8000, 0x8001),
        (0x007f_ffff, 0x0000, 0x0080),
        (0x807f_ffff, 0x8000, 0x8080),
        (0x0080_0000, 0x0080, 0x0080),
        (0x7f80_0001, 0x7fc0, 0x7fc0),
    ] {
        let value = f32::from_bits(input);
        assert_eq!(bf16_block_bits(value), vector);
        assert_eq!(ggml_fp32_to_bf16(value).bits, scalar);
    }
    let input = [f32::from_bits(0x8001_0000); 65];
    for n in [1_usize, 31, 32, 33, 63, 64, 65] {
        let mut reference = [GgmlBf16 { bits: 0x55aa }; 67];
        let mut row = [GgmlBf16 { bits: 0x55aa }; 67];
        unsafe {
            ggml_fp32_to_bf16_row_ref(input.as_ptr(), reference.as_mut_ptr().add(1), n as i64);
            ggml_fp32_to_bf16_row(input.as_ptr(), row.as_mut_ptr().add(1), n as i64);
        }
        let vector_count = if cfg!(all(target_arch = "x86_64", target_feature = "avx512bf16")) {
            (n / 32) * 32
        } else {
            0
        };
        for i in 0..n {
            assert_eq!(reference[i + 1].bits, 0x8001);
            assert_eq!(
                row[i + 1].bits,
                if i < vector_count { 0x8000 } else { 0x8001 }
            );
        }
        assert_eq!(row[0].bits, 0x55aa);
        assert_eq!(reference[0].bits, 0x55aa);
        for item in &row[n + 1..] {
            assert_eq!(item.bits, 0x55aa);
        }
        for item in &reference[n + 1..] {
            assert_eq!(item.bits, 0x55aa);
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86_default_controls {
    use super::*;

    // This is a read-only fixture check. These Rust tests never change MXCSR
    // controls or clear/seed exception flags. Directed-rounding and status
    // comparisons stay in the separate C observer and remain unqualified.
    fn assert_default_sse_controls() {
        let mut value = 0_u32;
        unsafe {
            core::arch::asm!(
                "stmxcsr [{address}]",
                address = in(reg) ptr::addr_of_mut!(value),
                options(nostack),
            );
        }
        assert_eq!(value & !0x3f, 0x1f80, "default SSE controls required");
    }

    #[test]
    fn fp16_decode_default_literals_preserve_zero_signs_and_nan_payloads() {
        assert_default_sse_controls();
        let cases = [
            (0x0001, 0x3380_0000),
            (0x03ff, 0x387f_c000),
            (0x0400, 0x3880_0000),
            (0x3c00, 0x3f80_0000),
            (0x3c01, 0x3f80_2000),
            (0x7bff, 0x477f_e000),
            (0x7c00, 0x7f80_0000),
            (0xfc00, 0xff80_0000),
            (0x7c01, 0x7fc0_2000),
            (0x7e01, 0x7fc0_2000),
            (0xfc01, 0xffc0_2000),
            (0x7fff, 0x7fff_e000),
        ];
        assert_eq!(ggml_fp16_to_fp32(0).to_bits(), 0);
        assert_eq!(ggml_fp16_to_fp32(0x8000).to_bits(), 0x8000_0000);
        for (input, expected) in cases {
            assert_eq!(ggml_fp16_to_fp32(input).to_bits(), expected);
        }
    }

    #[test]
    fn fp16_encode_default_uses_nearest_even_before_sign_restore() {
        assert_default_sse_controls();
        // Preserve the v2 literal matrix: nearest-even, downward, upward,
        // toward-zero. Only its first column is exercised by this Rust test.
        // All four modes remain in the unchanged external C observer corpus.
        for (input, [expected, _, _, _]) in [
            (0x3f80_1000, [0x3c00, 0x3c00, 0x3c01, 0x3c00]),
            (0x3f80_3000, [0x3c02, 0x3c01, 0x3c02, 0x3c01]),
            (0xbf80_1000, [0xbc00, 0xbc00, 0xbc01, 0xbc00]),
            (0xbf80_3000, [0xbc02, 0xbc01, 0xbc02, 0xbc01]),
            (0x477f_f000, [0x7c00, 0x7bff, 0x7c00, 0x7bff]),
            (0xc77f_f000, [0xfc00, 0xfbff, 0xfc00, 0xfbff]),
            (0x3300_0000, [0x0000, 0x0000, 0x0001, 0x0000]),
            (0xb300_0000, [0x8000, 0x8000, 0x8001, 0x8000]),
        ] {
            assert_eq!(ggml_fp32_to_fp16(f32::from_bits(input)), expected);
        }
    }

    #[test]
    fn scalar_nan_encoding_returns_signed_canonical_words() {
        assert_default_sse_controls();
        for input in [0x7f80_0001, 0xff80_0001, 0x7fc1_2345, 0xffc1_2345] {
            let output = ggml_fp32_to_fp16(f32::from_bits(input));
            assert_eq!(output, if input >> 31 == 0 { 0x7e00 } else { 0xfe00 });
        }
        // The GNU/MSVC signaling-NaN status distinction is not asserted here.
    }

    #[test]
    fn fp16_rows_keep_the_exact_typed_output_span_at_default_controls() {
        assert_default_sse_controls();
        let half = [0x0000, 0x8000, 0x0001, 0x0400, 0x3c00, 0x7c01, 0xfc00];
        let decoded = [
            0x0000_0000,
            0x8000_0000,
            0x3380_0000,
            0x3880_0000,
            0x3f80_0000,
            0x7fc0_2000,
            0xff80_0000,
        ];
        let mut output = [f32::from_bits(0x55aa_55aa); 9];
        unsafe {
            ggml_fp16_to_fp32_row(half.as_ptr(), output.as_mut_ptr().add(1), 7);
        }
        assert_eq!(output[0].to_bits(), 0x55aa_55aa);
        assert_eq!(output[8].to_bits(), 0x55aa_55aa);
        for (actual, expected) in output[1..8].iter().zip(decoded) {
            assert_eq!(actual.to_bits(), expected);
        }
        let input = [
            f32::from_bits(0x3f80_1000),
            f32::from_bits(0xbf80_1000),
            f32::from_bits(0x477f_f000),
            f32::from_bits(0x3300_0000),
        ];
        let mut encoded = [0x55aa_u16; 6];
        unsafe {
            ggml_fp32_to_fp16_row(input.as_ptr(), encoded.as_mut_ptr().add(1), 4);
        }
        assert_eq!(encoded, [0x55aa, 0x3c00, 0xbc00, 0x7c00, 0x0000, 0x55aa]);
    }
}

// Local integration checks in addition to the retained PR #1 literals.
// The F16 oracle below is llama-quant's integer implementation; it has no
// dependency on the floating point C implementation. BF16 uses raw bits.
#[cfg(target_arch = "x86_64")]
#[test]
fn all_half_words_and_rounding_boundaries() {
    let words = (0..=u16::MAX).collect::<Vec<_>>();
    let bwords = words
        .iter()
        .map(|&bits| GgmlBf16 { bits })
        .collect::<Vec<_>>();
    let mut half = vec![0.0; words.len()];
    let mut brain = vec![0.0; words.len()];
    unsafe {
        ggml_fp16_to_fp32_row(words.as_ptr(), half.as_mut_ptr(), words.len() as i64);
        ggml_bf16_to_fp32_row(bwords.as_ptr(), brain.as_mut_ptr(), words.len() as i64);
    }
    for (i, &word) in words.iter().enumerate() {
        let ieee = llama_quant::f16_to_f32(word).to_bits();
        let bf = (word as u32) << 16;
        assert_eq!(ggml_fp16_to_fp32(word).to_bits(), ieee, "{word:x}");
        assert_eq!(half[i].to_bits(), ieee, "{word:x}");
        assert_eq!(ggml_bf16_to_fp32(bwords[i]).to_bits(), bf, "{word:x}");
        assert_eq!(brain[i].to_bits(), bf, "{word:x}");
    }

    for sign in [0_u32, 1 << 31] {
        let mut points = Vec::with_capacity(0x7c00 * 3);
        for low in 0..0x7c00 {
            // At the overflow boundary the next finite value would be 65536.
            let a = llama_quant::f16_to_f32(low);
            let b = if low == 0x7bff {
                65536.0
            } else {
                llama_quant::f16_to_f32(low + 1)
            };
            let tie = ((a + b) * 0.5).to_bits();
            points.extend([tie - 1, tie, tie + 1].map(|v| f32::from_bits(sign | v)));
        }
        let mut encoded = vec![0; points.len()];
        unsafe {
            ggml_fp32_to_fp16_row(points.as_ptr(), encoded.as_mut_ptr(), points.len() as i64);
        }
        for (&p, &actual) in points.iter().zip(&encoded) {
            let expected = llama_quant::f32_to_f16(p);
            assert_eq!(ggml_fp32_to_fp16(p), expected, "{:x}", p.to_bits());
            assert_eq!(actual, expected, "{:x}", p.to_bits());
        }
    }
}
