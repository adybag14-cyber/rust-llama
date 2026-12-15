//! Arithmetic of the independently measured glibc 2.35 scalar F32 profile.
//!
//! Rust translation of s_tanhf.c, s_expm1f.c, s_erff.c and s_log1pf.c at glibc commit
//! f94f6d8a3572840d3ba42ab9ace3ea522c99c0c2. This is maintained Rust arithmetic;
//! it neither loads nor calls the reference library. The private exponential
//! follows MIT Arm optimized-routines v21.02 and the captured FMA operation graph.
//! The frozen CPU profile
//! assumes nearest-even rounding and gradual underflow. Floating exception
//! flags and errno are outside this numerical contract.
//!
//! Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//! Developed at SunPro, a Sun Microsystems, Inc. business.
//! Permission to use, copy, modify, and distribute this software is freely
//! granted, provided that this notice is preserved.
#![forbid(unsafe_code)]

/// The frozen GNU profile's tanh calculation, independent of the host libm.
///
/// This preserves the measured profile's F32 operation order, including its
/// occasional last-bit difference from a correctly rounded tanh. Signed zero,
/// infinity and NaN sign/payload behavior are covered by the original capture.
pub fn tanh_f32(x: f32) -> f32 {
    let bits = x.to_bits();
    let magnitude = bits & 0x7fff_ffff;
    if magnitude > 0x7f80_0000 {
        return f32::from_bits(bits | 0x0040_0000);
    }
    if magnitude == 0 {
        return x;
    }
    let value = if magnitude < 0x41b0_0000 {
        if magnitude < 0x2400_0000 {
            return x * (1.0 + x);
        }
        let absolute = f32::from_bits(magnitude);
        if magnitude >= 0x3f80_0000 {
            let t = expm1_f32(2.0 * absolute);
            1.0 - 2.0 / (t + 2.0)
        } else {
            let t = expm1_f32(-2.0 * absolute);
            -t / (t + 2.0)
        }
    } else {
        // The reference's 1 - 1e-30 rounds to exactly one in this profile.
        1.0
    };
    if bits & 0x8000_0000 == 0 {
        value
    } else {
        -value
    }
}

fn expm1_f32(mut x: f32) -> f32 {
    const LN2_HI: f32 = f32::from_bits(0x3f31_7180);
    const LN2_LO: f32 = f32::from_bits(0x3717_f7d1);
    const INV_LN2: f32 = f32::from_bits(0x3fb8_aa3b);
    const Q1: f32 = f32::from_bits(0xbd08_8889);
    const Q2: f32 = f32::from_bits(0x3ad0_0d01);
    const Q3: f32 = f32::from_bits(0xb8a6_70cd);
    const Q4: f32 = f32::from_bits(0x3686_7e54);
    const Q5: f32 = f32::from_bits(0xb457_edbb);

    let bits = x.to_bits();
    let negative = bits & 0x8000_0000 != 0;
    let magnitude = bits & 0x7fff_ffff;
    if magnitude >= 0x4195_b844 {
        if magnitude >= 0x42b1_7218 {
            if magnitude > 0x7f80_0000 {
                return f32::from_bits(bits | 0x0040_0000);
            }
            if magnitude == 0x7f80_0000 {
                return if negative { -1.0 } else { x };
            }
            if x > f32::from_bits(0x42b1_7180) {
                return f32::INFINITY;
            }
        }
        if negative {
            return -1.0;
        }
    }

    let (k, correction) = if magnitude > 0x3eb1_7218 {
        let (high, low, k) = if magnitude < 0x3f85_1592 {
            if negative {
                (x + LN2_HI, -LN2_LO, -1)
            } else {
                (x - LN2_HI, LN2_LO, 1)
            }
        } else {
            let k = (INV_LN2 * x + if negative { -0.5 } else { 0.5 }) as i32;
            let multiple = k as f32;
            (x - multiple * LN2_HI, multiple * LN2_LO, k)
        };
        x = high - low;
        (k, (high - x) - low)
    } else if magnitude < 0x3300_0000 {
        // The reference's huge+x cancellation returns x, including -0.
        return x;
    } else {
        (0, 0.0)
    };

    let half_x = 0.5 * x;
    let half_square = x * half_x;
    let polynomial = 1.0
        + half_square
            * (Q1
                + half_square * (Q2 + half_square * (Q3 + half_square * (Q4 + half_square * Q5))));
    let t = 3.0 - polynomial * half_x;
    let mut error = half_square * ((polynomial - t) / (6.0 - x * t));
    if k == 0 {
        return x - (x * error - half_square);
    }
    error = x * (error - correction) - correction;
    error -= half_square;
    if k == -1 {
        return 0.5 * (x - error) - 0.5;
    }
    if k == 1 {
        return if x < -0.25 {
            -2.0 * (error - (x + 0.5))
        } else {
            1.0 + 2.0 * (x - error)
        };
    }

    // Unsigned exponent arithmetic expresses the reference's bit operation
    // without shifting a negative signed integer or overflowing a signed add.
    let scale =
        |value: f32| f32::from_bits(value.to_bits().wrapping_add((k as u32).wrapping_shl(23)));
    if k <= -2 || k > 56 {
        return scale(1.0 - (error - x)) - 1.0;
    }
    if k < 23 {
        let t = f32::from_bits(0x3f80_0000 - (0x0100_0000 >> k as u32));
        scale(t - (error - x))
    } else {
        let t = f32::from_bits(((127 - k) as u32) << 23);
        let mut value = x - (error + t);
        value += 1.0;
        scale(value)
    }
}

/// Frozen GNU error function, including its original scalar polynomial order.
pub fn erf_f32(mut x: f32) -> f32 {
    const ERX: f32 = f32::from_bits(0x3f58_560b);
    const EFX: f32 = f32::from_bits(0x3e03_75d4);
    const PP0: f32 = f32::from_bits(0x3e03_75d4);
    const PP1: f32 = f32::from_bits(0xbea6_6beb);
    const PP2: f32 = f32::from_bits(0xbce9_528f);
    const PP3: f32 = f32::from_bits(0xbbbd_1489);
    const PP4: f32 = f32::from_bits(0xb7c7_56b1);
    const QQ1: f32 = f32::from_bits(0x3ecb_bbce);
    const QQ2: f32 = f32::from_bits(0x3d85_2a63);
    const QQ3: f32 = f32::from_bits(0x3ba6_8116);
    const QQ4: f32 = f32::from_bits(0x390a_ee49);
    const QQ5: f32 = f32::from_bits(0xb684_e21a);
    const PA0: f32 = f32::from_bits(0xbb1a_cdc6);
    const PA1: f32 = f32::from_bits(0x3ed4_6805);
    const PA2: f32 = f32::from_bits(0xbebe_9208);
    const PA3: f32 = f32::from_bits(0x3ea2_fe54);
    const PA4: f32 = f32::from_bits(0xbde3_1cc2);
    const PA5: f32 = f32::from_bits(0x3d11_51b3);
    const PA6: f32 = f32::from_bits(0xbb0d_f9c0);
    const QA1: f32 = f32::from_bits(0x3dd9_f331);
    const QA2: f32 = f32::from_bits(0x3f0a_5785);
    const QA3: f32 = f32::from_bits(0x3d93_1ae7);
    const QA4: f32 = f32::from_bits(0x3e01_3307);
    const QA5: f32 = f32::from_bits(0x3c5f_6e13);
    const QA6: f32 = f32::from_bits(0x3c44_5aa3);
    const RA0: f32 = f32::from_bits(0xbc21_a093);
    const RA1: f32 = f32::from_bits(0xbf31_a0b7);
    const RA2: f32 = f32::from_bits(0xc128_f022);
    const RA3: f32 = f32::from_bits(0xc279_8057);
    const RA4: f32 = f32::from_bits(0xc322_658c);
    const RA5: f32 = f32::from_bits(0xc338_9ae7);
    const RA6: f32 = f32::from_bits(0xc2a2_932b);
    const RA7: f32 = f32::from_bits(0xc11d_077e);
    const SA1: f32 = f32::from_bits(0x419d_35ce);
    const SA2: f32 = f32::from_bits(0x4309_a863);
    const SA3: f32 = f32::from_bits(0x43d9_486f);
    const SA4: f32 = f32::from_bits(0x4421_58c9);
    const SA5: f32 = f32::from_bits(0x43d6_810b);
    const SA6: f32 = f32::from_bits(0x42d9_451f);
    const SA7: f32 = f32::from_bits(0x40d2_3f7c);
    const SA8: f32 = f32::from_bits(0xbd77_7f97);
    const RB0: f32 = f32::from_bits(0xbc21_a092);
    const RB1: f32 = f32::from_bits(0xbf4c_9dd4);
    const RB2: f32 = f32::from_bits(0xc18e_104b);
    const RB3: f32 = f32::from_bits(0xc320_a2ea);
    const RB4: f32 = f32::from_bits(0xc41f_6441);
    const RB5: f32 = f32::from_bits(0xc480_230b);
    const RB6: f32 = f32::from_bits(0xc3f1_c275);
    const SB1: f32 = f32::from_bits(0x41f2_b459);
    const SB2: f32 = f32::from_bits(0x43a2_e571);
    const SB3: f32 = f32::from_bits(0x44c0_1759);
    const SB4: f32 = f32::from_bits(0x4547_fdbb);
    const SB5: f32 = f32::from_bits(0x451f_90ce);
    const SB6: f32 = f32::from_bits(0x43ed_43a7);
    const SB7: f32 = f32::from_bits(0xc1b3_8712);
    let bits = x.to_bits();
    let magnitude = bits & 0x7fff_ffff;
    let negative = bits & 0x8000_0000 != 0;
    if magnitude > 0x7f80_0000 {
        return f32::from_bits(bits | 0x0040_0000);
    }
    if magnitude >= 0x40c0_0000 {
        // Both infinity and finite |x| >= 6 produce exactly +/-1 in RNE.
        return if negative { -1.0 } else { 1.0 };
    }
    if magnitude < 0x3f58_0000 {
        if magnitude < 0x3180_0000 {
            if magnitude < 0x0400_0000 {
                // Preserve the source scaling that avoids intermediate underflow.
                return 0.0625 * (16.0 * x + (16.0 * EFX) * x);
            }
            return x + EFX * x;
        }
        let z = x * x;
        let r = PP0 + z * (PP1 + z * (PP2 + z * (PP3 + z * PP4)));
        let s = 1.0 + z * (QQ1 + z * (QQ2 + z * (QQ3 + z * (QQ4 + z * QQ5))));
        let y = r / s;
        return x + x * y;
    }
    if magnitude < 0x3fa0_0000 {
        let s = f32::from_bits(magnitude) - 1.0;
        let p = PA0 + s * (PA1 + s * (PA2 + s * (PA3 + s * (PA4 + s * (PA5 + s * PA6)))));
        let q = 1.0 + s * (QA1 + s * (QA2 + s * (QA3 + s * (QA4 + s * (QA5 + s * QA6)))));
        return if negative { -ERX - p / q } else { ERX + p / q };
    }
    x = f32::from_bits(magnitude);
    let s = 1.0 / (x * x);
    let (r, denominator) = if magnitude < 0x4036_db6e {
        (
            RA0 + s * (RA1 + s * (RA2 + s * (RA3 + s * (RA4 + s * (RA5 + s * (RA6 + s * RA7)))))),
            1.0 + s
                * (SA1
                    + s * (SA2
                        + s * (SA3 + s * (SA4 + s * (SA5 + s * (SA6 + s * (SA7 + s * SA8))))))),
        )
    } else {
        (
            RB0 + s * (RB1 + s * (RB2 + s * (RB3 + s * (RB4 + s * (RB5 + s * RB6))))),
            1.0 + s * (SB1 + s * (SB2 + s * (SB3 + s * (SB4 + s * (SB5 + s * (SB6 + s * SB7)))))),
        )
    };
    let z = f32::from_bits(magnitude & 0xffff_f000);
    let tail = exp_f32(-z * z - 0.5625) * exp_f32((z - x) * (z + x) + r / denominator);
    if negative {
        tail / x - 1.0
    } else {
        1.0 - tail / x
    }
}

/// The source softplus branch and composition, using the frozen GNU primitives.
pub fn softplus_f32(x: f32) -> f32 {
    if x > 20.0 { x } else { log1p_f32(exp_f32(x)) }
}

fn log1p_f32(x: f32) -> f32 {
    const LN2_HI: f32 = f32::from_bits(0x3f31_7180);
    const LN2_LO: f32 = f32::from_bits(0x3717_f7d1);
    const LP1: f32 = f32::from_bits(0x3f2a_aaab);
    const LP2: f32 = f32::from_bits(0x3ecc_cccd);
    const LP3: f32 = f32::from_bits(0x3e92_4925);
    const LP4: f32 = f32::from_bits(0x3e63_8e29);
    const LP5: f32 = f32::from_bits(0x3e3a_3325);
    const LP6: f32 = f32::from_bits(0x3e1c_d04f);
    const LP7: f32 = f32::from_bits(0x3e17_8897);

    let bits = x.to_bits();
    let magnitude = bits & 0x7fff_ffff;
    if magnitude > 0x7f80_0000 {
        return f32::from_bits(bits | 0x0040_0000);
    }
    if x == -1.0 {
        return f32::NEG_INFINITY;
    }
    if x < -1.0 {
        // The original SSE invalid operation produces this signed quiet NaN.
        return f32::from_bits(0xffc0_0000);
    }
    if magnitude == 0x7f80_0000 {
        return x;
    }
    if magnitude < 0x3100_0000 {
        return if magnitude < 0x2480_0000 {
            x
        } else {
            x - x * x * 0.5
        };
    }
    let signed = bits as i32;
    let direct = signed < 0x3ed4_13d7 && (signed > 0 || signed <= 0xbe95_f61f_u32 as i32);
    let (k, correction, f, fraction) = if direct {
        (0, 0.0, x, 1)
    } else {
        let (u, mut k, correction) = if signed < 0x5a00_0000 {
            let u = 1.0 + x;
            let k = (u.to_bits() >> 23) as i32 - 127;
            let correction = if k > 0 { 1.0 - (u - x) } else { x - (u - 1.0) };
            (u, k, correction / u)
        } else {
            (x, (bits >> 23) as i32 - 127, 0.0)
        };
        let mut fraction = u.to_bits() & 0x007f_ffff;
        let normalized = if fraction < 0x0035_04f7 {
            f32::from_bits(fraction | 0x3f80_0000)
        } else {
            k += 1;
            let result = f32::from_bits(fraction | 0x3f00_0000);
            fraction = (0x0080_0000 - fraction) >> 2;
            result
        };
        (k, correction, normalized - 1.0, fraction)
    };
    let multiple = k as f32;
    let half_square = 0.5 * f * f;
    if fraction == 0 {
        if f == 0.0 {
            return if k == 0 {
                0.0
            } else {
                multiple * LN2_HI + (correction + multiple * LN2_LO)
            };
        }
        let r = half_square * (1.0 - LP1 * f);
        return if k == 0 {
            f - r
        } else {
            multiple * LN2_HI - ((r - (multiple * LN2_LO + correction)) - f)
        };
    }
    let s = f / (2.0 + f);
    let z = s * s;
    let r = z * (LP1 + z * (LP2 + z * (LP3 + z * (LP4 + z * (LP5 + z * (LP6 + z * LP7))))));
    if k == 0 {
        f - (half_square - s * (half_square + r))
    } else {
        multiple * LN2_HI
            - ((half_square - (s * (half_square + r) + (multiple * LN2_LO + correction))) - f)
    }
}

// MIT Arm optimized-routines v21.02, expf.c and the N=32 exp2f_data.c table.
// Copyright (c) 2017-2019, Arm Limited. SPDX-License-Identifier: MIT.
// Complete source and permission notice: fixtures/gnu-math-expanded.
// Five explicit FMA64 sites reproduce the independently observed GNU dispatch.
fn exp_f32(x: f32) -> f32 {
    const TABLE: [u64; 32] = [
        0x3ff0000000000000,
        0x3fefd9b0d3158574,
        0x3fefb5586cf9890f,
        0x3fef9301d0125b51,
        0x3fef72b83c7d517b,
        0x3fef54873168b9aa,
        0x3fef387a6e756238,
        0x3fef1e9df51fdee1,
        0x3fef06fe0a31b715,
        0x3feef1a7373aa9cb,
        0x3feedea64c123422,
        0x3feece086061892d,
        0x3feebfdad5362a27,
        0x3feeb42b569d4f82,
        0x3feeab07dd485429,
        0x3feea47eb03a5585,
        0x3feea09e667f3bcd,
        0x3fee9f75e8ec5f74,
        0x3feea11473eb0187,
        0x3feea589994cce13,
        0x3feeace5422aa0db,
        0x3feeb737b0cdc5e5,
        0x3feec49182a3f090,
        0x3feed503b23e255d,
        0x3feee89f995ad3ad,
        0x3feeff76f2fb5e47,
        0x3fef199bdd85529c,
        0x3fef3720dcef9069,
        0x3fef5818dcfba487,
        0x3fef7c97337b9b5f,
        0x3fefa4afa2a490da,
        0x3fefd0765b6e4540,
    ];
    const SHIFT: f64 = f64::from_bits(0x4338_0000_0000_0000);
    const INV_LN2_N: f64 = f64::from_bits(0x4047_1547_652b_82fe);
    const C0: f64 = f64::from_bits(0x3ebc_6af8_4b91_2394);
    const C1: f64 = f64::from_bits(0x3f2e_bfce_50fa_c4f3);
    const C2: f64 = f64::from_bits(0x3f96_2e42_ff0c_52d6);

    let bits = x.to_bits();
    let magnitude = bits & 0x7fff_ffff;
    if magnitude > 0x7f80_0000 {
        return f32::from_bits(bits | 0x0040_0000);
    }
    if bits == 0xff80_0000 {
        return 0.0;
    }
    if x > f32::from_bits(0x42b1_7217) {
        return f32::INFINITY;
    }
    if x < f32::from_bits(0xc2cf_f1b4) {
        return 0.0;
    }
    if x < f32::from_bits(0xc2ce_8ecf) {
        // The selected original may-underflow helper rounds to 2^-149 in RNE.
        return f32::from_bits(1);
    }
    let x64 = f64::from(x);
    let biased = INV_LN2_N.mul_add(x64, SHIFT);
    let index = biased.to_bits();
    let k = biased - SHIFT;
    let r = INV_LN2_N.mul_add(x64, -k);
    let scale = f64::from_bits(TABLE[(index & 31) as usize].wrapping_add(index.wrapping_shl(47)));
    let a = C0.mul_add(r, C1);
    let squared = r * r;
    let b = r.mul_add(C2, 1.0);
    let value = a.mul_add(squared, b);
    (value * scale) as f32
}

#[cfg(test)]
mod reference {
    const RAW: &[u8] = include_bytes!("../../../fixtures/gnu-math/glibc-2.35-reference.u32le.bin");
    const ROWS: usize = 165_496;

    fn compare(function: fn(f32) -> f32, column: usize) {
        assert_eq!(RAW.len(), ROWS * 12);
        let mut differences = 0;
        let mut examples = Vec::new();
        for (index, row) in RAW.as_chunks::<12>().0.iter().enumerate() {
            let input = u32::from_le_bytes(row[..4].try_into().unwrap());
            let expected = u32::from_le_bytes(row[column * 4..column * 4 + 4].try_into().unwrap());
            let actual = function(f32::from_bits(input)).to_bits();
            if actual != expected {
                differences += 1;
                if examples.len() < 12 {
                    examples.push((index, input, actual, expected));
                }
            }
        }
        assert_eq!(
            differences, 0,
            "index/input/actual/expected: {examples:08x?}"
        );
        println!("Frozen GNU math column {column}: {ROWS} exact raw F32 outputs");
    }

    #[test]
    fn tanh_matches_independently_captured_glibc_235_words() {
        compare(super::tanh_f32, 1);
    }

    #[test]
    fn internal_expm1_matches_independently_captured_glibc_235_words() {
        compare(super::expm1_f32, 2);
    }
    const PRIMARY: &[u8] =
        include_bytes!("../../../fixtures/gnu-math-expanded/glibc-2.35-primary.u32le.bin");
    const INTERMEDIATE: &[u8] =
        include_bytes!("../../../fixtures/gnu-math-expanded/glibc-2.35-intermediate.u32le.bin");

    fn compare_expanded(function: fn(f32) -> f32, column: usize) {
        let mut differences = 0;
        let mut examples = Vec::new();
        let mut records = 0;
        for (phase, raw, rows) in [
            ("primary", PRIMARY, 262_459),
            ("intermediate", INTERMEDIATE, 388_118),
        ] {
            assert_eq!(raw.len(), rows * 32);
            for (index, row) in raw.as_chunks::<32>().0.iter().enumerate() {
                let input = u32::from_le_bytes(row[..4].try_into().unwrap());
                let expected =
                    u32::from_le_bytes(row[column * 4..column * 4 + 4].try_into().unwrap());
                let actual = function(f32::from_bits(input)).to_bits();
                if actual != expected {
                    differences += 1;
                    if examples.len() < 12 {
                        examples.push((phase, index, input, actual, expected));
                    }
                }
                if column == 7 {
                    let scaled =
                        (f32::from_bits(input) * std::f32::consts::FRAC_1_SQRT_2).to_bits();
                    let original_scaled = u32::from_le_bytes(row[24..28].try_into().unwrap());
                    assert_eq!(
                        scaled, original_scaled,
                        "original scaled argument: {phase}/{index}"
                    );
                }
                records += 1;
            }
        }
        assert_eq!(records, 650_577);
        assert_eq!(
            differences, 0,
            "phase/index/input/actual/expected: {examples:08x?}"
        );
        println!("Frozen GNU expanded math column {column}: {records} exact raw F32 outputs");
    }

    #[test]
    fn erf_matches_independently_captured_glibc_235_words() {
        compare_expanded(super::erf_f32, 1);
    }

    #[test]
    fn internal_exp_matches_independently_captured_glibc_235_words() {
        compare_expanded(super::exp_f32, 2);
    }

    #[test]
    fn internal_log1p_matches_independently_captured_glibc_235_words() {
        compare_expanded(super::log1p_f32, 3);
    }

    #[test]
    fn internal_log1p_exp_composition_matches_independently_captured_glibc_235_words() {
        compare_expanded(|x| super::log1p_f32(super::exp_f32(x)), 4);
    }

    #[test]
    fn softplus_matches_independently_captured_glibc_235_words() {
        compare_expanded(super::softplus_f32, 5);
    }

    #[test]
    fn scaled_erf_matches_independently_captured_glibc_235_words() {
        compare_expanded(|x| super::erf_f32(x * std::f32::consts::FRAC_1_SQRT_2), 7);
    }
}
