//! Safe scalar prepared-F32 Mamba `-exp` arithmetic.
//!
//! This independently written functional implementation preserves the rounded
//! instruction order of the pinned expf provider. The exp2 tables are generated
//! mathematically; no input/expected-output mapping or native provider is used.
//!
//! Floating-point contract: IEEE binary32/binary64, round to nearest ties to
//! even, gradual underflow, and no compiler fast-math/reassociation/contraction.
//! Multiplication and addition below intentionally remain separate. Do not
//! replace them with `mul_add`, a host exp routine, or an equivalent polynomial.
//! The function does not inspect or change the caller's floating-point controls.
//! NaN payload quieting and final sign inversion are explicit integer operations.

include!("math_tables.rs");

pub(crate) fn negative_exp_f32_bits(input: u32) -> u32 {
    let absolute = input & 0x7fff_ffff;
    if absolute > 0x7f80_0000 {
        return (input | 0x0040_0000) ^ 0x8000_0000;
    }
    if absolute == 0x7f80_0000 {
        return if input >> 31 != 0 {
            0x8000_0000
        } else {
            0xff80_0000
        };
    }
    let value = f32::from_bits(input);
    let positive = if absolute <= 0x42ae_ac4f {
        exp_main(value)
    } else {
        exp_rare(value)
    };
    positive.to_bits() ^ 0x8000_0000
}

fn exp_main(value: f32) -> f32 {
    // 128 / ln(2), then integer rounding through the 1.5 * 2^23 bias.
    let scaled = value * f32::from_bits(0x4338_aa3b);
    let rounded = scaled + f32::from_bits(0x4b40_0000);
    let multiple = rounded + f32::from_bits(0xcb40_0000);
    let index = (rounded.to_bits() & 127) as usize;
    let (high_bits, low_bits) = MAMBA_EXP2_F32_SPLIT[index];
    let table_high = f32::from_bits(high_bits);
    let table_low = f32::from_bits(low_bits);

    // Split ln(2)/128 reduction. Each operation rounds independently.
    let reduction_high = multiple * f32::from_bits(0x3bb1_8000);
    let reduced_high = value - reduction_high;
    let reduction_low = multiple * f32::from_bits(0x35de_8083);
    let reduced = reduction_low + reduced_high;
    let squared = reduced * reduced;
    let half_squared = squared * 0.5_f32;
    let polynomial = half_squared + reduced;
    let contribution = polynomial * table_high;
    let correction = contribution + table_low;
    let unscaled = correction + table_high;
    let scale_bits = rounded.to_bits().wrapping_shl(16).wrapping_add(0x3f80_0000) & 0x7f80_0000;
    unscaled * f32::from_bits(scale_bits)
}

fn exp_rare(value: f32) -> f32 {
    // This helper receives only finite |x| > 87.33654022216797. Therefore the
    // provider's tiny-input and binary64-overflow branches are unreachable.
    if value > f32::from_bits(0x42b1_7217) {
        return f32::INFINITY;
    }
    if value < f32::from_bits(0xc2cf_f1b4) {
        return 0.0;
    }
    let wide = f64::from(value);
    let scaled = wide * f64::from_bits(0x4057_1547_652b_82fe);
    let rounded = scaled + f64::from_bits(0x4338_0000_0000_0000);
    let multiple = rounded + f64::from_bits(0xc338_0000_0000_0000);
    let reduction_high = multiple * f64::from_bits(0xbf86_2e42_fefa_0000);
    let reduction_low = multiple * f64::from_bits(0xbd1c_f79a_bc9e_3b3a);
    let reduced_high = reduction_high + wide;
    let reduced = reduced_high + reduction_low;

    let mut polynomial = f64::from_bits(0x3f56_c16a_1c2a_3ffd) * reduced;
    for coefficient in [
        0x3f81_1112_3aaf_20d3,
        0x3fa5_5555_5555_8fcc,
        0x3fc5_5555_5555_48f8,
        0x3fe0_0000_0000_0000,
    ] {
        polynomial += f64::from_bits(coefficient);
        polynomial *= reduced;
    }
    polynomial *= reduced;
    polynomial += reduced;

    let rounded_low = rounded.to_bits() as u32;
    let (high_bits, low_bits) = MAMBA_EXP2_F64_SPLIT[(rounded_low & 63) as usize];
    let table_high = f64::from_bits(high_bits);
    polynomial += f64::from_bits(low_bits);
    let contribution = polynomial * table_high;
    if value >= f32::from_bits(0xc2ae_ac4f) {
        let unscaled = table_high + contribution;
        let exponent = ((rounded_low >> 6).wrapping_add(0x3ff)) & 0x7ff;
        let scale = f64::from_bits(u64::from(exponent) << 52);
        return (unscaled * scale) as f32;
    }

    // Compensated scaling preserves the provider's subnormal rounding.
    let exponent = ((rounded_low >> 6).wrapping_add(0x43b)) & 0x7ff;
    // The admitted finite interval gives exponents 933..=957, so the
    // provider's exponent<=50 shortcut is unreachable after the two cutoffs.
    debug_assert!(exponent > 50);
    let scale = f64::from_bits(u64::from(exponent) << 52);
    let scaled_contribution = contribution * scale;
    let scaled_table = table_high * scale;
    let sum = scaled_table + scaled_contribution;
    let residual_high = scaled_table - sum;
    let residual = residual_high + scaled_contribution;
    let splitter = sum * f64::from_bits(0x41f8_0000_0000_0000);
    let split_sum = sum + splitter;
    let high = split_sum - splitter;
    let low = sum - high;
    let low = low + residual;
    let downscale = f64::from_bits(0x3c30_0000_0000_0000);
    let high = high * downscale;
    let low = low * downscale;
    (high + low) as f32
}
