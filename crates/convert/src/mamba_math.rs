//! F16 and prepared-F32 A_log arithmetic for the frozen Torch CPU exp paths.
//! The F16 path follows the SLEEF 3.8.0 FMA polynomial, with explicit half
//! rounding and NaN payload/sign handling. Its source identity and BSL-1.0
//! attribution are retained in MAMBA_NOTICES.md. The prepared-F32 path uses the
//! separate independently written scalar module and generated exp2 tables.
//! Neither path loads a native math library.
#![allow(clippy::excessive_precision, clippy::approx_constant)]

use crate::codec::SourceProfile;

#[path = "mamba_f32/arithmetic.rs"]
mod f32_arithmetic;
use crate::{Error, Result};

/// Prepared-F32 is qualified only for the two captured source profiles.
/// Keep this check available before the shared writer emits its header.
pub(crate) fn require_f32_profile(profile: SourceProfile) -> Result<()> {
    if profile == SourceProfile::PortableFinite {
        return Err(Error::Unsupported(
            "unverified Mamba prepared-F32 source profile",
        ));
    }
    Ok(())
}

pub(crate) fn negative_exp_f32(data: &mut [u8], profile: SourceProfile) -> Result<()> {
    if !data.len().is_multiple_of(4) {
        return Err(Error::Invalid("Mamba F32 A_log scalar alignment"));
    }
    require_f32_profile(profile)?;
    for value in data.as_chunks_mut::<4>().0 {
        let input = u32::from_le_bytes(*value);
        *value = f32_arithmetic::negative_exp_f32_bits(input).to_le_bytes();
    }
    Ok(())
}

pub(crate) fn negative_exp_f16(data: &mut [u8], profile: SourceProfile) -> Result<()> {
    if !data.len().is_multiple_of(2) {
        return Err(Error::Invalid("Mamba F16 A_log scalar alignment"));
    }
    if profile == SourceProfile::PortableFinite
        && data
            .as_chunks::<2>()
            .0
            .iter()
            .any(|v| u16::from_le_bytes(*v) & 0x7fff > 0x7c00)
    {
        return Err(Error::Unsupported("unverified Mamba F16 NaN profile"));
    }
    for value in data.as_chunks_mut::<2>().0 {
        let input = u16::from_le_bytes(*value);
        let result = if input & 0x7fff > 0x7c00 {
            // exp quiets the signaling payload; unary minus flips its sign.
            (input | 0x0200) ^ 0x8000
        } else {
            llama_quant::f32_to_f16(exp_fma(llama_quant::f16_to_f32(input))) ^ 0x8000
        };
        *value = result.to_le_bytes();
    }
    Ok(())
}

fn exp_fma(value: f32) -> f32 {
    if value < -104.0 {
        return 0.0;
    }
    if value > 100.0 {
        return f32::INFINITY;
    }
    let exponent = (value * 1.442695040888963407359924681001892137426645954152985934135449406931f32)
        .round_ties_even() as i32;
    let reduced = (exponent as f32).mul_add(-0.693145751953125f32, value);
    let reduced = (exponent as f32).mul_add(-1.428606765330187045e-6f32, reduced);
    let mut polynomial = 0.000198527617612853646278381f32;
    for coefficient in [
        0.00139304355252534151077271f32,
        0.00833336077630519866943359,
        0.0416664853692054748535156,
        0.166666671633720397949219,
        0.5,
    ] {
        polynomial = polynomial.mul_add(reduced, coefficient);
    }
    // Keep the final addition separate: fusing it changes source rounding.
    let result = 1.0 + (reduced * reduced).mul_add(polynomial, reduced);
    let first = exponent >> 1;
    let left = f32::from_bits(((first + 127) as u32) << 23);
    let right = f32::from_bits(((exponent - first + 127) as u32) << 23);
    (result * left) * right
}

#[cfg(test)]
mod reference {
    use super::*;
    use crate::codec::{self, WorkingType};
    use llama_checkpoint::{Value as Json, json};
    use llama_conformance::digest;
    use llama_quant::DType;
    use std::{fs, path::PathBuf};

    fn member<'a>(value: &'a Json, key: &str) -> &'a Json {
        value.as_object().unwrap().get(key).unwrap()
    }
    fn string(value: &Json) -> &str {
        value.as_text().unwrap().as_str().unwrap()
    }
    fn number(value: &Json) -> u64 {
        let Json::Number(value) = value else {
            panic!("number")
        };
        value.as_integer().unwrap().as_u64().unwrap()
    }
    fn fixture() -> (Vec<u8>, String) {
        let root =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mamba-conversion");
        let manifest = json::parse(
            &fs::read(root.join("math.json")).unwrap(),
            llama_checkpoint::Limits::default(),
        )
        .unwrap();
        let payload = fs::read(root.join("math.bin")).unwrap();
        let index = fs::read(root.join("math.tsv")).unwrap();
        for (bytes, key) in [(&payload, "binary"), (&index, "index")] {
            let expected = member(&manifest, key);
            assert_eq!(bytes.len() as u64, number(member(expected, "bytes")));
            assert_eq!(digest::sha256(bytes), string(member(expected, "sha256")));
        }
        (payload, String::from_utf8(index).unwrap())
    }

    #[test]
    fn frozen_mamba_f16_all_encodings_and_lengths() {
        let (payload, index) = fixture();
        let mut counts = (0, 0);
        let mut encodings = vec![false; 1 << 16];
        for line in index.lines() {
            let fields: Vec<_> = line.split('\t').collect();
            assert_eq!(fields.len(), 12);
            if fields[2] != "F16" {
                continue;
            }
            assert_eq!(fields[1], "F16");
            let slice = |column: usize| {
                let offset: usize = fields[column].parse().unwrap();
                let bytes: usize = fields[column + 1].parse().unwrap();
                &payload[offset..offset + bytes]
            };
            let mut actual = slice(5).to_vec();
            for input in slice(3).as_chunks::<2>().0 {
                encodings[usize::from(u16::from_le_bytes(*input))] = true;
            }
            assert_eq!(slice(3), actual, "{} retained F16 preparation", fields[0]);
            negative_exp_f16(&mut actual, SourceProfile::current()).unwrap();
            assert_eq!(actual, slice(7), "{} original working result", fields[0]);
            let mut encoded = vec![0; actual.len() * 2];
            codec::encode_into_with_profile(
                WorkingType::F16,
                &actual,
                actual.len() / 2,
                DType::F32,
                SourceProfile::current(),
                &mut encoded,
            )
            .unwrap();
            assert_eq!(encoded, slice(9), "{} original final GGUF F32", fields[0]);
            counts.0 += 1;
            counts.1 += actual.len() / 2;
        }
        assert_eq!(counts, (1080, 236579));
        assert!(
            encodings.iter().all(|seen| *seen),
            "every F16 encoding has an original observation"
        );
        eprintln!(
            "Mamba exact F16 arithmetic: {} cases, {} values, 65536 input encodings; retained F16 and final GGUF F32 bytes",
            counts.0, counts.1
        );
    }

    #[test]
    fn frozen_mamba_prepared_f32_all_captured_values() {
        let (payload, index) = fixture();
        let (mut cases, mut values, mut empty) = (0, 0, 0);
        let (mut finite, mut infinities, mut nans) = (0, 0, 0);
        for line in index.lines() {
            let fields: Vec<_> = line.split('\t').collect();
            assert_eq!(fields.len(), 12);
            if fields[2] != "F32" {
                continue;
            }
            let slice = |column: usize| {
                let offset: usize = fields[column].parse().unwrap();
                let bytes: usize = fields[column + 1].parse().unwrap();
                &payload[offset..offset + bytes]
            };
            let mut actual = slice(5).to_vec();
            assert!(actual.len().is_multiple_of(4));
            for input in actual.as_chunks::<4>().0 {
                let absolute = u32::from_le_bytes(*input) & 0x7fff_ffff;
                if absolute > 0x7f80_0000 {
                    nans += 1;
                } else if absolute == 0x7f80_0000 {
                    infinities += 1;
                } else {
                    finite += 1;
                }
            }
            empty += usize::from(actual.is_empty());
            negative_exp_f32(&mut actual, SourceProfile::current()).unwrap();
            assert_eq!(
                actual,
                slice(7),
                "{} original working F32 result",
                fields[0]
            );
            let mut encoded = vec![0; actual.len()];
            codec::encode_into_with_profile(
                WorkingType::F32,
                &actual,
                actual.len() / 4,
                DType::F32,
                SourceProfile::current(),
                &mut encoded,
            )
            .unwrap();
            assert_eq!(encoded, slice(9), "{} original final GGUF F32", fields[0]);
            cases += 1;
            values += actual.len() / 4;
        }
        assert_eq!((cases, values, empty), (6_087, 582_837, 6));
        assert_eq!((finite, infinities, nans), (535_836, 17_585, 29_416));
        eprintln!(
            "Mamba exact prepared-F32 arithmetic: {cases} cases, {values} values, original working and final GGUF bytes"
        );
    }

    #[test]
    fn mamba_f32_validation_precedes_mutation() {
        let mut misaligned = [1, 2, 3];
        let original = misaligned;
        assert!(negative_exp_f32(&mut misaligned, SourceProfile::current()).is_err());
        assert_eq!(misaligned, original);
        let mut portable = [0, 0, 0x80, 0x3f];
        let original = portable;
        assert!(negative_exp_f32(&mut portable, SourceProfile::PortableFinite).is_err());
        assert_eq!(portable, original);
    }

    #[test]
    fn portable_mamba_nan_rejection_precedes_mutation() {
        let mut bytes = [0x00, 0x3c, 0x01, 0x7c];
        let original = bytes;
        assert!(negative_exp_f16(&mut bytes, SourceProfile::PortableFinite).is_err());
        assert_eq!(bytes, original);
    }
}
