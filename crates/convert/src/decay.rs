//! Scalar SSM decay preparation. The reference was captured independently
//! on the entire 16-bit domains, not sampled from any checkpoint. See
//! docs/SSM_DECAY.md for the capture, rounding policy and limits.
use crate::{Error, Result, codec::WorkingType};

/// For bfloat-grid inputs, a single F32 rounding of a double exp differs
/// by one ULP at these boundaries in the pinned Torch CPU implementation.
/// The table stores only the direction of that last rounding. Off-grid
/// F32 inputs still use double precision followed by one F32 rounding.
const BF_ROUNDING: &[(u16, i8)] = &[
    (0x3380, -1),
    (0x3ad9, -1),
    (0x3b49, 1),
    (0x3b4e, 1),
    (0x3b61, 1),
    (0x3df0, 1),
    (0x3e43, -1),
    (0x3ec1, 1),
    (0x3ed7, 1),
    (0x3f7a, -1),
    (0x3fb6, 1),
    (0x404c, 1),
    (0x4070, -1),
    (0x4079, -1),
    (0x407f, 1),
    (0x40ac, 1),
    (0x40e1, -1),
    (0x40e5, 1),
    (0x4226, 1),
    (0x425d, 1),
    (0x4279, -1),
    (0x428f, 1),
    (0xbae9, 1),
    (0xbafa, 1),
    (0xbafe, 1),
    (0xbb03, 1),
    (0xbb17, 1),
    (0xbb1c, 1),
    (0xbb24, 1),
    (0xbb33, -1),
    (0xbb3a, -1),
    (0xbb55, -1),
    (0xbc0d, -1),
    (0xbc42, 1),
    (0xbc69, -1),
    (0xbc9d, -1),
    (0xbc9e, -1),
    (0xbcc5, 1),
    (0xbd0e, 1),
    (0xbd11, -1),
    (0xbd95, 1),
    (0xbdc2, 1),
    (0xbe0d, 1),
    (0xbf52, 1),
    (0xbf67, -1),
];
fn decay32(x: f32) -> f32 {
    let base = f64::from(x).exp() as f32;
    let bits = x.to_bits();
    if bits & 0xffff == 0
        && let Ok(i) = BF_ROUNDING.binary_search_by_key(&((bits >> 16) as u16), |&(word, _)| word)
    {
        // Every exception is finite, positive and normal before negation.
        if BF_ROUNDING[i].1 > 0 {
            return -base.next_up();
        }
        return -base.next_down();
    }
    -base
}
pub(crate) fn apply(data: &mut [u8], kind: WorkingType) -> Result<()> {
    if !data.len().is_multiple_of(kind.bytes()) {
        return Err(Error::Invalid("misaligned SSM decay data"));
    }
    match kind {
        WorkingType::F16 => {
            for word in data.as_chunks_mut::<2>().0 {
                let x = llama_quant::f16_to_f32(u16::from_le_bytes(*word));
                // Retain the intermediate F32 rounding followed by F16.
                let y = llama_quant::f32_to_f16(-(f64::from(x).exp() as f32));
                if !x.is_finite() || !llama_quant::f16_to_f32(y).is_finite() {
                    return Err(Error::Invalid("nonfinite SSM decay"));
                }
                *word = y.to_le_bytes();
            }
        }
        WorkingType::F32 => {
            for word in data.as_chunks_mut::<4>().0 {
                let x = f32::from_le_bytes(*word);
                let y = decay32(x);
                if !x.is_finite() || !y.is_finite() {
                    return Err(Error::Invalid("nonfinite SSM decay"));
                }
                *word = y.to_le_bytes();
            }
        }
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use llama_conformance::digest::sha256;
    #[test]
    fn exhaustive_half_and_widened_bfloat_decay() {
        assert!(BF_ROUNDING.windows(2).all(|pair| pair[0].0 < pair[1].0));
        assert!(BF_ROUNDING.iter().all(|p| p.1.abs() == 1));
        let mut bf = Vec::new();
        let mut half = Vec::new();
        for bits in 0..=u16::MAX {
            let mut f = (u32::from(bits) << 16).to_le_bytes();
            let mut h = bits.to_le_bytes();
            if apply(&mut f, WorkingType::F32).is_ok() {
                bf.extend_from_slice(&f);
            }
            if apply(&mut h, WorkingType::F16).is_ok() {
                half.extend_from_slice(&h);
            }
        }
        assert_eq!(bf.len(), 49714 * 4);
        assert_eq!(half.len(), 50572 * 2);
        assert_eq!(
            sha256(&bf),
            "9ed6107cc9ab7e1aa086e5d4c5a9f975ae8a2dde6c934dcb4278343b94317ce9"
        );
        assert_eq!(
            sha256(&half),
            "45a89870cbdd4793c1d42b3de0f38e64213dac23317e15e6dfd571ea5ef07d79"
        );
    }
}
