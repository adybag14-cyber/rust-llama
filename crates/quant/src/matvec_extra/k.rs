//! Scalar-profile packed matrix/vector kernels for K superblocks.
//! Keep the original eight binary32 partial sums across ALL blocks.
//! Only exact integer operations are regrouped, inside each block.
use super::{bsum, f32le, q3_scales, scale_min};
use crate::half;

type Ints = [i32; 8];
type Q8 = [u8; 292];

#[inline]
fn lanes<const N: usize>(
    x: &[u8],
    y: &[u8],
    block: impl Fn(&[u8; N], &Q8, &mut f32) -> (Ints, f32),
) -> f32 {
    let mut sums = [0.0f32; 8];
    let mut minimum = 0.0f32;
    for (weights, acts) in x.as_chunks::<N>().0.iter().zip(y.as_chunks::<292>().0) {
        let (ints, d) = block(weights, acts, &mut minimum);
        for j in 0..8 {
            sums[j] += d * ints[j] as f32;
        }
    }
    sums.into_iter().fold(minimum, |acc, n| acc + n)
}

// Reduce either 16 or 32 signed products into the eight lanes before
// widening and applying the group scale. Even 4 * 32 * 128 fits i16.
#[inline]
fn group<const N: usize>(acc: &mut Ints, scale: i32, y: &[u8], unpack: impl Fn(usize) -> i16) {
    const {
        assert!(N == 16 || N == 32);
    }
    let y: &[u8; N] = y.first_chunk().expect("validated Q8_K group");
    let product = |j: usize| unpack(j) * (y[j] as i8 as i16);
    for (i, value) in acc.iter_mut().enumerate() {
        let mut sub = product(i) + product(i + 8);
        if N == 32 {
            sub += product(i + 16) + product(i + 24);
        }
        *value += scale * i32::from(sub);
    }
}

pub(super) fn q6(x: &[u8], y: &[u8]) -> f32 {
    lanes::<210>(x, y, |x, y, _| {
        let mut ints = [0; 8];
        for idx in 0..16 {
            let half_block = idx / 8;
            let side = idx / 2 % 4;
            let base = (idx % 2) * 16;
            let low = (half_block * 64) + (side % 2) * 32 + base;
            let high = 128 + half_block * 32 + base;
            let lo = x[low..].first_chunk::<16>().unwrap();
            let hi = x[high..].first_chunk::<16>().unwrap();
            let scale = x[192 + idx] as i8 as i32;
            group::<16>(&mut ints, scale, &y[4 + idx * 16..], |j| {
                let l = (lo[j] >> (4 * (side / 2))) & 15;
                let h = (hi[j] >> (2 * side)) & 3;
                i16::from(l | (h << 4)) - 32
            });
        }
        (ints, half(x, 208) * f32le(y, 0))
    })
}

pub(super) fn q3(x: &[u8], y: &[u8]) -> f32 {
    lanes::<110>(x, y, |x, y, _| {
        let mut ints = [0; 8];
        for (idx, scale) in q3_scales(x).into_iter().enumerate() {
            let base = (idx % 2) * 16;
            let hi = x[base..].first_chunk::<16>().unwrap();
            let lo = x[32 + 32 * (idx / 8) + base..].first_chunk::<16>().unwrap();
            group::<16>(&mut ints, scale, &y[4 + idx * 16..], |j| {
                let l = (lo[j] >> (2 * (idx / 2 % 4))) & 3;
                let h = (hi[j] >> (idx / 2)) & 1;
                i16::from(l | (h << 2)) - 4
            });
        }
        (ints, half(x, 108) * f32le(y, 0))
    })
}

pub(super) fn q45<const N: usize>(x: &[u8], y: &[u8]) -> f32 {
    const {
        assert!(N == 144 || N == 176);
    }
    lanes::<N>(x, y, |x, y, sum| {
        let mut ints = [0; 8];
        let mut mins = 0;
        for idx in 0..8 {
            let (scale, min) = scale_min(&x[4..16], idx);
            mins += (bsum(y, 2 * idx) + bsum(y, 2 * idx + 1)) * min;
            let data = x[N - 128 + (idx / 2) * 32..].first_chunk::<32>().unwrap();
            group::<32>(&mut ints, scale, &y[4 + idx * 32..], |j| {
                let l = (data[j] >> (4 * (idx % 2))) & 15;
                let h = if N == 176 { (x[16 + j] >> idx) & 1 } else { 0 };
                i16::from(l | (h << 4))
            });
        }
        *sum -= (half(x, 2) * f32le(y, 0)) * mins as f32;
        (ints, half(x, 0) * f32le(y, 0))
    })
}

pub(super) fn q2(x: &[u8], y: &[u8]) -> f32 {
    let mut sum = 0.0f32;
    for (x, y) in x.as_chunks::<84>().0.iter().zip(y.as_chunks::<292>().0) {
        let mut ints = 0;
        let mut mins = 0;
        for i in 0..16 {
            mins += bsum(y, i) * i32::from(x[i] >> 4);
            let data = x[16 + 32 * (i / 8) + 16 * (i % 2)..]
                .first_chunk::<16>()
                .unwrap();
            let acts = y[4 + 16 * i..].first_chunk::<16>().unwrap();
            let mut sub = 0i16;
            for j in 0..16 {
                sub += i16::from((data[j] >> (2 * (i / 2 % 4))) & 3) * (acts[j] as i8 as i16);
            }
            ints += i32::from(x[i] & 15) * i32::from(sub);
        }
        let scale = f32le(y, 0);
        sum += (scale * half(x, 80)) * ints as f32 - (scale * half(x, 82)) * mins as f32;
    }
    sum
}
