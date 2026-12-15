//! Streaming XXH64 with the frozen algorithm's unsigned wrapping arithmetic.
//! Constants and round structure follow the public XXH64 algorithm.

const P1: u64 = 11400714785074694791;
const P2: u64 = 14029467366897019727;
const P3: u64 = 1609587929392839161;
const P4: u64 = 9650029242287828579;
const P5: u64 = 2870177450012600261;

fn round(accumulator: u64, lane: u64) -> u64 {
    accumulator
        .wrapping_add(lane.wrapping_mul(P2))
        .rotate_left(31)
        .wrapping_mul(P1)
}
fn merge(accumulator: u64, lane: u64) -> u64 {
    (accumulator ^ round(0, lane))
        .wrapping_mul(P1)
        .wrapping_add(P4)
}

#[derive(Clone)]
pub struct Xxh64 {
    seed: u64,
    state: [u64; 4],
    block: [u8; 32],
    used: usize,
    bytes: u64,
}
impl Default for Xxh64 {
    fn default() -> Self {
        Self::new(0)
    }
}
impl Xxh64 {
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            state: [
                seed.wrapping_add(P1).wrapping_add(P2),
                seed.wrapping_add(P2),
                seed,
                seed.wrapping_sub(P1),
            ],
            block: [0; 32],
            used: 0,
            bytes: 0,
        }
    }
    fn compress(&mut self, block: &[u8; 32]) {
        for (state, bytes) in self.state.iter_mut().zip(block.as_chunks::<8>().0) {
            *state = round(*state, u64::from_le_bytes(*bytes));
        }
    }
    pub fn update(&mut self, mut input: &[u8]) {
        self.bytes = self
            .bytes
            .checked_add(input.len() as u64)
            .expect("XXH64 input length overflow");
        if self.used != 0 {
            let take = (32 - self.used).min(input.len());
            self.block[self.used..self.used + take].copy_from_slice(&input[..take]);
            self.used += take;
            input = &input[take..];
            if self.used < 32 {
                return;
            }
            let block = self.block;
            self.compress(&block);
            self.used = 0;
        }
        while let Some((block, rest)) = input.split_first_chunk::<32>() {
            self.compress(block);
            input = rest;
        }
        self.block[..input.len()].copy_from_slice(input);
        self.used = input.len();
    }
    pub fn finish(self) -> u64 {
        let mut result = if self.bytes >= 32 {
            let [v1, v2, v3, v4] = self.state;
            let mut acc = v1
                .rotate_left(1)
                .wrapping_add(v2.rotate_left(7))
                .wrapping_add(v3.rotate_left(12))
                .wrapping_add(v4.rotate_left(18));
            for value in self.state {
                acc = merge(acc, value);
            }
            acc
        } else {
            self.seed.wrapping_add(P5)
        };
        result = result.wrapping_add(self.bytes);
        let mut rest = &self.block[..self.used];
        while let Some((lane, tail)) = rest.split_first_chunk::<8>() {
            result ^= round(0, u64::from_le_bytes(*lane));
            result = result.rotate_left(27).wrapping_mul(P1).wrapping_add(P4);
            rest = tail;
        }
        if let Some((lane, tail)) = rest.split_first_chunk::<4>() {
            result ^= u64::from(u32::from_le_bytes(*lane)).wrapping_mul(P1);
            result = result.rotate_left(23).wrapping_mul(P2).wrapping_add(P3);
            rest = tail;
        }
        for &byte in rest {
            result ^= u64::from(byte).wrapping_mul(P5);
            result = result.rotate_left(11).wrapping_mul(P1);
        }
        result ^= result >> 33;
        result = result.wrapping_mul(P2);
        result ^= result >> 29;
        result = result.wrapping_mul(P3);
        result ^ (result >> 32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn standard_vectors() {
        for (input, expected) in [
            (b"".as_slice(), 0xef46db3751d8e999),
            (b"a", 0xd24ec4f1a98c6e5b),
            (b"abc", 0x44bc2cf5ad770999),
            (b"123456789", 0x8cb841db40e6ae83),
        ] {
            let mut hash = Xxh64::default();
            hash.update(input);
            assert_eq!(hash.finish(), expected);
        }
    }
}
