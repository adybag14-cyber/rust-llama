//! Complete scalar CPU dot receipts, produced by two original builds on
//! both Windows and Linux. See docs/CPU_PROJECTION.md for reproduction.
use llama_quant::{DType, matvec};
const WIDTH: usize = 2048;
const COUNT: usize = 2048;
const TYPES: [DType; 14] = [
    DType::Q2_K,
    DType::Q3_K,
    DType::Q4_K,
    DType::Q5_K,
    DType::Q6_K,
    DType::Q4_0,
    DType::Q4_1,
    DType::Q5_0,
    DType::Q5_1,
    DType::Q8_0,
    DType::F16,
    DType::BF16,
    DType::F32,
    DType::F8_E4M3,
];
const REFERENCE: &[u8; 14 * COUNT * 4] =
    include_bytes!("../../../fixtures/inference/projection/rows.bin");

fn inputs(t: DType, rows: usize) -> (Vec<u8>, Vec<f32>) {
    let mut seed = 0xf0ad_1234_u32 ^ t.id();
    let mut random = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as u8
    };
    let input = (0..WIDTH)
        .map(|_| (f32::from(random()) - 128.) / 128.)
        .collect();
    let stride = t.row_bytes(WIDTH).unwrap();
    let mut bytes = vec![0; rows * stride];
    for (r, row) in bytes.chunks_exact_mut(stride).enumerate() {
        for v in &mut *row {
            *v = random();
        }
        if r < 4 {
            row.fill([0, 255, 128, 127][r]);
        }
        for block in row.chunks_exact_mut(t.type_size()) {
            if t == DType::F8_E4M3 {
                if (block[0] & 127) == 127 {
                    block[0] -= 1;
                }
                continue;
            }
            let k = match t {
                DType::Q3_K => 108,
                DType::Q2_K => 80,
                DType::Q6_K => 208,
                DType::F32 => 2,
                _ => 0,
            };
            let hi = if matches!(t, DType::BF16 | DType::F32) {
                0x3c
            } else {
                0x1c
            };
            block[k + 1] = hi | (block[k + 1] & 128);
            if matches!(
                t,
                DType::Q4_1 | DType::Q5_1 | DType::Q2_K | DType::Q4_K | DType::Q5_K
            ) {
                block[k + 3] = 0x1f | (block[k + 3] & 128);
            }
        }
    }
    (bytes, input)
}

fn compare(rows: usize, timed_runs: usize) {
    for (index, t) in TYPES.into_iter().enumerate() {
        let (weights, input) = inputs(t, rows);
        let mut times = Vec::new();
        for n in 0..=timed_runs {
            let start = std::time::Instant::now();
            let outputs = matvec(t, &weights, rows, WIDTH, &input).unwrap();
            if n != 0 {
                times.push(start.elapsed());
            }
            assert_eq!(outputs.len(), rows);
            for (i, value) in outputs.iter().enumerate() {
                let offset = 4 * (index * COUNT + i);
                assert!(value.is_finite(), "{t:?} row {i}");
                assert_eq!(
                    value.to_le_bytes(),
                    REFERENCE[offset..offset + 4],
                    "{t:?} row {i}"
                );
            }
        }
        if !times.is_empty() {
            times.sort_unstable();
            eprintln!("{t:?} {rows}x{WIDTH} median {:?}", times[times.len() / 2]);
        }
    }
}

#[test]
fn long_rows_match_frozen_and_updated_cpu() {
    compare(if cfg!(debug_assertions) { 64 } else { COUNT }, 0);
}

#[test]
#[ignore = "optional single-thread CPU timing; use --release --ignored --nocapture"]
fn timed_projections() {
    compare(COUNT, 13);
}
