use llama_model_runtime::math::native_rows::{silu_f32_in_place, softmax_exp_sum_f32_in_place};
struct Reader {
    raw: &'static [u8],
    at: usize,
}
impl Reader {
    fn take(&mut self, n: usize) -> &'static [u8] {
        let s = &self.raw[self.at..self.at + n];
        self.at += n;
        s
    }
    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().unwrap())
    }
    fn u64(&mut self) -> usize {
        u64::from_le_bytes(self.take(8).try_into().unwrap()) as usize
    }
    fn f32(&mut self) -> f32 {
        f32::from_bits(self.u32())
    }
    fn string(&mut self) -> &'static str {
        let n = self.u32() as usize;
        std::str::from_utf8(self.take(n)).unwrap()
    }
}
#[test]
#[cfg(any(
    target_env = "msvc",
    all(target_arch = "x86_64", target_os = "linux", target_env = "gnu")
))]
fn actual_original_graphs_preserve_row_boundaries_scaling_and_platform_policy() {
    #[cfg(target_env = "msvc")]
    let bytes = include_bytes!("fixtures/native-rows/row-math-msvc-reference.bin");
    #[cfg(all(target_arch = "x86_64", target_os = "linux", target_env = "gnu"))]
    let bytes = include_bytes!("fixtures/native-rows/row-math-gnu-reference.bin");
    let mut r = Reader { raw: bytes, at: 0 };
    assert_eq!(r.take(8), b"GGTR0002");
    let count = r.u32();
    let mut compared = 0;
    let mut failures = Vec::new();
    for _ in 0..count {
        let name = r.string();
        let operation = r.string();
        assert_eq!(r.u32(), 0);
        assert_eq!(r.u32(), 0);
        assert_eq!(r.u32(), 1);
        let scale = r.f32();
        assert_eq!(r.u32(), 1);
        assert_eq!(r.u32(), 0);
        let shape: [usize; 4] = std::array::from_fn(|_| r.u64());
        let strides: [usize; 4] = std::array::from_fn(|_| r.u64());
        let length = r.u64();
        let raw = r.take(length);
        assert_eq!(r.u32(), 0);
        let output_shape: [usize; 4] = std::array::from_fn(|_| r.u64());
        assert_eq!(shape, output_shape);
        let length = r.u64();
        let expected = r.take(length);
        let mut output = Vec::new();
        for i3 in 0..shape[3] {
            for i2 in 0..shape[2] {
                for i1 in 0..shape[1] {
                    let start = i3 * strides[3] + i2 * strides[2] + i1 * strides[1];
                    let mut row = (0..shape[0])
                        .map(|i| {
                            let p = start + i * strides[0];
                            f32::from_le_bytes(raw[p..p + 4].try_into().unwrap())
                        })
                        .collect::<Vec<_>>();
                    if operation == "silu" {
                        silu_f32_in_place(&mut row);
                    } else {
                        assert_eq!(operation, "softmax");
                        for value in &mut row {
                            *value *= scale;
                        }
                        let maximum = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let sum = softmax_exp_sum_f32_in_place(&mut row, maximum);
                        let reciprocal = (1.0 / sum) as f32;
                        for value in &mut row {
                            *value *= reciprocal;
                        }
                    }
                    for value in row {
                        output.extend_from_slice(&value.to_le_bytes());
                    }
                }
            }
        }
        compared += output.len() / 4;
        if output != expected {
            let first = output
                .iter()
                .zip(expected)
                .position(|(a, b)| a != b)
                .unwrap()
                / 4
                * 4;
            failures.push(format!(
                "{name}: got {:08x}, expected {:08x}",
                u32::from_le_bytes(output[first..first + 4].try_into().unwrap()),
                u32::from_le_bytes(expected[first..first + 4].try_into().unwrap())
            ));
        }
    }
    assert_eq!(r.at, bytes.len());
    println!(
        "original graph cases={count}, exact F32 output checks={compared}, failures={}",
        failures.len()
    );
    assert!(
        failures.is_empty(),
        "{}\n{}",
        failures.len(),
        failures
            .iter()
            .take(20)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

// These invariants are independent of which CRT supplies the scalar tail.
#[test]
fn native_signed_zero_rows_keep_silu_bits_and_equal_softmax_weights() {
    for n in 1..=9 {
        let mut row: Vec<f32> = (0..n)
            .map(|i| if i % 2 == 0 { -0.0 } else { 0.0 })
            .collect();
        let bits: Vec<_> = row.iter().copied().map(f32::to_bits).collect();
        silu_f32_in_place(&mut row);
        assert_eq!(
            row.iter().copied().map(f32::to_bits).collect::<Vec<_>>(),
            bits
        );
        let sum = softmax_exp_sum_f32_in_place(&mut row, 0.0);
        assert_eq!(sum, n as f64);
        assert!(row.iter().all(|&v| v.to_bits() == 1.0f32.to_bits()));
    }
}

// Verify both corpora on every target. This checks the framing and the
// strided source/packed output contract, not cross-platform numerical parity.
#[test]
fn both_row_captures_cover_their_full_strided_input_and_packed_output() {
    for bytes in [
        include_bytes!("fixtures/native-rows/row-math-msvc-reference.bin").as_slice(),
        include_bytes!("fixtures/native-rows/row-math-gnu-reference.bin").as_slice(),
    ] {
        let mut r = Reader { raw: bytes, at: 0 };
        assert_eq!(r.take(8), b"GGTR0002");
        let mut ops = [false; 2];
        for _ in 0..r.u32() {
            let name = r.string();
            let op = r.string();
            match op {
                "silu" => ops[0] = true,
                "softmax" => ops[1] = true,
                _ => panic!("{name}: unknown row operation {op}"),
            }
            assert_eq!([r.u32(), r.u32(), r.u32()], [0, 0, 1]);
            let scale = r.f32();
            assert!(op != "softmax" || scale.is_finite(), "{name}");
            assert_eq!([r.u32(), r.u32()], [1, 0]);
            let shape: [usize; 4] = std::array::from_fn(|_| r.u64());
            let strides: [usize; 4] = std::array::from_fn(|_| r.u64());
            assert!(!shape.contains(&0), "{name}");
            let end = shape.iter().zip(strides).fold(4usize, |at, (&n, stride)| {
                at.checked_add((n - 1).checked_mul(stride).unwrap())
                    .unwrap()
            });
            let input_bytes = r.u64();
            assert!(input_bytes >= end, "{name}");
            r.take(input_bytes);
            assert_eq!(r.u32(), 0);
            assert_eq!(std::array::from_fn::<_, 4, _>(|_| r.u64()), shape);
            let output_bytes = r.u64();
            let expected = shape
                .into_iter()
                .try_fold(4usize, usize::checked_mul)
                .unwrap();
            assert_eq!(output_bytes, expected, "{name}");
            r.take(output_bytes);
        }
        assert_eq!(ops, [true, true]);
        assert_eq!(r.at, bytes.len());
    }
}
