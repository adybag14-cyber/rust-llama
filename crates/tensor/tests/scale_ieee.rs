//! Frozen ggml.c stores SCALE words without a finite-parameter restriction;
//! ops.cpp omits bias addition for both signs of zero. These are source-derived
//! contract checks; the RPC wire corpus captures independent native raw bytes.
use llama_tensor::{Graph, Op, Tensor};

fn scale(values: &[f32], factor: f32, bias: f32) -> Vec<f32> {
    let mut graph = Graph::new();
    let input = graph.input(Tensor::from_f32([values.len(), 1, 1, 1], values).unwrap());
    let output = graph
        .op(
            Op::Scale {
                scale: factor,
                bias,
            },
            &[input],
        )
        .unwrap();
    graph.evaluate(output).unwrap().to_f32().unwrap()
}

#[test]
fn zero_bias_skips_addition_for_both_zero_signs() {
    let values = [-3., -0., 0., 3.];
    for bias in [0., -0.] {
        assert_eq!(
            scale(&values, 0., bias)
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
            [0x8000_0000, 0x8000_0000, 0, 0]
        );
        assert_eq!(
            scale(&values, -0., bias)
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
            [0, 0, 0x8000_0000, 0x8000_0000]
        );
    }
}

#[test]
fn infinite_and_nan_parameter_words_reach_ieee_arithmetic() {
    let input = [-2., -0., 0., 2.];
    for (factor, bias) in [
        (f32::INFINITY, 0.),
        (f32::NEG_INFINITY, -0.),
        (1., f32::INFINITY),
        (1., f32::NEG_INFINITY),
        (f32::from_bits(0x7fc1_2345), 0.),
        (1., f32::from_bits(0x7fc1_2345)),
    ] {
        let output = scale(&input, factor, bias);
        for (actual, x) in output.into_iter().zip(input) {
            let expected = if bias == 0.0 {
                x * factor
            } else {
                x * factor + bias
            };
            if expected.is_nan() {
                assert!(actual.is_nan());
            } else {
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }
    }
}
