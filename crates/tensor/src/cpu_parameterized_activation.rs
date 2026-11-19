//! Scalar arithmetic for the frozen parameterized activation kernels.
//! Parameters already prepared by the public XIELU constructor are distinct
//! from the unconstrained parameters accepted by the high-level Rust DAG.
//! This preserves the source operation order without contraction into an FMA.

/// The constructor uses log(1 + exp(x)), including the F32 addition rounding.
/// The ordinary SOFTPLUS activation uses log1p(exp(x)) and is not interchangeable.
pub fn xielu_constructor_parameters(alpha_n: f32, alpha_p: f32, beta: f32, eps: f32) -> [f32; 4] {
    fn softplus(value: f32) -> f32 {
        if value > 20.0 {
            value
        } else {
            (1.0_f32 + value.exp()).ln()
        }
    }
    [beta + softplus(alpha_n), softplus(alpha_p), beta, eps]
}

/// Both comparisons are required: a NaN input selects zero in both branches.
/// Nonfinite slopes remain ordinary source arithmetic, including infinity*zero.
pub fn leaky_relu_scalar(value: f32, negative_slope: f32) -> f32 {
    let positive = if value > 0.0 { value } else { 0.0 };
    let negative = if value < 0.0 { value } else { 0.0 };
    positive + negative_slope * negative
}

/// Execute parameters copied literally from words 1..=4 of a GGML XIELU node.
/// No second softplus transformation or finite-parameter restriction is applied.
pub fn xielu_prepared_scalar(value: f32, parameters: [f32; 4]) -> f32 {
    let [alpha_n, alpha_p, beta, eps] = parameters;
    if value > 0.0 {
        alpha_p * value * value + beta * value
    } else {
        (value.min(eps).exp_m1() - value) * alpha_n + beta * value
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constructor_keeps_literal_tail_and_uses_strict_threshold() {
        let beta = -0.0_f32;
        let eps = f32::from_bits(0x7fc1_2345);
        let parameters = xielu_constructor_parameters(21.0, 32.0, beta, eps);
        assert_eq!(
            parameters.map(f32::to_bits),
            [
                21.0_f32.to_bits(),
                32.0_f32.to_bits(),
                0x8000_0000,
                0x7fc1_2345
            ]
        );
        // At a sufficiently negative input, 1+exp rounds to exactly1 before log.
        assert_eq!(
            xielu_constructor_parameters(-32.0, -32.0, 0.0, 0.0)[0].to_bits(),
            0
        );
        assert!(llama_quant::cpu_math::softplus_f32(-32.0) > 0.0);
    }

    #[test]
    fn leaky_branch_semantics_include_nan_and_signed_zero() {
        let inputs = [-4.0, -0.0, 0.0, 4.0, f32::NAN];
        assert_eq!(
            inputs.map(|x| leaky_relu_scalar(x, 0.25).to_bits()),
            [(-1.0_f32).to_bits(), 0, 0, 4.0_f32.to_bits(), 0]
        );
        assert!(leaky_relu_scalar(4.0, f32::INFINITY).is_nan());
        assert!(leaky_relu_scalar(-4.0, f32::NAN).is_nan());
    }

    #[test]
    fn prepared_xielu_does_not_transform_alphas_twice() {
        let parameters = [0.0, 2.0, 0.0, 0.0];
        for (input, expected) in [(0.5, 0.5), (1.0, 2.0), (2.0, 8.0), (4.0, 32.0)] {
            assert_eq!(xielu_prepared_scalar(input, parameters), expected);
        }
        assert_eq!(xielu_prepared_scalar(-2.0, parameters), 0.0);
    }
}
