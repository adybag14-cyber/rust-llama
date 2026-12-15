// Included only in the private OLMo unit-test module on measured scalar hosts.
// Inputs and expected outputs are read directly from the preserved original
// caller records. The same files are SHA-pinned by the inference corpus test and
// the repository fixture catalogue. No alternate normalization kernel is used.
fn norm_reference_word(bytes: &[u8], position: &mut usize) -> u32 {
    let end = position.checked_add(4).unwrap();
    let value = u32::from_le_bytes(bytes[*position..end].try_into().unwrap());
    *position = end;
    value
}

#[test]
fn frozen_original_unweighted_normalization_rows_match_bits() {
    const CASES: &[&str] = &[
        "f32-gqa",
        "f32-mha",
        "fused-no-bias",
        "fused-own-bias",
        "fused-separate-complete",
        "fused-separate-partial",
        "separate-biases",
        "clamp-positive",
        "clamp-after-fused-bias",
        "clamp-after-separate-bias",
        "clamp-zero",
        "clamp-negative",
        "untied-output",
        "f16-all-matrices",
        "bf16-all-matrices",
        "q4-0-all-matrices",
        "q8-0-all-matrices",
        "uniform-arrays",
        "head-defaults",
        "epsilon-large",
        "rope-base-seven",
        "ignored-f16-partial-bias",
        "norm-tail-width-six",
    ];
    let profile = if cfg!(target_env = "msvc") {
        "msvc"
    } else {
        "gnu"
    };
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/inference/olmo")
        .join(profile);
    assert_eq!(CASES.len(), 23);
    let mut rows = 0;
    let mut words = 0;
    for &name in CASES {
        let path = root.join(format!("{name}.reference.bin"));
        let bytes =
            std::fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        let tail = name == "norm-tail-width-six";
        assert_eq!(bytes.len(), if tail { 33_284 } else { 34_324 }, "{name}");
        assert_eq!(&bytes[..8], b"OLMOOR1\0", "{name}");
        let mut position = 8;
        let width = norm_reference_word(&bytes, &mut position) as usize;
        let vocabulary = norm_reference_word(&bytes, &mut position);
        let layers = norm_reference_word(&bytes, &mut position);
        let heads = norm_reference_word(&bytes, &mut position);
        let kv_heads = norm_reference_word(&bytes, &mut position);
        let ff = norm_reference_word(&bytes, &mut position);
        let expected_heads = if tail {
            3
        } else if name == "f32-mha" {
            4
        } else {
            2
        };
        let expected_kv = if name == "f32-mha" {
            4
        } else if name == "head-defaults" {
            2
        } else {
            1
        };
        assert_eq!(
            (width, vocabulary, layers, heads, kv_heads, ff),
            (
                if tail { 6 } else { 32 },
                512,
                2,
                expected_heads,
                expected_kv,
                if tail { 10 } else { 32 }
            ),
            "{name}"
        );
        assert_eq!(norm_reference_word(&bytes, &mut position), 5);
        for variant in 0..5 {
            assert_eq!(norm_reference_word(&bytes, &mut position), variant);
            let epsilon = f32::from_bits(norm_reference_word(&bytes, &mut position));
            let expected_epsilon = if name == "epsilon-large" {
                0.125_f32
            } else {
                1e-5_f32
            };
            assert_eq!(epsilon.to_bits(), expected_epsilon.to_bits());
            let input: Vec<_> = (0..width)
                .map(|_| f32::from_bits(norm_reference_word(&bytes, &mut position)))
                .collect();
            let expected: Vec<_> = (0..width)
                .map(|_| norm_reference_word(&bytes, &mut position))
                .collect();
            assert!(input.iter().all(|value| value.is_finite()));
            assert!(
                expected
                    .iter()
                    .all(|&word| f32::from_bits(word).is_finite())
            );
            let actual = crate::math::layer_norm_bare(&input, epsilon).unwrap();
            assert_eq!(
                actual.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                expected,
                "{name} {profile} variant {variant}"
            );
            rows += 1;
            words += width;
        }
        // The ordinary inference test validates both remaining cache schedules,
        // their complete EOF and the SHA-256 of this same original capture.
        assert_eq!(norm_reference_word(&bytes, &mut position), 2);
    }
    assert_eq!(rows, 115);
    assert_eq!(words, 3550);
}
