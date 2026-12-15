// Actual shared RMS helper replay against preserved original rows. These files
// are independently SHA-pinned by the fixture catalogue and inference replay.
fn norm_reference_word(bytes: &[u8], position: &mut usize) -> u32 {
    let end = position.checked_add(4).unwrap();
    let value = u32::from_le_bytes(bytes[*position..end].try_into().unwrap());
    *position = end;
    value
}

#[test]
fn frozen_original_learned_rms_rows_match_actual_helper_bits() {
    // name, width, layers, heads, KV heads, FFN width, epsilon; metadata only.
    const CASES: &[(&str, usize, usize, usize, usize, usize, f32)] = &[
        ("f32-gqa", 32, 2, 2, 1, 32, 1e-05_f32),
        ("f32-mha", 32, 2, 4, 4, 32, 1e-05_f32),
        ("fused-no-bias", 32, 2, 2, 1, 32, 1e-05_f32),
        ("fused-own-bias", 32, 2, 2, 1, 32, 1e-05_f32),
        ("fused-separate-complete", 32, 2, 2, 1, 32, 1e-05_f32),
        ("fused-separate-partial", 32, 2, 2, 1, 32, 1e-05_f32),
        ("separate-biases", 32, 2, 2, 1, 32, 1e-05_f32),
        ("f16-all-matrices", 32, 2, 2, 1, 32, 1e-05_f32),
        ("bf16-all-matrices", 32, 2, 2, 1, 32, 1e-05_f32),
        ("q4-0-all-matrices", 32, 2, 2, 1, 32, 1e-05_f32),
        ("q8-0-all-matrices", 32, 2, 2, 1, 32, 1e-05_f32),
        ("uniform-arrays", 32, 2, 2, 1, 32, 1e-05_f32),
        ("head-defaults", 32, 2, 2, 2, 32, 1e-05_f32),
        ("epsilon-large", 32, 2, 2, 1, 32, 0.125_f32),
        ("rope-base-seven", 32, 2, 2, 1, 32, 1e-05_f32),
        ("ignored-f16-partial-bias", 32, 2, 2, 1, 32, 1e-05_f32),
        ("norm-tail-width-six", 6, 2, 3, 1, 10, 1e-05_f32),
        ("ignored-clamp", 32, 2, 2, 1, 32, 1e-05_f32),
        ("rope-linear-two", 32, 2, 2, 1, 32, 1e-05_f32),
        ("rope-legacy-three", 32, 2, 2, 1, 32, 1e-05_f32),
        ("rope-none-ignores-factor", 32, 2, 2, 1, 32, 1e-05_f32),
        ("rope-yarn-two", 32, 2, 2, 1, 32, 1e-05_f32),
        ("rope-longrope-two", 32, 2, 2, 1, 32, 1e-05_f32),
        ("rope-attention-gain", 32, 2, 2, 1, 32, 1e-05_f32),
        ("rope-zero-factor", 32, 2, 2, 1, 32, 1e-05_f32),
        ("swa-default-four", 32, 4, 2, 1, 32, 1e-05_f32),
        ("swa-one-mixed", 32, 2, 2, 1, 32, 1e-05_f32),
        ("swa-five-all", 32, 2, 2, 1, 32, 1e-05_f32),
        ("swa-u32-array", 32, 2, 2, 1, 32, 1e-05_f32),
        ("swa-i32-array", 32, 2, 2, 1, 32, 1e-05_f32),
        ("swa-bool-array", 32, 2, 2, 1, 32, 1e-05_f32),
        ("swa-short-array", 32, 2, 2, 1, 32, 1e-05_f32),
        ("swa-array-extra-tail", 32, 2, 2, 1, 32, 1e-05_f32),
        ("swa-ignored-base", 32, 2, 2, 1, 32, 1e-05_f32),
        ("swa-linear-mixed", 32, 2, 2, 1, 32, 1e-05_f32),
        ("swa-yarn-mixed", 32, 2, 2, 1, 32, 1e-05_f32),
        ("swa-none-mixed", 32, 2, 2, 1, 32, 1e-05_f32),
        ("disabled-swa-ignores-pattern", 32, 2, 2, 1, 32, 1e-05_f32),
        ("rope-new-factor-precedence", 32, 2, 2, 1, 32, 1e-05_f32),
        ("swa-negative-linear", 32, 2, 2, 1, 32, 1e-05_f32),
    ];
    let profile = if cfg!(target_env = "msvc") {
        "msvc"
    } else {
        "gnu"
    };
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/inference/olmo2")
        .join(profile);
    let mut rows = 0;
    let mut words = 0;
    assert_eq!(CASES.len(), 40);
    for &(name, width, layers, heads, kv_heads, ff, expected_epsilon) in CASES {
        let path = root.join(format!("{name}.reference.bin"));
        let bytes =
            std::fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        let kv_width = width / heads * kv_heads;
        assert_eq!(bytes.len(), 33064 + 12 * (4 * width + kv_width), "{name}");
        assert_eq!(&bytes[..8], b"OLM2OR1\0", "{name}");
        let mut position = 8;
        for expected in [width, 512, layers, heads, kv_heads, ff] {
            assert_eq!(
                norm_reference_word(&bytes, &mut position) as usize,
                expected,
                "{name}"
            );
        }
        assert_eq!(norm_reference_word(&bytes, &mut position), 5);
        for role in 0..5 {
            assert_eq!(norm_reference_word(&bytes, &mut position), role);
            let row_width = if role == 1 { kv_width } else { width };
            assert_eq!(
                norm_reference_word(&bytes, &mut position) as usize,
                row_width
            );
            let epsilon = f32::from_bits(norm_reference_word(&bytes, &mut position));
            assert_eq!(epsilon.to_bits(), expected_epsilon.to_bits());
            let input: Vec<_> = (0..row_width)
                .map(|_| f32::from_bits(norm_reference_word(&bytes, &mut position)))
                .collect();
            let weight: Vec<_> = (0..row_width)
                .map(|_| f32::from_bits(norm_reference_word(&bytes, &mut position)))
                .collect();
            let expected: Vec<_> = (0..row_width)
                .map(|_| norm_reference_word(&bytes, &mut position))
                .collect();
            assert!(input.iter().chain(&weight).all(|value| value.is_finite()));
            assert!(
                expected
                    .iter()
                    .all(|&word| f32::from_bits(word).is_finite())
            );
            let actual = crate::math::rms_norm(&input, &weight, epsilon).unwrap();
            assert_eq!(
                actual.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
                expected,
                "{name} {profile} role {role}"
            );
            rows += 1;
            words += row_width;
        }
        assert_eq!(norm_reference_word(&bytes, &mut position), 2);
        // The inference replay validates both complete remaining schedules and
        // EOF, and SHA-pins this same capture together with its original model.
    }
    assert_eq!(rows, 200);
    assert_eq!(words, 5674);
}
