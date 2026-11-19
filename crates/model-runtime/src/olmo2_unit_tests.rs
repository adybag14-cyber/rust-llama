use super::*;

fn model() -> Olmo2Model {
    let config = Olmo2Config {
        vocabulary: 2,
        width: 8,
        feed_forward: 8,
        heads: 2,
        kv_heads: 1,
        max_context: 16,
        norm_epsilon: 0.875,
        rope: PhiRope {
            dimensions: 4,
            base: 7.0,
            frequency_scale: 0.5,
            attention_factor: 0.75,
            original_context: 16,
            yarn: true,
            factors: None,
        },
        sliding_window: 3,
        sliding_layers: vec![true, false],
    };
    let layer = || Olmo2Layer {
        qkv: Olmo2Qkv::Separate {
            query: Matrix::zeros(8, 8).unwrap(),
            key: Matrix::zeros(4, 8).unwrap(),
            value: Matrix::zeros(4, 8).unwrap(),
            query_bias: Some(vec![3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            key_bias: Some(vec![-3.0, 4.0, 0.0, 0.0]),
            value_bias: Some(vec![1.0, -2.0, 3.0, -4.0]),
        },
        query_norm: vec![1.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        key_norm: vec![1.0, 2.0, 1.0, 1.0],
        attention_output: Matrix::zeros(8, 8).unwrap(),
        post_attention_norm: vec![1.0; 8],
        gate: Matrix::zeros(8, 8).unwrap(),
        up: Matrix::zeros(8, 8).unwrap(),
        down: Matrix::zeros(8, 8).unwrap(),
        post_feed_forward_norm: vec![1.0; 8],
    };
    Olmo2Model::new(
        config,
        Olmo2Weights {
            token_embedding: Matrix::zeros(2, 8).unwrap(),
            layers: vec![layer(), layer()],
            output_norm: vec![1.0; 8],
            output: Matrix::zeros(2, 8).unwrap(),
        },
    )
    .unwrap()
}

#[test]
fn whole_qk_rows_are_normalized_before_neox_heads_and_layer_overrides() {
    let model = model();
    let projected = model
        .project_layer(0, &[0.0; 8], 0, &AdapterSet::default())
        .unwrap();
    // The entire eight-wide query has mean-square25/8; plus7/8 gives scale1/2.
    // Normalizing each four-wide head independently would not produce this row.
    let query = vec![1.5, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let scale = 7.125_f32.sqrt().recip();
    let key = vec![-3.0 * scale, 4.0 * scale * 2.0, 0.0, 0.0];
    assert_eq!(projected.query, query);
    assert_eq!(projected.key, key);
    assert_eq!(projected.value, [1.0, -2.0, 3.0, -4.0]);
    let mut sliding_query = query.clone();
    let mut sliding_key = key.clone();
    let sliding_rope = PhiRope {
        dimensions: 4,
        base: 7.0,
        frequency_scale: 1.0,
        attention_factor: 1.0,
        original_context: 16,
        yarn: false,
        factors: None,
    };
    sliding_rope.apply(&mut sliding_query, 4, 3).unwrap();
    sliding_rope.apply(&mut sliding_key, 4, 3).unwrap();
    let sliding = model
        .project_layer(0, &[0.0; 8], 3, &AdapterSet::default())
        .unwrap();
    assert_eq!(sliding.query, sliding_query);
    assert_eq!(sliding.key, sliding_key);
    let mut full_query = query;
    let mut full_key = key;
    model.config().rope.apply(&mut full_query, 4, 3).unwrap();
    model.config().rope.apply(&mut full_key, 4, 3).unwrap();
    let full = model
        .project_layer(1, &[0.0; 8], 3, &AdapterSet::default())
        .unwrap();
    assert_eq!(full.query, full_query);
    assert_eq!(full.key, full_key);
    assert_ne!(full.query, sliding.query);
    assert_eq!(full.value, sliding.value);
}

#[test]
fn window_mask_keeps_absolute_columns_and_preserves_full_cache() {
    let model = model();
    let kv = KvLayer {
        keys: (0..36)
            .map(|i| ((i * 13 % 17) as f32 - 8.0) / 8.0)
            .collect(),
        values: (0..36)
            .map(|i| ((i * 11 % 19) as f32 - 9.0) / 4.0)
            .collect(),
    };
    let before = (kv.keys.clone(), kv.values.clone());
    let query = [0.25, -0.5, 0.75, 1.0, -0.25, 0.5, -0.75, -1.0];
    let actual = model.attention(0, 8, &query, &kv, 4, 0.5).unwrap();
    let expected = math::attention_with_layout(
        &query,
        &kv.keys[24..],
        &kv.values[24..],
        2,
        1,
        4,
        0.5,
        math::AttentionLayout {
            row_len: 256,
            columns: Some(&[6, 7, 8]),
        },
    )
    .unwrap();
    assert_eq!(actual, expected);
    let full = model.attention(1, 8, &query, &kv, 4, 0.5).unwrap();
    assert_eq!(
        full,
        math::attention(&query, &kv.keys, &kv.values, 2, 1, 4, 0.5).unwrap()
    );
    assert_ne!(actual, full);
    assert_eq!((kv.keys, kv.values), before);
}

#[test]
fn invalid_cache_shape_rejects_before_any_layer_publication() {
    let model = model();
    let mut cache = vec![
        KvLayer {
            keys: vec![],
            values: vec![],
        },
        KvLayer {
            keys: vec![],
            values: vec![],
        },
    ];
    assert!(matches!(
        model.step(
            vec![0.0; 8],
            1,
            &mut cache,
            &AdapterSet::default(),
            &mut || false
        ),
        Err(Error::InvalidState(_))
    ));
    assert!(
        cache
            .iter()
            .all(|layer| layer.keys.is_empty() && layer.values.is_empty())
    );
}

#[cfg(all(
    target_arch = "x86_64",
    any(
        all(target_os = "windows", target_env = "msvc"),
        all(target_os = "linux", target_env = "gnu"),
    )
))]
include!("olmo2_normalization_tests.rs");
