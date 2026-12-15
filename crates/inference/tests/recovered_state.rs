//! State, inactive-input and adapter controls adapted from draft #1's
//! serial/tests.rs. All paths now start with real pinned GGUF inputs.
use llama_inference::{LoadOptions, Model};
use llama_model_runtime::{
    AdapterSet, BatchToken, Context, ContextOptions, Error, Input, Lora, Matrix, Model as Runtime,
    OutputSelection,
};
use std::{fs, path::Path, sync::Arc};

fn bytes(name: &str) -> Vec<u8> {
    fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../fixtures/inference/serial/models")
            .join(format!("{name}.gguf")),
    )
    .unwrap()
}
fn load(bytes: Vec<u8>) -> Arc<Runtime> {
    let set = llama_gguf::GgufSet::from_bytes(bytes, Default::default()).unwrap();
    Model::load_from_gguf(
        set,
        &LoadOptions {
            context_length: 64,
            max_decoded_weight_bytes: 64 * 1024 * 1024,
        },
    )
    .unwrap()
    .runtime_model()
    .unwrap()
}
fn context(model: Arc<Runtime>) -> Context {
    Context::new(
        model,
        ContextOptions {
            maximum_sequences: 3,
            maximum_batch_tokens: 8,
            microbatch_tokens: 4,
            max_state_bytes: 16 * 1024 * 1024,
        },
    )
    .unwrap()
}
fn field(bytes: &[u8], key: &str, kind: u32) -> usize {
    let set = llama_gguf::GgufSet::from_bytes(bytes.to_vec(), Default::default()).unwrap();
    let item = set.tensor(key).unwrap();
    assert_eq!(item.dtype.id(), kind);
    usize::try_from(set.shard_info(0).unwrap().data_offset + item.offset).unwrap()
}

#[test]
fn incomplete_fused_biases_are_owned_but_not_applied() {
    let mut data = bytes("xverse-fused-ignored-partial-f16");
    let offset = field(&data, "blk.0.attn_q.bias", 1);
    let original = load(data.clone());
    // Replace one F16 word with a different finite value, keeping the
    // checkpoint geometry, metadata and all active projection bytes fixed.
    let half = if data[offset..offset + 2] == 0x3c00u16.to_le_bytes() {
        0xb800u16
    } else {
        0x3c00u16
    };
    data[offset..offset + 2].copy_from_slice(&half.to_le_bytes());
    let changed = load(data);
    assert_ne!(original.fingerprint(), changed.fingerprint());
    let mut a = context(original);
    let mut b = context(changed);
    let rows = [
        BatchToken::token(0, 0, 1),
        BatchToken::token(0, 1, 7),
        BatchToken::token(0, 2, 2),
    ];
    assert_eq!(
        a.decode_batch(&rows).unwrap(),
        b.decode_batch(&rows).unwrap()
    );
    let before = b.save_state().unwrap();
    assert!(matches!(
        b.restore_checkpoint(&a.checkpoint().unwrap()),
        Err(Error::InvalidState(_))
    ));
    assert!(matches!(
        b.restore_state(&a.save_state().unwrap()),
        Err(Error::InvalidState(_))
    ));
    assert_eq!(b.save_state().unwrap(), before);
}

#[test]
fn serial_fork_truncation_and_byte_budget_are_transactional() {
    for family in [
        "xverse",
        "internlm2",
        "exaone",
        "smollm3",
        "granite",
        "minicpm",
        "arcee",
        "orion",
        "codeshell",
    ] {
        let mut data = bytes(&format!("{family}-f32-split-gqa"));
        let model = load(data.clone());
        let mut tested = context(model.clone());
        tested
            .decode_batch(&[BatchToken::token(0, 0, 0), BatchToken::token(0, 1, 1)])
            .unwrap();
        let original = tested.save_state().unwrap();
        let checkpoint = tested.checkpoint().unwrap();
        tested.fork_sequence(0, 7).unwrap();
        let rows = tested
            .decode_batch(&[BatchToken::token(0, 2, 2), BatchToken::token(7, 2, 2)])
            .unwrap();
        assert_eq!(rows[0].logits, rows[1].logits);
        assert_eq!(rows[0].embedding, rows[1].embedding);
        tested.restore_checkpoint(&checkpoint).unwrap();
        assert_eq!(tested.save_state().unwrap(), original);
        assert_eq!(
            tested.decode_batch(&[BatchToken::token(0, 2, 2)]).unwrap()[0].logits,
            rows[0].logits
        );
        tested.truncate_sequence(0, 2).unwrap();
        assert_eq!(tested.save_state().unwrap(), original);
        let offset = field(&data, "output_norm.weight", 0);
        // A one-bit edit to a finite normalisation weight changes the
        // runtime identity even though lengths and vocabulary still fit.
        data[offset] ^= 1;
        let mut other = context(load(data));
        assert!(matches!(
            other.restore_state(&original),
            Err(Error::InvalidState(_))
        ));
        assert!(matches!(
            other.restore_checkpoint(&checkpoint),
            Err(Error::InvalidState(_))
        ));
        assert_eq!(other.sequence_count(), 0);
        let mut tiny = Context::new(
            model,
            ContextOptions {
                max_state_bytes: 1,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(matches!(
            tiny.decode_batch(&[BatchToken::token(0, 0, 0)]),
            Err(Error::InvalidState(_))
        ));
        assert_eq!(tiny.sequence_count(), 0);
        assert_eq!(tiny.reserved_state_bytes(), 0);
    }
}

#[test]
fn cancellation_across_a_skipped_rotary_layer_keeps_both_sequences_atomic() {
    let model = load(bytes("smollm3-f32-split-gqa"));
    assert_eq!(model.layer_count(), 5);
    let mut seed = context(model.clone());
    seed.decode_batch(&[BatchToken::token(0, 0, 0)]).unwrap();
    let original = seed.save_state().unwrap();
    let mut cancelled = 0;
    let mut completed = false;
    for stop_at in 1..64 {
        let mut tested = context(model.clone());
        tested.restore_state(&original).unwrap();
        let reserved = tested.reserved_state_bytes();
        let mut calls = 0;
        let result = tested.decode_batch_with_cancel(
            &[BatchToken::token(0, 1, 1), BatchToken::token(7, 0, 2)],
            || {
                calls += 1;
                calls == stop_at
            },
        );
        match result {
            Err(Error::Cancelled) => {
                cancelled += 1;
                assert_eq!(tested.save_state().unwrap(), original);
                assert_eq!(tested.reserved_state_bytes(), reserved);
                assert_eq!(tested.next_position(7), None);
            }
            Ok(outputs) => {
                assert_eq!(outputs.len(), 2);
                completed = true;
                break;
            }
            other => panic!("unexpected serial cancellation result {other:?}"),
        }
    }
    assert!(
        completed && cancelled >= 12,
        "{cancelled} cancellation sites, completed={completed}"
    );
}

#[test]
fn embedding_lora_is_applied_before_scaling_for_granite_and_minicpm() {
    for name in ["granite-nonunit-scales", "minicpm-nonunit-scales-biases"] {
        let model = load(bytes(name));
        let raw = model
            .weight("token_embd.weight")
            .unwrap()
            .read_row(2)
            .unwrap();
        let token = BatchToken::token(0, 0, 2);
        let baseline = context(model.clone())
            .decode_batch(std::slice::from_ref(&token))
            .unwrap();
        for output in [
            OutputSelection::None,
            OutputSelection::Logits,
            OutputSelection::Embedding,
            OutputSelection::Both,
        ] {
            let actual = context(model.clone())
                .decode_batch(&[BatchToken {
                    input: Input::Embedding(raw.clone()),
                    output,
                    ..token.clone()
                }])
                .unwrap();
            if output == OutputSelection::None {
                assert!(actual.is_empty());
                continue;
            }
            let logits = matches!(output, OutputSelection::Logits | OutputSelection::Both);
            let embedding = matches!(output, OutputSelection::Embedding | OutputSelection::Both);
            assert_eq!(
                actual[0].logits,
                logits.then(|| baseline[0].logits.clone().unwrap())
            );
            assert_eq!(
                actual[0].embedding,
                embedding.then(|| baseline[0].embedding.clone().unwrap())
            );
        }
        // Rank-one analytic control: a[token]=1/4, b alternating +/-1/2,
        // scale=1/2, alpha=1. The exact unscaled correction is +/-1/16.
        let mut a = vec![0.0; model.vocabulary()];
        a[2] = 0.25;
        let mut b = Vec::new();
        let mut adjusted = raw;
        for (i, x) in adjusted.iter_mut().enumerate() {
            let direction = if i % 2 == 0 { 1.0 } else { -1.0 };
            b.push(direction * 0.5);
            *x += direction * 0.0625;
        }
        let expected = context(model.clone())
            .decode_batch(&[BatchToken {
                input: Input::Embedding(adjusted),
                ..token.clone()
            }])
            .unwrap();
        assert_ne!(expected[0].logits, baseline[0].logits);
        let adapters = AdapterSet {
            lora: vec![Lora {
                target: "token_embd.weight".into(),
                a: Matrix::new(model.vocabulary(), 1, a).unwrap(),
                b: Matrix::new(model.width(), 1, b).unwrap(),
                alpha: 1.0,
                scale: 0.5,
            }],
            ..Default::default()
        };
        let mut actual = context(model);
        actual.replace_adapters_and_reset(adapters).unwrap();
        assert_eq!(actual.decode_batch(&[token]).unwrap(), expected);
    }
}
