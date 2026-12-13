//! Independent pinned scalar checks, including actual local attention.
use llama_gguf::Value;
use llama_inference::{LoadOptions, Model};
use llama_model_runtime::{BatchToken, Context, ContextOptions};
use llama_quant::DType;
#[path = "support/tiny.rs"]
mod tiny;
#[path = "support/tiny_gemma.rs"]
mod tiny_gemma;
use tiny::{IDS, Tensor, Tiny, array, batch};
use tiny_gemma::WIDTH;
const CASES: [&str; 7] = [
    "gemma",
    "gemma-f16",
    "gemma2",
    "gemma2-default",
    "gemma3",
    "gemma3-period",
    "gemma3-full",
];

#[path = "support/native_profile.rs"]
mod native_profile;

fn capture() -> &'static str {
    native_profile::source_profile(
        include_str!("../../../fixtures/inference/gemma/rows-msvc.tsv"),
        include_str!("../../../fixtures/inference/gemma/rows-gnu.tsv"),
    )
}

#[test]
fn independent_gguf_and_per_token_native_rows() {
    tiny::compare(&CASES, Tiny::gemma, capture());
}

#[test]
fn sliding_window_preserves_rewind_checkpoint_fork_and_atomic_cancel() {
    for case in ["gemma2", "gemma3", "gemma3-period"] {
        let model = Tiny::gemma(case).model().runtime_model().unwrap();
        let mut ctx = Context::new(model.clone(), ContextOptions::default()).unwrap();
        let source = batch();
        ctx.decode_batch(&source[..4]).unwrap();
        let saved = ctx.save_state().unwrap();
        let before = ctx.reserved_state_bytes();
        let mut count = 0;
        let cancelled = ctx.decode_batch_with_cancel(&source[4..], || {
            count += 1;
            count == 6
        });
        assert!(matches!(
            cancelled,
            Err(llama_model_runtime::Error::Cancelled)
        ));
        assert_eq!(saved, ctx.save_state().unwrap());
        assert_eq!(before, ctx.reserved_state_bytes());
        let output = ctx.decode_batch(&source[4..]).unwrap();
        let end = ctx.save_state().unwrap();
        ctx.truncate_sequence(0, 4).unwrap();
        assert_eq!(ctx.decode_batch(&source[4..]).unwrap(), output);
        assert_eq!(ctx.save_state().unwrap(), end);
        let mut restored = Context::new(model, ContextOptions::default()).unwrap();
        restored.restore_state(&saved).unwrap();
        restored.fork_sequence(0, 1).unwrap();
        assert_eq!(restored.decode_batch(&source[4..]).unwrap(), output);
        let next = restored
            .decode_batch(&[BatchToken::token(1, 4, IDS[4])])
            .unwrap();
        assert_eq!(next[0].logits, output[0].logits);
        assert_eq!(restored.next_position(0), Some(8));
        assert_eq!(restored.next_position(1), Some(5));
        let mut changed = Tiny::gemma(case);
        let prefix = case.split('-').next().unwrap();
        changed
            .metadata
            .insert(format!("{prefix}.attention.sliding_window"), Value::U32(1));
        let mut other = Context::new(
            changed.model().runtime_model().unwrap(),
            ContextOptions::default(),
        )
        .unwrap();
        assert!(other.restore_state(&saved).is_err());
        assert_eq!(other.sequence_count(), 0);
    }
}

#[test]
fn token_vs_raw_input_scaling_follows_variant() {
    use llama_model_runtime::Input;
    for case in CASES {
        let model = Tiny::gemma(case).model().runtime_model().unwrap();
        let mut input = model
            .weight("token_embd.weight")
            .unwrap()
            .row(4)
            .unwrap()
            .to_vec();
        // Only Gemma 3 exempts raw embeddings from the graph's sqrt(width).
        if case.starts_with("gemma3") {
            for x in &mut input {
                *x *= (WIDTH as f32).sqrt();
            }
        }
        let mut ctx = Context::new(model, ContextOptions::default()).unwrap();
        let token = BatchToken::token(0, 0, 4);
        let raw = BatchToken {
            sequence: 1,
            input: Input::Embedding(input),
            ..token.clone()
        };
        let out = ctx.decode_batch(&[token, raw]).unwrap();
        assert_eq!(out[0].logits, out[1].logits);
        assert_eq!(out[0].embedding, out[1].embedding);
    }
}

#[test]
fn reject_invalid_metadata_shapes_active_dtypes_and_unconsumed_tensors() {
    for (case, key, value) in [
        ("gemma", "attention.sliding_window", Value::U32(4)),
        ("gemma2", "attention.sliding_window", Value::U32(0)),
        ("gemma2", "attention.sliding_window", Value::U32(u32::MAX)),
        ("gemma2", "attn_logit_softcapping", Value::F32(-0.1)),
        ("gemma2", "final_logit_softcapping", Value::F32(0.0)),
        (
            "gemma3",
            "attention.sliding_window_pattern",
            array(7, [Value::Bool(true)].into_iter()),
        ),
        ("gemma3", "attention.sliding_window_pattern", Value::I32(2)),
        ("gemma3", "rope.freq_base_swa", Value::F32(0.0)),
        ("gemma3", "attention.head_count_kv", Value::U32(3)),
        ("gemma3", "attention.key_length", Value::U32(3)),
        ("gemma3", "attention.value_length_swa", Value::U32(8)),
        ("gemma3", "rope.dimension_count", Value::U32(2)),
        ("gemma3", "attention.causal", Value::Bool(false)),
        ("gemma3", "block_count", Value::U32(513)),
        ("gemma3", "expert_count", Value::U32(2)),
        ("gemma3", "pooling_type", Value::U32(2)),
        (
            "gemma3",
            "attention.layer_norm_rms_epsilon",
            Value::F64(0.5),
        ),
        (
            "gemma3",
            "rope.scaling.type",
            Value::String("unknown".into()),
        ),
    ] {
        let mut tiny = Tiny::gemma(case);
        tiny.metadata.insert(format!("{case}.{key}"), value);
        assert!(Model::load(&tiny.file().0).is_err(), "{case}.{key}");
    }
    for name in [
        "blk.0.post_ffw_norm.weight",
        "blk.1.attn_q_norm.weight",
        "blk.2.attn_k_norm.weight",
    ] {
        let mut tiny = Tiny::gemma("gemma3");
        let index = tiny.tensors.iter().position(|t| t.name == name).unwrap();
        let t = &mut tiny.tensors[index];
        t.dtype = DType::from_id(1).unwrap();
        t.data.truncate(t.data.len() / 2);
        assert!(Model::load(&tiny.file().0).is_err());
        tiny.tensors.remove(index);
        assert!(Model::load(&tiny.file().0).is_err());
    }
    let mut tiny = Tiny::gemma("gemma3");
    tiny.tensors[0].dimensions.reverse();
    assert!(Model::load(&tiny.file().0).is_err());
    tiny.tensors[0].dimensions.reverse();
    tiny.tensors.push(Tensor {
        name: "cls.weight".into(),
        dimensions: vec![1],
        dtype: DType::from_id(0).unwrap(),
        data: vec![0; 4],
    });
    assert!(Model::load(&tiny.file().0).is_err());
}

#[test]
fn memory_admission_and_prompt_generation() {
    use llama_inference::GenerationOptions;
    for case in CASES {
        let tiny = Tiny::gemma(case);
        let bytes = tiny
            .tensors
            .iter()
            .map(|t| t.dimensions.iter().product::<u64>() as usize * 4)
            .sum::<usize>();
        let mut options = LoadOptions {
            context_length: 8,
            max_decoded_weight_bytes: bytes - 1,
        };
        let file = tiny.file();
        assert!(Model::load_with_options(&file.0, &options).is_err());
        options.max_decoded_weight_bytes = bytes;
        let model = Model::load_with_options(&file.0, &options).unwrap();
        assert_eq!(model.context_length(), 8);
        let predict = GenerationOptions {
            max_tokens: 3,
            ..GenerationOptions::default()
        };
        let stats = model
            .generate("ab", &predict, &|| false, &mut |_| true)
            .unwrap();
        assert_eq!(stats.prompt_tokens, 3);
        assert!(stats.completion_tokens <= 3);
        assert!(
            model
                .generate("abcdefgh", &predict, &|| false, &mut |_| true)
                .is_err()
        );
    }
}
