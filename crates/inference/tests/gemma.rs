//! Independent pinned scalar checks, including actual local attention.
use llama_gguf::Value;
use llama_inference::{LoadOptions, Model};
use llama_model_runtime::{BatchToken, Context, ContextOptions};
use llama_quant::DType;
#[path = "support/tiny.rs"]
mod tiny;
#[path = "support/tiny_gemma.rs"]
mod tiny_gemma;
#[path = "support/window.rs"]
mod window;
use tiny::{Tensor, Tiny, array};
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
        window::check(case, Tiny::gemma);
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
        ("gemma3", "pooling_type", Value::U32(4)),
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

#[test]
fn causal_embedding_defaults_overrides_and_cancel() {
    use llama_inference::{Error, Pooling};
    for (tag, mode) in [
        (0, Pooling::None),
        (1, Pooling::Mean),
        (2, Pooling::First),
        (3, Pooling::Last),
    ] {
        let mut source = Tiny::gemma("gemma3");
        source
            .metadata
            .insert("gemma3.pooling_type".into(), Value::U32(tag));
        let model = source.model();
        assert_eq!(model.default_embedding_pooling(), Some(mode));
        let rows = model.embed("ab", None, &|| false).unwrap();
        let ordinary = model.embed("ab", Some(Pooling::None), &|| false).unwrap();
        assert_eq!(rows.tokens, ordinary.tokens);
        assert_eq!(rows.pooled.is_some(), mode != Pooling::None);
        if mode == Pooling::First {
            assert_eq!(rows.pooled.as_ref(), rows.tokens.first());
        }
        if mode == Pooling::Last {
            assert_eq!(rows.pooled.as_ref(), rows.tokens.last());
        }
        assert!(matches!(
            model.embed_tokens(&[1], Pooling::Rank, &|| false),
            Err(Error::Unsupported(_))
        ));
        for tokens in [&[][..], &[-1], &[16]] {
            assert!(matches!(
                model.embed_tokens(tokens, mode, &|| false),
                Err(Error::Invalid(_))
            ));
        }
        let calls = std::cell::Cell::new(0);
        assert!(matches!(
            model.embed_tokens(&[1, 4, 5], mode, &|| {
                calls.set(calls.get() + 1);
                calls.get() > 2
            }),
            Err(Error::Cancelled)
        ));
        assert_eq!(
            model.embed("ab", None, &|| false).unwrap().tokens,
            rows.tokens
        );
    }
}

#[test]
fn pooling_failure_does_not_commit_the_native_cache() {
    use llama_model_runtime::{
        Error, NativeBatchToken, NativeContext, NativeContextOptions, OutputSelection, Pooling,
    };
    let model = Tiny::gemma("gemma").model();
    let mut ctx = NativeContext::new(
        model.runtime_model().unwrap(),
        NativeContextOptions {
            maximum_sequences: 2,
            context_tokens: 512,
            microbatch_tokens: 3,
            maximum_batch_tokens: 32,
            unified: true,
        },
    )
    .unwrap();
    let mut batch: Vec<_> = tiny::batch()
        .into_iter()
        .map(NativeBatchToken::from)
        .collect();
    let expected = ctx.save_native_state(None, 0).unwrap();
    assert!(
        ctx.decode_batch_with_pooling(&batch, Pooling::Last, || false, |_| Ok(()))
            .is_err()
    );
    ctx.set_embeddings(true);
    assert!(
        ctx.decode_batch_with_pooling(&batch, Pooling::First, || false, |_| Err(Error::Cancelled))
            .is_err()
    );
    batch[1].output = OutputSelection::Logits;
    assert!(
        ctx.decode_batch_with_pooling(&batch, Pooling::Mean, || false, |_| Ok(()))
            .is_err()
    );
    batch[1].output = OutputSelection::Both;
    assert_eq!(ctx.save_native_state(None, 0).unwrap(), expected);
    let result = ctx
        .decode_batch_with_pooling(&batch, Pooling::First, || false, |_| Ok(()))
        .unwrap();
    assert_eq!(result.sequences.get(&0), result.rows[6].embedding.as_ref());
}
