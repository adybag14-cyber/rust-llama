//! Independent OLMoE and Granite MoE rows and native cache checks.
#[allow(dead_code)]
#[path = "support/tiny.rs"]
mod tiny;
use llama_gguf::Value;
use llama_quant::DType;
use tiny::Tiny;

const CASES: [&str; 13] = [
    "olmoe-base",
    "olmoe-half",
    "olmoe-q8",
    "olmoe-fused",
    "olmoe-full",
    "granitemoe-base",
    "granitemoe-half",
    "granitemoe-q8",
    "granitemoe-fused",
    "granitemoe-full",
    "granitemoe-wide",
    "granitemoe-shared",
    "granitemoe-biased",
];

fn tiny_model(label: &str) -> Tiny {
    let (arch, case) = label.split_once('-').unwrap();
    let g = arch == "granitemoe";
    let (width, heads, layers, format, active) = match case {
        "base" => (16u64, 2u64, 2u64, DType::F32, 1u64),
        "half" => (32, 4, 3, DType::F16, 3),
        "q8" => (32, 2, 2, DType::Q8_0, 2),
        "fused" => (32, 4, 3, DType::F32, 2),
        "full" => (16, 4, 3, DType::F32, 4),
        "wide" => (32, 4, 4, DType::F32, 2),
        "shared" => (32, 2, 3, DType::F32, 3),
        "biased" => (32, 4, 3, DType::F32, 2),
        _ => panic!("unknown MoE fixture"),
    };
    let groups = if g { heads / 2 } else { heads };
    let ffn = if case == "half" { 2 * width } else { width };
    let mut metadata = tiny::metadata(label);
    let dim = if case == "wide" {
        for name in ["key_length", "value_length"] {
            metadata.insert(format!("{arch}.attention.{name}"), Value::U32(16));
        }
        16
    } else {
        width / heads
    };
    let query = heads * dim;
    let kv = groups * dim;
    let shared = matches!(case, "shared" | "biased");
    if g {
        if shared {
            metadata.insert(
                format!("{arch}.expert_shared_feed_forward_length"),
                Value::U32(48),
            );
        }
        metadata.insert(
            format!("{arch}.logit_scale"),
            Value::F32(if case == "base" { 1. } else { 6. }),
        );
        if case != "base" {
            for (key, n) in [
                ("attention.scale", 0.0625),
                ("embedding_scale", 12.),
                ("residual_scale", 0.22),
            ] {
                metadata.insert(format!("{arch}.{key}"), Value::F32(n));
            }
        }
    }
    for (key, n) in [
        ("block_count", layers),
        ("embedding_length", width),
        ("context_length", 512),
        ("feed_forward_length", ffn),
        ("attention.head_count", heads),
        ("attention.head_count_kv", groups),
        ("expert_count", 4),
        ("expert_used_count", active),
    ] {
        metadata.insert(format!("{arch}.{key}"), Value::U32(n as u32));
    }
    metadata.insert(format!("{arch}.rope.freq_base"), Value::F32(10000.));
    metadata.insert(
        format!("{arch}.attention.layer_norm_rms_epsilon"),
        Value::F32(1e-5),
    );
    let mut tensors = Vec::new();
    {
        let mut gen_tensor = tiny::generator(&mut tensors, false);
        gen_tensor("token_embd.weight".into(), &[width, tiny::VOCAB as u64]);
        gen_tensor("output_norm.weight".into(), &[width]);
        if !g || matches!(case, "half" | "shared" | "biased") {
            gen_tensor("output.weight".into(), &[width, tiny::VOCAB as u64]);
        }
        for i in 0..layers {
            let mut add = |name: &str, dims: &[u64]| gen_tensor(format!("blk.{i}.{name}"), dims);
            add("attn_norm.weight", &[width]);
            add("ffn_norm.weight", &[width]);
            add("ffn_gate_inp.weight", &[width, 4]);
            add("ffn_gate_exps.weight", &[width, ffn, 4]);
            add("ffn_up_exps.weight", &[width, ffn, 4]);
            add("ffn_down_exps.weight", &[ffn, width, 4]);
            if shared {
                add("ffn_gate_shexp.weight", &[width, 48]);
                add("ffn_up_shexp.weight", &[width, 48]);
                add("ffn_down_shexp.weight", &[48, width]);
            }
            if case == "fused" {
                add("attn_qkv.weight", &[width, query + 2 * kv]);
            } else {
                add("attn_q.weight", &[width, query]);
                add("attn_k.weight", &[width, kv]);
                add("attn_v.weight", &[width, kv]);
            }
            if !g {
                add("attn_q_norm.weight", &[width]);
                add("attn_k_norm.weight", &[width]);
            }
            add("attn_output.weight", &[query, width]);
            if case == "biased" {
                add("attn_q.bias", &[query]);
                add("attn_k.bias", &[kv]);
                add("attn_v.bias", &[kv]);
                add("attn_output.bias", &[width]);
            }
        }
    }
    for t in &mut tensors {
        if format != DType::F32
            && t.dimensions.len() >= 2
            && !t.name.ends_with(".ffn_gate_inp.weight")
        {
            let floats = t
                .data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect::<Vec<_>>();
            t.data = llama_quant::quantize(format, &floats).unwrap();
            t.dtype = format;
        }
    }
    Tiny { metadata, tensors }
}

#[path = "support/hybrid.rs"]
#[allow(dead_code)]
mod hybrid;
use hybrid::ssm_profile;
use llama_conformance::digest::sha256;
use llama_model_runtime::{
    Input, NativeBatchToken, NativeContext, NativeContextOptions, NativeExecutionOptions,
    NativeKvType, NativeProfile,
};
const LOGITS: &str = include_str!("../../../fixtures/inference/granite-olmoe/logits.tsv");
const PROFILES: &str = include_str!("../../../fixtures/inference/granite-olmoe/native.tsv");

#[test]
fn differential_strict_context() {
    for case in CASES {
        hybrid::check_reference(case, &tiny_model(case), LOGITS);
    }
}

#[test]
fn differential_native_cache_profiles() {
    let Some(provider) = ssm_profile::host() else {
        return;
    };
    let platform = if provider == "msvc" { "msvc" } else { "gnu" };
    for case in CASES {
        let t = tiny_model(case);
        let m = t.model();
        let runtime = m.runtime_model().unwrap();
        assert_eq!(runtime.architecture().name, case.split_once('-').unwrap().0);
        let width = runtime.width();
        for (tag, profile) in [
            ("f", NativeProfile::Frozen),
            ("n", NativeProfile::Upstream4a32c88f),
        ] {
            let key = format!("{case}\t{platform}\t{tag}\t");
            let mut matches = PROFILES.lines().filter_map(|line| line.strip_prefix(&key));
            let mut fields = matches.next().unwrap().split('\t');
            assert!(matches.next().is_none());
            assert_eq!(fields.next().unwrap(), sha256(&t.bytes()));
            assert_eq!(
                fields.next().unwrap(),
                if case.starts_with("olmoe") { "2" } else { "0" }
            );
            for mode in 0..5 {
                let kv = if matches!(mode, 1 | 2) {
                    NativeKvType::F16
                } else {
                    NativeKvType::F32
                };
                let opts = NativeContextOptions {
                    context_tokens: 512,
                    maximum_sequences: 1,
                    microbatch_tokens: 512,
                    maximum_batch_tokens: 512,
                    unified: false,
                };
                let execution = NativeExecutionOptions {
                    flash_attention: mode == 2,
                    ..Default::default()
                };
                let mut c = NativeContext::new_with_profile(
                    runtime.clone(),
                    opts,
                    kv,
                    kv,
                    execution,
                    profile,
                )
                .unwrap();
                let mut tokens = tiny::batch()
                    .into_iter()
                    .map(NativeBatchToken::from)
                    .collect::<Vec<_>>();
                if mode == 3 {
                    for (j, row) in tokens.iter_mut().enumerate() {
                        row.input = Input::Embedding(
                            (0..width)
                                .map(|k| (((13 * j + 7 * k) % 31) as f32 - 15.) / 64.)
                                .collect(),
                        );
                    }
                }
                let mut rows = Vec::new();
                for (part, chunk) in tokens.chunks_mut(3).enumerate() {
                    if mode == 4 && part == 2 {
                        assert!(c.remove_range(0, 0, 2).unwrap());
                        c.shift_range(0, 2, 6, -2).unwrap();
                        for row in chunk.iter_mut() {
                            row.position -= 2;
                        }
                    }
                    rows.extend(c.decode_batch(chunk).unwrap());
                }
                let bytes = rows
                    .iter()
                    .flat_map(|row| row.logits.as_ref().unwrap())
                    .chain(rows.iter().flat_map(|row| row.embedding.as_ref().unwrap()))
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<_>>();
                assert_eq!(bytes.len(), 8 * (width + tiny::VOCAB) * 4);
                assert_eq!(
                    sha256(&bytes),
                    fields.next().unwrap(),
                    "{case} {tag} {platform} mode {mode}"
                );
            }
            assert!(fields.next().is_none());
        }
    }
}

#[test]
fn invalid_scaling_and_shared_layout_do_not_fall_back_to_plain_moe() {
    for (key, value) in [
        ("granitemoe.logit_scale", Value::F32(0.0)),
        ("granitemoe.residual_scale", Value::F32(f32::INFINITY)),
        (
            "granitemoe.expert_shared_feed_forward_length",
            Value::U32(2),
        ),
        ("granitemoe.expert_weights_scale", Value::F32(1.25)),
    ] {
        let mut t = tiny_model("granitemoe-shared");
        t.metadata.insert(key.into(), value);
        assert!(llama_inference::Model::load(&t.file().0).is_err());
    }
    let mut t = tiny_model("olmoe-base");
    t.metadata
        .insert("olmoe.attention.head_count_kv".into(), Value::U32(1));
    assert!(llama_inference::Model::load(&t.file().0).is_err());
}

#[test]
fn residual_multiplier_is_part_of_state_identity() {
    let mut t = tiny_model("granitemoe-shared");
    let mut c = hybrid::context(&t.model());
    c.decode_batch(&tiny::batch()[..2]).unwrap();
    let bytes = c.save_state().unwrap();
    t.metadata
        .insert("granitemoe.residual_scale".into(), Value::F32(1.));
    assert!(hybrid::context(&t.model()).restore_state(&bytes).is_err());
}
