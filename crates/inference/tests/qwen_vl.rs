//! Differential Qwen2-VL / Qwen3-VL language backbones and projected inputs.
#[allow(dead_code)]
#[path = "support/tiny.rs"]
mod tiny;
use llama_gguf::Value;
use llama_quant::DType;
use tiny::Tiny;

const CASES: [&str; 17] = [
    "qwen2vl-base",
    "qwen2vl-half",
    "qwen2vl-q8",
    "qwen2vl-fused",
    "qwen2vl-groups",
    "qwen3vl-base",
    "qwen3vl-half",
    "qwen3vl-q8",
    "qwen3vl-fused",
    "qwen3vl-groups",
    "qwen3vlmoe-base",
    "qwen3vlmoe-half",
    "qwen3vlmoe-q8",
    "qwen3vlmoe-fused",
    "qwen3vlmoe-groups",
    "qwen3vl-wide",
    "qwen3vlmoe-wide",
];

fn tiny_model(label: &str) -> Tiny {
    let (arch, case) = label.split_once('-').unwrap();
    let (width, heads, groups, layers, format, tied, stack, sections) = match case {
        "base" => (
            16u64,
            2u64,
            2u64,
            3u64,
            DType::F32,
            true,
            1u32,
            [2, 1, 1, 0],
        ),
        "half" => (32, 2, 1, 4, DType::F16, false, 2, [3, 2, 2, 1]),
        "q8" => (64, 2, 1, 3, DType::Q8_0, true, 2, [6, 5, 5, 0]),
        "fused" => (32, 4, 2, 3, DType::F32, false, 0, [1, 2, 1, 0]),
        "groups" => (64, 4, 1, 4, DType::F32, true, 3, [2, 3, 3, 0]),
        "wide" => (32, 4, 1, 4, DType::F32, false, 2, [3, 3, 2, 0]),
        _ => panic!("unknown Qwen-VL fixture"),
    };
    let active = match case {
        "half" => 3,
        "groups" => 1,
        _ => 2,
    };
    let expert_width = if case == "half" { 2 * width } else { width };
    let mut metadata = tiny::metadata(label);
    if arch == "qwen3vlmoe" {
        for (key, n) in [
            ("expert_count", 4),
            ("expert_used_count", active),
            ("expert_feed_forward_length", expert_width as u32),
        ] {
            metadata.insert(format!("{arch}.{key}"), Value::U32(n));
        }
    }
    if arch != "qwen2vl" && stack != 0 {
        metadata.insert(format!("{arch}.n_deepstack_layers"), Value::U32(stack));
    }
    for (key, n) in [
        ("block_count", layers),
        ("embedding_length", width),
        ("context_length", 512),
        ("feed_forward_length", 2 * width),
        ("attention.head_count", heads),
        ("attention.head_count_kv", groups),
    ] {
        metadata.insert(format!("{arch}.{key}"), Value::U32(n as u32));
    }
    metadata.insert(
        format!("{arch}.rope.dimension_sections"),
        tiny::array(5, sections.into_iter().map(Value::I32)),
    );
    metadata.insert(format!("{arch}.rope.freq_base"), Value::F32(1_000_000.));
    metadata.insert(
        format!("{arch}.attention.layer_norm_rms_epsilon"),
        Value::F32(1e-5),
    );
    let dim = if case == "wide" {
        for name in ["key_length", "value_length"] {
            metadata.insert(format!("{arch}.attention.{name}"), Value::U32(16));
        }
        16
    } else {
        width / heads
    };
    let query_width = dim * heads;
    let mut tensors = Vec::new();
    {
        let mut gen_tensor = tiny::generator(&mut tensors, false);
        gen_tensor("token_embd.weight".into(), &[width, tiny::VOCAB as u64]);
        gen_tensor("output_norm.weight".into(), &[width]);
        if !tied {
            gen_tensor("output.weight".into(), &[width, tiny::VOCAB as u64]);
        }
        for i in 0..layers {
            let mut add = |name: &str, dims: &[u64]| gen_tensor(format!("blk.{i}.{name}"), dims);
            add("attn_norm.weight", &[width]);
            add("ffn_norm.weight", &[width]);
            if arch == "qwen3vlmoe" {
                add("ffn_gate_inp.weight", &[width, 4]);
                add("ffn_gate_exps.weight", &[width, expert_width, 4]);
                add("ffn_up_exps.weight", &[width, expert_width, 4]);
                add("ffn_down_exps.weight", &[expert_width, width, 4]);
            } else {
                add("ffn_gate.weight", &[width, 2 * width]);
                add("ffn_up.weight", &[width, 2 * width]);
                add("ffn_down.weight", &[2 * width, width]);
            }
            if case == "fused" {
                add("attn_qkv.weight", &[width, query_width + 2 * groups * dim]);
                if arch == "qwen2vl" {
                    add("attn_qkv.bias", &[query_width + 2 * groups * dim]);
                }
            } else {
                add("attn_q.weight", &[width, query_width]);
                add("attn_k.weight", &[width, groups * dim]);
                add("attn_v.weight", &[width, groups * dim]);
                if arch == "qwen2vl" && case != "base" {
                    add("attn_q.bias", &[query_width]);
                    add("attn_k.bias", &[groups * dim]);
                    add("attn_v.bias", &[groups * dim]);
                }
            }
            if arch != "qwen2vl" {
                add("attn_q_norm.weight", &[dim]);
                add("attn_k_norm.weight", &[dim]);
            }
            add("attn_output.weight", &[query_width, width]);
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
use llama_model_runtime::{BatchToken, Input, Model};
const TEXT: &str = include_str!("../../../fixtures/inference/qwen-vl/logits.tsv");
const PROJECTED: &str = include_str!("../../../fixtures/inference/qwen-vl/projected.tsv");

fn projected(width: usize) -> (Vec<BatchToken>, Vec<[usize; 4]>) {
    let mut batch = tiny::batch();
    let mut axes = Vec::new();
    for (j, row) in batch.iter_mut().enumerate() {
        row.input = Input::Embedding(
            (0..width)
                .map(|i| (((j * 23 + i * 11 + 17) % 41) as f32 - 20.) / 64.)
                .collect(),
        );
        axes.push([j, j % 3, j % 2, 0]);
    }
    (batch, axes)
}

#[test]
fn complete_text_rows() {
    for case in CASES {
        hybrid::check_reference(case, &tiny_model(case), TEXT);
    }
}

#[test]
fn complete_preprojected_rows_and_incremental_state() {
    for case in CASES {
        let t = tiny_model(case);
        let m = t.model();
        let model = m.runtime_model().unwrap();
        let Model::QwenVl(vl) = model.as_ref() else {
            panic!("wrong model")
        };
        assert_eq!(vl.architecture().name, case.split_once('-').unwrap().0);
        let (batch, axes) = projected(vl.projected_width());
        let mut c = hybrid::context(&m);
        let mut one = hybrid::context(&m);
        let rows = c.decode_projected_batch(&batch, &axes, || false).unwrap();
        for (j, token) in batch.iter().enumerate() {
            let mut single = one
                .decode_projected_batch(std::slice::from_ref(token), &axes[j..=j], || false)
                .unwrap();
            single[0].batch_index = j;
            assert_eq!(single[0], rows[j]);
        }
        assert_eq!(one.save_state().unwrap(), c.save_state().unwrap());
        hybrid::check_rows(case, &t, PROJECTED, &rows);
        let after = BatchToken::token(0, 8, 5);
        let continued = one.decode_batch(std::slice::from_ref(&after)).unwrap();
        c.truncate_sequence(0, 4).unwrap();
        c.decode_projected_batch(&batch[4..], &axes[4..], || false)
            .unwrap();
        assert_eq!(c.decode_batch(&[after]).unwrap(), continued);
    }
}

#[test]
fn no_partial_commit_on_malformed_or_cancelled_projected_rows() {
    let m = tiny_model("qwen3vlmoe-groups").model();
    let mut c = hybrid::context(&m);
    let (batch, axes) = projected(4 * 64);
    c.decode_batch(&tiny::batch()[..2]).unwrap();
    let before = c.save_state().unwrap();
    let data = &batch[2..];
    let positions = &axes[2..];
    assert!(c.decode_batch(data).is_err());
    assert!(c.decode_projected_batch(data, &axes, || false).is_err());
    for invalid in [[1, 2, 2, 0], [7, 512, 0, 0], [7, 2, usize::MAX, 0]] {
        let mut bad = positions.to_vec();
        bad[5] = invalid;
        assert!(c.decode_projected_batch(data, &bad, || false).is_err());
    }
    for input in [
        Input::Token(0),
        Input::Embedding(vec![0.; 64]),
        Input::Embedding(vec![f32::NAN; 256]),
    ] {
        let mut bad = data.to_vec();
        bad[5].input = input;
        assert!(c.decode_projected_batch(&bad, positions, || false).is_err());
    }
    let mut count = 0;
    assert!(matches!(
        c.decode_projected_batch(data, positions, || {
            count += 1;
            count == 12
        }),
        Err(llama_model_runtime::Error::Cancelled)
    ));
    assert_eq!(c.save_state().unwrap(), before);
    c.decode_projected_batch(data, positions, || false).unwrap();
}

#[test]
fn reject_incomplete_layouts_and_cache_mismatch() {
    let mut t = tiny_model("qwen3vl-base");
    let c = hybrid::context(&t.model());
    let state = c.save_state().unwrap();
    let key = "qwen3vl.rope.dimension_sections".to_string();
    for s in [
        vec![2, 1, 1],
        vec![1, 1, 1, -1],
        vec![2, 2, 2, 0],
        vec![1, 0, 3, 0],
    ] {
        t.metadata
            .insert(key.clone(), tiny::array(5, s.into_iter().map(Value::I32)));
        assert!(llama_inference::Model::load(&t.file().0).is_err());
    }
    t.metadata.insert(
        key,
        tiny::array(5, [1, 1, 2, 0].into_iter().map(Value::I32)),
    );
    assert!(hybrid::context(&t.model()).restore_state(&state).is_err());
    t.metadata
        .insert("qwen3vl.n_deepstack_layers".into(), Value::U32(4));
    assert!(llama_inference::Model::load(&t.file().0).is_err());
    let mut expert = tiny_model("qwen3vlmoe-base");
    expert
        .metadata
        .insert("qwen3vlmoe.expert_weights_scale".into(), Value::F32(0.5));
    assert!(llama_inference::Model::load(&expert.file().0).is_err());
}
