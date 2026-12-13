use super::tiny::{Tiny, array, generator, metadata};
use llama_gguf::Value;
pub const WIDTH: usize = 12;
impl Tiny {
    pub fn gemma(case: &str) -> Self {
        let arch = case.split('-').next().unwrap();
        let layers = if matches!(case, "gemma3" | "gemma3-period") {
            3
        } else {
            2
        };
        let mut metadata = metadata(case);
        for (key, value) in [
            ("context_length", 512),
            ("embedding_length", WIDTH as u32),
            ("block_count", layers),
            ("feed_forward_length", 20),
            ("attention.head_count", 2),
            ("attention.head_count_kv", 1),
            ("attention.key_length", 4),
            ("attention.value_length", 4),
            ("rope.dimension_count", 4),
        ] {
            metadata.insert(format!("{arch}.{key}"), Value::U32(value));
        }
        metadata.insert(format!("{arch}.rope.freq_base"), Value::F32(81.0));
        metadata.insert(
            format!("{arch}.attention.layer_norm_rms_epsilon"),
            Value::F32(1e-5),
        );
        if case == "gemma2" || case == "gemma3" {
            metadata.insert(format!("{arch}.attention.sliding_window"), Value::U32(3));
            metadata.insert(format!("{arch}.rope.freq_base_swa"), Value::F32(16.0));
            metadata.insert(format!("{arch}.final_logit_softcapping"), Value::F32(0.75));
        }
        if case == "gemma3-period" {
            metadata.insert(format!("{arch}.attention.sliding_window"), Value::U32(2));
            metadata.insert(
                format!("{arch}.attention.sliding_window_pattern"),
                Value::U32(3),
            );
        }
        if case == "gemma2" {
            metadata.insert(format!("{arch}.attn_logit_softcapping"), Value::F32(0.375));
        }
        if case == "gemma3" {
            metadata.insert(
                format!("{arch}.attention.sliding_window_pattern"),
                array(7, [true, false, true].into_iter().map(Value::Bool)),
            );
        }

        let mut tensors = Vec::new();
        {
            let mut tensor = generator(&mut tensors, case == "gemma-f16");
            tensor("token_embd.weight".into(), &[12, 16]);
            tensor("output_norm.weight".into(), &[12]);
            if case == "gemma3" {
                tensor("output.weight".into(), &[12, 16]);
            }
            for layer in 0..layers {
                let mut block =
                    |name: &str, dims: &[u64]| tensor(format!("blk.{layer}.{name}.weight"), dims);
                block("attn_norm", &[12]);
                if case == "gemma2" || (case == "gemma3" && layer == 1) {
                    block("attn_qkv", &[12, 16]);
                } else {
                    block("attn_q", &[12, 8]);
                    block("attn_k", &[12, 4]);
                    block("attn_v", &[12, 4]);
                }
                if arch == "gemma3" {
                    block("attn_q_norm", &[4]);
                    block("attn_k_norm", &[4]);
                }
                block("attn_output", &[8, 12]);
                block("ffn_norm", &[12]);
                block("ffn_gate", &[12, 20]);
                block("ffn_up", &[12, 20]);
                block("ffn_down", &[20, 12]);
                if arch != "gemma" {
                    block("post_attention_norm", &[12]);
                    block("post_ffw_norm", &[12]);
                }
            }
        }
        Self { metadata, tensors }
    }
}
