//! Ordered, typed dense-Llama projection from the frozen llama-model-saver,
//! llama-hparams defaults and llama-arch KV spellings. Even disabled feature
//! families emit their defaults in this wire format. No original metadata
//! blob, reference GGUF or source path is read by the serializer.
use super::*;
use llama_gguf::MetadataValue::{Array, Bool, F32, I32, U32};

type Entries = Vec<(&'static str, Value)>;

fn array(element_type: u32, values: Vec<Value>) -> Value {
    Array {
        element_type,
        values,
    }
}

pub(super) fn build(
    data: &ModelData,
    model: &LlamaModel,
    p: &Profile,
    dialect: SaveDialect,
) -> Result<Entries> {
    let current = dialect == SaveDialect::Upstream4a32c88f;
    let c = model.config();
    let head = c.head_dim().map_err(|e| e.to_string())? as u32;
    let layers = model.layer_count();
    let train = c.max_context as u32;
    let scale = model.rope_frequency_scale_train();
    let factor = if scale == 1.0 { 0.0 } else { 1.0 / scale };
    let mut m = Vec::with_capacity(192);
    m.push(("general.architecture", Value::String("llama".into())));
    if !p.name.is_empty() {
        m.push(("general.name", Value::String(p.name.clone())));
    }
    m.extend([
        ("llama.vocab_size", U32(c.vocabulary as u32)),
        ("llama.context_length", U32(train)),
        ("llama.embedding_length", U32(c.width as u32)),
        ("llama.block_count", U32(layers as u32)),
        ("llama.leading_dense_block_count", U32(0)),
        ("llama.feed_forward_length", U32(c.feed_forward as u32)),
        ("llama.expert_feed_forward_length", U32(0)),
        ("llama.expert_latent_length", U32(0)),
        ("llama.moe_latent_size", U32(0)),
        ("llama.expert_shared_feed_forward_length", U32(0)),
        ("llama.expert_chunk_feed_forward_length", U32(0)),
        ("llama.swiglu_clamp", array(6, vec![F32(0.0); layers])),
        ("llama.swiglu_clamp_exp", array(6, vec![F32(0.0); layers])),
        ("llama.swiglu_clamp_shexp", array(6, vec![F32(0.0); layers])),
        ("llama.use_parallel_residual", Bool(false)),
        ("llama.expert_count", U32(0)),
        ("llama.expert_used_count", U32(0)),
        ("llama.expert_shared_count", U32(0)),
        ("llama.expert_group_count", U32(0)),
        ("llama.expert_group_used_count", U32(0)),
        ("llama.expert_weights_scale", F32(0.0)),
        ("llama.expert_weights_norm", Bool(false)),
        ("llama.expert_gating_func", U32(0)),
        ("llama.expert_group_scale", F32(0.05)),
        ("llama.experts_per_group", U32(0)),
        ("llama.moe_every_n_layers", U32(0)),
        ("llama.nextn_predict_layers", U32(0)),
        ("llama.n_deepstack_layers", U32(0)),
        ("llama.deepstack_mapping", array(5, vec![I32(-1); 512])),
        ("llama.pooling_type", U32(u32::MAX)),
        ("llama.logit_scale", F32(0.0)),
        ("llama.decoder_start_token_id", I32(-1)),
        ("llama.decoder_block_count", U32(0)),
        ("llama.attn_logit_softcapping", F32(50.0)),
        ("llama.router_logit_softcapping", F32(30.0)),
    ]);
    if current {
        m.push(("llama.router_hidden_size", U32(0)));
    }
    m.extend([
        ("llama.final_logit_softcapping", F32(30.0)),
        ("llama.swin_norm", Bool(false)),
        ("llama.rescale_every_n_layers", U32(0)),
        ("llama.time_mix_extra_dim", U32(0)),
        ("llama.time_decay_extra_dim", U32(0)),
        ("llama.residual_scale", F32(0.0)),
        ("llama.embedding_scale", F32(0.0)),
        ("llama.hrm.layers_per_stack", U32(0)),
        ("llama.hrm.h_cycles", U32(0)),
        ("llama.hrm.l_cycles", U32(0)),
        ("llama.hrm.prefix_lm", Bool(false)),
        ("llama.metis.pass_count", U32(0)),
        ("llama.metis.memory_length", U32(0)),
        ("llama.metis.route_length", U32(0)),
        ("llama.metis.continuation_logit_limit", F32(0.0)),
        ("llama.mudd.feed_forward_length", U32(0)),
        ("llama.mudd.tap_count", U32(0)),
        ("llama.token_shift_count", U32(2)),
        ("llama.interleave_moe_layer_step", U32(0)),
        ("llama.attention.head_count", U32(c.heads as u32)),
        ("llama.attention.head_count_kv", U32(c.kv_heads as u32)),
        ("llama.attention.max_alibi_bias", F32(0.0)),
        ("llama.attention.clamp_kqv", F32(0.0)),
        ("llama.attention.key_length", U32(head)),
        ("llama.attention.value_length", U32(head)),
        ("llama.attention.layer_norm_epsilon", F32(0.0)),
        ("llama.attention.layer_norm_rms_epsilon", F32(c.rms_epsilon)),
        ("llama.post_norm_epsilon", F32(0.0)),
    ]);
    if current {
        m.push(("llama.attention.latent_norm_rms_epsilon", F32(0.0)));
    }
    m.extend([
        ("llama.attention.group_norm_epsilon", F32(0.0)),
        ("llama.attention.group_norm_groups", U32(0)),
        ("llama.attention.value_expert_count", U32(0)),
        ("llama.attention.value_expert_used_count", U32(0)),
        ("llama.attention.causal", Bool(true)),
        ("llama.attention.q_lora_rank", U32(0)),
        ("llama.attention.kv_lora_rank", U32(0)),
        ("llama.attention.decay_lora_rank", U32(0)),
        ("llama.attention.iclr_lora_rank", U32(0)),
        ("llama.attention.value_residual_mix_lora_rank", U32(0)),
        ("llama.attention.gate_lora_rank", U32(0)),
        ("llama.attention.relative_buckets_count", U32(0)),
        ("llama.attention.rope_pattern", U32(1)),
        ("llama.attention.sliding_window", U32(0)),
        (
            "llama.attention.scale",
            F32(c.attention_scale.unwrap_or_default()),
        ),
        ("llama.attention.xsa_epsilon", F32(0.0)),
        ("llama.attention.output_scale", F32(0.0)),
        ("llama.attention.value_scale", F32(0.0)),
        ("llama.attention.temperature_length", U32(0)),
        ("llama.attention.temperature_scale", F32(0.0)),
        ("llama.attention.key_length_mla", U32(0)),
        ("llama.attention.value_length_mla", U32(0)),
        ("llama.attention.key_length_swa", U32(head)),
        ("llama.attention.value_length_swa", U32(head)),
        ("llama.attention.key_length_mla_swa", U32(0)),
        ("llama.attention.value_length_mla_swa", U32(0)),
        ("llama.attention.kv_lora_rank_swa", U32(0)),
        ("llama.attention.indexer.head_count", U32(0)),
        ("llama.attention.indexer.key_length", U32(0)),
        ("llama.attention.indexer.top_k", U32(0)),
        ("llama.attention.indexer.block_size", U32(0)),
        ("llama.attention.indexer.kpool", U32(0)),
        ("llama.attention.indexer.kpool_select_tail", Bool(true)),
        ("llama.attention.indexer.local_blocks", U32(0)),
        ("llama.attention.indexer.types", U32(0)),
        ("llama.attention.recurrent_layers", U32(0)),
        ("llama.attention.output_group_count", U32(0)),
        ("llama.attention.output_lora_rank", U32(0)),
        ("llama.attention.pass_lora_rank", U32(0)),
        ("llama.attention.compress_rope_freq_base", F32(0.0)),
        ("llama.attention.compress_ratios", U32(0)),
        ("llama.hyper_connection.count", U32(0)),
        ("llama.hyper_connection.sinkhorn_iterations", U32(0)),
        ("llama.hyper_connection.epsilon", F32(0.0)),
        ("llama.hyper_connection.magnitude", F32(0.0)),
        ("llama.hash_layer_count", U32(0)),
        ("llama.hyper_connection.low_rank", U32(0)),
        ("llama.rope.dimension_count", U32(head)),
        ("llama.rope.dimension_count_swa", U32(head)),
        ("llama.rope.dimension_sections", array(5, vec![I32(0); 4])),
        ("llama.rope.section_order", Value::String("tyxz".into())),
        ("llama.rope.freq_base", F32(c.rope_base)),
        ("llama.rope.freq_base_swa", F32(10000.0)),
        ("llama.rope.scaling.type", Value::String(p.scaling.clone())),
        ("llama.rope.scaling.factor", F32(factor)),
        ("llama.rope.scaling.attn_factor", F32(p.attn_factor)),
        (
            "llama.rope.scaling.original_context_length",
            // Fine-tuning changes n_ctx_train but not the original RoPE
            // span inferred when loading the source model.
            U32(p.original_ctx.unwrap_or(data.train_context as u32)),
        ),
        ("llama.rope.scaling.finetuned", Bool(p.finetuned)),
        ("llama.rope.scaling.yarn_log_multiplier", F32(0.0)),
        (
            "llama.rope.scaling.yarn_ext_factor",
            F32(if current { p.ext_factor } else { -1.0 }),
        ),
        (
            "llama.rope.scaling.yarn_attn_factor",
            F32(if current { p.yarn_attn_factor } else { 1.0 }),
        ),
        (
            "llama.rope.scaling.yarn_beta_fast",
            F32(if current { p.beta_fast } else { 32.0 }),
        ),
        (
            "llama.rope.scaling.yarn_beta_slow",
            F32(if current { p.beta_slow } else { 1.0 }),
        ),
        ("llama.ssm.inner_size", U32(0)),
        ("llama.ssm.conv_kernel", U32(0)),
        ("llama.ssm.state_size", U32(0)),
        ("llama.ssm.time_step_rank", U32(0)),
        ("llama.ssm.group_count", U32(0)),
        ("llama.ssm.dt_b_c_rms", Bool(false)),
        ("llama.ssm.norm_epsilon", F32(0.0)),
        ("llama.kda.head_dim", U32(0)),
        ("llama.kda.safe_gate", Bool(false)),
        ("llama.kda.gate_lower_bound", F32(f32::NEG_INFINITY)),
        ("llama.wkv.head_size", U32(0)),
    ]);
    vocabulary(&mut m, data, p)?;
    m.extend([
        ("llama.posnet.embedding_length", U32(0)),
        ("llama.posnet.block_count", U32(0)),
        ("llama.convnext.embedding_length", U32(0)),
        ("llama.convnext.block_count", U32(0)),
        ("llama.classifier.output_labels", array(8, vec![])),
        ("llama.shortconv.l_cache", U32(0)),
        ("xielu.alpha_n", array(6, vec![F32(0.0); 512])),
        ("xielu.alpha_p", array(6, vec![F32(0.0); 512])),
        ("xielu.beta", array(6, vec![F32(0.0); 512])),
        ("xielu.eps", array(6, vec![F32(0.0); 512])),
        ("llama.attn_res.block_size", U32(0)),
        ("llama.activation.situ_beta", F32(1.0)),
        ("llama.activation.situ_linear_beta", F32(0.0)),
        ("llama.dense_2_feat_in", U32(0)),
        ("llama.dense_2_feat_out", U32(0)),
        ("llama.dense_3_feat_in", U32(0)),
        ("llama.dense_3_feat_out", U32(0)),
    ]);
    Ok(m)
}

// Frozen saver switches on the entire attribute word, not a bit test:
// composite attributes serialize as UNDEFINED.
fn token_type(attr: i32) -> Value {
    I32(match attr {
        1 => 2,
        2 => 5,
        4 => 1,
        8 => 3,
        16 => 4,
        32 => 6,
        _ => 0,
    })
}
fn vocabulary(m: &mut Entries, data: &ModelData, p: &Profile) -> Result<()> {
    let v = &data.vocab;
    let t = &v.tokenizer;
    let count = v.texts.len();
    let overhead = 3 * size_of::<Value>() + 32;
    let cost = v.texts.iter().try_fold(0usize, |total, s| {
        total.checked_add(overhead)?.checked_add(s.len())
    });
    let mut len = 0;
    let mut cost = cost;
    for (rank, a, b) in t.bpe_merge_ranks() {
        len = len.max(rank + 1);
        cost = cost.and_then(|n| {
            n.checked_add(a.len())?
                .checked_add(b.len())?
                .checked_add(33)
        });
    }
    cost = cost.and_then(|n| n.checked_add(len.checked_mul(size_of::<Value>())?));
    if count == 0 || cost.is_none_or(|n| n > 256 * 1024 * 1024) {
        return Err("model-save vocabulary exceeds the 256 MiB serialization budget".into());
    }
    let mut merges = vec![Value::ByteString(Vec::new()); len];
    for (rank, a, b) in t.bpe_merge_ranks() {
        merges[rank] = Value::ByteString([a, b" ", b].concat());
    }
    let family = match t.vocab_type() {
        llama_tokenizer::VocabType::Spm => "llama",
        llama_tokenizer::VocabType::Bpe => "gpt2",
        _ => return Err("unsupported vocabulary for save".into()),
    };
    m.push(("tokenizer.ggml.model", Value::String(family.into())));
    if !p.pre.is_empty() {
        m.push(("tokenizer.ggml.pre", Value::String(p.pre.clone())));
    }
    let tokens = v
        .texts
        .iter()
        .map(|s| Value::ByteString(s[..s.len() - 1].to_owned()))
        .collect();
    m.extend([
        ("tokenizer.ggml.tokens", array(8, tokens)),
        (
            "tokenizer.ggml.token_type",
            array(5, v.attrs.iter().copied().map(token_type).collect()),
        ),
        ("tokenizer.ggml.token_type_count", U32(t.token_type_count())),
        (
            "tokenizer.ggml.scores",
            array(6, v.scores.iter().copied().map(F32).collect()),
        ),
        ("tokenizer.ggml.merges", array(8, merges)),
    ]);
    for (key, id) in [
        ("tokenizer.ggml.bos_token_id", t.bos_id),
        ("tokenizer.ggml.eos_token_id", t.eos_id),
        ("tokenizer.ggml.eot_token_id", t.eot_id),
        ("tokenizer.ggml.eom_token_id", t.eom_id),
        ("tokenizer.ggml.unknown_token_id", t.unk_id),
        ("tokenizer.ggml.seperator_token_id", t.sep_id),
        ("tokenizer.ggml.padding_token_id", t.pad_id),
    ] {
        if id >= 0 {
            m.push((key, U32(id as u32)));
        }
    }
    m.extend([
        ("tokenizer.ggml.add_bos_token", Bool(t.add_bos)),
        ("tokenizer.ggml.add_eos_token", Bool(t.add_eos)),
        ("tokenizer.ggml.add_sep_token", Bool(t.add_sep)),
        ("tokenizer.ggml.add_space_prefix", Bool(t.add_space_prefix)),
        (
            "tokenizer.ggml.remove_extra_whitespaces",
            Bool(p.remove_extra_ws),
        ),
        ("tokenizer.ggml.clean_spaces", Bool(t.clean_spaces)),
    ]);
    for (key, id) in [
        ("tokenizer.ggml.fim_pre_token_id", t.fim_pre_id),
        ("tokenizer.ggml.fim_suf_token_id", t.fim_suf_id),
        ("tokenizer.ggml.fim_mid_token_id", t.fim_mid_id),
        ("tokenizer.ggml.fim_pad_token_id", t.fim_pad_id),
        ("tokenizer.ggml.fim_rep_token_id", t.fim_rep_id),
        ("tokenizer.ggml.fim_sep_token_id", t.fim_sep_id),
    ] {
        if id >= 0 {
            m.push((key, U32(id as u32)));
        }
    }
    Ok(())
}
