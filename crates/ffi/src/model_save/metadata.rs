//! Canonical saver setters, translated from frozen src/llama-model-saver.cpp.
//! Defaults come from llama-hparams.h and the base + architecture hparam loaders.
//! Unrecognized input metadata is intentionally not copied into the saved model.
use crate::Result;
use llama_gguf::{GgufSet, RawValue as V};
use llama_tokenizer::Tokenizer;
use std::collections::BTreeMap;

pub(super) type Metadata = Vec<(Vec<u8>, V)>;
fn array(element_type: u32, values: Vec<V>) -> V {
    V::Array {
        element_type,
        values,
    }
}
fn string(bytes: &[u8]) -> V {
    V::String(bytes.to_vec())
}
fn key(arch: &str, suffix: &str) -> Vec<u8> {
    if suffix.starts_with("xielu.") {
        suffix.as_bytes().to_vec()
    } else {
        format!("{arch}.{suffix}").into_bytes()
    }
}
pub(super) fn build(files: &GgufSet, tokenizer: &Tokenizer, arch: &str) -> Result<Metadata> {
    // Frozen precision policy is a pointer-ordered map of resolved tensors.
    // The scalar runtime does not own that backend precision state; never
    // silently discard an active policy and present the result as canonical.
    if let Some(names) = files.raw_metadata_native(b"general.tensor_extra.name") {
        let names = names
            .as_array()
            .ok_or("model saver tensor-extra names must be an array")?;
        let values = files
            .raw_metadata_native(b"general.tensor_extra.prec_a4")
            .and_then(V::as_array)
            .ok_or("model saver tensor-extra precision must be a BOOL array")?;
        if names.len() != values.len() {
            return Err("model saver tensor-extra lengths differ".into());
        }
        for (name, value) in names.iter().zip(values) {
            let name = name
                .as_c_string()
                .ok_or("model saver tensor-extra name must be STRING")?;
            let enabled = value
                .as_bool()
                .ok_or("model saver tensor-extra precision must be BOOL")?;
            if !enabled
                && files
                    .tensors()
                    .iter()
                    .any(|tensor| tensor.name.as_bytes() == name)
            {
                return Err(
                    "model saver does not own resolved per-tensor backend precision policies"
                        .into(),
                );
            }
        }
    }
    let get = |suffix: &str| files.raw_metadata_native(&key(arch, suffix));
    let u = |suffix: &str, default: u32| -> Result<u32> {
        match get(suffix) {
            None => Ok(default),
            Some(V::U32(n)) => Ok(*n),
            _ => Err(format!("model saver requires UINT32 {arch}.{suffix}")),
        }
    };
    let f = |suffix: &str, default: f32| -> Result<f32> {
        match get(suffix) {
            None => Ok(default),
            Some(V::F32(n)) => Ok(*n),
            _ => Err(format!("model saver requires FLOAT32 {arch}.{suffix}")),
        }
    };
    let b = |suffix: &str, default: bool| -> Result<bool> {
        match get(suffix) {
            None => Ok(default),
            Some(V::Bool(n)) => Ok(*n),
            _ => Err(format!("model saver requires BOOL {arch}.{suffix}")),
        }
    };
    let layers = u("block_count", 0)? as usize;
    if !(1..=512).contains(&layers) {
        return Err("model saver layer count is outside 1..512".into());
    }
    let context = u("context_length", 0)?;
    let width = u("embedding_length", 0)?;
    let heads = u("attention.head_count", 0)?;
    let head_width = width.checked_div(heads).unwrap_or(0);
    let key_length = u("attention.key_length", head_width)?;
    let value_length = u("attention.value_length", head_width)?;
    let rotary = u("rope.dimension_count", key_length)?;
    let p = |suffix: &str, default: u32| -> Result<Option<V>> {
        if layers == 0 {
            return Ok(None);
        }
        let values = match get(suffix) {
            None => vec![V::U32(default); layers],
            Some(V::U32(n)) => vec![V::U32(*n); layers],
            Some(V::Array {
                element_type: 4,
                values,
            }) if values.len() == layers => values.clone(),
            _ => {
                return Err(format!(
                    "invalid model saver per-layer field {arch}.{suffix}"
                ));
            }
        };
        if values.iter().all(|v| v == &values[0]) {
            Ok(Some(values[0].clone()))
        } else {
            Ok(Some(array(4, values)))
        }
    };
    let scaling_type = get("rope.scaling.type")
        .and_then(V::as_c_string)
        .unwrap_or(b"linear")
        .to_vec();
    if !matches!(scaling_type.as_slice(), b"none" | b"linear") {
        return Err("model saver only has resolved none/linear RoPE hparams".into());
    }
    let factor = if get("rope.scaling.factor").is_some() {
        f("rope.scaling.factor", 0.0)?
    } else {
        f("rope.scale_linear", 0.0)?
    };
    let frequency = if factor == 0.0 { 1.0 } else { 1.0 / factor };
    let scaling_factor = if frequency == 1.0 {
        0.0
    } else {
        1.0 / frequency
    };
    let labels = match get("classifier.output_labels") {
        None => array(8, vec![]),
        Some(V::Array {
            element_type: 8,
            values,
        }) => array(8, values.clone()),
        _ => return Err("invalid model saver classifier labels".into()),
    };
    let mut output = Vec::new();
    output
        .try_reserve_exact(220)
        .map_err(|_| "model saver metadata allocation")?;
    output.push((b"general.architecture".to_vec(), string(arch.as_bytes())));
    let name = files
        .raw_metadata_native(b"general.name")
        .and_then(V::as_c_string)
        .unwrap_or(b"n/a");
    if !name.is_empty() {
        output.push((b"general.name".to_vec(), string(name)));
    }
    output.push((
        key(arch, "vocab_size"),
        V::U32(tokenizer.vocabulary_size() as u32),
    ));
    {
        let mut add = |suffix: &str, value: V| output.push((key(arch, suffix), value));
        add("context_length", V::U32(u("context_length", 0)?));
        add("embedding_length", V::U32(u("embedding_length", 0)?));
        let output_width = u("embedding_length_out", 0)?;
        if output_width != 0 {
            add("embedding_length_out", V::U32(output_width));
        }
        add("block_count", V::U32(u("block_count", 0)?));
        add("leading_dense_block_count", V::U32(0));
        if let Some(v) = p("feed_forward_length", 0)? {
            add("feed_forward_length", v);
        }
        if let Some(v) = if layers == 0 { None } else { Some(V::U32(0)) } {
            add("expert_feed_forward_length", v);
        }
        add("expert_latent_length", V::U32(0));
        add("moe_latent_size", V::U32(0));
        add("expert_shared_feed_forward_length", V::U32(0));
        add("expert_chunk_feed_forward_length", V::U32(0));
        if layers != 0 {
            for key in ["swiglu_clamp", "swiglu_clamp_exp", "swiglu_clamp_shexp"] {
                add(key, array(6, vec![V::F32(0.0); layers]));
            }
        }
        add("use_parallel_residual", V::Bool(false));
        add("expert_count", V::U32(u("expert_count", 0)?));
        add("expert_used_count", V::U32(0));
        add("expert_shared_count", V::U32(0));
        add("expert_group_count", V::U32(u("expert_group_count", 0)?));
        add(
            "expert_group_used_count",
            V::U32(u("expert_group_used_count", 0)?),
        );
        add("expert_weights_scale", V::F32(0.0));
        add("expert_weights_norm", V::Bool(false));
        add("expert_gating_func", V::U32(0));
        add("expert_group_scale", V::F32(0.05));
        add("experts_per_group", V::U32(0));
        add("moe_every_n_layers", V::U32(0));
        add(
            "nextn_predict_layers",
            V::U32(u("nextn_predict_layers", 0)?),
        );
        add("n_deepstack_layers", V::U32(0));
        add("deepstack_mapping", array(5, vec![V::I32(-1); 512]));
        add("pooling_type", V::U32(u("pooling_type", u32::MAX)?));
        add("logit_scale", V::F32(0.0));
        add("decoder_start_token_id", V::I32(-1));
        add("decoder_block_count", V::U32(0));
        add("attn_logit_softcapping", V::F32(50.0));
        add("router_logit_softcapping", V::F32(30.0));
        add("final_logit_softcapping", V::F32(30.0));
        add("swin_norm", V::Bool(false));
        add("rescale_every_n_layers", V::U32(0));
        add("time_mix_extra_dim", V::U32(0));
        add("time_decay_extra_dim", V::U32(0));
        add("residual_scale", V::F32(0.0));
        add("embedding_scale", V::F32(0.0));
        add("hrm.layers_per_stack", V::U32(0));
        add("hrm.h_cycles", V::U32(0));
        add("hrm.l_cycles", V::U32(0));
        add("hrm.prefix_lm", V::Bool(false));
        add("metis.pass_count", V::U32(0));
        add("metis.memory_length", V::U32(0));
        add("metis.route_length", V::U32(0));
        add("metis.continuation_logit_limit", V::F32(0.0));
        add("mudd.feed_forward_length", V::U32(0));
        add("mudd.tap_count", V::U32(0));
        add("token_shift_count", V::U32(2));
        add("interleave_moe_layer_step", V::U32(0));
        if let Some(v) = p("attention.head_count", 0)? {
            add("attention.head_count", v);
        }
        if let Some(v) = p("attention.head_count_kv", heads)? {
            add("attention.head_count_kv", v);
        }
        add("attention.max_alibi_bias", V::F32(0.0));
        add("attention.clamp_kqv", V::F32(0.0));
        add("attention.key_length", V::U32(key_length));
        add("attention.value_length", V::U32(value_length));
        add(
            "attention.layer_norm_epsilon",
            V::F32(if arch == "bert" {
                f("attention.layer_norm_epsilon", 0.0)?
            } else {
                0.0
            }),
        );
        add(
            "attention.layer_norm_rms_epsilon",
            V::F32(if matches!(arch, "llama" | "qwen2" | "qwen3") {
                f("attention.layer_norm_rms_epsilon", 0.0)?
            } else {
                0.0
            }),
        );
        add("post_norm_epsilon", V::F32(0.0));
        add("attention.group_norm_epsilon", V::F32(0.0));
        add("attention.group_norm_groups", V::U32(0));
        add("attention.value_expert_count", V::U32(0));
        add("attention.value_expert_used_count", V::U32(0));
        add("attention.causal", V::Bool(b("attention.causal", true)?));
        add("attention.q_lora_rank", V::U32(0));
        add("attention.kv_lora_rank", V::U32(0));
        add("attention.decay_lora_rank", V::U32(0));
        add("attention.iclr_lora_rank", V::U32(0));
        add("attention.value_residual_mix_lora_rank", V::U32(0));
        add("attention.gate_lora_rank", V::U32(0));
        add("attention.relative_buckets_count", V::U32(0));
        if let Some(v) = if layers == 0 { None } else { Some(V::U32(1)) } {
            add("attention.rope_pattern", v);
        }
        add("attention.sliding_window", V::U32(0));
        add("attention.scale", V::F32(0.0));
        add("attention.xsa_epsilon", V::F32(0.0));
        add("attention.output_scale", V::F32(0.0));
        add("attention.value_scale", V::F32(0.0));
        add("attention.temperature_length", V::U32(0));
        add("attention.temperature_scale", V::F32(0.0));
        add("attention.key_length_mla", V::U32(0));
        add("attention.value_length_mla", V::U32(0));
        add(
            "attention.key_length_swa",
            V::U32(u("attention.key_length_swa", key_length)?),
        );
        add(
            "attention.value_length_swa",
            V::U32(u("attention.value_length_swa", value_length)?),
        );
        add("attention.key_length_mla_swa", V::U32(0));
        add("attention.value_length_mla_swa", V::U32(0));
        add("attention.kv_lora_rank_swa", V::U32(0));
        add("attention.indexer.head_count", V::U32(0));
        add("attention.indexer.key_length", V::U32(0));
        add("attention.indexer.top_k", V::U32(0));
        add("attention.indexer.block_size", V::U32(0));
        add("attention.indexer.kpool", V::U32(0));
        add("attention.indexer.kpool_select_tail", V::Bool(true));
        add("attention.indexer.local_blocks", V::U32(0));
        if let Some(v) = if layers == 0 { None } else { Some(V::U32(0)) } {
            add("attention.indexer.types", v);
        }
        if let Some(v) = if layers == 0 { None } else { Some(V::U32(0)) } {
            add("attention.recurrent_layers", v);
        }
        add("attention.output_group_count", V::U32(0));
        add("attention.output_lora_rank", V::U32(0));
        add("attention.pass_lora_rank", V::U32(0));
        add("attention.compress_rope_freq_base", V::F32(0.0));
        if let Some(v) = if layers == 0 { None } else { Some(V::U32(0)) } {
            add("attention.compress_ratios", v);
        }
        add("hyper_connection.count", V::U32(0));
        add("hyper_connection.sinkhorn_iterations", V::U32(0));
        add("hyper_connection.epsilon", V::F32(0.0));
        add("hyper_connection.magnitude", V::F32(0.0));
        add("hash_layer_count", V::U32(0));
        add("hyper_connection.low_rank", V::U32(0));
        add("rope.dimension_count", V::U32(rotary));
        add(
            "rope.dimension_count_swa",
            V::U32(u("rope.dimension_count_swa", rotary)?),
        );
        add("rope.dimension_sections", array(5, vec![V::I32(0); 4]));
        add("rope.section_order", string(b"tyxz"));
        add("rope.freq_base", V::F32(f("rope.freq_base", 10000.0)?));
        add("rope.freq_base_swa", V::F32(10000.0));
        add("rope.scaling.type", string(&scaling_type));
        add("rope.scaling.factor", V::F32(scaling_factor));
        add(
            "rope.scaling.attn_factor",
            V::F32(f("rope.scaling.attn_factor", 1.0)?),
        );
        add(
            "rope.scaling.original_context_length",
            V::U32(u("rope.scaling.original_context_length", context)?),
        );
        add(
            "rope.scaling.finetuned",
            V::Bool(b("rope.scaling.finetuned", false)?),
        );
        add("rope.scaling.yarn_log_multiplier", V::F32(0.0));
        add("rope.scaling.yarn_ext_factor", V::F32(-1.0));
        add("rope.scaling.yarn_attn_factor", V::F32(1.0));
        add("rope.scaling.yarn_beta_fast", V::F32(32.0));
        add("rope.scaling.yarn_beta_slow", V::F32(1.0));
        add("ssm.inner_size", V::U32(0));
        add("ssm.conv_kernel", V::U32(0));
        add("ssm.state_size", V::U32(0));
        add("ssm.time_step_rank", V::U32(0));
        add("ssm.group_count", V::U32(0));
        add("ssm.dt_b_c_rms", V::Bool(false));
        add("ssm.norm_epsilon", V::F32(0.0));
        add("kda.head_dim", V::U32(0));
        add("kda.safe_gate", V::Bool(false));
        add("kda.gate_lower_bound", V::F32(f32::NEG_INFINITY));
        add("wkv.head_size", V::U32(0));
    }
    append_vocab(&mut output, files, tokenizer)?;
    {
        let mut add = |suffix: &str, value: V| output.push((key(arch, suffix), value));
        add("posnet.embedding_length", V::U32(0));
        add("posnet.block_count", V::U32(0));
        add("convnext.embedding_length", V::U32(0));
        add("convnext.block_count", V::U32(0));
        add("classifier.output_labels", labels);
        add("shortconv.l_cache", V::U32(0));
        add("xielu.alpha_n", array(6, vec![V::F32(0.0); 512]));
        add("xielu.alpha_p", array(6, vec![V::F32(0.0); 512]));
        add("xielu.beta", array(6, vec![V::F32(0.0); 512]));
        add("xielu.eps", array(6, vec![V::F32(0.0); 512]));
        add("attn_res.block_size", V::U32(0));
        add("activation.situ_beta", V::F32(1.0));
        add("activation.situ_linear_beta", V::F32(0.0));
        add("dense_2_feat_in", V::U32(0));
        add("dense_2_feat_out", V::U32(0));
        add("dense_3_feat_in", V::U32(0));
        add("dense_3_feat_out", V::U32(0));
    }
    Ok(output)
}
fn append_vocab(output: &mut Metadata, files: &GgufSet, tokenizer: &Tokenizer) -> Result<()> {
    let get = |key: &str| files.raw_metadata_native(key.as_bytes());
    let model = get("tokenizer.ggml.model")
        .and_then(V::as_c_string)
        .ok_or("missing saved tokenizer model")?;
    let pre = if model == b"gemma4" {
        &b"gemma4"[..]
    } else {
        get("tokenizer.ggml.pre")
            .and_then(V::as_c_string)
            .unwrap_or(b"")
    };
    if model == b"t5"
        && get("tokenizer.ggml.precompiled_charsmap")
            .and_then(V::as_array)
            .is_some_and(|v| !v.is_empty())
    {
        // The frozen saver instantiates its unsupported vector<char> overload
        // and aborts here. Keep this undefined domain a checked error.
        return Err("frozen model saver cannot serialize a nonempty UGM charsmap".into());
    }
    let mut tokens = Vec::new();
    let mut scores = Vec::new();
    let mut types = Vec::new();
    let n = tokenizer.vocabulary_size();
    for buffer in [&mut tokens, &mut scores, &mut types] {
        buffer
            .try_reserve_exact(n)
            .map_err(|_| "model saver vocabulary allocation")?;
    }
    for id in 0..n {
        if tokenizer.vocab_type() as i32 == 0 {
            tokens.push(string(b""));
            scores.push(V::F32(0.0));
            types.push(V::I32(0));
        } else {
            let (text, score, _) = tokenizer
                .token_info(id as i32)
                .ok_or("missing saved token")?;
            let attr = tokenizer
                .token_attributes(id as i32)
                .ok_or("missing saved token attributes")?;
            let kind = match attr {
                1 => 2,
                2 => 5,
                4 => 1,
                8 => 3,
                16 => 4,
                32 => 6,
                _ => 0,
            };
            tokens.push(string(text.as_bytes()));
            scores.push(V::F32(score));
            types.push(V::I32(kind));
        }
    }
    let mut add =
        |key: &str, value: V| output.push((format!("tokenizer.ggml.{key}").into_bytes(), value));
    if !model.is_empty() {
        add("model", string(model));
    }
    if !pre.is_empty() {
        add("pre", string(pre));
    }
    add("tokens", array(8, tokens));
    add("token_type", array(5, types));
    add("token_type_count", V::U32(tokenizer.token_type_count()));
    add("scores", array(6, scores));
    // The source retains the first rank of each (first, second) pair. A malformed
    // merge resolves to ("", ""), and holes in the rank array remain empty.
    let mut ranked = BTreeMap::<(Vec<u8>, Vec<u8>), usize>::new();
    if tokenizer.vocab_type() as i32 == 2
        && let Some(values) = get("tokenizer.ggml.merges").and_then(V::as_array)
    {
        for (rank, value) in values.iter().enumerate() {
            let word = value.as_c_string().ok_or("non-string saved BPE merge")?;
            let pair = if let Some(pos) = word
                .iter()
                .enumerate()
                .skip(1)
                .find_map(|(i, b)| (*b == b' ').then_some(i))
            {
                (word[..pos].to_vec(), word[pos + 1..].to_vec())
            } else {
                (vec![], vec![])
            };
            ranked.entry(pair).or_insert(rank);
        }
    }
    let mut merges = vec![string(b""); ranked.values().copied().max().map_or(0, |n| n + 1)];
    for ((mut first, second), rank) in ranked {
        first.push(b' ');
        first.extend(second);
        merges[rank] = V::String(first);
    }
    add("merges", array(8, merges));
    for (name, id) in [
        ("bos_token_id", tokenizer.bos_id),
        ("eos_token_id", tokenizer.eos_id),
        ("eot_token_id", tokenizer.eot_id),
        ("eom_token_id", tokenizer.eom_id),
        ("unknown_token_id", tokenizer.unk_id),
        ("seperator_token_id", tokenizer.sep_id),
        ("padding_token_id", tokenizer.pad_id),
    ] {
        if id != -1 {
            add(name, V::U32(id as u32));
        }
    }
    add("add_bos_token", V::Bool(tokenizer.add_bos));
    add("add_eos_token", V::Bool(tokenizer.add_eos));
    add("add_sep_token", V::Bool(tokenizer.add_sep));
    add("add_space_prefix", V::Bool(tokenizer.add_space_prefix));
    let remove = if tokenizer.vocab_type() as i32 == 0 {
        false
    } else {
        get("tokenizer.ggml.remove_extra_whitespaces")
            .and_then(V::as_bool)
            .unwrap_or(false)
    };
    add("remove_extra_whitespaces", V::Bool(remove));
    add("clean_spaces", V::Bool(tokenizer.clean_spaces));
    for (name, id) in [
        ("fim_pre_token_id", tokenizer.fim_pre_id),
        ("fim_suf_token_id", tokenizer.fim_suf_id),
        ("fim_mid_token_id", tokenizer.fim_mid_id),
        ("fim_pad_token_id", tokenizer.fim_pad_id),
        ("fim_rep_token_id", tokenizer.fim_rep_id),
        ("fim_sep_token_id", tokenizer.fim_sep_id),
    ] {
        if id != -1 {
            add(name, V::U32(id as u32));
        }
    }
    Ok(())
}
