//! Candidate-only admission checks. Authored but not compiled or executed.
//! Included by serial_loader.rs; source adoption and execution remain root-owned.
use super::*;

fn metadata(family: &str) -> BTreeMap<String, Value> {
    let mut m = BTreeMap::new();
    for (name, value) in [
        ("block_count", 2),
        ("context_length", 128),
        ("embedding_length", 32),
        ("feed_forward_length", 64),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 2),
    ] {
        m.insert(format!("{family}.{name}"), Value::U32(value));
    }
    let epsilon = if matches!(family, "orion" | "codeshell") {
        "attention.layer_norm_epsilon"
    } else {
        "attention.layer_norm_rms_epsilon"
    };
    m.insert(format!("{family}.{epsilon}"), Value::F32(1e-5));
    if family == "granite" {
        m.insert("granite.logit_scale".into(), Value::F32(1.0));
    }
    m
}
fn resolved(name: &str, m: &BTreeMap<String, Value>) -> Result<SerialConfig> {
    Ok(resolve_config(
        m,
        family_for_name(name).unwrap(),
        512,
        &LoadOptions::default(),
    )?
    .0)
}

#[test]
fn names_are_closed_and_retain_each_family_identity() {
    for name in [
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
        let family = family_for_name(name).unwrap();
        assert_eq!(family.name(), name);
        assert_eq!(resolved(name, &metadata(name)).unwrap().family.name(), name);
    }
    for name in [
        "llama",
        "granitemoe",
        "granitehybrid",
        "granite_swa",
        "minicpm3",
        "InternLM2",
        "",
    ] {
        assert!(family_for_name(name).is_none(), "false alias {name}");
    }
}
#[test]
fn affine_and_rms_epsilon_are_distinct_required_keys() {
    for name in ["orion", "codeshell", "arcee"] {
        let mut m = metadata(name);
        let expected = if name == "arcee" {
            "attention.layer_norm_rms_epsilon"
        } else {
            "attention.layer_norm_epsilon"
        };
        m.remove(&format!("{name}.{expected}"));
        m.insert(
            format!("{name}.attention.layer_norm_other_epsilon"),
            Value::F32(1e-5),
        );
        assert!(resolved(name, &m).is_err());
    }
}
#[test]
fn only_granite_consumes_attention_scale() {
    for name in [
        "xverse",
        "internlm2",
        "exaone",
        "smollm3",
        "minicpm",
        "arcee",
        "orion",
        "codeshell",
    ] {
        let mut m = metadata(name);
        m.insert(
            format!("{name}.attention.scale"),
            Value::String("source ignores this key".into()),
        );
        assert!(resolved(name, &m).unwrap().attention_scale.is_none());
    }
    let mut m = metadata("granite");
    m.insert("granite.attention.scale".into(), Value::F32(0.0));
    assert!(resolved("granite", &m).unwrap().attention_scale.is_none());
    m.insert("granite.attention.scale".into(), Value::F32(0.625));
    assert_eq!(
        resolved("granite", &m).unwrap().attention_scale,
        Some(0.625)
    );
    m.insert("granite.attention.scale".into(), Value::F64(0.625));
    assert!(resolved("granite", &m).is_err());
}
#[test]
fn minicpm_defaults_and_zero_scale_operations_remain_explicit() {
    let mut m = metadata("minicpm");
    let config = resolved("minicpm", &m).unwrap();
    let scales = config.scales.unwrap();
    assert_eq!(scales.embedding.to_bits(), 12.0_f32.to_bits());
    assert_eq!(scales.logit.to_bits(), 8.0_f32.to_bits());
    assert_eq!(scales.residual.to_bits(), 0.98994946_f32.to_bits());
    for key in ["embedding_scale", "residual_scale"] {
        m.insert(format!("minicpm.{key}"), Value::F32(-0.0));
    }
    let scales = resolved("minicpm", &m).unwrap().scales.unwrap();
    assert_eq!(scales.embedding.to_bits(), (-0.0_f32).to_bits());
    assert_eq!(scales.residual.to_bits(), (-0.0_f32).to_bits());
    m.insert("minicpm.logit_scale".into(), Value::F32(0.0));
    assert!(resolved("minicpm", &m).is_err());
    let mut granite = metadata("granite");
    granite.remove("granite.logit_scale");
    assert!(resolved("granite", &granite).is_err());
}
#[test]
fn granite_rotary_switch_and_minicpm_override_differ() {
    for (name, enabled) in [("granite", false), ("minicpm", true), ("xverse", true)] {
        let mut m = metadata(name);
        m.insert(format!("{name}.rope.scaling.finetuned"), Value::Bool(false));
        assert_eq!(resolved(name, &m).unwrap().rope_enabled, enabled);
        m.insert(format!("{name}.rope.scaling.finetuned"), Value::U32(0));
        assert!(resolved(name, &m).is_err());
    }
}
#[test]
fn rotary_factor_precedence_none_and_original_context_zero() {
    let mut m = metadata("exaone");
    m.insert("exaone.rope.scale_linear".into(), Value::F32(4.0));
    assert_eq!(resolved("exaone", &m).unwrap().rope.frequency_scale, 0.25);
    m.insert("exaone.rope.scaling.factor".into(), Value::F32(2.0));
    assert_eq!(resolved("exaone", &m).unwrap().rope.frequency_scale, 0.5);
    m.insert(
        "exaone.rope.scale_linear".into(),
        Value::String("shadowed legacy value".into()),
    );
    assert_eq!(resolved("exaone", &m).unwrap().rope.frequency_scale, 0.5);
    m.insert(
        "exaone.rope.scaling.type".into(),
        Value::String("none".into()),
    );
    m.insert(
        "exaone.rope.scaling.original_context_length".into(),
        Value::U32(0),
    );
    let rope = resolved("exaone", &m).unwrap().rope;
    assert_eq!(rope.frequency_scale, 1.0);
    assert_eq!(rope.original_context, 128);
}
#[test]
fn uniform_array_admission_rejects_heterogeneity_and_coercion() {
    let mut m = metadata("xverse");
    let key = "xverse.feed_forward_length";
    m.insert(
        key.into(),
        Value::Array {
            element_type: 4,
            values: vec![Value::U32(64), Value::U32(64)],
        },
    );
    assert_eq!(resolved("xverse", &m).unwrap().feed_forward, 64);
    for values in [
        vec![Value::U32(64)],
        vec![Value::U32(64), Value::U32(96)],
        vec![Value::U32(64), Value::I32(64)],
    ] {
        m.insert(
            key.into(),
            Value::Array {
                element_type: 4,
                values,
            },
        );
        assert!(resolved("xverse", &m).is_err());
    }
    m.insert(key.into(), Value::I32(64));
    assert!(resolved("xverse", &m).is_err());
}
#[test]
fn dense_only_excludes_experts_and_active_deepstack() {
    for key in [
        "expert_count",
        "expert_group_count",
        "expert_used_count",
        "expert_shared_feed_forward_length",
    ] {
        let mut m = metadata("granite");
        m.insert(format!("granite.{key}"), Value::U32(1));
        assert!(resolved("granite", &m).is_err());
    }
    let mut m = metadata("granite");
    m.insert(
        "granite.deepstack_mapping".into(),
        Value::Array {
            element_type: 5,
            values: vec![Value::I32(-1), Value::I32(-2)],
        },
    );
    assert!(resolved("granite", &m).is_ok());
    m.insert(
        "granite.deepstack_mapping".into(),
        Value::Array {
            element_type: 4,
            values: vec![Value::U32(u32::MAX), Value::U32(0)],
        },
    );
    assert!(resolved("granite", &m).is_err());
}
#[test]
fn geometry_and_noncausal_paths_are_checked_before_allocation() {
    for (key, value) in [
        ("attention.key_length", Value::U32(6)),
        ("attention.value_length", Value::U32(10)),
        ("rope.dimension_count", Value::U32(4)),
        ("attention.causal", Value::Bool(false)),
        ("block_count", Value::U32(513)),
        ("pooling_type", Value::U32(1)),
    ] {
        let mut m = metadata("orion");
        m.insert(format!("orion.{key}"), value);
        assert!(resolved("orion", &m).is_err(), "{key}");
    }
}
