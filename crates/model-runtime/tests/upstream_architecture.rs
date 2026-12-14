use llama_model_runtime::registry::{self, ARCHITECTURES, EXTENSIONS};
use std::collections::BTreeSet;

#[test]
fn every_current_source_discriminant_round_trips_without_renumbering_the_base() {
    let table = include_str!("../../../fixtures/inference/upstream-architecture/ids.tsv");
    let mut ids = BTreeSet::new();
    let mut changed = 0;
    for (expected, row) in table.lines().skip(1).enumerate() {
        let (number, name) = row.split_once('\t').unwrap();
        let ordinal = number.parse::<u16>().unwrap();
        assert_eq!(ordinal as usize, expected);
        let entry = registry::from_upstream_4a32c88f(ordinal).unwrap();
        assert_eq!(entry.name, name);
        assert!(ids.insert(entry.id));
        assert_eq!(registry::by_id(entry.id).unwrap().name, name);
        assert_eq!(registry::upstream_id_4a32c88f(name), Some(ordinal));
        if entry.id < 0x8000 {
            assert_eq!(ARCHITECTURES[entry.id as usize].name, name);
            changed += usize::from(ordinal != entry.id);
        } else {
            assert_eq!(EXTENSIONS[(entry.id - 0x8000) as usize].name, name);
        }
    }
    assert_eq!(ids.len(), 188);
    assert_eq!(changed, 136);
    assert!(registry::from_upstream_4a32c88f(188).is_none());
    assert!(registry::upstream_id_4a32c88f("not_a_model").is_none());
    assert!(registry::by_id(173).is_none());
    assert!(registry::by_id(0x8010).is_none());
    assert!(registry::by_name("ergo").is_some());
    assert!(registry::require_execution_slice("ergo").is_err());
}

#[test]
fn clef2_insertion_is_scoped_to_the_new_source_enum() {
    let table = include_str!("../../../fixtures/inference/upstream-architecture/ids-e1d0e16f.tsv");
    let mut seen = BTreeSet::new();
    for (index, row) in table.lines().skip(1).enumerate() {
        let (number, name) = row.split_once('\t').unwrap();
        let ordinal = number.parse::<u16>().unwrap();
        assert_eq!(ordinal as usize, index);
        let entry = registry::from_upstream_e1d0e16f(ordinal).unwrap();
        assert_eq!(entry.name, name);
        assert!(seen.insert(entry.id));
        assert_eq!(registry::upstream_id_e1d0e16f(name), Some(ordinal));
        assert_eq!(registry::by_name(name).unwrap().id, entry.id);
    }
    assert_eq!(seen.len(), 189);
    assert_eq!(registry::upstream_id_4a32c88f("clef2"), None);
    assert_eq!(registry::upstream_id_4a32c88f("vllm-decision2"), Some(38));
    assert_eq!(registry::upstream_id_e1d0e16f("vllm-decision2"), Some(39));
    assert_eq!(registry::upstream_id_e1d0e16f("CLEF2"), None);
    assert!(registry::from_upstream_e1d0e16f(189).is_none());
    assert!(registry::from_upstream_e1d0e16f(u16::MAX).is_none());
    assert_eq!(registry::by_id(0x800f).unwrap().name, "clef2");
    assert!(registry::require_execution_slice("clef2").is_err());
}
