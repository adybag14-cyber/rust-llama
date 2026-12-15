use super::*;
use std::sync::Barrier;

#[test]
fn all_six_real_cache_entries_are_reused_then_released() {
    let cache = QuantizationCache::new();
    for dtype in [DType::IQ2_XXS, DType::IQ2_XS, DType::IQ1_S, DType::IQ2_S] {
        let first = cache.iq12(dtype).unwrap();
        cache.initialize(dtype).unwrap();
        let second = cache.iq12(dtype).unwrap();
        assert!(Arc::ptr_eq(&first, &second));
        if dtype == DType::IQ1_S {
            let medium = cache.iq12(DType::IQ1_M).unwrap();
            assert!(Arc::ptr_eq(&first, &medium));
        }
    }
    for dtype in [DType::IQ3_XXS, DType::IQ3_S] {
        let first = cache.iq3(dtype).unwrap();
        cache.initialize(dtype).unwrap();
        assert!(Arc::ptr_eq(&first, &cache.iq3(dtype).unwrap()));
    }
    let tables = cache.lock();
    let iq12 = tables
        .iq12
        .each_ref()
        .map(|slot| Arc::downgrade(slot.as_ref().unwrap()));
    let iq3 = tables
        .iq3
        .each_ref()
        .map(|slot| Arc::downgrade(slot.as_ref().unwrap()));
    drop(tables);
    cache.free();
    assert!(iq12.iter().all(|weak| weak.upgrade().is_none()));
    assert!(iq3.iter().all(|weak| weak.upgrade().is_none()));
    let tables = cache.lock();
    assert!(tables.iq12.iter().all(Option::is_none));
    assert!(tables.iq3.iter().all(Option::is_none));
    drop(tables);
    cache.free();
}

#[test]
fn free_detaches_ownership_without_invalidating_an_active_reader() {
    let cache = Arc::new(QuantizationCache::new());
    let lease = cache.iq12(DType::IQ2_XXS).unwrap();
    let weak = Arc::downgrade(&lease);
    let before = lease.levels[0];
    let ready = Arc::new(Barrier::new(2));
    let finish = Arc::new(Barrier::new(2));
    let worker_ready = Arc::clone(&ready);
    let worker_finish = Arc::clone(&finish);
    let worker = std::thread::spawn(move || {
        worker_ready.wait();
        worker_finish.wait();
        assert_eq!(lease.levels[0], before);
        assert_eq!(lease.index(0), Some(0));
    });
    ready.wait();
    cache.free();
    let new = cache.iq12(DType::IQ2_XXS).unwrap();
    assert!(!Arc::ptr_eq(&new, &weak.upgrade().unwrap()));
    cache.free();
    drop(new);
    assert!(weak.upgrade().is_some());
    finish.wait();
    worker.join().unwrap();
    assert!(weak.upgrade().is_none());
}

#[test]
fn poisoned_mutex_recovers_only_complete_entries_and_can_still_free() {
    let cache = QuantizationCache::new();
    let lease = cache.iq3(DType::IQ3_XXS).unwrap();
    let weak = Arc::downgrade(&lease);
    let result = std::panic::catch_unwind(|| {
        let _guard = cache.tables.lock().unwrap();
        panic!("simulate an interrupted unpublished table build");
    });
    assert!(result.is_err());
    assert!(cache.tables.is_poisoned());
    assert!(Arc::ptr_eq(&lease, &cache.iq3(DType::IQ3_XXS).unwrap()));
    assert!(!cache.tables.is_poisoned());
    cache.free();
    drop(lease);
    assert!(weak.upgrade().is_none());
    cache.initialize(DType::IQ3_XXS).unwrap();
    assert!(cache.lock().iq3[0].is_some());
}

#[test]
fn ordinary_types_have_no_dynamic_table_and_wrong_table_requests_preserve_state() {
    let cache = QuantizationCache::new();
    for dtype in DType::ALL {
        if !matches!(
            dtype,
            DType::IQ2_XXS
                | DType::IQ2_XS
                | DType::IQ2_S
                | DType::IQ1_S
                | DType::IQ1_M
                | DType::IQ3_XXS
                | DType::IQ3_S
        ) {
            cache.initialize(dtype).unwrap();
        }
    }
    let tables = cache.lock();
    assert!(tables.iq12.iter().all(Option::is_none));
    assert!(tables.iq3.iter().all(Option::is_none));
    drop(tables);
    let lease = cache.iq3(DType::IQ3_S).unwrap();
    assert!(matches!(
        cache.iq12(DType::F32),
        Err(QuantError::UnsupportedQuantization(DType::F32))
    ));
    assert!(matches!(
        cache.iq3(DType::IQ1_M),
        Err(QuantError::UnsupportedQuantization(DType::IQ1_M))
    ));
    assert!(Arc::ptr_eq(&lease, &cache.iq3(DType::IQ3_S).unwrap()));
}
