#![cfg(all(
    target_arch = "x86_64",
    any(
        all(target_os = "windows", target_env = "msvc"),
        all(target_os = "linux", target_env = "gnu")
    )
))]
#[path = "common/flash_rows_fixture.rs"]
mod fixture;
use llama_quant::flash_attention::{Branch, ExecutionMode, KvRows, Limits, Plan, Selection};

fn different(actual: &[f32], expected: &[u8]) -> (usize, usize, Option<(usize, u32, u32)>) {
    assert_eq!(actual.len() * 4, expected.len());
    let mut changed = 0;
    let mut finite = 0;
    let mut first = None;
    for (index, (value, bytes)) in actual.iter().zip(expected.as_chunks::<4>().0).enumerate() {
        let native = u32::from_le_bytes(*bytes);
        if value.to_bits() != native {
            changed += 1;
            finite += usize::from(value.is_finite() && f32::from_bits(native).is_finite());
            first.get_or_insert((index, value.to_bits(), native));
        }
    }
    (changed, finite, first)
}
#[test]
fn original_row_map_graphs_match_default_and_reference_with_real_workers() {
    let cases = fixture::load();
    let mut total = 0;
    let mut failing = 0;
    let mut changed = 0;
    let mut finite_changed = 0;
    let mut details = Vec::new();
    for case in &cases {
        for force in [false, true] {
            let mut params = case.params;
            params.force_reference = force;
            let plan = Plan::new_with_rows(case.inputs, case.rows, params).unwrap();
            assert_ne!(plan.branch(), Branch::SplitKv);
            let result = plan.execute(Selection::All, Limits::default()).unwrap();
            assert_eq!(result.shape, case.shape, "{}", case.name);
            assert_eq!(result.stats.configured_workers, params.workers);
            assert_eq!(result.stats.completed_partitions, params.workers);
            assert_eq!(result.stats.worker_threads, params.workers);
            assert_eq!(result.stats.mode, ExecutionMode::ScopedWorkers);
            let expected = if force { case.forced } else { case.expected };
            let (count, finite, first) = different(&result.values, expected);
            total += result.values.len();
            if count != 0 {
                failing += 1;
                changed += count;
                finite_changed += finite;
                if details.len() < 80 {
                    details.push(format!("{} {} force={force}: {count} differing ({finite} finite), first {first:08x?}", case.cohort, case.name));
                }
            }
        }
    }
    println!(
        "{} original row-map graphs, default and forced-reference: {total} F32 words, {failing} failing cases, {changed} changed words, {finite_changed} finite changes",
        cases.len()
    );
    assert_eq!(total, 2_119_032);
    assert_eq!(failing, 0, "{}", details.join("\n"));
}
#[test]
fn selected_rows_keep_full_row_map_batch_and_mask_geometry() {
    let cases = fixture::load();
    let mut checked = 0;
    let mut details = Vec::new();
    for case in &cases {
        let [_, queries, heads, batches] = case.inputs.q.shape();
        let coordinates = [
            (0, 0, 0),
            (queries - 1, heads - 1, batches - 1),
            (queries / 2, heads / 2, 0),
        ];
        let plan = Plan::new_with_rows(case.inputs, case.rows, case.params).unwrap();
        for (query, head, batch) in coordinates {
            let output = plan
                .execute_serial_partitions(Selection::Row { query, head, batch }, Limits::default())
                .unwrap();
            assert_eq!(output.stats.worker_threads, 1);
            let width = case.shape[0];
            let offset = ((batch * queries + query) * heads + head) * width * 4;
            let (count, _, first) =
                different(&output.values, &case.expected[offset..offset + width * 4]);
            checked += width;
            if count > 0 && details.len() < 80 {
                details.push(format!(
                    "{} ({query},{head},{batch}): {count} changed, {first:08x?}",
                    case.name
                ));
            }
        }
    }
    println!("Original row-map selected-row comparisons: {checked}");
    assert!(checked > 10_000);
    assert!(details.is_empty(), "{}", details.join("\n"));
}
#[test]
fn typed_and_offset_row_map_storage_preserve_original_words() {
    let cases = fixture::load();
    let mut checked = 0;
    for case in cases.iter().step_by(11) {
        let raw = case.raw_inputs.last().unwrap();
        let mut words = vec![77_i32, -99, 55];
        words.extend(
            raw.raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&bytes| i32::from_le_bytes(bytes)),
        );
        let rows = KvRows::from_i32(&words, case.rows.shape(), 12).unwrap();
        let result = Plan::new_with_rows(case.inputs, rows, case.params)
            .unwrap()
            .execute(Selection::All, Limits::default())
            .unwrap();
        assert_eq!(
            different(&result.values, case.expected).0,
            0,
            "{}",
            case.name
        );
        let mut bytes = vec![0xa5_u8; 12];
        bytes.extend_from_slice(raw.raw);
        let rows = KvRows::from_bytes(&bytes, case.rows.shape(), 12).unwrap();
        let selected = Plan::new_with_rows(case.inputs, rows, case.params)
            .unwrap()
            .execute_serial_partitions(
                Selection::Row {
                    query: 0,
                    head: 0,
                    batch: 0,
                },
                Limits::default(),
            )
            .unwrap();
        assert_eq!(
            different(&selected.values, &case.expected[..case.shape[0] * 4]).0,
            0,
            "{}",
            case.name
        );
        checked += result.values.len() + selected.values.len();
    }
    println!("Original typed/offset row-map comparisons: {checked}");
    assert!(checked > 10_000);
}

#[test]
fn original_tiled_gemm_nan_position_controls_match_dense_and_mapped_paths() {
    let cases = fixture::load_gemm_order();
    let mut total = 0;
    let mut failing = 0;
    let mut changed = 0;
    let mut details = Vec::new();
    for case in &cases {
        for force in [false, true] {
            let params = llama_quant::flash_attention::Params {
                force_reference: force,
                ..case.params
            };
            for mapped in [false, true] {
                let plan = if mapped {
                    Plan::new_with_rows(case.inputs, case.rows, params)
                } else {
                    Plan::new(case.inputs, params)
                }
                .unwrap();
                let result = plan.execute(Selection::All, Limits::default()).unwrap();
                let expected = if force { case.forced } else { case.expected };
                let (count, _, first) = different(&result.values, expected);
                total += result.values.len();
                if count > 0 {
                    failing += 1;
                    changed += count;
                    if details.len() < 80 {
                        details.push(format!(
                            "{} force={force} mapped={mapped}: {count} changed, first {first:08x?}",
                            case.name
                        ));
                    }
                }
            }
        }
    }
    println!(
        "{} original tiled GEMM position controls and independent dense controls, default and forced: {total} F32 words, {failing} failing comparisons, {changed} changed words",
        cases.len()
    );
    assert_eq!(total, 1_449_432);
    assert_eq!(failing, 0, "{}", details.join("\n"));
}

#[test]
fn original_tiled_qk_nan_channel_controls_match_dense_and_mapped_paths() {
    let cases = fixture::load_qk_order();
    let mut total = 0;
    let mut failing = 0;
    let mut changed = 0;
    let mut details = Vec::new();
    for case in &cases {
        for force in [false, true] {
            let params = llama_quant::flash_attention::Params {
                force_reference: force,
                ..case.params
            };
            for mapped in [false, true] {
                let plan = if mapped {
                    Plan::new_with_rows(case.inputs, case.rows, params)
                } else {
                    Plan::new(case.inputs, params)
                }
                .unwrap();
                let result = plan.execute(Selection::All, Limits::default()).unwrap();
                let expected = if force { case.forced } else { case.expected };
                let (count, _, first) = different(&result.values, expected);
                total += result.values.len();
                if count > 0 {
                    failing += 1;
                    changed += count;
                    if details.len() < 80 {
                        details.push(format!(
                            "{} force={force} mapped={mapped}: {count} changed, first {first:08x?}",
                            case.name
                        ));
                    }
                }
            }
        }
    }
    println!(
        "{} original tiled QK channel controls and independent dense controls, default and forced: {total} F32 words, {failing} failing comparisons, {changed} changed words",
        cases.len()
    );
    assert_eq!(total, 720_384);
    assert_eq!(failing, 0, "{}", details.join("\n"));
}

#[test]
fn persistent_workers_replay_original_mapped_branches_and_exceptional_words() {
    use llama_quant::threadpool::ThreadPool;
    use std::collections::BTreeSet;
    let mut selected = BTreeSet::new();
    let mut branches = [false; 2];
    let mut words = 0;
    for case in fixture::load() {
        let plan = Plan::new_with_rows(case.inputs, case.rows, case.params).unwrap();
        let branch = match plan.branch() {
            Branch::OneChunk => 0,
            Branch::Tiled => 1,
            Branch::SplitKv => panic!("source row maps do not select split-KV"),
        };
        let exceptional = case
            .expected
            .as_chunks::<4>()
            .0
            .iter()
            .any(|bytes| !f32::from_bits(u32::from_le_bytes(*bytes)).is_finite());
        let key = (
            branch,
            case.params.workers,
            case.inputs.k.dtype() == llama_quant::DType::F16,
            case.inputs.v.dtype() == llama_quant::DType::F16,
            exceptional,
        );
        if !selected.insert(key) {
            continue;
        }
        branches[branch] = true;
        let pool = ThreadPool::new(case.params.workers, 0, true).unwrap();
        for force in [false, true] {
            let params = llama_quant::flash_attention::Params {
                force_reference: force,
                ..case.params
            };
            let result = Plan::new_with_rows(case.inputs, case.rows, params)
                .unwrap()
                .execute_with_threadpool(Selection::All, Limits::default(), &pool)
                .unwrap();
            assert_eq!(result.stats.mode, ExecutionMode::PersistentWorkers);
            assert_eq!(result.stats.worker_threads, params.workers);
            assert_eq!(result.stats.completed_partitions, params.workers);
            assert_eq!(result.shape, case.shape);
            assert_eq!(
                different(
                    &result.values,
                    if force { case.forced } else { case.expected }
                )
                .0,
                0,
                "{} persistent mapped force={force}",
                case.name
            );
            words += result.values.len();
        }
    }
    assert_eq!(branches, [true; 2]);
    println!(
        "Persistent mapped: {} original graphs, {words} exact default/forced words",
        selected.len()
    );
}
