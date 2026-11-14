//! Expectations come from frozen native GGML graph callbacks, not this pool.
//! Every case uses an expendable test thread, so settings cannot affect the
//! test harness or another case. No process-wide setting or privilege changes.
#![cfg(any(windows, all(target_os = "linux", target_env = "gnu")))]
#![deny(unsafe_op_in_unsafe_fn)]

use llama_cpu_threadpool::{Priority, Scheduling, ThreadPool};
use std::collections::BTreeMap;

#[cfg(windows)]
const CORPUS: &str = include_str!("../../../fixtures/ffi/threadpool-scheduling/reference-msvc.tsv");
#[cfg(all(target_os = "linux", target_env = "gnu"))]
const CORPUS: &str = include_str!("../../../fixtures/ffi/threadpool-scheduling/reference-gnu.tsv");

#[derive(Clone, Debug, PartialEq, Eq)]
struct Observed {
    cpus: Vec<usize>,
    policy: i32,
    priority: i32,
}

#[cfg(windows)]
fn observe() -> Observed {
    use std::ffi::c_void;
    #[repr(C)]
    struct GroupAffinity {
        mask: usize,
        group: u16,
        reserved: [u16; 3],
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> *mut c_void;
        fn GetThreadPriority(thread: *mut c_void) -> i32;
        fn GetThreadGroupAffinity(thread: *mut c_void, result: *mut GroupAffinity) -> i32;
    }
    let mut affinity = GroupAffinity {
        mask: 0,
        group: 0,
        reserved: [0; 3],
    };
    // SAFETY: the current-thread pseudo handle remains live, and affinity is a
    // complete owned GROUP_AFFINITY output. Neither operation changes settings.
    let (ok, priority) = unsafe {
        let thread = GetCurrentThread();
        (
            GetThreadGroupAffinity(thread, &mut affinity),
            GetThreadPriority(thread),
        )
    };
    assert_ne!(ok, 0);
    assert_ne!(priority, i32::MAX);
    assert_eq!(
        affinity.group, 0,
        "corpus covers the source's first CPU group"
    );
    Observed {
        cpus: (0..usize::BITS as usize)
            .filter(|&bit| affinity.mask & (1 << bit) != 0)
            .collect(),
        policy: 0,
        priority,
    }
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn observe() -> Observed {
    use std::ffi::{c_int, c_ulong};
    #[repr(C)]
    struct Set([c_ulong; 1024 / c_ulong::BITS as usize]);
    #[repr(C)]
    struct Param {
        priority: c_int,
    }
    unsafe extern "C" {
        fn sched_getaffinity(tid: c_int, bytes: usize, result: *mut Set) -> c_int;
        fn sched_getscheduler(tid: c_int) -> c_int;
        fn sched_getparam(tid: c_int, result: *mut Param) -> c_int;
    }
    let mut mask = Set([0; 1024 / c_ulong::BITS as usize]);
    let mut param = Param { priority: 0 };
    // SAFETY: tid zero means this calling thread; both complete glibc output
    // structs remain live and disjoint. These query functions change no state.
    let (affinity_ok, param_ok, policy) = unsafe {
        (
            sched_getaffinity(0, std::mem::size_of::<Set>(), &mut mask),
            sched_getparam(0, &mut param),
            sched_getscheduler(0),
        )
    };
    assert_eq!(affinity_ok, 0);
    assert_eq!(param_ok, 0);
    assert!(policy >= 0);
    Observed {
        cpus: (0..1024)
            .filter(|&bit| {
                mask.0[bit / c_ulong::BITS as usize] & (1 << (bit % c_ulong::BITS as usize)) != 0
            })
            .collect(),
        policy,
        priority: param.priority,
    }
}

fn compare(row: &[&str], actual: Observed, baseline: &Observed) {
    let mut cpus = match row[10] {
        "all" => baseline.cpus.clone(),
        "first" => vec![baseline.cpus[0]],
        "last" => vec![*baseline.cpus.last().unwrap()],
        "ends" => vec![baseline.cpus[0], *baseline.cpus.last().unwrap()],
        _ => panic!("unknown corpus CPU role"),
    };
    cpus.dedup();
    let (policy, priority) = if row[11] == "inherit" {
        (baseline.policy, baseline.priority)
    } else {
        let (policy, priority) = row[11].split_once(',').unwrap();
        (policy.parse().unwrap(), priority.parse().unwrap())
    };
    assert_eq!(
        actual,
        Observed {
            cpus,
            policy,
            priority
        },
        "case {}, phase {}, worker {}",
        row[0],
        row[8],
        row[9],
    );
}

#[test]
fn frozen_native_affinity_priority_and_caller_timing() {
    let mut cases = BTreeMap::<usize, Vec<Vec<&str>>>::new();
    for line in CORPUS.lines().skip(1) {
        let row: Vec<_> = line.split('\t').collect();
        assert_eq!(row.len(), 12);
        cases.entry(row[0].parse().unwrap()).or_default().push(row);
    }
    assert_eq!(cases.len(), 14);
    assert_eq!(cases.values().map(Vec::len).sum::<usize>(), 152);
    for rows in cases.into_values() {
        std::thread::spawn(move || {
            let baseline = observe();
            assert!(!baseline.cpus.is_empty());
            assert!(baseline.cpus.iter().all(|&cpu| cpu < 512));
            let setting = &rows[0];
            let threads: usize = setting[1].parse().unwrap();
            let priority = Priority::try_from(setting[2].parse::<i32>().unwrap()).unwrap();
            let strict = setting[3] == "1";
            let paused = setting[4] == "1";
            let mut mask = [false; 512];
            if setting[5] == "1" {
                mask[baseline.cpus[0]] = true;
                mask[*baseline.cpus.last().unwrap()] = true;
            }
            let check = |phase: &str, values: &[Observed]| {
                let selected: Vec<_> = rows.iter().filter(|row| row[8] == phase).collect();
                assert_eq!(selected.len(), values.len());
                for row in selected {
                    compare(
                        row,
                        values[row[9].parse::<usize>().unwrap()].clone(),
                        &baseline,
                    );
                }
            };
            check("baseline", &[observe()]);
            if setting[7] == "1" {
                drop(
                    ThreadPool::new_with_scheduling(
                        1,
                        0,
                        false,
                        Scheduling::new([false; 512], Priority::Low, false),
                    )
                    .unwrap(),
                );
            }
            check("inherited", &[observe()]);
            let pool = ThreadPool::new_with_scheduling(
                threads,
                0,
                paused,
                Scheduling::new(mask, priority, strict),
            )
            .unwrap();
            check("after_new", &[observe()]);
            if setting[6] == "1" {
                pool.resume();
            }
            check("after_resume", &[observe()]);
            for phase in ["work0", "work1"] {
                if phase == "work1" {
                    pool.pause();
                }
                let observed = pool.map((0..threads).collect(), |_| observe()).unwrap();
                check(phase, &observed);
            }
            drop(pool);
            check("after_free", &[observe()]);
        })
        .join()
        .unwrap();
    }
}
