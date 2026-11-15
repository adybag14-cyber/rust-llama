use super::*;

struct FixtureProbe<'a> {
    fields: Vec<&'a str>,
    affinity: CpuMask,
    members: [CpuMask; MAX_NODES],
}
fn number(text: &str) -> i32 {
    text.parse().expect("integer fixture field")
}
fn mask(text: &str) -> CpuMask {
    let mut mask = CpuMask::EMPTY;
    if text != "-" {
        for word in text.split(',') {
            let cpu: usize = word.parse().expect("CPU fixture ID");
            assert!(cpu < MASK_BITS);
            mask.insert(cpu);
        }
    }
    mask
}
impl<'a> FixtureProbe<'a> {
    fn new(line: &'a str) -> Self {
        let fields: Vec<_> = line.split('\t').collect();
        assert_eq!(fields.len(), 21);
        let affinity = mask(fields[12]);
        let members = std::array::from_fn(|node| mask(fields[13 + node]));
        Self {
            fields,
            affinity,
            members,
        }
    }
}
impl Probe for FixtureProbe<'_> {
    fn affinity(&mut self) -> CpuMask {
        if number(self.fields[9]) == 0 {
            self.affinity
        } else {
            CpuMask::EMPTY
        }
    }
    fn node_exists(&mut self, node: usize) -> bool {
        node < number(self.fields[3]) as usize && node as i32 != number(self.fields[5])
    }
    fn cpu_exists(&mut self, cpu: usize) -> bool {
        cpu < number(self.fields[4]) as usize && cpu as i32 != number(self.fields[6])
    }
    fn current_node(&mut self) -> Option<usize> {
        (number(self.fields[8]) == 0).then(|| number(self.fields[7]) as usize)
    }
    fn belongs(&mut self, node: usize, cpu: usize) -> bool {
        self.members[node].contains(cpu)
    }
    fn balancing_enabled(&mut self) -> bool {
        matches!(number(self.fields[10]), 1 | 2)
    }
}
fn format_binding(mask: Option<CpuMask>, size: usize) -> String {
    let Some(mask) = mask else {
        return "-".to_owned();
    };
    let cpus: Vec<_> = (0..size * 8)
        .filter(|&cpu| mask.contains(cpu))
        .map(|cpu| cpu.to_string())
        .collect();
    format!(
        "{size}:{}",
        if cpus.is_empty() {
            "empty".to_owned()
        } else {
            cpus.join(",")
        }
    )
}

#[test]
#[cfg(target_pointer_width = "64")]
fn frozen_source_topology_and_affinity_oracle() {
    let input = include_str!("../../tests/fixtures/numa-inputs.tsv");
    let output = include_str!("../../tests/fixtures/numa-original.tsv");
    let inputs: Vec<_> = input.lines().skip(1).collect();
    let outputs: Vec<_> = output.lines().skip(1).collect();
    assert_eq!(inputs.len(), outputs.len());
    assert_eq!(inputs.len(), 35);
    let mut state = State::EMPTY;
    for (line, expected) in inputs.into_iter().zip(outputs) {
        let mut probe = FixtureProbe::new(line);
        let name = probe.fields[0];
        if number(probe.fields[1]) != 0 {
            state = State::EMPTY;
        }
        let strategy = Strategy::try_from(number(probe.fields[2])).unwrap();
        let was_initialized = state.node_count != 0;
        let (outcome, warning) = discover(&mut state, strategy, &mut probe);
        assert_eq!(
            outcome == Init::AlreadyInitialized,
            was_initialized,
            "{name}"
        );
        let info = state.info();
        let mut observed = vec![
            name.to_owned(),
            (info.strategy as i32).to_string(),
            info.nodes.to_string(),
            info.cpus.to_string(),
            info.current_node.to_string(),
            usize::from(warning).to_string(),
            usize::from(info.is_numa()).to_string(),
        ];
        for worker in [0, 1, 2, 7, 511] {
            observed.push(format_binding(state.binding(worker), state.set_size()));
        }
        observed.push(format_binding(state.cleared(), state.set_size()));
        assert_eq!(observed.join("\t"), expected, "frozen source case {name}");
    }
}

#[test]
fn inconsistent_current_node_is_safely_rejected() {
    let input = include_str!("../../tests/fixtures/numa-inputs.tsv");
    let line = input
        .lines()
        .find(|line| line.starts_with("two-2\t"))
        .unwrap();
    let mut probe = FixtureProbe::new(line);
    probe.fields[7] = "9";
    let mut state = State::EMPTY;
    assert_eq!(
        discover(&mut state, Strategy::Isolate, &mut probe),
        (Init::Unavailable, false)
    );
    assert!(!state.info().is_numa());
    assert!(state.binding(0).is_none());
    assert!(state.cleared().is_none());
}

#[test]
fn source_strategy_values_and_cpu_alloc_rounding() {
    for value in 0..=4 {
        assert_eq!(Strategy::try_from(value).unwrap() as i32, value);
    }
    for invalid in [i32::MIN, -1, 5, i32::MAX] {
        assert!(Strategy::try_from(invalid).is_err());
    }
    let mut state = State::EMPTY;
    for count in [1, WORD_BITS - 1, WORD_BITS, WORD_BITS + 1, MAX_CPUS] {
        state.cpu_count = count;
        assert!(state.set_size() * 8 >= count);
        assert!(state.set_size() * 8 < count + WORD_BITS);
        assert!(state.set_size() <= std::mem::size_of::<CpuMask>());
    }
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
#[test]
fn native_discovery_and_real_thread_affinity_in_isolated_processes() {
    for mode in ["discovery", "logical-topology"] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "numa::tests::numa_child_process",
                "--nocapture",
                "--test-threads=1",
            ])
            .env("LLAMA_NUMA_TEST_CHILD", mode)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{mode}: stdout={} stderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        println!("{}", String::from_utf8_lossy(&output.stdout));
    }
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
#[test]
fn numa_child_process() {
    let Ok(mode) = std::env::var("LLAMA_NUMA_TEST_CHILD") else {
        return;
    };
    let mut system = platform::System;
    if mode == "discovery" {
        let expected_nodes = (0..MAX_NODES)
            .take_while(|&n| system.node_exists(n))
            .count();
        let expected_cpus = (0..MAX_CPUS).take_while(|&c| system.cpu_exists(c)).count();
        let before = system.affinity();
        let outcome = initialize(Strategy::Distribute, |_| {});
        assert_eq!(outcome, Init::Initialized);
        let first = info();
        assert_eq!(first.nodes, expected_nodes);
        assert_eq!(first.cpus, expected_cpus);
        assert!(first.current_node < first.nodes);
        assert_eq!(
            before,
            system.affinity(),
            "initialization must not pin caller"
        );
        assert_eq!(
            initialize(Strategy::Isolate, |_| {}),
            Init::AlreadyInitialized
        );
        assert_eq!(info(), first);
        println!(
            "Live discovery: nodes={} cpus={} current_node={}; repeated init preserved state",
            first.nodes, first.cpus, first.current_node
        );
        return;
    }
    assert_eq!(mode, "logical-topology");
    let cpus = (0..MAX_CPUS).take_while(|&c| system.cpu_exists(c)).count();
    let mut all = CpuMask::EMPTY;
    for cpu in 0..cpus {
        all.insert(cpu);
    }
    let size = cpus.div_ceil(WORD_BITS) * std::mem::size_of::<usize>();
    platform::bind(&all, size);
    let wide = system.affinity();
    let ids: Vec<_> = (0..cpus).filter(|&cpu| wide.contains(cpu)).collect();
    assert!(
        ids.len() >= 2,
        "real affinity test needs two permitted CPUs below source cap"
    );
    let mut groups = [CpuMask::EMPTY; MAX_NODES];
    for (index, &cpu) in ids.iter().enumerate() {
        groups[index % 2].insert(cpu);
    }
    let mut custom = [false; crate::MAX_THREADS];
    custom[ids[0]] = true;
    custom[ids[1]] = true;
    for strategy in [
        Strategy::Disabled,
        Strategy::Distribute,
        Strategy::Isolate,
        Strategy::Numactl,
        Strategy::Mirror,
    ] {
        platform::bind(&wide, size);
        *state() = State {
            strategy,
            nodes: groups,
            node_count: 2,
            cpu_count: cpus,
            current_node: 1,
            initial_affinity: groups[0],
        };
        let pool = crate::ThreadPool::new_with_scheduling(
            4,
            0,
            true,
            crate::Scheduling::new(custom, crate::Priority::Normal, true),
        )
        .unwrap();
        // Source caller scheduling applies first, and NUMA then overrides it.
        // This standalone kickoff also clears the source caller's NUMA mask.
        pool.for_each(1, |_| {}).unwrap();
        let calls = platform::bind_calls();
        let pins = usize::from(matches!(
            strategy,
            Strategy::Distribute | Strategy::Isolate | Strategy::Numactl
        ));
        let outer = GraphScope::enter();
        assert_eq!(platform::bind_calls(), calls + pins);
        {
            let _nested = GraphScope::enter();
            assert_eq!(platform::bind_calls(), calls + pins);
        }
        assert_eq!(platform::bind_calls(), calls + pins);
        let mut expected = [wide; 4];
        for (index, value) in expected.iter_mut().enumerate() {
            *value = match strategy {
                Strategy::Distribute => groups[index % 2],
                Strategy::Isolate => groups[1],
                Strategy::Numactl => groups[0],
                Strategy::Disabled | Strategy::Mirror => {
                    let mut chosen = CpuMask::EMPTY;
                    // Strict workers are assigned 1,2,3 before caller 0.
                    chosen.insert(ids[if index == 0 { 1 } else { (index - 1) % 2 }]);
                    chosen
                }
            };
        }
        // Mirror/Disabled perform no NUMA pinning. The first graph cleanup
        // expands caller zero; sleeping background workers retain scheduling.
        if matches!(strategy, Strategy::Disabled | Strategy::Mirror) {
            expected[0] = wide;
        }
        let observed = std::sync::Mutex::new(Vec::new());
        pool.for_each(4, |index| {
            let mut probe = platform::System;
            observed.lock().unwrap().push((index, probe.affinity()));
        })
        .unwrap();
        let mut observed = observed.into_inner().unwrap();
        observed.sort_by_key(|entry| entry.0);
        for (index, mask) in observed {
            assert_eq!(mask, expected[index], "{strategy:?} worker {index}");
        }
        assert_eq!(
            system.affinity(),
            expected[0],
            "nested graph prematurely cleared caller"
        );
        assert_eq!(
            platform::bind_calls(),
            calls + pins,
            "ordinary nested dispatch must not duplicate caller affinity calls"
        );
        // A paused pool's caller scheduling can replace the outer NUMA mask.
        // Its kickoff must reapply NUMA without ending the enclosing graph.
        pool.pause();
        pool.for_each(4, |_| {}).unwrap();
        let mut paused_expected = expected[0];
        if matches!(strategy, Strategy::Disabled | Strategy::Mirror) {
            paused_expected = CpuMask::EMPTY;
            paused_expected.insert(ids[1]);
        }
        assert_eq!(
            system.affinity(),
            paused_expected,
            "{strategy:?} paused nested kickoff"
        );
        assert_eq!(platform::bind_calls(), calls + 2 * pins);
        drop(outer);
        assert_eq!(system.affinity(), wide, "{strategy:?} caller cleanup");
        assert_eq!(platform::bind_calls(), calls + 2 * pins + 1);
        let failure = pool.for_each(4, |index| {
            if index == 2 {
                panic!("NUMA cleanup probe");
            }
        });
        assert!(matches!(failure, Err(crate::Error::WorkerPanic)));
        assert_eq!(system.affinity(), wide, "panic path must clear caller");
        pool.pause();
        pool.for_each(4, |_| {}).unwrap();
        assert_eq!(system.affinity(), wide, "paused kickoff cleanup");
    }
    *state() = State::EMPTY;
    println!(
        "Real affinity calls passed for five strategies, four persistent workers, nested scopes without duplicate pins, panic and paused reuse; topology was simulated on {} permitted CPU IDs",
        ids.len()
    );
}
