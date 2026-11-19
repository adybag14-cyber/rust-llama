//! Exact replay of the complete independently captured public control traces.
use super::*;
use llama_conformance::digest::sha256;
use std::collections::BTreeMap;
use std::ffi::CString;

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
    snapshots: usize,
    descriptors: usize,
    graphs: usize,
    payload_bytes: usize,
}
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> &'a [u8] {
        let end = self.at.checked_add(n).unwrap();
        let value = self
            .bytes
            .get(self.at..end)
            .expect("complete original control record");
        self.at = end;
        value
    }
    fn word(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().unwrap())
    }
    fn signed(&mut self) -> i32 {
        i32::from_le_bytes(self.take(4).try_into().unwrap())
    }
    fn wide(&mut self) -> u64 {
        u64::from_le_bytes(self.take(8).try_into().unwrap())
    }
    fn boolean(&mut self) -> bool {
        let v = self.take(1)[0];
        assert!(v <= 1);
        v != 0
    }
    fn count(&mut self, maximum: usize) -> usize {
        let value = self.word() as usize;
        assert!(value <= maximum);
        value
    }
    fn blob(&mut self, maximum: usize) -> &'a [u8] {
        let size = self.count(maximum);
        self.take(size)
    }
    fn text(&mut self) -> &'a str {
        std::str::from_utf8(self.blob(128)).unwrap()
    }
    fn optional(&mut self) -> Option<usize> {
        let value = self.signed();
        assert!(value >= -1);
        if value == -1 {
            None
        } else {
            Some(value as usize)
        }
    }
}
struct Guard {
    storage: Vec<u64>,
    length: usize,
}
impl Guard {
    fn new(payload: &[u8]) -> Self {
        let mut result = Self {
            storage: vec![0xa5a5_a5a5_a5a5_a5a5; payload.len().div_ceil(8) + 2],
            length: payload.len(),
        };
        // SAFETY: the aligned initialized owner covers the complete guarded span.
        unsafe { ptr::copy_nonoverlapping(payload.as_ptr(), result.pointer(), payload.len()) };
        result
    }
    fn pointer(&mut self) -> *mut u8 {
        self.storage.as_mut_ptr().cast::<u8>().wrapping_add(8)
    }
    fn check(&self) {
        // SAFETY: initialized integer storage can be observed as bytes.
        let raw = unsafe {
            std::slice::from_raw_parts(self.storage.as_ptr().cast::<u8>(), self.storage.len() * 8)
        };
        assert!(
            raw[..8]
                .iter()
                .chain(&raw[8 + self.length..])
                .all(|&v| v == 0xa5)
        );
    }
}
fn payload(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn span(tensor: &GgmlTensor) -> usize {
    assert_eq!(tensor.type_, 0);
    assert!(tensor.ne.iter().all(|&n| (0..=64).contains(&n)));
    let bytes = if tensor.ne.contains(&0) {
        0
    } else {
        4 + tensor
            .ne
            .iter()
            .zip(tensor.nb)
            .map(|(&n, s)| (n as usize - 1) * s)
            .sum::<usize>()
    };
    assert!(bytes <= 4096);
    bytes
}

struct Environment {
    context: Context,
    backend: Backend,
    route: String,
    no_alloc: bool,
    unnamed: bool,
    values: Vec<*mut GgmlTensor>,
    owners: Vec<Guard>,
    graphs: BTreeMap<String, *mut GgmlGraph>,
    checkpoints: usize,
}
impl Environment {
    fn new(route: &str, no_alloc: bool, unnamed: bool, parameter: bool) -> Self {
        let mut env = Self {
            context: Context::new(no_alloc),
            backend: Backend::new(),
            route: route.into(),
            no_alloc,
            unnamed,
            values: Vec::new(),
            owners: Vec::new(),
            graphs: BTreeMap::new(),
            checkpoints: 0,
        };
        let x = env.tensor("x", &[1.0, -2.0, 3.5, -0.0], [4, 1, 1, 1]);
        let y = env.tensor("y", &[0.25, 4.0, -0.5, 0.0], [4, 1, 1, 1]);
        // SAFETY: construction borrows only this live context and its descriptors.
        unsafe {
            if parameter {
                ggml_set_param(x);
            }
            let shared = ggml_add(env.context.0, x, y);
            env.append("shared", shared, None);
            let a = ggml_scale(env.context.0, shared, 2.0);
            env.append("branch_a", a, None);
            let middle = ggml_mul(env.context.0, shared, y);
            env.append("middle", middle, None);
            let b = ggml_add(env.context.0, middle, x);
            env.append("branch_b", b, None);
            let tail = ggml_sub(env.context.0, shared, y);
            env.append("tail", tail, None);
            let c = ggml_add(env.context.0, tail, shared);
            env.append("branch_c", c, None);
        }
        env
    }
    fn append(&mut self, label: &str, pointer: *mut GgmlTensor, initial: Option<&[u8]>) {
        assert!(!pointer.is_null(), "{label}: {}", error());
        assert!(self.values.len() < 128);
        self.values.push(pointer);
        // SAFETY: the descriptor is exclusively owned by this environment.
        unsafe {
            if !self.unnamed {
                set_name(&mut *pointer, label.as_bytes());
            }
            if !self.no_alloc && (*pointer).view_src.is_null() {
                let zeros;
                let bytes = match initial {
                    Some(v) => v,
                    None => {
                        zeros = vec![0x5a; span(&*pointer)];
                        &zeros
                    }
                };
                self.bind(pointer, bytes);
            }
        }
    }
    fn tensor(&mut self, label: &str, values: &[f32], shape: [i64; 4]) -> *mut GgmlTensor {
        let pointer = self.context.tensor(shape);
        let bytes = payload(values);
        // SAFETY: the constructor returned a live, bounded F32 descriptor.
        assert_eq!(bytes.len(), unsafe { span(&*pointer) });
        self.append(label, pointer, Some(&bytes));
        pointer
    }
    fn bind(&mut self, pointer: *mut GgmlTensor, bytes: &[u8]) {
        // SAFETY: the owned guard remains in this environment through all uses.
        unsafe {
            assert!((*pointer).view_src.is_null());
            assert_eq!(bytes.len(), span(&*pointer));
            let mut guard = Guard::new(bytes);
            (*pointer).data = guard.pointer().cast();
            self.owners.push(guard);
        }
    }
    fn graph(&mut self, name: &str, capacity: usize) -> *mut GgmlGraph {
        let graph = self.context.graph(capacity, false);
        assert!(self.graphs.insert(name.into(), graph).is_none());
        graph
    }
    fn index(&self, pointer: *mut GgmlTensor) -> Option<usize> {
        if pointer.is_null() {
            None
        } else {
            Some(
                self.values
                    .iter()
                    .position(|&v| v == pointer)
                    .expect("retained original tensor identity"),
            )
        }
    }
    fn roots(&self) -> [*mut GgmlTensor; 3] {
        [self.values[3], self.values[5], self.values[7]]
    }
    fn order(&self, graph: *mut GgmlGraph) {
        // SAFETY: all three complete descriptor chains share the live context.
        unsafe {
            for root in self.roots() {
                ggml_build_forward_order(graph, root);
                assert!(error().is_empty(), "{}", error());
            }
        }
    }
    fn select(
        &self,
        graph: *mut GgmlGraph,
        roots: &[*mut GgmlTensor],
        index: usize,
    ) -> Option<usize> {
        let mut roots = roots.to_vec();
        // SAFETY: roots are retained live pointers; selection bounds are fixed.
        let result = unsafe {
            ggml_build_forward_select(graph, roots.as_mut_ptr(), roots.len() as i32, index as i32)
        };
        assert_eq!(result, roots[index], "{}", error());
        self.index(result)
    }
    fn clear_flags(&self) {
        // SAFETY: the environment exclusively owns each complete descriptor.
        unsafe {
            for &value in &self.values {
                (*value).flags &= !FLAG_COMPUTE;
            }
        }
    }
    fn compute(&self, graph: *mut GgmlGraph) -> i32 {
        // SAFETY: graph, backend, all used descriptors and full payloads remain live.
        let result = unsafe {
            if self.route == "context" {
                ggml_graph_compute_with_ctx(self.context.0, graph, 1)
            } else {
                assert_eq!(self.route, "backend");
                ggml_backend_graph_compute(self.backend.0, graph)
            }
        };
        assert_eq!(result, 0, "{}", error());
        result
    }
    fn checkpoint(
        &mut self,
        r: &mut Reader<'_>,
        label: &str,
        status: Option<i32>,
        returned: Option<usize>,
    ) {
        assert_eq!(r.text(), label);
        self.checkpoints += 1;
        r.snapshots += 1;
        assert_eq!(r.signed(), status.unwrap_or(i32::MIN), "{label} status");
        assert_eq!(r.optional(), returned, "{label} selected pointer");
        // SAFETY: every descriptor and payload remains exclusively owned through the snapshot.
        unsafe {
            assert_eq!(
                r.wide() as usize,
                ggml_used_mem(self.context.0),
                "{label} context accounting"
            );
            let mut all = Vec::new();
            let mut next = ggml_get_first_tensor(self.context.0);
            while !next.is_null() {
                assert!(all.len() < 128 && !all.contains(&next));
                all.push(next);
                next = ggml_get_next_tensor(self.context.0, next);
            }
            assert_eq!(all, self.values, "{label} complete creation order");
            for owner in &self.owners {
                owner.check();
            }
            let count = r.count(2);
            assert_eq!(count, self.graphs.len());
            r.graphs += count;
            for _ in 0..count {
                let graph_name = r.text();
                let graph = self.graphs[graph_name];
                assert_eq!(r.word() as i32, ggml_graph_size(graph));
                let nodes = r.count(64);
                assert_eq!(nodes as i32, ggml_graph_n_nodes(graph));
                for index in 0..nodes {
                    assert_eq!(
                        r.word() as usize,
                        self.index(ggml_graph_node(graph, index as i32)).unwrap(),
                        "{label} node {index}"
                    );
                }
                for _ in 0..r.count(160) {
                    let query = CString::new(r.blob(64)).unwrap();
                    let expected = r.optional();
                    assert_eq!(
                        self.index(ggml_graph_get_tensor(graph, query.as_ptr())),
                        expected,
                        "{label} {graph_name} lookup {query:?}"
                    );
                }
            }
            let count = r.count(128);
            assert_eq!(count, self.values.len());
            r.descriptors += count;
            for (index, &pointer) in self.values.iter().enumerate() {
                let tensor = &*pointer;
                assert_eq!(r.signed(), tensor.type_, "{label} tensor {index} type");
                for &extent in &tensor.ne {
                    assert_eq!(r.wide(), extent as u64);
                }
                for stride in tensor.nb {
                    assert_eq!(r.wide(), stride as u64);
                }
                assert_eq!(r.signed(), tensor.op, "{label} tensor {index} op");
                for parameter in tensor.op_params {
                    assert_eq!(r.signed(), parameter);
                }
                assert_eq!(r.signed(), tensor.flags, "{label} tensor {index} flags");
                for actual in [
                    tensor.buffer.is_null(),
                    tensor.data.is_null(),
                    tensor.extra.is_null(),
                    tensor.view_src.is_null(),
                ] {
                    assert_eq!(
                        r.boolean(),
                        actual,
                        "{label} tensor {index} pointer metadata"
                    );
                }
                assert_eq!(r.wide(), tensor.view_offs as u64);
                assert_eq!(r.optional(), self.index(tensor.view_src));
                for source in tensor.src {
                    assert_eq!(r.optional(), self.index(source));
                }
                assert_eq!(
                    r.blob(64),
                    name(tensor).unwrap(),
                    "{label} tensor {index} name"
                );
                let length = r.signed();
                if length == -1 {
                    assert!(tensor.data.is_null());
                } else {
                    assert!(length >= 0);
                    assert_eq!(length as usize, span(tensor));
                    assert!(!tensor.data.is_null());
                    r.payload_bytes += length as usize;
                    assert_eq!(
                        r.take(length as usize),
                        std::slice::from_raw_parts(tensor.data.cast::<u8>(), length as usize),
                        "{label} tensor {index} physical bytes"
                    );
                }
            }
        }
    }
    fn computed(&mut self, r: &mut Reader<'_>, label: &str, graph: *mut GgmlGraph) {
        let status = self.compute(graph);
        self.checkpoint(r, label, Some(status), None);
    }
}

fn replay_forward(r: &mut Reader<'_>, mode: &str, route: &str, selected: Option<usize>) {
    let no_alloc = r.boolean();
    assert_eq!(
        no_alloc,
        matches!(mode, "inactive-unallocated" | "all-inactive-unallocated")
    );
    let snapshots = r.count(16);
    let mut env = Environment::new(
        route,
        no_alloc,
        mode == "select-unnamed",
        mode == "select-param",
    );
    let graph = env.graph("main", if mode == "copy-same-bucket" { 33 } else { 64 });
    env.checkpoint(r, "initial", None, None);
    let [a, b, c] = env.roots();
    let x = env.values[0];
    let y = env.values[1];
    let shared = env.values[2];
    // SAFETY: each fixed action uses only the environment's retained owners.
    unsafe {
        match mode {
            "select" | "select-ordered" | "select-unnamed" | "select-param" => {
                if mode == "select-ordered" {
                    env.order(graph);
                    env.checkpoint(r, "ordered", None, None);
                }
                let result = env.select(graph, &env.roots(), selected.unwrap());
                env.checkpoint(r, "selected", None, result);
                env.computed(r, "computed", graph);
            }
            "order-only" | "promote-visited" => {
                env.order(graph);
                env.checkpoint(r, "ordered", None, None);
                if mode == "promote-visited" {
                    ggml_build_forward_expand(graph, c);
                    env.checkpoint(r, "expanded-visited", None, None);
                }
                env.computed(r, "computed", graph);
            }
            "sticky-select" | "clear-and-reselect" => {
                env.select(graph, &env.roots(), 0);
                env.computed(r, "first-compute", graph);
                ptr::copy_nonoverlapping([-0.5f32, 0.25, 1.5, 0.0].as_ptr(), (*x).data.cast(), 4);
                if mode == "clear-and-reselect" {
                    env.clear_flags();
                }
                env.select(graph, &env.roots(), 2);
                env.checkpoint(r, "second-selected", None, None);
                env.computed(r, "second-compute", graph);
                if mode == "clear-and-reselect" {
                    env.clear_flags();
                    ggml_graph_clear(graph);
                    env.checkpoint(r, "graph-cleared", None, None);
                    env.select(graph, &env.roots(), 1);
                    env.computed(r, "third-compute", graph);
                }
            }
            "duplicate-root" | "single-root" => {
                let roots = if mode == "duplicate-root" {
                    vec![a, b, a]
                } else {
                    vec![c]
                };
                let result = env.select(graph, &roots, roots.len() - 1);
                env.checkpoint(r, "selected", None, result);
                env.computed(r, "computed", graph);
            }
            "manual-nodes" => {
                let step = ggml_scale_inplace(env.context.0, x, 2.0);
                env.append("raw_step", step, None);
                ggml_graph_add_node(graph, step);
                env.checkpoint(r, "unmarked-raw-node", None, None);
                env.computed(r, "unmarked-compute", graph);
                (*step).flags |= FLAG_COMPUTE;
                env.computed(r, "marked-compute", graph);
                ggml_graph_add_node(graph, step);
                env.checkpoint(r, "duplicate-raw-node", None, None);
                env.computed(r, "duplicate-compute", graph);
                ggml_build_forward_order(graph, step);
                env.checkpoint(r, "order-after-raw-append", None, None);
                env.computed(r, "ordered-compute", graph);
            }
            "copy" | "copy-reused" | "copy-same-bucket" | "copy-cleared" => {
                ggml_build_forward_expand(graph, b);
                let target = env.graph("target", if mode == "copy-same-bucket" { 32 } else { 128 });
                let mut old = ptr::null_mut();
                if mode == "copy-reused" {
                    let input =
                        env.tensor("old_target_input", &[3.0, -0.5, 0.0, 7.0], [4, 1, 1, 1]);
                    old = ggml_add(env.context.0, input, input);
                    env.append("old_target_branch", old, None);
                    ggml_build_forward_expand(target, old);
                    env.computed(r, "old-target-computed", target);
                }
                env.checkpoint(r, "before-copy", None, None);
                ggml_graph_cpy(graph, target);
                assert!(error().is_empty(), "{}", error());
                env.checkpoint(r, "copied", None, None);
                if mode == "copy-reused" {
                    ggml_build_forward_order(target, old);
                    env.checkpoint(r, "old-visited-not-readded", None, None);
                } else if mode == "copy-cleared" {
                    ggml_graph_clear(target);
                    env.checkpoint(r, "target-cleared", None, None);
                    ggml_graph_cpy(graph, target);
                    assert!(error().is_empty(), "{}", error());
                    env.checkpoint(r, "copied-after-clear", None, None);
                }
                ggml_build_forward_expand(graph, c);
                env.checkpoint(r, "source-table-expanded", None, None);
                ptr::copy_nonoverlapping([2.0f32, -0.5, 0.75, -0.0].as_ptr(), (*y).data.cast(), 4);
                env.computed(r, "target-computed", target);
            }
            "lookup" => {
                set_name(&mut *x, b"dup");
                set_name(&mut *a, b"dup");
                set_name(&mut *y, &[0xff, 0x80]);
                ggml_build_forward_expand(graph, a);
                let target = env.graph("target", 128);
                ggml_graph_cpy(graph, target);
                env.checkpoint(r, "leaf-first-raw-byte-lookup", None, None);
                set_name(&mut *x, b"");
                set_name(&mut *y, b"renamed");
                env.checkpoint(r, "shallow-descriptor-renames", None, None);
                env.computed(r, "computed", target);
            }
            "inactive-unallocated" | "all-inactive-unallocated" => {
                if mode == "inactive-unallocated" {
                    env.bind(x, &payload(&[1.0, -2.0, 3.5, -0.0]));
                    env.bind(y, &payload(&[0.25, 4.0, -0.5, 0.0]));
                    for value in [shared, a] {
                        env.bind(value, &vec![0x5a; span(&*value)]);
                    }
                    env.select(graph, &env.roots(), 0);
                } else {
                    env.order(graph);
                }
                env.checkpoint(r, "unallocated-inactive-branches", None, None);
                env.computed(r, "computed", graph);
            }
            "inactive-zero-diagonal" => {
                let matrix = env.tensor("zero_diagonal", &[0.0, 1.0, 2.0, 0.0], [2, 2, 1, 1]);
                let rhs = env.tensor("solve_rhs", &[1.0, 2.0, 3.0, 4.0], [2, 2, 1, 1]);
                let solve = crate::ggml_attention_aux::ggml_solve_tri(
                    env.context.0,
                    matrix,
                    rhs,
                    true,
                    true,
                    false,
                );
                env.append("inactive_solve", solve, None);
                ggml_build_forward_order(graph, solve);
                ggml_build_forward_expand(graph, a);
                env.checkpoint(r, "inactive-solve-ordered", None, None);
                env.computed(r, "computed-without-solve", graph);
            }
            _ => panic!("unknown frozen original case {mode}"),
        }
    }
    assert_eq!(env.checkpoints, snapshots, "{mode} complete snapshot count");
}

fn replay_gradient(r: &mut Reader<'_>, supplied: bool) {
    let context = Context::new(false);
    let target_context = Context::new(false);
    let x = context.tensor([4, 1, 1, 1]);
    // SAFETY: both contexts and every source tensor outlive both shallow graphs.
    unsafe {
        ptr::copy_nonoverlapping([1.0f32, -2.0, 3.5, 0.0].as_ptr(), (*x).data.cast(), 4);
        ggml_set_param(x);
        let squared = ggml_sqr(context.0, x);
        let loss = ggml_sum(context.0, squared);
        assert!(!squared.is_null() && !loss.is_null());
        ggml_set_loss(loss);
        let source = context.graph(64, true);
        let target = target_context.graph(128, true);
        ggml_build_forward_expand(source, loss);
        let count = ggml_graph_n_nodes(source) as usize;
        assert!((1..32).contains(&count));
        let mut accumulators = vec![ptr::null_mut(); count];
        let mut accumulator = ptr::null_mut();
        if supplied {
            accumulator = context.tensor([4, 1, 1, 1]);
            let mut matches = 0;
            for (index, slot) in accumulators.iter_mut().enumerate() {
                if ggml_graph_node(source, index as i32) == x {
                    *slot = accumulator;
                    matches += 1;
                }
            }
            assert_eq!(matches, 1);
        }
        ggml_build_backward_expand(
            context.0,
            source,
            if supplied {
                accumulators.as_ptr()
            } else {
                ptr::null()
            },
        );
        assert!(error().is_empty(), "{}", error());
        let nodes = (*source).nodes.clone();
        assert!(!nodes.is_empty() && nodes.len() < 64);
        let gradients = [
            ggml_graph_get_grad(source, x),
            ggml_graph_get_grad(source, loss),
        ];
        let acc = [
            ggml_graph_get_grad_acc(source, x),
            ggml_graph_get_grad_acc(source, loss),
        ];
        assert!(gradients.iter().all(|p| !p.is_null()) && !acc[1].is_null());
        if supplied {
            assert_eq!(acc[0], accumulator);
        }
        ggml_graph_cpy(source, target);
        assert!(error().is_empty(), "{}", error());
        assert_eq!(r.word() as i32, ggml_graph_size(source));
        assert_eq!(r.word() as i32, ggml_graph_size(target));
        for gradient in gradients {
            for extent in (*gradient).ne {
                assert_eq!(r.wide(), extent as u64);
            }
        }
        assert_eq!(r.boolean(), (*target).nodes == nodes);
        for value in acc {
            assert_eq!(r.boolean(), !value.is_null());
        }
        for (node, value) in [x, loss].into_iter().zip(gradients) {
            assert_eq!(r.boolean(), ggml_graph_get_grad(target, node) == value);
        }
        for (node, value) in [x, loss].into_iter().zip(acc) {
            assert_eq!(r.boolean(), ggml_graph_get_grad_acc(target, node) == value);
        }
        ggml_graph_clear(target);
        assert_eq!(r.boolean(), ggml_graph_n_nodes(target) == 0);
        for node in [x, loss] {
            assert_eq!(r.boolean(), ggml_graph_get_grad(target, node).is_null());
        }
        for node in [x, loss] {
            assert_eq!(r.boolean(), ggml_graph_get_grad_acc(target, node).is_null());
        }
        assert_eq!(r.boolean(), (*source).nodes == nodes);
        for (node, value) in [x, loss].into_iter().zip(gradients) {
            assert_eq!(r.boolean(), ggml_graph_get_grad(source, node) == value);
        }
        let nongradient = context.graph(64, false);
        ggml_build_forward_expand(nongradient, squared);
        ggml_graph_cpy(nongradient, target);
        assert!(error().is_empty(), "{}", error());
        for node in [x, loss] {
            assert_eq!(r.boolean(), ggml_graph_get_grad(target, node).is_null());
        }
        for node in [x, loss] {
            assert_eq!(r.boolean(), ggml_graph_get_grad_acc(target, node).is_null());
        }
    }
}

#[test]
fn frozen_original_control_corpus_matches_every_descriptor_table_and_payload() {
    let data = include_bytes!("../tests/fixtures/ggml-graph-control-original.bin");
    assert_eq!(data.len(), 463_068);
    assert_eq!(
        sha256(data),
        "78b140a198f010f37defce490e4858439739db1db7275006bc2d199698b2881a"
    );
    let mut r = Reader {
        bytes: data,
        at: 0,
        snapshots: 0,
        descriptors: 0,
        graphs: 0,
        payload_bytes: 0,
    };
    assert_eq!(r.take(8), b"GCTLOR1\0");
    assert_eq!(r.word(), 56);
    let mut names = HashSet::new();
    let mut forward = 0;
    let mut gradients = 0;
    for _ in 0..56 {
        let label = r.text();
        assert!(names.insert(label));
        let mode = r.text();
        let route = r.text();
        let selected = r.optional();
        let supplied = r.boolean();
        if mode == "gradient" {
            assert!(route.is_empty() && selected.is_none());
            replay_gradient(&mut r, supplied);
            gradients += 1;
        } else {
            assert!(!supplied && matches!(route, "context" | "backend"));
            replay_forward(&mut r, mode, route, selected);
            forward += 1;
        }
    }
    assert_eq!((forward, gradients), (54, 2));
    assert_eq!(
        (r.snapshots, r.descriptors, r.graphs, r.payload_bytes),
        (214, 1762, 260, 26912)
    );
    assert_eq!(r.at, data.len());
}
