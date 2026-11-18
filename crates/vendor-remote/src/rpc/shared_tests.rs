//! Source-contract regressions. Independent original output is captured by the
//! separate bounded wire corpus; these expectations do not masquerade as it.
use super::*;
use crate::rpc::{Command, Limits, RemoteBuffer};

fn session(limits: Limits) -> ServerSession {
    let mut session = ServerSession::new(limits).unwrap();
    session.handle(Command::Hello, &[0; 24]).unwrap();
    session
}
fn allocate(session: &mut ServerSession, size: u64) -> RemoteBuffer {
    let mut body = 0u32.to_le_bytes().to_vec();
    body.extend(size.to_le_bytes());
    let reply = session
        .handle(Command::AllocBuffer, &body)
        .unwrap()
        .unwrap();
    let handle = u64::from_le_bytes(reply[..8].try_into().unwrap());
    assert_ne!(handle, 0);
    let reply = session
        .handle(Command::BufferGetBase, &handle.to_le_bytes())
        .unwrap()
        .unwrap();
    let buffer = RemoteBuffer {
        handle,
        base: u64::from_le_bytes(reply.try_into().unwrap()),
        size,
    };
    let mut clear = handle.to_le_bytes().to_vec();
    clear.push(0xa5);
    session.handle(Command::BufferClear, &clear).unwrap();
    buffer
}
fn words(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn set(session: &mut ServerSession, tensor: &RpcTensor, bytes: &[u8]) {
    let mut body = tensor.encode();
    body.push(0);
    body.extend(0u64.to_le_bytes());
    body.extend(bytes);
    session.handle(Command::SetTensor, &body).unwrap();
}
fn get(session: &mut ServerSession, tensor: &RpcTensor) -> Vec<u8> {
    let mut body = tensor.encode();
    body.extend(0u64.to_le_bytes());
    body.extend(tensor.byte_len().unwrap().to_le_bytes());
    session.handle(Command::GetTensor, &body).unwrap().unwrap()
}
fn snapshot(session: &mut ServerSession, buffer: RemoteBuffer) -> Vec<u8> {
    let tensor = buffer
        .tensor_f32(9999, 0, [buffer.size as u32 / 4, 1, 1, 1], "guards")
        .unwrap();
    get(session, &tensor)
}
fn compute(session: &mut ServerSession, graph: &Graph) -> Result<Option<Vec<u8>>> {
    session.handle(Command::GraphCompute, &graph.encode().unwrap())
}
fn recompute(session: &mut ServerSession, uid: u64) -> Result<Option<Vec<u8>>> {
    let mut body = 0u32.to_le_bytes().to_vec();
    body.extend(uid.to_le_bytes());
    session.handle(Command::GraphRecompute, &body)
}
fn output(
    buffer: RemoteBuffer,
    id: u64,
    offset: u64,
    shape: [u32; 4],
    op: u32,
    a: u64,
) -> RpcTensor {
    let mut tensor = buffer.tensor_f32(id, offset, shape, "output").unwrap();
    tensor.op = op;
    tensor.flags = 16; // OUTPUT is deliberately not required for publication.
    tensor.src[0] = a;
    tensor
}
fn square_graph(buffer: RemoteBuffer, uid: u64) -> Graph {
    let a = buffer.tensor_f32(1, 64, [4, 1, 1, 1], "input").unwrap();
    let out = output(buffer, 2, 320, a.ne, 9, a.id);
    Graph {
        device: 0,
        uid,
        nodes: vec![2],
        tensors: vec![a, out],
    }
}

#[test]
fn every_admitted_wire_operation_computes_and_preserves_guards() {
    for op in [1, 34, 35, 2, 4, 6, 7, 8, 9, 10, 11, 12, 13, 32, 29] {
        let mut session = session(Limits::default());
        let buffer = allocate(&mut session, 512);
        let a = buffer.tensor_f32(1, 64, [2, 2, 1, 1], "a").unwrap();
        let bshape = if op == 4 { [1; 4] } else { [2, 2, 1, 1] };
        let b = buffer.tensor_f32(2, 192, bshape, "b").unwrap();
        let mut out = output(buffer, 3, 320, a.ne, op, a.id);
        if [2, 4, 6, 7, 8, 29].contains(&op) {
            out.src[1] = b.id;
        }
        out.op_params[0] = 2.0f32.to_bits() as i32;
        out.op_params[1] = (-1.0f32).to_bits() as i32;
        if op != 32 {
            out.op_params = [0; 16];
        }
        let input = match op {
            11 => [1.; 4],
            12 | 13 => [0.; 4],
            _ => [1., 4., 9., 16.],
        };
        let expected = match op {
            1 | 34 | 35 => [1., 4., 9., 16.],
            2 | 4 => [3., 6., 11., 18.],
            6 => [-1., 2., 7., 14.],
            7 => [2., 8., 18., 32.],
            8 => [0.5, 2., 4.5, 8.],
            9 => [1., 16., 81., 256.],
            10 => [1., 2., 3., 4.],
            11 | 12 => [0.; 4],
            13 => [1.; 4],
            32 => [1., 7., 17., 31.],
            29 => [10., 50., 10., 50.],
            _ => unreachable!(),
        };
        set(&mut session, &a, &words(&input));
        set(&mut session, &b, &words(&vec![2.; b.elements().unwrap()]));
        let mut whole = snapshot(&mut session, buffer);
        let graph = Graph {
            device: 0,
            uid: 0,
            nodes: vec![3],
            tensors: vec![a, b, out],
        };
        compute(&mut session, &graph).unwrap();
        whole[320..336].copy_from_slice(&words(&expected));
        assert_eq!(snapshot(&mut session, buffer), whole, "wire operation {op}");
        assert_eq!(session.cached_graphs(), 0);
    }
}

#[test]
fn copies_reshape_and_preserve_every_storage_word() {
    let raw: Vec<u8> = [
        0u32,
        0x8000_0000,
        0x7fc1_2345,
        0x7f81_2345,
        0x7f80_0000,
        0xff80_0000,
        1,
        0x8000_0001,
    ]
    .into_iter()
    .flat_map(u32::to_le_bytes)
    .collect();
    for op in [1, 34, 35] {
        let mut session = session(Limits::default());
        let buffer = allocate(&mut session, 512);
        let a = buffer.tensor_f32(1, 64, [8, 1, 1, 1], "raw").unwrap();
        let out = output(buffer, 2, 320, [2, 4, 1, 1], op, a.id);
        set(&mut session, &a, &raw);
        let mut expected = snapshot(&mut session, buffer);
        let graph = Graph {
            device: 0,
            uid: 0,
            nodes: vec![2],
            tensors: vec![a, out],
        };
        compute(&mut session, &graph).unwrap();
        expected[320..352].copy_from_slice(&raw);
        assert_eq!(
            snapshot(&mut session, buffer),
            expected,
            "copy operation {op}"
        );
    }
}

#[test]
fn scale_preserves_zero_signs_and_accepts_nonfinite_parameters() {
    for (scale, bias, expected) in [
        (0.0f32, 0.0f32, [0x8000_0000u32, 0x8000_0000, 0, 0]),
        (0.0, -0.0, [0x8000_0000, 0x8000_0000, 0, 0]),
        (-0.0, 0.0, [0, 0, 0x8000_0000, 0x8000_0000]),
        (-0.0, -0.0, [0, 0, 0x8000_0000, 0x8000_0000]),
    ] {
        let mut session = session(Limits::default());
        let buffer = allocate(&mut session, 512);
        let mut graph = square_graph(buffer, 0);
        graph.tensors[1].op = 32;
        graph.tensors[1].op_params[0] = scale.to_bits() as i32;
        graph.tensors[1].op_params[1] = bias.to_bits() as i32;
        set(&mut session, &graph.tensors[0], &words(&[-3., -0., 3., 0.]));
        compute(&mut session, &graph).unwrap();
        assert_eq!(
            get(&mut session, &graph.tensors[1]),
            expected
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>()
        );
    }
    for (scale, bias) in [
        (f32::INFINITY, 0.0),
        (f32::NEG_INFINITY, 0.0),
        (1.0, f32::INFINITY),
        (1.0, f32::NEG_INFINITY),
        (f32::NAN, 0.0),
        (1.0, f32::NAN),
    ] {
        let mut session = session(Limits::default());
        let buffer = allocate(&mut session, 512);
        let mut graph = square_graph(buffer, 0);
        graph.tensors[1].op = 32;
        graph.tensors[1].op_params[0] = scale.to_bits() as i32;
        graph.tensors[1].op_params[1] = bias.to_bits() as i32;
        let input = [-2.0, -0.0, 0.0, 2.0];
        set(&mut session, &graph.tensors[0], &words(&input));
        compute(&mut session, &graph).unwrap();
        let bytes = get(&mut session, &graph.tensors[1]);
        for (raw, x) in bytes.as_chunks::<4>().0.iter().zip(input) {
            let actual = f32::from_le_bytes(*raw);
            let expected = if bias == 0.0 {
                x * scale
            } else {
                x * scale + bias
            };
            if expected.is_nan() {
                assert!(actual.is_nan());
            } else {
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }
    }
}

#[test]
fn matmul_uses_scalar_f64_accumulation_and_grouped_batch_axes() {
    let mut session = session(Limits::default());
    let buffer = allocate(&mut session, 2048);
    let a = buffer.tensor_f32(1, 64, [3, 2, 2, 2], "weights").unwrap();
    let b = buffer.tensor_f32(2, 256, [3, 1, 4, 4], "rhs").unwrap();
    let mut out = output(buffer, 3, 512, [2, 1, 4, 4], 29, 1);
    out.src[1] = 2;
    let mut left = Vec::new();
    for batch in 0..4 {
        left.extend([16_777_216., 1., -16_777_216., (batch + 2) as f32, 0., 0.]);
    }
    set(&mut session, &a, &words(&left));
    set(&mut session, &b, &words(&[1.; 48]));
    let graph = Graph {
        device: 0,
        uid: 7,
        nodes: vec![3],
        tensors: vec![a, b, out.clone()],
    };
    compute(&mut session, &graph).unwrap();
    let expected: Vec<f32> = [
        2., 2., 3., 3., 2., 2., 3., 3., 4., 4., 5., 5., 4., 4., 5., 5.,
    ]
    .into_iter()
    .flat_map(|batch| [1., batch])
    .collect();
    assert_eq!(get(&mut session, &out), words(&expected));
}

#[test]
fn all_active_disconnected_nodes_publish_and_replay_reads_current_inputs() {
    let mut session = session(Limits::default());
    let buffer = allocate(&mut session, 1024);
    let a = buffer.tensor_f32(1, 64, [2, 1, 1, 1], "a").unwrap();
    let b = buffer.tensor_f32(2, 128, a.ne, "b").unwrap();
    let c = output(buffer, 3, 256, a.ne, 9, 1);
    let e = output(buffer, 4, 384, a.ne, 1, 2);
    let mut inactive = output(buffer, 5, 512, a.ne, 14, 1); // Valid SUM opcode, no COMPUTE flag.
    inactive.flags = 2;
    let mut d = output(buffer, 6, 640, a.ne, 32, 3);
    d.op_params[0] = 2.0f32.to_bits() as i32;
    set(&mut session, &a, &words(&[2., 3.]));
    set(&mut session, &b, &words(&[7., 8.]));
    let mut expected = snapshot(&mut session, buffer);
    let graph = Graph {
        device: 0,
        uid: 17,
        nodes: vec![3, 4, 5, 6],
        tensors: vec![a.clone(), b, c.clone(), e, inactive, d.clone()],
    };
    compute(&mut session, &graph).unwrap();
    for (offset, values) in [(256, [4., 9.]), (384, [7., 8.]), (640, [8., 18.])] {
        expected[offset..offset + 8].copy_from_slice(&words(&values));
    }
    assert_eq!(snapshot(&mut session, buffer), expected);
    set(&mut session, &a, &words(&[3., 4.]));
    recompute(&mut session, graph.uid).unwrap();
    assert_eq!(get(&mut session, &c), words(&[9., 16.]));
    assert_eq!(get(&mut session, &d), words(&[18., 32.]));
}

#[test]
fn late_invalid_node_preserves_all_storage_and_cached_descriptor() {
    let mut session = session(Limits::default());
    let buffer = allocate(&mut session, 512);
    let graph = square_graph(buffer, 41);
    set(&mut session, &graph.tensors[0], &words(&[1., 2., 3., 4.]));
    compute(&mut session, &graph).unwrap();
    let cached_bytes = session.graph_bytes;
    let cached = session.graphs[&41].encode().unwrap();
    for failure in 0..4 {
        let mut invalid = graph.clone();
        let mut late = output(buffer, 3, 384, [4, 1, 1, 1], 9, 2);
        match failure {
            0 => late.op = 999,
            1 => {
                late.ne = [2, 2, 1, 1];
                late.nb = [4, 8, 16, 16];
            }
            2 => {
                late.op = 32;
                late.op_params[2] = 1;
            }
            3 => session.limits.max_graph_operations = 7,
            _ => unreachable!(),
        }
        invalid.nodes.push(late.id);
        invalid.tensors.push(late);
        let before = snapshot(&mut session, buffer);
        assert!(compute(&mut session, &invalid).is_err());
        assert_eq!(snapshot(&mut session, buffer), before);
        assert_eq!(session.graph_bytes, cached_bytes);
        assert_eq!(session.graphs[&41].encode().unwrap(), cached);
        session.limits.max_graph_operations = Limits::default().max_graph_operations;
    }
    set(&mut session, &graph.tensors[0], &words(&[2., 3., 4., 5.]));
    recompute(&mut session, 41).unwrap();
    assert_eq!(
        get(&mut session, &graph.tensors[1]),
        words(&[4., 9., 16., 25.])
    );
}

#[test]
fn failed_eviction_keeps_every_cached_graph_and_zero_uid_never_evicts() {
    let mut session = session(Limits::default());
    let buffer = allocate(&mut session, 512);
    for uid in [1, 2] {
        let graph = square_graph(buffer, uid);
        let bytes = graph.encode().unwrap().len();
        session.compute_and_cache(graph, bytes, 2).unwrap();
    }
    let before = snapshot(&mut session, buffer);
    let cache_bytes = session.graph_bytes;
    let cache: HashMap<_, _> = session
        .graphs
        .iter()
        .map(|(id, graph)| (*id, graph.encode().unwrap()))
        .collect();
    let mut bad = square_graph(buffer, 3);
    bad.tensors[1].op = 999;
    let bytes = bad.encode().unwrap().len();
    assert!(session.compute_and_cache(bad, bytes, 2).is_err());
    assert_eq!(snapshot(&mut session, buffer), before);
    assert_eq!(session.graph_bytes, cache_bytes);
    assert_eq!(session.graphs.len(), 2);
    for (id, encoded) in cache {
        assert_eq!(session.graphs[&id].encode().unwrap(), encoded);
    }
    let uncached = square_graph(buffer, 0);
    let bytes = uncached.encode().unwrap().len();
    session.compute_and_cache(uncached, bytes, 2).unwrap();
    assert_eq!(session.cached_graphs(), 2);
    assert_eq!(session.graph_bytes, cache_bytes);
    let replacement = square_graph(buffer, 3);
    let bytes = replacement.encode().unwrap().len();
    session.compute_and_cache(replacement, bytes, 2).unwrap();
    assert_eq!(session.cached_graphs(), 1);
    assert!(session.graphs.contains_key(&3));
    assert_eq!(session.graph_bytes, bytes);
}

#[test]
fn temporary_workspace_is_enforced_before_storage_or_cache_changes() {
    // Four F32 input/output values: retained 32, pending 16, unary scratch 32.
    // The descriptors fit easily in the session cap, but 79 < 80 payload bytes.
    let mut session = session(Limits::default());
    let buffer = allocate(&mut session, 512);
    let graph = square_graph(buffer, 9);
    set(&mut session, &graph.tensors[0], &words(&[1., 2., 3., 4.]));
    compute(&mut session, &graph).unwrap();
    let before = snapshot(&mut session, buffer);
    let cache = session.graphs[&9].encode().unwrap();
    let cache_bytes = session.graph_bytes;
    session.limits.max_graph_workspace_bytes = 79;
    let error = compute(&mut session, &graph).unwrap_err();
    assert!(error.to_string().contains("tensor workspace limit"));
    assert_eq!(snapshot(&mut session, buffer), before);
    assert_eq!(session.graphs[&9].encode().unwrap(), cache);
    assert_eq!(session.graph_bytes, cache_bytes);
    assert!(recompute(&mut session, 9).is_err());
    session.limits.max_graph_workspace_bytes = 80;
    recompute(&mut session, 9).unwrap();
    assert_eq!(
        get(&mut session, &graph.tensors[1]),
        words(&[1., 4., 9., 16.])
    );
}

#[test]
fn holes_views_overlapping_outputs_and_metadata_cycles_remain_excluded() {
    let mut session = session(Limits::default());
    let buffer = allocate(&mut session, 512);
    for kind in 0..5 {
        let mut graph = square_graph(buffer, 0);
        match kind {
            0 => {
                graph.tensors[0].ne = [2, 2, 1, 1];
                graph.tensors[0].nb = [4, 12, 24, 24];
            }
            1 => graph.tensors[1].view_src = 1,
            2 => graph.tensors[1].data = buffer.base + 68,
            3 => {
                graph.tensors[1].op = 34;
                graph.tensors[1].src[1] = 2;
            }
            4 => graph.tensors[1].src[0] = 2,
            _ => unreachable!(),
        }
        let before = snapshot(&mut session, buffer);
        assert!(compute(&mut session, &graph).is_err());
        assert_eq!(snapshot(&mut session, buffer), before);
        assert_eq!(session.cached_graphs(), 0);
    }
}
