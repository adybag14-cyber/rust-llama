//! Public metadata/graph regressions and replay of unchanged original fixtures.

use super::*;
use crate::GgmlInitParams;
use crate::ggml::*;
use std::ffi::CStr;

const CODES: [OpCode; 6] = [
    OpCode::SSM_CONV,
    OpCode::SSM_SCAN,
    OpCode::RWKV_WKV6,
    OpCode::GATED_LINEAR_ATTN,
    OpCode::RWKV_WKV7,
    OpCode::GATED_DELTA_NET,
];

fn error() -> String {
    // SAFETY: copy the current thread's diagnostic before another FFI call.
    unsafe { CStr::from_ptr(crate::llama_rust_last_error()) }
        .to_string_lossy()
        .into_owned()
}

struct Context(*mut GgmlContext);
impl Context {
    fn new() -> Self {
        Self::with_allocation(true)
    }
    fn with_allocation(no_alloc: bool) -> Self {
        // SAFETY: this test owns the new bounded metadata context exclusively.
        unsafe {
            crate::llama_rust_clear_error();
            let context = ggml_init(GgmlInitParams {
                mem_size: 1_048_576,
                mem_buffer: ptr::null_mut(),
                no_alloc: u8::from(no_alloc),
            });
            assert!(!context.is_null(), "{}", error());
            Self(context)
        }
    }
    fn used(&self) -> usize {
        // SAFETY: the context is live and exclusively owned.
        unsafe { ggml_used_mem(self.0) }
    }
    fn install(
        &self,
        value: GgmlTensor,
        payload: &[u8],
        capacity: usize,
    ) -> (*mut GgmlTensor, Guard) {
        let mut guard = Guard::new(payload, capacity);
        // SAFETY: dimensions are live and all foreign payload ranges fit the
        // aligned guard owner which the caller keeps alive until graph teardown.
        unsafe {
            let pointer = ggml_new_tensor(self.0, value.type_, 4, value.ne.as_ptr());
            assert!(!pointer.is_null(), "{}", error());
            (*pointer).nb = value.nb;
            if !payload.is_empty() {
                (*pointer).data = guard.pointer().cast();
            }
            (pointer, guard)
        }
    }
    fn tensors(&self) -> Vec<*mut GgmlTensor> {
        let mut tensors = Vec::new();
        // SAFETY: this test owns the context and every returned descriptor.
        unsafe {
            let mut tensor = ggml_get_first_tensor(self.0);
            while !tensor.is_null() {
                assert!(tensors.len() < 64 && !tensors.contains(&tensor));
                tensors.push(tensor);
                tensor = ggml_get_next_tensor(self.0, tensor);
            }
        }
        tensors
    }
    fn graph(&self, output: *mut GgmlTensor) -> *mut crate::ggml_graph::GgmlGraph {
        // SAFETY: every descriptor, view and payload owner outlives this call.
        unsafe {
            crate::llama_rust_clear_error();
            let graph = ggml_new_graph_custom(self.0, 64, 0);
            assert!(!graph.is_null(), "{}", error());
            ggml_build_forward_expand(graph, output);
            assert!(error().is_empty(), "{}", error());
            graph
        }
    }
    fn compute(&self, output: *mut GgmlTensor) -> i32 {
        let graph = self.graph(output);
        // SAFETY: graph and all payload owners remain live through execution.
        unsafe { ggml_graph_compute_with_ctx(self.0, graph, 1) }
    }
}
impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: this is the sole owning context handle.
        unsafe { ggml_free(self.0) };
    }
}

struct Guard(Vec<u64>);
impl Guard {
    fn new(payload: &[u8], capacity: usize) -> Self {
        let mut out = Self(vec![
            0xa5a5_a5a5_a5a5_a5a5;
            payload.len().max(capacity).div_ceil(8) + 2
        ]);
        // SAFETY: the aligned owned range has at least payload.len() bytes.
        unsafe { ptr::copy_nonoverlapping(payload.as_ptr(), out.pointer(), payload.len()) };
        out
    }
    fn pointer(&mut self) -> *mut u8 {
        self.0.as_mut_ptr().cast::<u8>().wrapping_add(8)
    }
    fn bytes(&self) -> &[u8] {
        // SAFETY: every byte of this initialized u64 owner may be read as u8.
        unsafe { std::slice::from_raw_parts(self.0.as_ptr().cast(), self.0.len() * 8) }
    }
}

fn dense(kind: i32, ne: [i64; 4]) -> GgmlTensor {
    let size = type_layout(kind).unwrap().0;
    assert!(ne.iter().all(|&n| n >= 0));
    let nb = [
        size,
        size * ne[0] as usize,
        size * ne[0] as usize * ne[1] as usize,
        size * ne[0] as usize * ne[1] as usize * ne[2] as usize,
    ];
    GgmlTensor {
        type_: kind,
        ne,
        nb,
        ..GgmlTensor::default()
    }
}

fn definition(code: OpCode) -> (Vec<GgmlTensor>, i64) {
    let (shapes, parameter) = match code {
        OpCode::SSM_CONV => (vec![[3, 2, 1, 1], [2, 2, 1, 1]], 0),
        OpCode::SSM_SCAN => (
            vec![
                [2, 1, 2, 2],
                [1, 2, 2, 1],
                [2, 2, 1, 1],
                [1, 2, 1, 1],
                [2, 1, 2, 1],
                [2, 1, 2, 1],
                [1, 1, 1, 1],
            ],
            1,
        ),
        OpCode::RWKV_WKV6 => (
            vec![
                [2, 2, 2, 1],
                [2, 2, 2, 1],
                [2, 2, 2, 1],
                [4, 1, 1, 1],
                [2, 2, 2, 1],
                [8, 1, 1, 1],
            ],
            0,
        ),
        OpCode::GATED_LINEAR_ATTN => (
            vec![[2, 2, 2, 1]; 4]
                .into_iter()
                .chain([[8, 1, 1, 1]])
                .collect(),
            0x3f00_0000,
        ),
        OpCode::RWKV_WKV7 => (
            vec![[2, 2, 2, 1]; 6]
                .into_iter()
                .chain([[8, 1, 1, 1]])
                .collect(),
            0,
        ),
        OpCode::GATED_DELTA_NET => (
            vec![
                [2, 1, 2, 1],
                [2, 1, 2, 1],
                [2, 2, 2, 1],
                [1, 2, 2, 1],
                [1, 2, 2, 1],
                [2, 2, 2, 1],
            ],
            1,
        ),
        _ => unreachable!(),
    };
    let values = shapes
        .into_iter()
        .enumerate()
        .map(|(i, shape)| {
            dense(
                if code == OpCode::SSM_SCAN && i == 6 {
                    26
                } else {
                    0
                },
                shape,
            )
        })
        .collect();
    (values, parameter)
}

/// # Safety
/// Context and all descriptors are live for the entire constructor call.
unsafe fn construct(
    context: &Context,
    code: OpCode,
    sources: &[*mut GgmlTensor],
    parameter: i64,
) -> *mut GgmlTensor {
    unsafe {
        match code {
            OpCode::SSM_CONV => ggml_ssm_conv(context.0, sources[0], sources[1]),
            OpCode::SSM_SCAN => ggml_ssm_scan(
                context.0, sources[0], sources[1], sources[2], sources[3], sources[4], sources[5],
                sources[6], parameter,
            ),
            OpCode::RWKV_WKV6 => ggml_rwkv_wkv6(
                context.0, sources[0], sources[1], sources[2], sources[3], sources[4], sources[5],
            ),
            OpCode::GATED_LINEAR_ATTN => ggml_gated_linear_attn(
                context.0,
                sources[0],
                sources[1],
                sources[2],
                sources[3],
                sources[4],
                f32::from_bits(parameter as u32),
            ),
            OpCode::RWKV_WKV7 => ggml_rwkv_wkv7(
                context.0, sources[0], sources[1], sources[2], sources[3], sources[4], sources[5],
                sources[6],
            ),
            OpCode::GATED_DELTA_NET => ggml_gated_delta_net(
                context.0, sources[0], sources[1], sources[2], sources[3], sources[4], sources[5],
                parameter,
            ),
            _ => unreachable!(),
        }
    }
}

fn pointers(values: &mut [GgmlTensor]) -> Vec<*mut GgmlTensor> {
    values
        .iter_mut()
        .map(|value| value as *mut GgmlTensor)
        .collect()
}

fn bound(context: &Context, values: &[GgmlTensor]) -> (Vec<*mut GgmlTensor>, Vec<Guard>) {
    values
        .iter()
        .map(|&value| {
            let count: usize = value.ne.iter().map(|&n| n as usize).product();
            let word = if value.type_ == 26 {
                0_u32
            } else {
                0.125_f32.to_bits()
            };
            let bytes = (0..count)
                .flat_map(|_| word.to_le_bytes())
                .collect::<Vec<_>>();
            context.install(value, &bytes, 1024)
        })
        .unzip()
}

#[test]
fn constructors_preserve_source_roles_dense_f32_layout_and_raw_parameters() {
    for code in CODES {
        let context = Context::new();
        let (mut values, parameter) = definition(code);
        let originals = values.clone();
        let sources = pointers(&mut values);
        let before = context.used();
        // SAFETY: descriptors remain live; constructors do not inspect payloads.
        unsafe {
            let output = construct(&context, code, &sources, parameter);
            assert!(!output.is_null(), "{code:?}: {}", error());
            let value = &*output;
            assert_eq!(value.type_, 0);
            assert_eq!(value.op, code.id() as i32);
            assert_eq!(&value.src[..sources.len()], sources.as_slice());
            assert!(value.src[sources.len()..].iter().all(|p| p.is_null()));
            assert!(value.data.is_null() && value.buffer.is_null() && value.view_src.is_null());
            assert_eq!(value.view_offs, 0);
            assert_eq!(value.flags, 0);
            assert_eq!(value.name, [0; 64]);
            assert_eq!(value.op_params[0], parameter as i32);
            assert_eq!(&value.op_params[1..], &[0; 15]);
            assert_eq!(value.nb, dense(0, value.ne).nb);
            assert!(context.used() > before);
            let lowered = lower(value).unwrap();
            assert_eq!(lowered.op.code(), code);
            assert_eq!(lowered.sources, sources);
            let desc = crate::ggml_memory::descriptor(value).unwrap();
            let encoded =
                crate::ggml_ops::from_core(&mut *context.0, &lowered.op, desc, &sources, None)
                    .unwrap();
            assert_eq!((*encoded).op_params, value.op_params);
            assert_eq!(context.tensors(), [output, encoded]);
        }
        assert_eq!(values, originals);
    }
}

#[test]
fn metadata_defers_only_the_checks_deferred_by_each_frozen_constructor() {
    for code in CODES {
        let context = Context::new();
        let (mut values, mut parameter) = definition(code);
        match code {
            OpCode::SSM_CONV => {
                for value in &mut values {
                    value.type_ = 999;
                    value.nb = [0; 4];
                }
            }
            OpCode::SSM_SCAN => {
                for value in &mut values[..6] {
                    *value = dense(1, value.ne);
                }
                values[4] = dense(1, [2, 3, 2, 1]);
                values[5] = values[4];
                parameter = 7;
            }
            OpCode::RWKV_WKV6 => {
                for value in &mut values {
                    *value = dense(1, value.ne);
                }
                values[3] = dense(1, [0, 1, 1, 1]);
            }
            OpCode::GATED_LINEAR_ATTN => {
                for value in &mut values {
                    *value = dense(26, value.ne);
                }
                parameter = 0x7fc0_1234;
            }
            OpCode::RWKV_WKV7 => values[0] = dense(30, [1, 1, 1, 1]),
            OpCode::GATED_DELTA_NET => {
                values[0] = dense(0, [1, 1, 1, 1]);
                values[0].nb[0] = 12; // contiguous_rows ignores a single scalar.
                values[3] = dense(0, [1, 1, 1, 1]);
                parameter = 7;
            }
            _ => unreachable!(),
        }
        let sources = pointers(&mut values);
        // SAFETY: successful metadata-only original domains, no payload access.
        let output = unsafe { construct(&context, code, &sources, parameter) };
        assert!(!output.is_null(), "{code:?}: {}", error());
        // SAFETY: a successful output in the live context.
        unsafe {
            assert_eq!((*output).op_params[0], parameter as i32);
        }
    }
}

#[test]
fn checked_constructor_failures_do_not_allocate_partial_outputs() {
    for code in CODES {
        for choice in 0..4 {
            let context = Context::new();
            let (mut values, mut parameter) = definition(code);
            match (code, choice) {
                (OpCode::SSM_CONV, 0) => values[0].ne[3] = 2,
                (OpCode::SSM_CONV, 1) => values[1].ne[2] = 2,
                (OpCode::SSM_CONV, 2) => values[0].ne[0] = 0,
                (OpCode::SSM_CONV, 3) => {
                    values[0].ne[0] = i64::MAX;
                    values[1].ne[0] = -1;
                }
                (OpCode::SSM_SCAN, 0) => parameter = 0,
                (OpCode::SSM_SCAN, 1) => parameter = i64::from(i32::MAX) + 1,
                (OpCode::SSM_SCAN, 2) => values[6].type_ = 0,
                (OpCode::SSM_SCAN, 3) => values[1].nb[1] += 4,
                (OpCode::GATED_DELTA_NET, 0) => parameter = 0,
                (OpCode::GATED_DELTA_NET, 1) => values[0].type_ = 26,
                (OpCode::GATED_DELTA_NET, 2) => values[5].ne[2] += 1,
                (OpCode::GATED_DELTA_NET, 3) => values[0].nb[0] = 8,
                (_, 0) => values[0].nb[0] = 8,
                (_, 1) => values[1].ne[0] += 1,
                (_, 2) => values.last_mut().unwrap().ne[0] += 1,
                (_, 3) => values[1].ne[2] += 1,
                _ => unreachable!(),
            }
            let sources = pointers(&mut values);
            let before = context.used();
            // SAFETY: all descriptors are live even when their metadata is invalid.
            unsafe {
                crate::llama_rust_clear_error();
                assert!(
                    construct(&context, code, &sources, parameter).is_null(),
                    "{code:?}/{choice}"
                );
            }
            assert!(!error().is_empty());
            assert_eq!(context.used(), before, "{code:?}/{choice}");
        }
    }
}

#[test]
fn empty_outputs_skip_numerical_type_and_parameter_restrictions() {
    for code in CODES {
        let context = Context::new();
        let (mut values, parameter) = definition(code);
        match code {
            OpCode::SSM_CONV => values[0] = dense(0, [1, 2, 1, 1]),
            OpCode::SSM_SCAN => {
                for (index, axis) in [(1, 3), (2, 2), (4, 3), (5, 3), (6, 0)] {
                    let mut ne = values[index].ne;
                    ne[axis] = 0;
                    values[index] = dense(values[index].type_, ne);
                }
            }
            OpCode::GATED_DELTA_NET => {
                for value in &mut values[..3] {
                    let mut ne = value.ne;
                    ne[0] = 0;
                    *value = dense(0, ne);
                }
                values[5] = dense(0, [0, 0, 2, 1]);
            }
            _ => {
                let last = values.len() - 1;
                for (index, value) in values[..last].iter_mut().enumerate() {
                    if code != OpCode::RWKV_WKV6 || index != 3 {
                        let mut ne = value.ne;
                        ne[0] = 0;
                        *value = dense(0, ne);
                    }
                }
                values[last] = dense(0, [0, 1, 1, 1]);
            }
        }
        let (sources, guards) = bound(&context, &values);
        let before = guards.iter().map(|g| g.0.clone()).collect::<Vec<_>>();
        // SAFETY: sources and empty output stay live; byte spans remain valid
        // after the raw type/parameter changes that empty dispatch must ignore.
        unsafe {
            let output = construct(&context, code, &sources, parameter);
            assert!(!output.is_null(), "{code:?}: {}", error());
            let value = &mut *output;
            assert!(value.ne.contains(&0));
            value.type_ = 26;
            value.op_params[0] = -7;
            assert_eq!(context.compute(output), 0, "{code:?}: {}", error());
        }
        for (guard, expected) in guards.iter().zip(before) {
            assert_eq!(guard.0, expected);
        }
    }
}

#[test]
fn gated_delta_snapshot_narrowing_is_metadata_only_and_allocation_bounded() {
    for snapshots in [1_i64, i64::from(i32::MAX) + 2, (1_i64 << 32) + 1] {
        let context = Context::new();
        let (mut values, _) = definition(OpCode::GATED_DELTA_NET);
        for value in &mut values[..3] {
            let mut ne = value.ne;
            ne[0] = 0;
            *value = dense(0, ne);
        }
        values[5] = dense(0, [0, 0, 2, 1]);
        let (sources, _owners) = bound(&context, &values);
        // SAFETY: zero width keeps every snapshot product and allocation empty.
        unsafe {
            let output = construct(&context, OpCode::GATED_DELTA_NET, &sources, snapshots);
            assert!(!output.is_null(), "{}", error());
            assert_eq!((*output).ne, [0, 2, 1, 1]);
            assert_eq!((*output).op_params[0], snapshots as i32);
            assert_eq!(context.compute(output), 0, "{}", error());
        }
    }
}

#[test]
fn all_nonempty_recurrent_outputs_reject_input_overlap_before_publication() {
    for code in CODES {
        let context = Context::new();
        let (values, parameter) = definition(code);
        let (sources, guards) = bound(&context, &values);
        let before = guards.iter().map(|g| g.0.clone()).collect::<Vec<_>>();
        // SAFETY: every owner reserves 1024 bytes, covering both the source and
        // this small output descriptor even while the pointers overlap.
        unsafe {
            let output = construct(&context, code, &sources, parameter);
            assert!(!output.is_null(), "{}", error());
            for &source in &sources {
                if (*source).ne.contains(&0) {
                    continue;
                }
                (*output).data = (*source).data;
                assert_ne!(context.compute(output), 0, "{code:?}");
                assert!(error().contains("overlap"), "{code:?}: {}", error());
                for (guard, expected) in guards.iter().zip(&before) {
                    assert_eq!(&guard.0, expected);
                }
            }
        }
    }
}

#[test]
fn malformed_flat_output_layout_and_late_gated_delta_failure_are_atomic() {
    for code in CODES {
        let context = Context::new();
        let (values, parameter) = definition(code);
        let (sources, _owners) = bound(&context, &values);
        let mut output_guard = Guard::new(&[], 1024);
        let before = output_guard.0.clone();
        // SAFETY: the complete malformed output span fits this aligned owner.
        unsafe {
            let output = construct(&context, code, &sources, parameter);
            assert!(!output.is_null(), "{}", error());
            (*output).data = output_guard.pointer().cast();
            if code == OpCode::SSM_CONV {
                (*output).nb[0] = 8;
            } else {
                (*output).nb[1] += 4;
            }
            // A one-dimensional scan needs its active scalar stride changed.
            if code == OpCode::SSM_SCAN {
                (*output).nb[0] = 8;
            }
            assert_ne!(context.compute(output), 0, "{code:?}");
            assert_eq!(output_guard.0, before);
        }
    }
    let context = Context::new();
    let (values, parameter) = definition(OpCode::GATED_DELTA_NET);
    let (sources, mut owners) = bound(&context, &values);
    // A later token's beta is NaN, after valid local working-state updates.
    let nan = f32::NAN.to_le_bytes();
    // SAFETY: beta has four F32 words; mutate only its last word.
    unsafe { ptr::copy_nonoverlapping(nan.as_ptr(), owners[4].pointer().add(12), 4) };
    let inputs_before = owners.iter().map(|g| g.0.clone()).collect::<Vec<_>>();
    let mut destination = Guard::new(&[], 1024);
    let destination_before = destination.0.clone();
    // SAFETY: source and output owner spans are live and disjoint.
    unsafe {
        let output = construct(&context, OpCode::GATED_DELTA_NET, &sources, parameter);
        assert!(!output.is_null(), "{}", error());
        (*output).data = destination.pointer().cast();
        assert_ne!(context.compute(output), 0);
        assert!(error().contains("nonfinite"), "{}", error());
    }
    assert_eq!(destination.0, destination_before);
    for (owner, before) in owners.iter().zip(inputs_before) {
        assert_eq!(owner.0, before);
    }
}

#[test]
fn ssm_convolution_publishes_in_native_sequence_token_channel_order() {
    let context = Context::new();
    let input = [1.0_f32, 2.0, 3.0, 10.0, 20.0, 30.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<_>>();
    let weights = [1.0_f32; 4]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<_>>();
    let (a, _a_owner) = context.install(dense(0, [3, 2, 1, 1]), &input, 64);
    let (b, _b_owner) = context.install(dense(0, [2, 2, 1, 1]), &weights, 64);
    let mut output_guard = Guard::new(&[], 64);
    // SAFETY: intentionally overlapping destination rows remain disjoint from
    // both inputs, and every address fits the exclusively owned output guard.
    unsafe {
        let output = ggml_ssm_conv(context.0, a, b);
        assert!(!output.is_null(), "{}", error());
        (*output).nb = [4, 4, 8, 8];
        (*output).data = output_guard.pointer().cast();
        assert_eq!(context.compute(output), 0, "{}", error());
    }
    assert_eq!(
        &output_guard.bytes()[8..20],
        [3.0_f32, 5.0, 50.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>()
    );
    assert!(
        output_guard.bytes()[..8]
            .iter()
            .chain(&output_guard.bytes()[20..])
            .all(|&v| v == 0xa5)
    );
}

#[cfg(any(
    all(target_arch = "x86_64", target_os = "windows", target_env = "msvc"),
    all(target_arch = "x86_64", target_os = "linux", target_env = "gnu")
))]
mod original {
    use super::*;

    struct Record {
        metadata: GgmlTensor,
        payload: &'static [u8],
    }
    struct Reader {
        bytes: &'static [u8],
        at: usize,
    }
    impl Reader {
        fn take(&mut self, n: usize) -> &'static [u8] {
            let value = &self.bytes[self.at..self.at + n];
            self.at += n;
            value
        }
        fn u8(&mut self) -> u8 {
            self.take(1)[0]
        }
        fn u32(&mut self) -> u32 {
            u32::from_le_bytes(self.take(4).try_into().unwrap())
        }
        fn i32(&mut self) -> i32 {
            i32::from_le_bytes(self.take(4).try_into().unwrap())
        }
        fn i64(&mut self) -> i64 {
            i64::from_le_bytes(self.take(8).try_into().unwrap())
        }
        fn wide(&mut self) -> usize {
            u64::from_le_bytes(self.take(8).try_into().unwrap())
                .try_into()
                .unwrap()
        }
        fn blob(&mut self) -> &'static [u8] {
            let n = self.u32() as usize;
            self.take(n)
        }
        fn string(&mut self) -> &'static str {
            std::str::from_utf8(self.blob()).unwrap()
        }
        fn indices(&mut self) -> Vec<usize> {
            let n = self.u32();
            (0..n).map(|_| self.u32() as usize).collect()
        }
        fn tensor(&mut self) -> Record {
            let kind = self.u32() as i32;
            let ne = std::array::from_fn(|_| i64::try_from(self.wide()).unwrap());
            let nb = std::array::from_fn(|_| self.wide());
            let n = self.wide();
            Record {
                metadata: GgmlTensor {
                    type_: kind,
                    ne,
                    nb,
                    ..GgmlTensor::default()
                },
                payload: self.take(n),
            }
        }
    }

    fn run(
        name: &str,
        code: OpCode,
        parameter: i64,
        inputs: &[Record],
        expected: &Record,
        unsupported: bool,
    ) -> usize {
        let context = Context::new();
        let (sources, owners): (Vec<_>, Vec<_>) = inputs
            .iter()
            .map(|record| context.install(record.metadata, record.payload, record.payload.len()))
            .unzip();
        let originals = owners
            .iter()
            .map(|owner| owner.0.clone())
            .collect::<Vec<_>>();
        let mut destination =
            Guard::new(&vec![0x5a; expected.payload.len()], expected.payload.len());
        let before = destination.0.clone();
        // SAFETY: all fixture descriptors have original bounded spans retained
        // in owned aligned buffers. The output guard stays live through compute.
        unsafe {
            let output = construct(&context, code, &sources, parameter);
            assert!(!output.is_null(), "{name}: {}", error());
            assert_eq!((*output).type_, expected.metadata.type_, "{name}");
            assert_eq!((*output).ne, expected.metadata.ne, "{name}");
            assert_eq!((*output).nb, expected.metadata.nb, "{name}");
            if !expected.payload.is_empty() {
                (*output).data = destination.pointer().cast();
            }
            let status = context.compute(output);
            if unsupported {
                assert_ne!(status, 0, "{name}: expected explicit numerical boundary");
                let domain = if code == OpCode::GATED_DELTA_NET {
                    "unverified"
                } else {
                    "competing NaN payloads"
                };
                assert!(error().contains(domain), "{name}: {}", error());
                assert_eq!(
                    destination.0, before,
                    "{name}: failed computation published bytes"
                );
            } else {
                assert_eq!(status, 0, "{name}: {}", error());
                assert_eq!(
                    &destination.bytes()[8..8 + expected.payload.len()],
                    expected.payload,
                    "{name}"
                );
                assert_eq!(&destination.bytes()[..8], &[0xa5; 8], "{name}");
                assert!(
                    destination.bytes()[8 + expected.payload.len()..]
                        .iter()
                        .all(|&v| v == 0xa5),
                    "{name}"
                );
            }
        }
        for (owner, before) in owners.iter().zip(originals) {
            assert_eq!(owner.0, before, "{name}: source mutation");
        }
        if unsupported {
            0
        } else {
            expected.payload.len()
        }
    }

    fn recurrent(bytes: &'static [u8]) -> (u32, usize, usize) {
        let mut reader = Reader { bytes, at: 0 };
        assert_eq!(reader.take(8), b"GGRC0001");
        let count = reader.u32();
        let mut compared = 0;
        let mut rejected = 0;
        for _ in 0..count {
            let name = reader.string();
            let tag = reader.string();
            assert!(matches!(reader.u32(), 1 | 3));
            let snapshots = reader.u32();
            let scale = reader.u32();
            let ninputs = reader.u32();
            let inputs = (0..ninputs).map(|_| reader.tensor()).collect::<Vec<_>>();
            let expected = reader.tensor();
            let (code, parameter) = match tag {
                "ssm_conv" => (OpCode::SSM_CONV, 0),
                "ssm_scan" => (OpCode::SSM_SCAN, i64::from(snapshots)),
                "rwkv_wkv6" => (OpCode::RWKV_WKV6, 0),
                "gated_linear_attn" => (OpCode::GATED_LINEAR_ATTN, i64::from(scale)),
                "rwkv_wkv7" => (OpCode::RWKV_WKV7, 0),
                _ => panic!("unexpected original operation {tag}"),
            };
            let unsupported = matches!(
                name,
                "nan_payloads_ssm_conv"
                    | "nan_payloads_ssm_scan"
                    | "nan_payloads_rwkv_wkv6"
                    | "nan_payloads_gated_linear_attn"
                    | "nan_payloads_rwkv_wkv7"
            );
            rejected += usize::from(unsupported);
            compared += run(name, code, parameter, &inputs, &expected, unsupported);
        }
        assert_eq!(reader.at, bytes.len());
        (count, compared, rejected)
    }

    fn gated_delta(bytes: &'static [u8], expected_total: u32) -> (usize, usize, usize) {
        let mut reader = Reader { bytes, at: 0 };
        assert_eq!(reader.take(8), b"GGHC0001");
        let count = reader.u32();
        assert_eq!(count, expected_total);
        let (mut selected, mut compared, mut rejected) = (0, 0, 0);
        for _ in 0..count {
            let name = reader.string();
            let tag = reader.string();
            assert!(matches!(reader.u32(), 1 | 3));
            let nparams = reader.u32();
            let parameters = (0..nparams).map(|_| reader.wide()).collect::<Vec<_>>();
            let ninputs = reader.u32();
            let inputs = (0..ninputs).map(|_| reader.tensor()).collect::<Vec<_>>();
            let expected = reader.tensor();
            if tag == "gated_delta_net" {
                let unsupported = name.starts_with("unsupported_");
                selected += 1;
                rejected += usize::from(unsupported);
                compared += run(
                    name,
                    OpCode::GATED_DELTA_NET,
                    parameters[0] as i64,
                    &inputs,
                    &expected,
                    unsupported,
                );
            }
        }
        assert_eq!(reader.at, bytes.len());
        (selected, compared, rejected)
    }

    #[test]
    fn public_recurrent_graphs_replay_all_retained_original_profiles() {
        #[cfg(target_os = "windows")]
        let data =
            include_bytes!("../../tensor/tests/fixtures/recurrent/msvc/recurrent-reference.bin");
        #[cfg(target_os = "linux")]
        let data =
            include_bytes!("../../tensor/tests/fixtures/recurrent/gnu/recurrent-reference.bin");
        assert_eq!(recurrent(data), (944, 1_145_804, 5));
        #[cfg(target_os = "windows")]
        let ieee = include_bytes!(
            "../../tensor/tests/fixtures/recurrent/msvc/recurrent-ieee-reference.bin"
        );
        #[cfg(target_os = "linux")]
        let ieee = include_bytes!(
            "../../tensor/tests/fixtures/recurrent/gnu/recurrent-ieee-reference.bin"
        );
        assert_eq!(recurrent(ieee), (450, 132_336, 0));
    }

    #[test]
    fn public_gated_delta_graphs_replay_retained_original_native_and_edge_cases() {
        #[cfg(target_os = "windows")]
        let data = include_bytes!(
            "../../tensor/tests/fixtures/gated-delta-hyperconnection/msvc/attention-reference.bin"
        );
        #[cfg(target_os = "linux")]
        let data = include_bytes!(
            "../../tensor/tests/fixtures/gated-delta-hyperconnection/gnu/attention-reference.bin"
        );
        let (cases, compared, rejected) = gated_delta(data, 867);
        assert_eq!(cases, 300);
        assert_eq!(rejected, 0);
        assert!(compared > 0);
        #[cfg(target_os = "windows")]
        let edges = include_bytes!(
            "../../tensor/tests/fixtures/gated-delta-hyperconnection/msvc/edges/attention-reference.bin"
        );
        #[cfg(target_os = "linux")]
        let edges = include_bytes!(
            "../../tensor/tests/fixtures/gated-delta-hyperconnection/gnu/edges/attention-reference.bin"
        );
        let (cases, edge_bytes, rejected) = gated_delta(edges, 89);
        assert_eq!(cases, 31);
        assert!(edge_bytes > 0);
        assert!(rejected > 0);
        eprintln!(
            "public GATED_DELTA_NET original cases=331, exact bytes={}, explicit nonfinite rejections={rejected}",
            compared + edge_bytes
        );
    }

    struct PublicRecord {
        metadata: GgmlTensor,
        sources: [i32; 10],
        view: i32,
        null_flags: u32,
        name: &'static [u8],
        initial_kind: i32,
        input: &'static [u8],
        logical: &'static [u8],
    }
    impl PublicRecord {
        fn read(reader: &mut Reader) -> Self {
            let kind = reader.i32();
            let code = reader.i32();
            let ne = std::array::from_fn(|_| reader.i64());
            let nb = std::array::from_fn(|_| reader.wide());
            let params = std::array::from_fn(|_| reader.i32());
            let flags = reader.i32();
            let sources = std::array::from_fn(|_| reader.i32());
            let view = reader.i32();
            let offset = reader.wide();
            let null_flags = reader.u32();
            let name = reader.blob();
            let initial_kind = reader.i32();
            let input = reader.blob();
            let logical = reader.blob();
            Self {
                metadata: GgmlTensor {
                    type_: kind,
                    op: code,
                    ne,
                    nb,
                    op_params: params,
                    flags,
                    view_offs: offset,
                    ..GgmlTensor::default()
                },
                sources,
                view,
                null_flags,
                name,
                initial_kind,
                input,
                logical,
            }
        }
        unsafe fn check(&self, pointer: *mut GgmlTensor, tensors: &[*mut GgmlTensor], label: &str) {
            // SAFETY: caller supplies the live context's complete tensor table.
            let actual = unsafe { &*pointer };
            let expected = &self.metadata;
            let resolve = |index: i32| {
                if index < 0 {
                    ptr::null_mut()
                } else {
                    tensors[index as usize]
                }
            };
            assert_eq!(actual.type_, expected.type_, "{label}: type");
            assert_eq!(actual.ne, expected.ne, "{label}: shape");
            assert_eq!(actual.nb, expected.nb, "{label}: strides");
            assert_eq!(actual.op, expected.op, "{label}: operation");
            assert_eq!(actual.op_params, expected.op_params, "{label}: parameters");
            assert_eq!(actual.flags, expected.flags, "{label}: flags");
            assert_eq!(
                actual.src,
                self.sources.map(resolve),
                "{label}: source slots"
            );
            assert_eq!(
                actual.view_src,
                resolve(self.view),
                "{label}: canonical view owner"
            );
            assert_eq!(actual.view_offs, expected.view_offs, "{label}: view offset");
            assert_eq!(
                crate::ggml_ops::name(actual).unwrap(),
                self.name,
                "{label}: name"
            );
            let flags = u32::from(actual.buffer.is_null())
                | (u32::from(actual.data.is_null()) << 1)
                | (u32::from(actual.extra.is_null()) << 2)
                | (u32::from(actual.view_src.is_null()) << 3);
            assert_eq!(flags, self.null_flags, "{label}: pointer presence");
            if self.view >= 0 && !actual.data.is_null() {
                // SAFETY: captured views are inside their live canonical owner.
                let owner = unsafe { &*resolve(self.view) };
                assert_eq!(
                    actual.data.cast::<u8>(),
                    owner.data.cast::<u8>().wrapping_add(actual.view_offs),
                    "{label}: view data owner"
                );
            }
        }
    }

    #[test]
    fn all_original_public_recurrent_metadata_allocations_graphs_and_words_replay() {
        let data = include_bytes!("../tests/fixtures/ggml-recurrent-constructors-original.bin");
        let mut reader = Reader { bytes: data, at: 0 };
        assert_eq!(reader.take(8), b"GGRABI01");
        assert_eq!(reader.u32(), 83);
        let (mut metadata_cases, mut numeric_cases, mut descriptors, mut compared) = (0, 0, 0, 0);
        for _ in 0..83 {
            let label = reader.string();
            let code = OpCode::from_id(reader.i32() as u32).unwrap();
            let no_alloc = reader.u8() != 0;
            let parameter = reader.i64();
            let source_indices = reader.indices();
            let result_index = reader.u32() as usize;
            let allocation = reader.wide();
            let output_strides = (reader.u8() != 0).then(|| std::array::from_fn(|_| reader.wide()));
            let count = reader.u32() as usize;
            let records = (0..count)
                .map(|_| PublicRecord::read(&mut reader))
                .collect::<Vec<_>>();
            let graph_order = reader.indices();
            let context = Context::with_allocation(no_alloc);
            assert_eq!(
                result_index + 1,
                records.len(),
                "{label}: fresh final result"
            );
            let mut tensors: Vec<*mut GgmlTensor> = Vec::new();
            let mut owners = Vec::new();
            for record in &records[..result_index] {
                // ggml_view_tensor preserves OP_NONE. Ownership is carried by
                // view_src, not by the separate numerical VIEW operation.
                assert_eq!(record.metadata.op, 0, "{label}: source operation");
                // SAFETY: input records and owners remain live, views only
                // reference earlier context descriptors with complete spans.
                let tensor = unsafe {
                    if record.view < 0 {
                        assert!(record.initial_kind >= 0);
                        let mut initial = record.metadata;
                        initial.type_ = record.initial_kind;
                        let (tensor, guard) =
                            context.install(initial, record.input, record.input.len());
                        (*tensor).type_ = record.metadata.type_;
                        crate::ggml_ops::set_name(&mut *tensor, record.name);
                        owners.push(guard);
                        tensor
                    } else {
                        assert_eq!(record.initial_kind, -1, "{label}: borrowed view type");
                        assert!((record.view as usize) < tensors.len());
                        crate::ggml_alias_constructors::ggml_view_tensor(
                            context.0,
                            tensors[record.view as usize],
                        )
                    }
                };
                assert!(!tensor.is_null(), "{label}: {}", error());
                if !no_alloc {
                    let mut physical = vec![0; record.input.len()];
                    // SAFETY: owner/view spans contain the complete captured
                    // physical input, including unchanged padding bytes.
                    unsafe { crate::ggml_memory::read(&*tensor, 0, &mut physical) }.unwrap();
                    assert_eq!(physical, record.input, "{label}: physical input bytes");
                }
                tensors.push(tensor);
            }
            let sources = source_indices
                .iter()
                .map(|&index| tensors[index])
                .collect::<Vec<_>>();
            let before = context.used();
            // SAFETY: all captured source metadata and constructor arguments
            // have live owners; constructor outputs do not alias their inputs.
            let output = unsafe { construct(&context, code, &sources, parameter) };
            assert!(!output.is_null(), "{label}: {}", error());
            assert_eq!(
                context.used() - before,
                allocation,
                "{label}: output arena allocation"
            );
            tensors.push(output);
            assert_eq!(context.tensors(), tensors, "{label}: tensor creation order");
            let mut output_owner = None;
            // SAFETY: captured stride overrides apply only to this dedicated
            // output, whose replacement owner covers the complete byte span.
            unsafe {
                if let Some(strides) = output_strides {
                    (*output).nb = strides;
                }
                if !no_alloc {
                    let span = crate::ggml_memory::descriptor(&*output)
                        .unwrap()
                        .byte_span()
                        .unwrap();
                    if span > 0 {
                        let mut guard = Guard::new(&vec![0x5a; span], span);
                        (*output).data = guard.pointer().cast();
                        output_owner = Some(guard);
                    }
                }
                for (record, &tensor) in records.iter().zip(&tensors) {
                    record.check(tensor, &tensors, label);
                }
            }
            descriptors += records.len();
            let graph = context.graph(output);
            // SAFETY: graph and node indices refer to the live context table.
            unsafe {
                assert_eq!(
                    ggml_graph_n_nodes(graph) as usize,
                    graph_order.len(),
                    "{label}: graph size"
                );
                for (index, &expected) in graph_order.iter().enumerate() {
                    assert_eq!(
                        ggml_graph_node(graph, index as i32),
                        tensors[expected],
                        "{label}: graph order"
                    );
                }
            }
            if no_alloc {
                metadata_cases += 1;
                continue;
            }
            let inputs_before = owners
                .iter()
                .map(|guard| guard.0.clone())
                .collect::<Vec<_>>();
            let output_before = output_owner.as_ref().map(|guard| guard.0.clone());
            // SAFETY: every numerical payload and guard outlives this call.
            unsafe {
                assert_eq!(
                    ggml_graph_compute_with_ctx(context.0, graph, 1),
                    0,
                    "{label}: {}",
                    error()
                );
            }
            for (guard, before) in owners.iter().zip(inputs_before) {
                assert_eq!(guard.0, before, "{label}: source bytes or guards");
            }
            for (&tensor, record) in tensors.iter().zip(&records) {
                // SAFETY: descriptor and complete original-sized payload live.
                let actual = unsafe { crate::ggml_memory::snapshot(tensor) }
                    .unwrap()
                    .to_bytes()
                    .unwrap();
                assert_eq!(actual, record.logical, "{label}: captured logical words");
                compared += actual.len();
            }
            if let (Some(guard), Some(before)) = (&output_owner, &output_before) {
                let expected = &records[result_index].metadata;
                let mut written = vec![false; guard.bytes().len()];
                for i3 in 0..expected.ne[3] as usize {
                    for i2 in 0..expected.ne[2] as usize {
                        for i1 in 0..expected.ne[1] as usize {
                            for i0 in 0..expected.ne[0] as usize {
                                let offset = 8
                                    + i0 * expected.nb[0]
                                    + i1 * expected.nb[1]
                                    + i2 * expected.nb[2]
                                    + i3 * expected.nb[3];
                                written[offset..offset + 4].fill(true);
                            }
                        }
                    }
                }
                // SAFETY: every initialized u64 in the saved owner is readable.
                let before_bytes = unsafe {
                    std::slice::from_raw_parts(before.as_ptr().cast::<u8>(), before.len() * 8)
                };
                for (index, (&got, &old)) in guard.bytes().iter().zip(before_bytes).enumerate() {
                    if !written[index] {
                        assert_eq!(got, old, "{label}: output guard/padding {index}");
                    }
                }
            }
            assert_eq!(
                context.tensors(),
                tensors,
                "{label}: compute allocation stability"
            );
            numeric_cases += 1;
        }
        assert_eq!(reader.at, data.len());
        assert_eq!(
            (metadata_cases, numeric_cases, descriptors, compared),
            (47, 36, 612, 36_712)
        );
    }
}
