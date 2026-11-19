//! Public constructors, checked storage boundaries and unchanged original HC graphs.

use super::*;
use crate::GgmlInitParams;
use crate::ggml::*;
use std::ffi::CStr;

fn error() -> String {
    // SAFETY: this thread's diagnostic remains live until the next FFI call.
    unsafe { CStr::from_ptr(crate::llama_rust_last_error()) }
        .to_string_lossy()
        .into_owned()
}

struct Context(*mut GgmlContext);
impl Context {
    fn new(no_alloc: bool) -> Self {
        // SAFETY: this test exclusively owns the new bounded context.
        unsafe {
            crate::llama_rust_clear_error();
            let context = ggml_init(GgmlInitParams {
                mem_size: 262_144,
                mem_buffer: ptr::null_mut(),
                no_alloc: u8::from(no_alloc),
            });
            assert!(!context.is_null(), "{}", error());
            Self(context)
        }
    }
    fn used(&self) -> usize {
        // SAFETY: this is a live exclusively owned context.
        unsafe { ggml_used_mem(self.0) }
    }
    fn compute(&self, output: *mut GgmlTensor) -> i32 {
        let graph = self.graph(output);
        // SAFETY: every descriptor and borrowed allocation outlives this call.
        unsafe { ggml_graph_compute_with_ctx(self.0, graph, 1) }
    }
    fn graph(&self, output: *mut GgmlTensor) -> *mut crate::ggml_graph::GgmlGraph {
        // SAFETY: every descriptor and borrowed allocation outlives this call.
        unsafe {
            crate::llama_rust_clear_error();
            let graph = ggml_new_graph_custom(self.0, 32, 0);
            assert!(!graph.is_null(), "{}", error());
            ggml_build_forward_expand(graph, output);
            assert!(error().is_empty(), "{}", error());
            graph
        }
    }
    #[cfg(any(
        all(target_arch = "x86_64", target_os = "windows", target_env = "msvc"),
        all(target_arch = "x86_64", target_os = "linux", target_env = "gnu")
    ))]
    fn tensors(&self) -> Vec<*mut GgmlTensor> {
        let mut result = Vec::new();
        // SAFETY: this test owns the complete live context descriptor list.
        unsafe {
            let mut tensor = ggml_get_first_tensor(self.0);
            while !tensor.is_null() {
                assert!(result.len() < 32 && !result.contains(&tensor));
                result.push(tensor);
                tensor = ggml_get_next_tensor(self.0, tensor);
            }
        }
        result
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
        let mut result = Self(vec![
            0xa5a5_a5a5_a5a5_a5a5;
            payload.len().max(capacity).div_ceil(8) + 2
        ]);
        // SAFETY: the aligned initialized owner contains the complete payload.
        unsafe { ptr::copy_nonoverlapping(payload.as_ptr(), result.pointer(), payload.len()) };
        result
    }
    fn pointer(&mut self) -> *mut u8 {
        self.0.as_mut_ptr().cast::<u8>().wrapping_add(8)
    }
    fn bytes(&self) -> &[u8] {
        // SAFETY: all bytes of these initialized u64 values may be read as u8.
        unsafe { std::slice::from_raw_parts(self.0.as_ptr().cast(), self.0.len() * 8) }
    }
}

fn dense(ne: [i64; 4]) -> GgmlTensor {
    assert!(ne.iter().all(|&n| n >= 0));
    let row = ne[0] as usize * 4;
    let plane = row * ne[1] as usize;
    GgmlTensor {
        type_: 0,
        ne,
        nb: [4, row, plane, plane * ne[2] as usize],
        ..GgmlTensor::default()
    }
}

#[derive(Clone, Copy, Debug)]
enum Kind {
    Comb,
    Pre,
    Gated,
    Post,
    PostWithCombination,
}
const KINDS: [Kind; 5] = [
    Kind::Comb,
    Kind::Pre,
    Kind::Gated,
    Kind::Post,
    Kind::PostWithCombination,
];

fn definition(kind: Kind, tokens: i64) -> Vec<GgmlTensor> {
    let shapes = match kind {
        Kind::Comb => vec![[24, tokens, 1, 1], [3, 1, 1, 1], [24, 1, 1, 1]],
        Kind::Pre => vec![[3, 4, tokens, 1], [4, tokens, 1, 1]],
        Kind::Gated => vec![[3, 4, tokens, 1]; 2],
        Kind::Post => vec![[3, tokens, 1, 1], [3, 4, tokens, 1], [4, tokens, 1, 1]],
        Kind::PostWithCombination => vec![
            [3, tokens, 1, 1],
            [3, 4, tokens, 1],
            [4, tokens, 1, 1],
            [4, 4, tokens, 1],
        ],
    };
    shapes.into_iter().map(dense).collect()
}

fn pointers(values: &mut [GgmlTensor]) -> Vec<*mut GgmlTensor> {
    values.iter_mut().map(ptr::from_mut).collect()
}

/// # Safety
/// Every source descriptor is live and exclusively accessible for the call.
unsafe fn construct(
    context: &Context,
    kind: Kind,
    sources: &[*mut GgmlTensor],
    scalar: f32,
    iterations: i32,
) -> *mut GgmlTensor {
    // SAFETY: the caller retains all source descriptors and the live context.
    unsafe {
        match kind {
            Kind::Comb => ggml_dsv4_hc_comb(
                context.0, sources[0], sources[1], sources[2], scalar, iterations,
            ),
            Kind::Pre => ggml_dsv4_hc_pre(context.0, sources[0], sources[1]),
            Kind::Gated => ggml_dsv4_hc_pre_gated(context.0, sources[0], sources[1], scalar),
            Kind::Post | Kind::PostWithCombination => ggml_dsv4_hc_post(
                context.0,
                sources[0],
                sources[1],
                sources[2],
                sources.get(3).copied().unwrap_or(ptr::null_mut()),
            ),
        }
    }
}

fn install(values: &mut [GgmlTensor]) -> Vec<Guard> {
    values
        .iter_mut()
        .enumerate()
        .map(|(index, value)| {
            let n = value.ne.iter().product::<i64>() as usize;
            let payload = (0..n)
                .flat_map(|i| (((i + index * 3) % 17) as f32 * 0.0625 - 0.375).to_le_bytes())
                .collect::<Vec<_>>();
            let mut guard = Guard::new(&payload, 1024);
            value.data = guard.pointer().cast();
            guard
        })
        .collect()
}

#[test]
fn metadata_uses_only_asserted_fields_and_roundtrips_every_core_variant() {
    for no_alloc in [false, true] {
        for kind in KINDS {
            let context = Context::new(no_alloc);
            let mut values = definition(kind, 2);
            for value in &mut values {
                value.nb = [usize::MAX, 1, 0, 3];
                value.flags = 31;
                value.name = [b'x' as _; 64];
            }
            let before = values.clone();
            let sources = pointers(&mut values);
            // SAFETY: construction and metadata lowering never read payloads.
            unsafe {
                let output = construct(&context, kind, &sources, -0.0, 3);
                assert!(!output.is_null(), "{kind:?}: {}", error());
                let tensor = &*output;
                let expected_shape = match kind {
                    Kind::Comb => [4, 4, 2, 1],
                    Kind::Pre | Kind::Gated => [3, 2, 1, 1],
                    Kind::Post | Kind::PostWithCombination => [3, 4, 2, 1],
                };
                assert_eq!(tensor.ne, expected_shape);
                assert_eq!(tensor.nb, dense(expected_shape).nb);
                assert_eq!(tensor.type_, 0);
                assert_eq!(tensor.flags, 0);
                assert_eq!(tensor.name, [0; 64]);
                assert!(tensor.buffer.is_null() && tensor.view_src.is_null());
                assert_eq!(tensor.view_offs, 0);
                assert_eq!(tensor.data.is_null(), no_alloc);
                assert_eq!(&tensor.src[..sources.len()], sources.as_slice());
                assert!(
                    tensor.src[sources.len()..]
                        .iter()
                        .all(|source| source.is_null())
                );
                let mut params = [0; 16];
                match kind {
                    Kind::Comb => {
                        params[0] = (-0.0f32).to_bits() as i32;
                        params[1] = 3;
                    }
                    Kind::Pre => params[0] = 1.0f32.to_bits() as i32,
                    Kind::Gated => {
                        params[0] = (-0.0f32).to_bits() as i32;
                        params[1] = 1;
                    }
                    Kind::Post | Kind::PostWithCombination => {}
                }
                assert_eq!(tensor.op_params, params);
                let lowered = lower(tensor).unwrap();
                assert_eq!(lowered.sources, sources);
                let encoded = crate::ggml_ops::from_core(
                    &mut *context.0,
                    &lowered.op,
                    descriptor(tensor).unwrap(),
                    &sources,
                    None,
                )
                .unwrap();
                assert_eq!((*encoded).op, tensor.op);
                assert_eq!((*encoded).op_params, params);
                assert_eq!((*encoded).ne, tensor.ne);
                assert_eq!(lower(&*encoded).unwrap().sources, sources);
            }
            assert_eq!(values, before, "{kind:?}: source mutation");
        }
    }
}

#[test]
fn constructors_preserve_raw_nonfinite_scalar_bits_but_reject_asserted_metadata_atomically() {
    let context = Context::new(true);
    for kind in [Kind::Comb, Kind::Gated] {
        for bits in [0u32, 0x8000_0000, 0x7f80_0000, 0xff80_0000, 0x7fc1_2345] {
            let mut values = definition(kind, 1);
            let sources = pointers(&mut values);
            // SAFETY: only metadata is inspected; nonfinite scalars are retained.
            unsafe {
                let result = construct(&context, kind, &sources, f32::from_bits(bits), i32::MAX);
                assert!(!result.is_null(), "{}", error());
                assert_eq!((*result).op_params[0] as u32, bits);
            }
        }
    }
    for kind in KINDS {
        for bad_type in 0..definition(kind, 1).len() {
            let mut values = definition(kind, 1);
            values[bad_type].type_ = 1;
            let before = values.clone();
            let sources = pointers(&mut values);
            let used = context.used();
            // SAFETY: invalid metadata remains live; rejection precedes allocation.
            unsafe {
                assert!(construct(&context, kind, &sources, 0.01, 3).is_null());
            }
            assert!(!error().is_empty());
            assert_eq!(context.used(), used);
            assert_eq!(values, before);
        }
        for bad_shape in 0..definition(kind, 1).len() {
            let mut values = definition(kind, 1);
            values[bad_shape].ne[3] = 2;
            let before = values.clone();
            let sources = pointers(&mut values);
            let used = context.used();
            // SAFETY: every source descriptor is live despite invalid outer axes.
            unsafe {
                assert!(construct(&context, kind, &sources, 0.01, 3).is_null());
            }
            assert!(!error().is_empty());
            assert_eq!(context.used(), used);
            assert_eq!(values, before);
        }
    }
    for iterations in [i32::MIN, -1, 0] {
        let mut values = definition(Kind::Comb, 1);
        let sources = pointers(&mut values);
        let used = context.used();
        // SAFETY: checked constructor handles invalid iteration counts.
        unsafe {
            assert!(construct(&context, Kind::Comb, &sources, 0.01, iterations).is_null());
        }
        assert_eq!(context.used(), used);
    }
}

#[test]
fn empty_outputs_skip_payloads_and_raw_kernel_parameters() {
    for kind in KINDS {
        let context = Context::new(true);
        let mut values = definition(kind, 0);
        let sources = pointers(&mut values);
        // SAFETY: zero-token outputs read no inputs, including nonempty scale/base.
        unsafe {
            let output = construct(&context, kind, &sources, 0.01, 3);
            assert!(!output.is_null(), "{}", error());
            (*output).op_params[0] = 0x7fc1_2345;
            (*output).op_params[1] = 0;
            assert_eq!(context.compute(output), 0, "{kind:?}: {}", error());
            assert!((*output).data.is_null());
        }
    }
}

#[test]
fn raw_gate_flags_keep_nonzero_semantics_and_ungated_scale_is_checked() {
    let context = Context::new(false);
    let mut values = definition(Kind::Gated, 2);
    let owners = install(&mut values);
    let before = owners
        .iter()
        .map(|owner| owner.0.clone())
        .collect::<Vec<_>>();
    let sources = pointers(&mut values);
    // SAFETY: payloads are live, aligned and disjoint from context-owned outputs.
    unsafe {
        let output = construct(&context, Kind::Gated, &sources, 0.75, 3);
        assert!(!output.is_null(), "{}", error());
        assert_eq!(context.compute(output), 0, "{}", error());
        let bytes = ggml_nbytes(output);
        let expected = std::slice::from_raw_parts((*output).data.cast::<u8>(), bytes).to_vec();
        for flag in [-1, 2, i32::MAX] {
            (*output).op_params[1] = flag;
            assert_eq!(context.compute(output), 0, "{}", error());
            assert_eq!(
                std::slice::from_raw_parts((*output).data.cast::<u8>(), bytes),
                expected
            );
            assert_eq!((*output).op_params[1], flag);
        }
    }
    for (owner, saved) in owners.iter().zip(before) {
        assert_eq!(owner.0, saved);
    }
    let mut values = definition(Kind::Pre, 2);
    let _owners = install(&mut values);
    let sources = pointers(&mut values);
    // SAFETY: raw mutation changes metadata only and must reject before writes.
    unsafe {
        let output = construct(&context, Kind::Pre, &sources, 0.01, 3);
        let bytes = ggml_nbytes(output);
        ptr::write_bytes((*output).data.cast::<u8>(), 0x5a, bytes);
        for bits in [0, 0x8000_0000u32, 2.0f32.to_bits(), f32::NAN.to_bits()] {
            (*output).op_params[0] = bits as i32;
            assert_ne!(context.compute(output), 0);
            assert!(error().contains("scale other than one"), "{}", error());
            assert!(
                std::slice::from_raw_parts((*output).data.cast::<u8>(), bytes)
                    .iter()
                    .all(|&x| x == 0x5a)
            );
        }
    }
}

#[test]
fn admitted_destination_overlap_keeps_ordered_scatter_and_padding() {
    for kind in KINDS {
        let context = Context::new(false);
        let mut values = definition(kind, 2);
        let owners = install(&mut values);
        let before = owners
            .iter()
            .map(|owner| owner.0.clone())
            .collect::<Vec<_>>();
        let sources = pointers(&mut values);
        // SAFETY: outputs borrow an aligned owner with enough space for all strides.
        unsafe {
            let output = construct(&context, kind, &sources, 0.125, 3);
            assert!(!output.is_null(), "{}", error());
            assert_eq!(context.compute(output), 0, "{kind:?}: {}", error());
            let shape = (*output).ne.map(|n| n as usize);
            let logical =
                std::slice::from_raw_parts((*output).data.cast::<u8>(), ggml_nbytes(output))
                    .to_vec();
            for strides in [
                [4, 0, 0, 0],
                [4, 4, 4, 4],
                [
                    8,
                    shape[0] * 8 + 12,
                    (shape[0] * 8 + 12) * shape[1] + 16,
                    2048,
                ],
            ] {
                let mut owner = Guard::new(&[], 4096);
                let mut expected = owner.bytes().to_vec();
                let mut at = 0;
                for i3 in 0..shape[3] {
                    for i2 in 0..shape[2] {
                        for i1 in 0..shape[1] {
                            for i0 in 0..shape[0] {
                                let offset = 8
                                    + i0 * strides[0]
                                    + i1 * strides[1]
                                    + i2 * strides[2]
                                    + i3 * strides[3];
                                expected[offset..offset + 4].copy_from_slice(&logical[at..at + 4]);
                                at += 4;
                            }
                        }
                    }
                }
                (*output).nb = strides;
                (*output).data = owner.pointer().cast();
                assert_eq!(
                    context.compute(output),
                    0,
                    "{kind:?} {strides:?}: {}",
                    error()
                );
                assert_eq!(owner.bytes(), expected, "{kind:?} {strides:?}");
            }
        }
        for (owner, saved) in owners.iter().zip(before) {
            assert_eq!(owner.0, saved);
        }
    }
}

#[test]
fn destination_input_overlap_and_invalid_scalar_stride_reject_without_publication() {
    for kind in KINDS {
        let context = Context::new(false);
        let mut values = definition(kind, 2);
        let owners = install(&mut values);
        let before = owners
            .iter()
            .map(|owner| owner.0.clone())
            .collect::<Vec<_>>();
        let sources = pointers(&mut values);
        // SAFETY: every test range fits the 1024-byte aligned foreign owner.
        unsafe {
            let output = construct(&context, kind, &sources, 0.125, 3);
            assert!(!output.is_null(), "{}", error());
            for source in &sources {
                (*output).data = (**source).data;
                assert_ne!(context.compute(output), 0, "{kind:?}");
                assert!(error().contains("overlap"), "{kind:?}: {}", error());
                for (owner, saved) in owners.iter().zip(&before) {
                    assert_eq!(&owner.0, saved);
                }
            }
            let mut destination = Guard::new(&[], 4096);
            let saved = destination.0.clone();
            (*output).data = destination.pointer().cast();
            for stride in [0, 3, 5] {
                (*output).nb[0] = stride;
                assert_ne!(context.compute(output), 0, "{kind:?} stride={stride}");
                assert!(!error().is_empty());
                assert_eq!(destination.0, saved);
            }
        }
    }
}

#[cfg(any(
    all(target_arch = "x86_64", target_os = "windows", target_env = "msvc"),
    all(target_arch = "x86_64", target_os = "linux", target_env = "gnu")
))]
mod original {
    use super::*;
    use llama_conformance::digest::sha256;
    use std::path::Path;

    struct Reader<'a> {
        bytes: &'a [u8],
        at: usize,
    }
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> &'a [u8] {
            let result = &self.bytes[self.at..self.at.checked_add(n).unwrap()];
            self.at += n;
            result
        }
        fn word(&mut self) -> u32 {
            u32::from_le_bytes(self.take(4).try_into().unwrap())
        }
        fn byte(&mut self) -> u8 {
            self.take(1)[0]
        }
        fn signed(&mut self) -> i32 {
            i32::from_le_bytes(self.take(4).try_into().unwrap())
        }
        fn long(&mut self) -> i64 {
            i64::from_le_bytes(self.take(8).try_into().unwrap())
        }
        fn wide(&mut self) -> usize {
            u64::from_le_bytes(self.take(8).try_into().unwrap())
                .try_into()
                .unwrap()
        }
        fn blob(&mut self) -> &'a [u8] {
            let n = self.word() as usize;
            assert!(n <= 1_048_576);
            self.take(n)
        }
        fn indices(&mut self) -> Vec<usize> {
            let n = self.word();
            assert!(n <= 32);
            (0..n).map(|_| self.word() as usize).collect()
        }
        fn string(&mut self) -> &'a str {
            let n = self.word() as usize;
            assert!(n < 4096);
            std::str::from_utf8(self.take(n)).unwrap()
        }
        fn tensor(&mut self) -> (GgmlTensor, &'a [u8]) {
            let kind = self.word() as i32;
            let ne = std::array::from_fn(|_| i64::try_from(self.wide()).unwrap());
            let nb = std::array::from_fn(|_| self.wide());
            let n = self.wide();
            assert!(n <= 1_048_576);
            (
                GgmlTensor {
                    type_: kind,
                    ne,
                    nb,
                    ..GgmlTensor::default()
                },
                self.take(n),
            )
        }
    }

    fn compare(relative: &str, bytes: usize, digest: &str) -> (usize, usize, usize, usize) {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../tensor/tests/fixtures/gated-delta-hyperconnection")
            .join(relative);
        let data = std::fs::read(&path).unwrap();
        assert_eq!(data.len(), bytes, "{}", path.display());
        assert_eq!(sha256(&data), digest, "{}", path.display());
        let mut reader = Reader {
            bytes: &data,
            at: 0,
        };
        assert_eq!(reader.take(8), b"GGHC0001");
        let total = reader.word();
        let mut counts = (0, 0, 0, 0);
        for _ in 0..total {
            let name = reader.string();
            let tag = reader.string();
            assert!(matches!(reader.word(), 1 | 3));
            let nparams = reader.word();
            assert!(nparams <= 4);
            let params = (0..nparams).map(|_| reader.wide()).collect::<Vec<_>>();
            let ninputs = reader.word();
            assert!(ninputs <= 8);
            let records = (0..ninputs).map(|_| reader.tensor()).collect::<Vec<_>>();
            let (expected, expected_bytes) = reader.tensor();
            if tag == "gated_delta_net" {
                continue;
            }
            let (kind, scalar, iterations) = match tag {
                "dsv4_hc_comb" => {
                    assert_eq!(params.len(), 2);
                    (
                        Kind::Comb,
                        f32::from_bits(params[0] as u32),
                        i32::try_from(params[1]).unwrap(),
                    )
                }
                "dsv4_hc_pre" => {
                    assert!(params.is_empty());
                    (Kind::Pre, 1.0, 1)
                }
                "dsv4_hc_pre_gated" => {
                    assert_eq!(params.len(), 1);
                    (Kind::Gated, f32::from_bits(params[0] as u32), 1)
                }
                "dsv4_hc_post" => {
                    assert_eq!(params.len(), 1);
                    (
                        if params[0] == 0 {
                            Kind::Post
                        } else {
                            Kind::PostWithCombination
                        },
                        1.0,
                        1,
                    )
                }
                _ => panic!("unknown frozen operation {tag}"),
            };
            counts.0 += 1;
            let context = Context::new(false);
            let mut values = records
                .iter()
                .map(|(metadata, _)| *metadata)
                .collect::<Vec<_>>();
            let mut owners = records
                .iter()
                .map(|(_, payload)| Guard::new(payload, payload.len()))
                .collect::<Vec<_>>();
            for (index, (value, owner)) in values.iter_mut().zip(&mut owners).enumerate() {
                value.data = owner.pointer().cast();
                // A nonempty name avoids the source-defined graph-build
                // default naming transition in the read-only-input assertion.
                let name = format!("original_source_{index}");
                for (out, byte) in value.name.iter_mut().zip(name.bytes()) {
                    *out = byte as _;
                }
            }
            let before_values = values.clone();
            let before = owners
                .iter()
                .map(|owner| owner.0.clone())
                .collect::<Vec<_>>();
            let sources = pointers(&mut values);
            // SAFETY: captured descriptors point into complete aligned retained
            // payloads; all owners remain live through the one-worker graph call.
            unsafe {
                let output = construct(&context, kind, &sources, scalar, iterations);
                assert!(!output.is_null(), "{name}: constructor: {}", error());
                assert_eq!((*output).type_, expected.type_, "{name}");
                assert_eq!((*output).ne, expected.ne, "{name}");
                assert_eq!((*output).nb, expected.nb, "{name}");
                assert_eq!(ggml_nbytes(output), expected_bytes.len(), "{name}");
                ptr::write_bytes((*output).data.cast::<u8>(), 0x5a, expected_bytes.len());
                let status = context.compute(output);
                let actual =
                    std::slice::from_raw_parts((*output).data.cast::<u8>(), expected_bytes.len());
                if name.starts_with("unsupported_") {
                    assert_ne!(
                        status, 0,
                        "{name}: source-success boundary was silently accepted"
                    );
                    assert!(error().contains("nonfinite"), "{name}: {}", error());
                    assert!(
                        actual.iter().all(|&x| x == 0x5a),
                        "{name}: failed execution published output"
                    );
                    counts.2 += 1;
                    counts.3 += expected_bytes.len();
                } else {
                    assert_eq!(status, 0, "{name}: {}", error());
                    assert_eq!(actual, expected_bytes, "{name}: original output bytes");
                    counts.1 += expected_bytes.len();
                }
            }
            assert_eq!(values, before_values, "{name}: descriptor mutation");
            for (owner, saved) in owners.iter().zip(before) {
                assert_eq!(owner.0, saved, "{name}: input/guard mutation");
            }
        }
        assert_eq!(reader.at, data.len());
        counts
    }

    #[test]
    fn public_hyperconnection_graphs_replay_all_retained_original_cases() {
        #[cfg(target_os = "windows")]
        let (profile, digest) = (
            "msvc",
            "51b40885a00c48af431bb7f76ee30250d4423032c4abf9ed146f8d58acfbbc31",
        );
        #[cfg(target_os = "linux")]
        let (profile, digest) = (
            "gnu",
            "4f28571626004444d430fc5894023333f0429b079d32c0cf32ad5c6b86ca4ac8",
        );
        assert_eq!(
            compare(
                &format!("{profile}/attention-reference.bin"),
                9_825_714,
                digest
            ),
            (567, 115_972, 0, 0)
        );
        assert_eq!(
            compare(
                &format!("{profile}/edges/attention-reference.bin"),
                144_844,
                "114d2efd7ed82fe8a3588be95bb8bb43e99159523c3561d9b8998558006da717"
            ),
            (58, 1_856, 48, 3_532)
        );
    }

    struct PublicRecord<'a> {
        metadata: GgmlTensor,
        sources: [i32; 10],
        view: i32,
        null_flags: u32,
        name: &'a [u8],
        graph_flags: i32,
        graph_name: &'a [u8],
        input: &'a [u8],
        logical: &'a [u8],
    }
    impl<'a> PublicRecord<'a> {
        fn read(reader: &mut Reader<'a>) -> Self {
            let kind = reader.signed();
            let code = reader.signed();
            let ne = std::array::from_fn(|_| reader.long());
            let nb = std::array::from_fn(|_| reader.wide());
            let params = std::array::from_fn(|_| reader.signed());
            let flags = reader.signed();
            let sources = std::array::from_fn(|_| reader.signed());
            let view = reader.signed();
            let offset = reader.wide();
            let null_flags = reader.word();
            let name = reader.blob();
            let graph_flags = reader.signed();
            let graph_name = reader.blob();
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
                graph_flags,
                graph_name,
                input,
                logical,
            }
        }
        /// # Safety
        /// The pointer and complete context tensor table remain live.
        unsafe fn check(
            &self,
            pointer: *mut GgmlTensor,
            tensors: &[*mut GgmlTensor],
            built: bool,
            label: &str,
        ) {
            // SAFETY: caller retains the actual descriptor and all source owners.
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
            assert_eq!(
                actual.flags,
                if built {
                    self.graph_flags
                } else {
                    expected.flags
                },
                "{label}: flags"
            );
            assert_eq!(
                actual.src,
                self.sources.map(resolve),
                "{label}: source slots"
            );
            assert_eq!(actual.view_src, resolve(self.view), "{label}: view owner");
            assert_eq!(actual.view_offs, expected.view_offs, "{label}: view offset");
            assert_eq!(
                crate::ggml_ops::name(actual).unwrap(),
                if built { self.graph_name } else { self.name },
                "{label}: name"
            );
            let flags = u32::from(actual.buffer.is_null())
                | (u32::from(actual.data.is_null()) << 1)
                | (u32::from(actual.extra.is_null()) << 2)
                | (u32::from(actual.view_src.is_null()) << 3);
            assert_eq!(flags, self.null_flags, "{label}: pointer presence");
            if self.view >= 0 && !actual.data.is_null() {
                // SAFETY: the captured view is within its retained canonical owner.
                let owner = unsafe { &*resolve(self.view) };
                assert_eq!(
                    actual.data.cast::<u8>(),
                    owner.data.cast::<u8>().wrapping_add(actual.view_offs),
                    "{label}: view data"
                );
            }
        }
    }

    fn physical_span(value: &GgmlTensor) -> usize {
        assert_eq!(value.type_, 0);
        assert!(value.ne.iter().all(|&extent| (0..=4096).contains(&extent)));
        if value.ne.contains(&0) {
            return 0;
        }
        let span = 4 + value
            .ne
            .into_iter()
            .zip(value.nb)
            .map(|(n, stride)| (n as usize - 1) * stride)
            .sum::<usize>();
        assert!(span <= 1_048_576);
        span
    }

    /// # Safety
    /// The F32 descriptor and its complete aligned captured span remain live.
    unsafe fn logical(pointer: *mut GgmlTensor) -> Vec<u8> {
        // SAFETY: caller retains the exact checked fixture descriptor and owner.
        let value = unsafe { &*pointer };
        let span = physical_span(value);
        if span == 0 {
            return Vec::new();
        }
        assert!(!value.data.is_null());
        // SAFETY: the borrowed payload covers its validated captured span.
        let bytes = unsafe { std::slice::from_raw_parts(value.data.cast::<u8>(), span) };
        let mut result = Vec::new();
        for i3 in 0..value.ne[3] as usize {
            for i2 in 0..value.ne[2] as usize {
                for i1 in 0..value.ne[1] as usize {
                    for i0 in 0..value.ne[0] as usize {
                        let offset = i0 * value.nb[0]
                            + i1 * value.nb[1]
                            + i2 * value.nb[2]
                            + i3 * value.nb[3];
                        result.extend_from_slice(&bytes[offset..offset + 4]);
                    }
                }
            }
        }
        result
    }

    #[test]
    fn all_original_public_hyperconnection_metadata_graph_transitions_and_bytes_replay() {
        let data =
            include_bytes!("../tests/fixtures/ggml-hyperconnection-constructors-original.bin");
        assert_eq!(data.len(), 135_646);
        assert_eq!(
            sha256(data),
            "ce747903739f6caa54cc2070fb16c505ee755055e64509ce7702d71fe3f1a012"
        );
        let mut reader = Reader { bytes: data, at: 0 };
        assert_eq!(reader.take(8), b"GGHCABI2");
        assert_eq!(reader.word(), 108);
        let (
            mut metadata_cases,
            mut numeric_cases,
            mut empty_computes,
            mut descriptors,
            mut compared,
            mut physical,
        ) = (0, 0, 0, 0, 0, 0);
        for _ in 0..108 {
            let label = reader.string();
            let api = reader.word();
            let no_alloc = reader.byte() != 0;
            let compute = reader.byte() != 0;
            let scalar = f32::from_bits(reader.word());
            let iterations = reader.signed();
            let raw_count = reader.word();
            assert!(raw_count <= 2);
            let raw = (0..raw_count)
                .map(|_| (reader.word() as usize, reader.signed()))
                .collect::<Vec<_>>();
            let source_indices = reader.indices();
            let result_index = reader.word() as usize;
            let allocation = reader.wide();
            let output_strides =
                (reader.byte() != 0).then(|| std::array::from_fn(|_| reader.wide()));
            let count = reader.word() as usize;
            assert!(count <= 16);
            let records = (0..count)
                .map(|_| PublicRecord::read(&mut reader))
                .collect::<Vec<_>>();
            let graph_order = reader.indices();
            let expected_physical = reader.blob();
            let kind = match api {
                0 => Kind::Comb,
                1 => Kind::Pre,
                2 => Kind::Gated,
                3 if source_indices.len() == 3 => Kind::Post,
                3 if source_indices.len() == 4 => Kind::PostWithCombination,
                _ => panic!("unknown original HC constructor"),
            };
            let context = Context::new(no_alloc);
            assert_eq!(result_index + 1, count, "{label}: fresh final result");
            let mut tensors: Vec<*mut GgmlTensor> = Vec::new();
            let mut owners = Vec::new();
            for record in &records[..result_index] {
                // SAFETY: all borrowed view owners are earlier live context
                // descriptors. Root source payloads fit their aligned guards.
                let tensor = unsafe {
                    if record.view >= 0 {
                        assert!((record.view as usize) < tensors.len());
                        crate::ggml_alias_constructors::ggml_view_tensor(
                            context.0,
                            tensors[record.view as usize],
                        )
                    } else {
                        assert_eq!(record.metadata.op, 0);
                        let tensor = ggml_new_tensor(
                            context.0,
                            record.metadata.type_,
                            4,
                            record.metadata.ne.as_ptr(),
                        );
                        assert!(!tensor.is_null(), "{label}: {}", error());
                        (*tensor).nb = record.metadata.nb;
                        (*tensor).flags = record.metadata.flags;
                        crate::ggml_ops::set_name(&mut *tensor, record.name);
                        if !record.input.is_empty() {
                            assert!(!no_alloc);
                            let mut guard = Guard::new(record.input, record.input.len());
                            (*tensor).data = guard.pointer().cast();
                            owners.push(guard);
                        }
                        tensor
                    }
                };
                assert!(!tensor.is_null(), "{label}: {}", error());
                tensors.push(tensor);
            }
            let sources = source_indices
                .iter()
                .map(|&index| tensors[index])
                .collect::<Vec<_>>();
            let before = context.used();
            // SAFETY: every public operand and the context remain exclusively live.
            let output = unsafe { construct(&context, kind, &sources, scalar, iterations) };
            assert!(!output.is_null(), "{label}: {}", error());
            assert_eq!(
                context.used() - before,
                allocation,
                "{label}: allocation delta"
            );
            tensors.push(output);
            assert_eq!(context.tensors(), tensors, "{label}: allocation order");
            let mut output_owner = None;
            // SAFETY: only caller-requested raw metadata changes are replayed;
            // the output owner covers every captured physical destination byte.
            unsafe {
                if let Some(strides) = output_strides {
                    (*output).nb = strides;
                }
                for (index, value) in raw {
                    (*output).op_params[index] = value;
                }
                if !no_alloc {
                    let span = physical_span(&*output);
                    if span != 0 {
                        let mut guard = Guard::new(&vec![0x5a; span], span);
                        (*output).data = guard.pointer().cast();
                        output_owner = Some(guard);
                    }
                }
                for (record, &tensor) in records.iter().zip(&tensors) {
                    record.check(tensor, &tensors, false, label);
                }
            }
            descriptors += records.len();
            let graph = context.graph(output);
            // SAFETY: both captured snapshots refer to the same live descriptors.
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
                for (record, &tensor) in records.iter().zip(&tensors) {
                    record.check(tensor, &tensors, true, label);
                }
            }
            if no_alloc {
                metadata_cases += 1;
            } else {
                numeric_cases += 1;
            }
            if !compute {
                assert!(no_alloc);
                continue;
            }
            let input_before = owners
                .iter()
                .map(|owner| owner.0.clone())
                .collect::<Vec<_>>();
            // SAFETY: numerical calls retain every input/output allocation;
            // no-allocation calls have empty outputs and read no input payloads.
            unsafe {
                assert_eq!(
                    ggml_graph_compute_with_ctx(context.0, graph, 1),
                    0,
                    "{label}: {}",
                    error()
                );
            }
            for (owner, old) in owners.iter().zip(input_before) {
                assert_eq!(owner.0, old, "{label}: input guard/payload");
            }
            // SAFETY: compute may not alter any post-build descriptor field.
            unsafe {
                for (record, &tensor) in records.iter().zip(&tensors) {
                    record.check(tensor, &tensors, true, label);
                }
            }
            assert_eq!(
                context.tensors(),
                tensors,
                "{label}: compute allocation order"
            );
            if no_alloc {
                empty_computes += 1;
                assert!(records[result_index].metadata.ne.contains(&0));
                assert!(expected_physical.is_empty());
                continue;
            }
            for (record, &tensor) in records.iter().zip(&tensors) {
                // SAFETY: all complete captured spans remain live in their owners.
                let actual = unsafe { logical(tensor) };
                assert_eq!(actual, record.logical, "{label}: original logical words");
                compared += actual.len();
            }
            if let Some(owner) = output_owner {
                assert_eq!(
                    &owner.bytes()[8..8 + expected_physical.len()],
                    expected_physical,
                    "{label}: original destination span"
                );
                assert!(
                    owner.bytes()[..8]
                        .iter()
                        .chain(&owner.bytes()[8 + expected_physical.len()..])
                        .all(|&x| x == 0xa5),
                    "{label}: destination guards"
                );
            } else {
                assert!(expected_physical.is_empty());
            }
            physical += expected_physical.len();
        }
        assert_eq!(reader.at, data.len());
        assert_eq!(
            (
                metadata_cases,
                numeric_cases,
                empty_computes,
                descriptors,
                compared,
                physical
            ),
            (59, 49, 4, 415, 13_852, 2_784)
        );
    }
}
