//! Public metadata, transactional boundaries and unchanged original auxiliary graphs.

use super::*;
use crate::GgmlInitParams;
use crate::ggml::*;
use std::ffi::CStr;

fn error() -> String {
    // SAFETY: the thread-local error string lives until the next FFI call.
    unsafe { CStr::from_ptr(crate::llama_rust_last_error()) }
        .to_string_lossy()
        .into_owned()
}

struct Context(*mut GgmlContext);
impl Context {
    fn new(no_alloc: bool) -> Self {
        // SAFETY: this test owns the new bounded context exclusively.
        unsafe {
            crate::llama_rust_clear_error();
            let pointer = ggml_init(GgmlInitParams {
                mem_size: 1_048_576,
                mem_buffer: ptr::null_mut(),
                no_alloc: u8::from(no_alloc),
            });
            assert!(!pointer.is_null(), "{}", error());
            Self(pointer)
        }
    }
    fn used(&self) -> usize {
        // SAFETY: the context remains live and exclusively owned.
        unsafe { ggml_used_mem(self.0) }
    }
    fn graph(&self, output: *mut GgmlTensor) -> *mut crate::ggml_graph::GgmlGraph {
        // SAFETY: the complete descriptor graph outlives this call.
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
        // SAFETY: all descriptors and their complete payloads remain live.
        unsafe { ggml_graph_compute_with_ctx(self.0, graph, 1) }
    }
    #[cfg(any(
        all(target_arch = "x86_64", target_os = "windows", target_env = "msvc"),
        all(target_arch = "x86_64", target_os = "linux", target_env = "gnu")
    ))]
    fn tensors(&self) -> Vec<*mut GgmlTensor> {
        let mut result = Vec::new();
        // SAFETY: this test owns the full live context descriptor list.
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
        let mut owner = Self(vec![
            0xa5a5_a5a5_a5a5_a5a5;
            payload.len().max(capacity).div_ceil(8) + 2
        ]);
        // SAFETY: this aligned initialized allocation contains the full payload.
        unsafe { ptr::copy_nonoverlapping(payload.as_ptr(), owner.pointer(), payload.len()) };
        owner
    }
    fn pointer(&mut self) -> *mut u8 {
        self.0.as_mut_ptr().cast::<u8>().wrapping_add(8)
    }
    fn bytes(&self) -> &[u8] {
        // SAFETY: every byte of initialized u64 storage may be observed as u8.
        unsafe { std::slice::from_raw_parts(self.0.as_ptr().cast(), self.0.len() * 8) }
    }
}

fn dense(kind: i32, ne: [i64; 4]) -> GgmlTensor {
    assert!(ne.iter().all(|&n| n >= 0));
    let size = if matches!(kind, 1 | 30) { 2 } else { 4 };
    let row = ne[0] as usize * size;
    let plane = row * ne[1] as usize;
    GgmlTensor {
        type_: kind,
        ne,
        nb: [size, row, plane, plane * ne[2] as usize],
        ..GgmlTensor::default()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Relative,
    RelativeInplace,
    Solve,
    Lightning,
}
const KINDS: [Kind; 4] = [
    Kind::Relative,
    Kind::RelativeInplace,
    Kind::Solve,
    Kind::Lightning,
];

fn definition(kind: Kind) -> Vec<GgmlTensor> {
    let mut values = match kind {
        Kind::Relative | Kind::RelativeInplace => vec![
            dense(0, [4, 6, 2, 2]),
            dense(0, [2, 2, 3, 2]),
            dense(0, [2, 2, 3, 2]),
        ],
        Kind::Solve => vec![dense(0, [3, 3, 2, 2]), dense(0, [2, 3, 2, 2])],
        Kind::Lightning => vec![
            dense(0, [3, 2, 2, 4]),
            dense(0, [3, 1, 3, 4]),
            dense(0, [2, 2, 1, 4]),
            dense(1, [3, 2, 1, 2]),
        ],
    };
    for (index, value) in values.iter_mut().enumerate() {
        crate::ggml_ops::set_name(value, format!("source_{index}").as_bytes());
    }
    values
}
fn pointers(values: &mut [GgmlTensor]) -> Vec<*mut GgmlTensor> {
    values.iter_mut().map(ptr::from_mut).collect()
}

/// # Safety
/// Context and every source descriptor remain live for the complete call.
unsafe fn construct(context: &Context, kind: Kind, sources: &[*mut GgmlTensor]) -> *mut GgmlTensor {
    // SAFETY: the caller retains the exact source count and all descriptors.
    unsafe {
        match kind {
            Kind::Relative => ggml_add_rel_pos(context.0, sources[0], sources[1], sources[2]),
            Kind::RelativeInplace => {
                ggml_add_rel_pos_inplace(context.0, sources[0], sources[1], sources[2])
            }
            Kind::Solve => ggml_solve_tri(context.0, sources[0], sources[1], true, true, false),
            Kind::Lightning => {
                ggml_lightning_indexer(context.0, sources[0], sources[1], sources[2], sources[3])
            }
        }
    }
}

fn install(kind: Kind, values: &mut [GgmlTensor]) -> Vec<Guard> {
    values
        .iter_mut()
        .enumerate()
        .map(|(index, value)| {
            let count = value.ne.iter().product::<i64>() as usize;
            let payload = if value.type_ == 1 {
                vec![0; count * 2]
            } else {
                (0..count)
                    .flat_map(|i| {
                        let f = if kind == Kind::Solve && index == 0 && i % 9 % 4 == 0 {
                            2.0
                        } else {
                            ((i + index * 3) % 17) as f32 * 0.0625 - 0.375
                        };
                        f.to_le_bytes()
                    })
                    .collect()
            };
            let mut guard = Guard::new(&payload, 1024);
            value.data = guard.pointer().cast();
            guard
        })
        .collect()
}

#[test]
fn public_metadata_and_reverse_conversion_preserve_roles_aliases_and_parameters() {
    for kind in KINDS {
        let context = Context::new(true);
        let mut values = definition(kind);
        for value in &mut values {
            value.flags = 31;
        }
        let before = values.clone();
        let sources = pointers(&mut values);
        // SAFETY: construction and lowering inspect only live metadata.
        unsafe {
            let result = construct(&context, kind, &sources);
            assert!(!result.is_null(), "{kind:?}: {}", error());
            let value = &*result;
            let shape = match kind {
                Kind::Relative | Kind::RelativeInplace => [4, 6, 2, 2],
                Kind::Solve => [2, 3, 2, 2],
                Kind::Lightning => [3, 2, 1, 4],
            };
            assert_eq!(value.type_, 0);
            assert_eq!(value.ne, shape);
            assert_eq!(value.nb, dense(0, shape).nb);
            assert_eq!(value.flags, 0);
            assert!(value.data.is_null());
            assert!(value.buffer.is_null() && value.extra.is_null());
            assert_eq!(&value.src[..sources.len()], sources.as_slice());
            assert!(
                value.src[sources.len()..]
                    .iter()
                    .all(|source| source.is_null())
            );
            let inplace = kind == Kind::RelativeInplace;
            assert_eq!(
                value.view_src,
                if inplace { sources[0] } else { ptr::null_mut() }
            );
            assert_eq!(value.view_offs, 0);
            let mut parameters = [0; 16];
            parameters[0] = i32::from(inplace);
            assert_eq!(value.op_params, parameters);
            assert_eq!(
                crate::ggml_ops::name(value).unwrap(),
                if inplace {
                    b"source_0 (view)".as_slice()
                } else {
                    b""
                }
            );
            let lowered = lower(value).unwrap();
            assert_eq!(lowered.sources, sources);
            let alias = inplace.then_some((sources[0], 0));
            let encoded = crate::ggml_ops::from_core(
                &mut *context.0,
                &lowered.op,
                crate::ggml_memory::descriptor(value).unwrap(),
                &sources,
                alias,
            )
            .unwrap();
            assert_eq!((*encoded).op, value.op);
            assert_eq!((*encoded).op_params, parameters);
            assert_eq!((*encoded).ne, value.ne);
            assert_eq!((*encoded).view_src, value.view_src);
            assert_eq!(lower(&*encoded).unwrap().sources, sources);
        }
        assert_eq!(values, before, "{kind:?}: source metadata changed");
    }
}

#[test]
fn constructors_defer_score_and_key_kernel_types_without_reading_storage() {
    let context = Context::new(true);
    for kind in [Kind::Relative, Kind::RelativeInplace] {
        let mut values = definition(kind);
        values[0] = dense(1, values[0].ne);
        let sources = pointers(&mut values);
        // SAFETY: the original constructor accepts contiguous half score metadata.
        unsafe {
            let output = construct(&context, kind, &sources);
            assert!(!output.is_null(), "{}", error());
            assert_eq!((*output).type_, 1);
        }
    }
    for key_kind in [26, 999] {
        let mut values = definition(Kind::Lightning);
        values[1].type_ = key_kind;
        for value in &mut values {
            value.nb = [usize::MAX, 1, 0, 3];
        }
        let sources = pointers(&mut values);
        // SAFETY: no key payload or row layout enters this constructor.
        unsafe {
            let output = construct(&context, Kind::Lightning, &sources);
            assert!(!output.is_null(), "{}", error());
            assert_eq!((*output).type_, 0);
            assert_eq!((*output).ne, [3, 2, 1, 4]);
        }
    }
}

#[test]
fn constructor_assertion_domains_fail_before_result_allocation() {
    let context = Context::new(true);
    for kind in KINDS {
        for mutation in 0..3 {
            let mut values = definition(kind);
            match (kind, mutation) {
                (Kind::Relative | Kind::RelativeInplace, 0) => values[1].type_ = 1,
                (Kind::Relative | Kind::RelativeInplace, 1) => values[2].ne[0] += 1,
                (Kind::Relative | Kind::RelativeInplace, _) => values[0].nb[1] += 4,
                (Kind::Solve, 0) => values[0].type_ = 1,
                (Kind::Solve, 1) => values[0].ne[0] += 1,
                (Kind::Solve, _) => values[1].ne[3] += 1,
                (Kind::Lightning, 0) => values[3].type_ = 0,
                (Kind::Lightning, 1) => values[1].ne[1] = 2,
                (Kind::Lightning, _) => values[3].ne[3] = 0,
            }
            let before = values.clone();
            let sources = pointers(&mut values);
            let used = context.used();
            // SAFETY: malformed metadata is live and must reject without allocation.
            unsafe {
                assert!(construct(&context, kind, &sources).is_null());
            }
            assert!(!error().is_empty());
            assert_eq!(context.used(), used);
            assert_eq!(values, before);
        }
    }
    let mut values = definition(Kind::Solve);
    let sources = pointers(&mut values);
    for (left, lower, unit) in [
        (false, true, false),
        (true, false, false),
        (true, true, true),
    ] {
        let used = context.used();
        // SAFETY: unsupported solve forms are checked before any result allocation.
        unsafe {
            assert!(ggml_solve_tri(context.0, sources[0], sources[1], left, lower, unit).is_null());
        }
        assert_eq!(context.used(), used);
    }
}

#[test]
fn empty_outputs_skip_kernel_type_parameters_and_nonempty_source_payloads() {
    for kind in KINDS {
        let context = Context::new(true);
        let mut values = match kind {
            Kind::Relative | Kind::RelativeInplace => vec![
                dense(1, [4, 0, 2, 1]),
                dense(0, [2, 0, 3, 2]),
                dense(0, [2, 0, 3, 2]),
            ],
            Kind::Solve => vec![dense(0, [3, 3, 2, 2]), dense(0, [0, 3, 2, 2])],
            Kind::Lightning => vec![
                dense(0, [3, 2, 2, 4]),
                dense(26, [3, 1, 0, 4]),
                dense(0, [2, 2, 1, 4]),
                dense(1, [0, 2, 1, 2]),
            ],
        };
        let sources = pointers(&mut values);
        // SAFETY: descriptors are valid but all data pointers are intentionally null.
        unsafe {
            let output = construct(&context, kind, &sources);
            assert!(!output.is_null(), "{kind:?}: {}", error());
            (&mut *output).op_params.fill(i32::MAX);
            assert_eq!(context.compute(output), 0, "{kind:?}: {}", error());
            assert!((*output).data.is_null());
        }
    }
}

#[test]
fn output_input_aliases_and_false_inplace_claims_reject_without_writes() {
    for kind in KINDS {
        let context = Context::new(false);
        let mut values = definition(kind);
        let owners = install(kind, &mut values);
        let mut sources = pointers(&mut values);
        let saved = owners
            .iter()
            .map(|owner| owner.0.clone())
            .collect::<Vec<_>>();
        // SAFETY: all overlapping test ranges fit the 1024-byte foreign owners.
        unsafe {
            let output = construct(&context, kind, &sources);
            assert!(!output.is_null(), "{}", error());
            if kind == Kind::RelativeInplace {
                // The canonical score alias itself is valid; a bias sharing it is not.
                (*sources[1]).data = (*sources[0]).data;
                assert_ne!(context.compute(output), 0);
            } else {
                for &source in &sources {
                    (*output).data = (*source).data;
                    assert_ne!(context.compute(output), 0, "{kind:?}");
                    assert!(!error().is_empty());
                }
            }
        }
        for (owner, before) in owners.iter().zip(saved) {
            assert_eq!(owner.0, before);
        }
    }
    let context = Context::new(false);
    let mut values = definition(Kind::Relative);
    let owners = install(Kind::Relative, &mut values);
    let sources = pointers(&mut values);
    let saved = owners
        .iter()
        .map(|owner| owner.0.clone())
        .collect::<Vec<_>>();
    // SAFETY: the fresh result has no score alias; every true flag must reject.
    unsafe {
        let output = construct(&context, Kind::Relative, &sources);
        let bytes = ggml_nbytes(output);
        ptr::write_bytes((*output).data.cast::<u8>(), 0x5a, bytes);
        for flag in [-1, 1, 2] {
            (*output).op_params[0] = flag;
            assert_ne!(context.compute(output), 0);
            assert!(
                error().contains("complete original score-buffer alias"),
                "{}",
                error()
            );
            assert!(
                std::slice::from_raw_parts((*output).data.cast::<u8>(), bytes)
                    .iter()
                    .all(|&x| x == 0x5a)
            );
        }
    }
    for (owner, before) in owners.iter().zip(saved) {
        assert_eq!(owner.0, before);
    }
}

#[test]
fn malformed_output_layouts_and_single_key_scalar_stride_reject_atomically() {
    for kind in [Kind::Relative, Kind::Solve, Kind::Lightning] {
        let context = Context::new(false);
        let mut values = definition(kind);
        if kind == Kind::Lightning {
            values[1] = dense(0, [3, 1, 1, 4]);
            values[3] = dense(1, [1, 2, 1, 2]);
        }
        let _owners = install(kind, &mut values);
        let sources = pointers(&mut values);
        let mut destination = Guard::new(&[], 4096);
        let before = destination.0.clone();
        // SAFETY: every mutated output span fits the independent aligned owner.
        unsafe {
            let output = construct(&context, kind, &sources);
            assert!(!output.is_null(), "{}", error());
            (*output).data = destination.pointer().cast();
            match kind {
                Kind::Relative | Kind::Solve => (*output).nb[1] += 4,
                Kind::Lightning => (*output).nb[0] = 8,
                Kind::RelativeInplace => unreachable!(),
            }
            assert_ne!(context.compute(output), 0, "{kind:?}");
            assert!(!error().is_empty());
            assert_eq!(destination.0, before);
        }
    }
}

#[test]
fn late_zero_diagonal_and_nonfinite_score_failures_do_not_publish_prefixes() {
    for kind in [Kind::Solve, Kind::Lightning] {
        let context = Context::new(false);
        let mut values = definition(kind);
        let owners = install(kind, &mut values);
        let sources = pointers(&mut values);
        // SAFETY: the final diagonal/weight word lies in its complete F32 owner.
        unsafe {
            let index = if kind == Kind::Solve { 0 } else { 2 };
            let value = &*sources[index];
            let count = value.ne.iter().product::<i64>() as usize;
            (*sources[index])
                .data
                .cast::<f32>()
                .add(count - 1)
                .write(if kind == Kind::Solve {
                    0.0
                } else {
                    f32::INFINITY
                });
            let saved = owners
                .iter()
                .map(|owner| owner.0.clone())
                .collect::<Vec<_>>();
            let output = construct(&context, kind, &sources);
            assert!(!output.is_null(), "{}", error());
            let bytes = ggml_nbytes(output);
            ptr::write_bytes((*output).data.cast::<u8>(), 0x5a, bytes);
            assert_ne!(context.compute(output), 0, "{kind:?}");
            assert!(!error().is_empty());
            assert!(
                std::slice::from_raw_parts((*output).data.cast::<u8>(), bytes)
                    .iter()
                    .all(|&x| x == 0x5a)
            );
            for (owner, before) in owners.iter().zip(saved) {
                assert_eq!(owner.0, before);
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
        fn take(&mut self, count: usize) -> &'a [u8] {
            let result = &self.bytes[self.at..self.at.checked_add(count).unwrap()];
            self.at += count;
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
            assert!(n <= 16 * 1024 * 1024);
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

    fn fixture(relative: &str, length: usize, digest: &str) -> Vec<u8> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../tensor/tests/fixtures")
            .join(relative);
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(bytes.len(), length, "{}", path.display());
        assert_eq!(sha256(&bytes), digest, "{}", path.display());
        bytes
    }

    fn retained_graph(
        kind: Kind,
        inputs: &[(GgmlTensor, &[u8])],
        expected: &GgmlTensor,
        expected_bytes: &[u8],
        rejected: bool,
        label: &str,
    ) {
        let context = Context::new(false);
        let mut values = inputs.iter().map(|(desc, _)| *desc).collect::<Vec<_>>();
        let mut owners = inputs
            .iter()
            .map(|(_, bytes)| Guard::new(bytes, bytes.len()))
            .collect::<Vec<_>>();
        for (index, (value, owner)) in values.iter_mut().zip(&mut owners).enumerate() {
            value.data = owner.pointer().cast();
            crate::ggml_ops::set_name(value, format!("retained_source_{index}").as_bytes());
        }
        let before_values = values.clone();
        let before = owners
            .iter()
            .map(|owner| owner.0.clone())
            .collect::<Vec<_>>();
        let sources = pointers(&mut values);
        let mut destination = Guard::new(&vec![0x5a; expected_bytes.len()], expected_bytes.len());
        // SAFETY: captured descriptors and all source/result spans remain live
        // in independent aligned owners throughout this bounded scalar graph.
        unsafe {
            let output = construct(&context, kind, &sources);
            assert!(!output.is_null(), "{label}: constructor: {}", error());
            assert_eq!((*output).type_, expected.type_, "{label}: type");
            assert_eq!((*output).ne, expected.ne, "{label}: shape");
            assert_eq!((*output).nb, expected.nb, "{label}: strides");
            assert_eq!(
                ggml_nbytes(output),
                expected_bytes.len(),
                "{label}: output bytes"
            );
            (*output).data = destination.pointer().cast();
            let status = context.compute(output);
            let actual = &destination.bytes()[8..8 + expected_bytes.len()];
            if rejected {
                assert_ne!(
                    status, 0,
                    "{label}: source-success nonfinite boundary was accepted"
                );
                assert!(error().contains("finite"), "{label}: {}", error());
                assert!(
                    actual.iter().all(|&x| x == 0x5a),
                    "{label}: failed graph published bytes"
                );
            } else {
                assert_eq!(status, 0, "{label}: {}", error());
                assert_eq!(actual, expected_bytes, "{label}: unchanged original words");
            }
        }
        assert!(
            destination.bytes()[..8]
                .iter()
                .chain(&destination.bytes()[8 + expected_bytes.len()..])
                .all(|&x| x == 0xa5),
            "{label}: output guards"
        );
        assert_eq!(values, before_values, "{label}: source descriptors");
        for (owner, saved) in owners.iter().zip(before) {
            assert_eq!(owner.0, saved, "{label}: source guards/payload");
        }
    }

    fn vision(relative: &str, length: usize, digest: &str) -> (usize, usize) {
        let bytes = fixture(relative, length, digest);
        let mut reader = Reader {
            bytes: &bytes,
            at: 0,
        };
        assert_eq!(reader.take(8), b"GGVL0001");
        let count = reader.word();
        let mut graphs = 0;
        let mut compared = 0;
        for _ in 0..count {
            let name = reader.string();
            let operation = reader.string();
            assert!(matches!(reader.word(), 1 | 3));
            let n = reader.word();
            assert!(n <= 8);
            let parameters = (0..n).map(|_| reader.wide()).collect::<Vec<_>>();
            let n = reader.word();
            assert!(n <= 8);
            let inputs = (0..n).map(|_| reader.tensor()).collect::<Vec<_>>();
            let (expected, payload) = reader.tensor();
            let kind = match operation {
                "add_rel_pos" => {
                    assert!(parameters.is_empty());
                    Kind::Relative
                }
                "solve_tri" => {
                    assert!(parameters.is_empty() || parameters == [1, 1, 0]);
                    Kind::Solve
                }
                "win_part"
                | "win_unpart"
                | "get_rel_pos"
                | "cross_entropy_loss"
                | "cross_entropy_loss_back" => continue,
                _ => panic!("unknown frozen vision operation {operation}"),
            };
            retained_graph(kind, &inputs, &expected, payload, false, name);
            graphs += 1;
            compared += payload.len();
        }
        assert_eq!(reader.at, bytes.len());
        (graphs, compared)
    }

    #[test]
    fn public_relative_and_solve_graphs_replay_all_639_retained_originals() {
        #[cfg(target_os = "windows")]
        let (profile, digests) = (
            "msvc",
            [
                "a0aaf7d91585cfa8861563d88c8941f259b8bfb71d1e4f2d4330e40061f984bc",
                "95cd792892d15edda5a7e0e3823183e0be0923ec87e8d638211d40aee5ed1cdd",
                "c5af76098ae45ca474fb145a5fe14bad45851aa8fdb826d5d504243550df7d34",
                "e8ee892f08a717b2076153615ca97ac863b1f7fe66f91255834a56155cebdef5",
            ],
        );
        #[cfg(target_os = "linux")]
        let (profile, digests) = (
            "gnu",
            [
                "c9e124a0a4497001d95fcce6c5f60c9fcef10b4c6dfcc6632915f852d6912353",
                "f0238cea83bec0dead62e81a5a76afd63e7bc3d51ed0a96da3318cb7bd8e8ac6",
                "f9ac9a5272196a067c9d609666927f5e986e0215402fee3e2984d731eb4cc233",
                "b4532b13c5814fbb671f05d144da0dd91e8b27e8125e97439e3c5f0be3bb3c8a",
            ],
        );
        let main = vision(
            &format!("vision-loss/{profile}/vision-loss-reference.bin"),
            3_246_326,
            digests[0],
        );
        assert_eq!(main.0, 138);
        assert_eq!(
            vision(
                &format!("vision-loss/{profile}/ieee/vision-loss-reference.bin"),
                100_523,
                digests[1]
            ),
            (111, 25_992)
        );
        assert_eq!(
            vision(
                &format!("vision-loss/{profile}/policy/vision-loss-reference.bin"),
                411_186,
                digests[2]
            ),
            (222, 83_424)
        );
        assert_eq!(
            vision(
                &format!("vision-loss/{profile}/width/vision-loss-reference.bin"),
                165_420,
                digests[3]
            ),
            (168, 26_208)
        );
    }

    fn lightning(
        relative: &str,
        length: usize,
        digest: &str,
    ) -> (usize, usize, usize, usize, usize) {
        let bytes = fixture(relative, length, digest);
        let mut reader = Reader {
            bytes: &bytes,
            at: 0,
        };
        assert_eq!(reader.take(8), b"GGLI0001");
        let count = reader.word() as usize;
        let (mut exact, mut exact_bytes, mut rejected, mut retained_bytes) = (0, 0, 0, 0);
        let mut key_types = std::collections::BTreeSet::new();
        for _ in 0..count {
            let name = reader.string();
            assert_eq!(reader.string(), "lightning_indexer");
            assert!(matches!(reader.word(), 1 | 3));
            assert_eq!(reader.word(), 0);
            assert_eq!(reader.word(), 4);
            let inputs = (0..4).map(|_| reader.tensor()).collect::<Vec<_>>();
            key_types.insert(inputs[1].0.type_);
            let (score, score_bytes) = reader.tensor();
            let (masked, masked_bytes) = reader.tensor();
            assert_eq!(score, masked);
            // Admission is classified only from the second captured original
            // zero-mask graph, never from a Rust-generated expected answer.
            let unsupported = score_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .any(|word| !f32::from_le_bytes(*word).is_finite());
            for (with_mask, expected, payload) in
                [(false, &score, score_bytes), (true, &masked, masked_bytes)]
            {
                let mut arguments = inputs.clone();
                let zero_mask = vec![0; inputs[3].1.len()];
                if !with_mask {
                    arguments[3].1 = &zero_mask;
                }
                retained_graph(
                    Kind::Lightning,
                    &arguments,
                    expected,
                    payload,
                    unsupported,
                    name,
                );
                if unsupported {
                    rejected += 1;
                    retained_bytes += payload.len();
                } else {
                    exact += 1;
                    exact_bytes += payload.len();
                }
            }
        }
        assert_eq!(reader.at, bytes.len());
        if count == 652 {
            assert_eq!(key_types.len(), 29);
        }
        (count, exact, exact_bytes, rejected, retained_bytes)
    }

    #[test]
    fn public_lightning_graphs_replay_all_1406_original_score_and_mask_controls() {
        assert_eq!(
            lightning(
                "lightning-indexer/lightning-reference.bin",
                26_795_537,
                "38fc9d5fde88dee2e7e3f2b68d67d30e80a30a0a2f0793d9515719931ded2c46"
            ),
            (652, 1304, 2_802_864, 0, 0)
        );
        assert_eq!(
            lightning(
                "lightning-indexer/edges/lightning-reference.bin",
                39_057,
                "3a66ec9690857aeb0bfce9856c2e20662ee16d39fb8c8c8843839d66375e739b"
            ),
            (51, 78, 2784, 24, 1152)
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
        initial_kind: i32,
        initial: &'a [u8],
        logical: &'a [u8],
    }
    impl<'a> PublicRecord<'a> {
        fn read(reader: &mut Reader<'a>) -> Self {
            let kind = reader.signed();
            let code = reader.signed();
            let ne = std::array::from_fn(|_| reader.long());
            let nb = std::array::from_fn(|_| reader.wide());
            let parameters = std::array::from_fn(|_| reader.signed());
            let flags = reader.signed();
            let sources = std::array::from_fn(|_| reader.signed());
            let view = reader.signed();
            let offset = reader.wide();
            let null_flags = reader.word();
            let name = reader.blob();
            let graph_flags = reader.signed();
            let graph_name = reader.blob();
            let initial_kind = reader.signed();
            let initial = reader.blob();
            let logical = reader.blob();
            Self {
                metadata: GgmlTensor {
                    type_: kind,
                    op: code,
                    ne,
                    nb,
                    op_params: parameters,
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
                initial_kind,
                initial,
                logical,
            }
        }
        /// # Safety
        /// The descriptor and all referenced tensor-table entries remain live.
        unsafe fn check(
            &self,
            pointer: *mut GgmlTensor,
            tensors: &[*mut GgmlTensor],
            built: bool,
            label: &str,
        ) {
            // SAFETY: the caller retains all actual descriptor/source owners.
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
                // SAFETY: this captured view lies within its earlier canonical owner.
                let owner = unsafe { &*resolve(self.view) };
                assert_eq!(
                    actual.data.cast::<u8>(),
                    owner.data.cast::<u8>().wrapping_add(actual.view_offs),
                    "{label}: view data"
                );
            }
        }
    }

    fn scalar_size(kind: i32) -> usize {
        match kind {
            0 | 26 => 4,
            1 | 30 => 2,
            _ => panic!("unexpected public numerical dtype {kind}"),
        }
    }
    fn physical_span(value: &GgmlTensor) -> usize {
        assert!(value.ne.iter().all(|&n| (0..=4096).contains(&n)));
        if value.ne.contains(&0) {
            return 0;
        }
        let span = scalar_size(value.type_)
            + value
                .ne
                .into_iter()
                .zip(value.nb)
                .map(|(n, stride)| (n as usize - 1) * stride)
                .sum::<usize>();
        assert!(span <= 1_048_576);
        span
    }
    fn offsets(value: &GgmlTensor) -> Vec<usize> {
        let mut result = Vec::new();
        for i3 in 0..value.ne[3] as usize {
            for i2 in 0..value.ne[2] as usize {
                for i1 in 0..value.ne[1] as usize {
                    for i0 in 0..value.ne[0] as usize {
                        result.push(
                            i0 * value.nb[0]
                                + i1 * value.nb[1]
                                + i2 * value.nb[2]
                                + i3 * value.nb[3],
                        );
                    }
                }
            }
        }
        result
    }
    /// # Safety
    /// The complete captured physical span remains live for the call.
    unsafe fn physical(pointer: *mut GgmlTensor) -> Vec<u8> {
        // SAFETY: the descriptor is retained by the caller.
        let value = unsafe { &*pointer };
        let span = physical_span(value);
        if span == 0 {
            return Vec::new();
        }
        assert!(!value.data.is_null());
        // SAFETY: the owner contains this validated captured physical span.
        unsafe { std::slice::from_raw_parts(value.data.cast::<u8>(), span).to_vec() }
    }
    /// # Safety
    /// The descriptor and full captured physical span remain live.
    unsafe fn logical(pointer: *mut GgmlTensor) -> Vec<u8> {
        // SAFETY: the descriptor and its complete owner are retained by the caller.
        let value = unsafe { &*pointer };
        let bytes = unsafe { physical(pointer) };
        if bytes.is_empty() {
            return Vec::new();
        }
        let width = scalar_size(value.type_);
        offsets(value)
            .into_iter()
            .flat_map(|offset| bytes[offset..offset + width].iter().copied())
            .collect()
    }

    #[test]
    fn all_original_public_auxiliary_metadata_graphs_initial_storage_and_words_replay() {
        #[cfg(target_os = "windows")]
        let (data, digest) = (
            include_bytes!("../tests/fixtures/ggml-attention-aux-constructors-msvc.bin").as_slice(),
            "1067259acaffaeed941139b7c0430901b759e9750773647fec01249064d509b6",
        );
        #[cfg(target_os = "linux")]
        let (data, digest) = (
            include_bytes!("../tests/fixtures/ggml-attention-aux-constructors-gnu.bin").as_slice(),
            "8d9207328e4cfafb599dd62e467e8f55b98184454b7e2768217b05900f788f6d",
        );
        assert_eq!(data.len(), 182_558);
        assert_eq!(sha256(data), digest);
        let mut reader = Reader { bytes: data, at: 0 };
        assert_eq!(reader.take(8), b"GGAXABI1");
        assert_eq!(reader.word(), 116);
        let (
            mut metadata_cases,
            mut numerical_cases,
            mut empty_computes,
            mut descriptors,
            mut initial_bytes,
            mut compared,
            mut physical_bytes,
        ) = (0, 0, 0, 0, 0, 0, 0);
        for _ in 0..116 {
            let label = reader.string();
            let kind = match reader.word() {
                0 => Kind::Relative,
                1 => Kind::RelativeInplace,
                2 => Kind::Solve,
                3 => Kind::Lightning,
                _ => panic!("unknown public auxiliary API"),
            };
            let no_alloc = reader.byte() != 0;
            let compute = reader.byte() != 0;
            let count = reader.word();
            assert!(count <= 3);
            let arguments = (0..count).map(|_| reader.byte() != 0).collect::<Vec<_>>();
            assert_eq!(
                arguments,
                if kind == Kind::Solve {
                    vec![true, true, false]
                } else {
                    Vec::new()
                }
            );
            let count = reader.word();
            assert!(count <= 1);
            let raw = (0..count)
                .map(|_| (reader.word() as usize, reader.signed()))
                .collect::<Vec<_>>();
            let source_indices = reader.indices();
            let result_index = reader.word() as usize;
            let allocation = reader.wide();
            let strides = (reader.byte() != 0).then(|| std::array::from_fn(|_| reader.wide()));
            let count = reader.word() as usize;
            assert!(count <= 16);
            let records = (0..count)
                .map(|_| PublicRecord::read(&mut reader))
                .collect::<Vec<_>>();
            let graph_order = reader.indices();
            let expected_physical = reader.blob();
            assert_eq!(
                result_index + 1,
                records.len(),
                "{label}: final result allocation"
            );
            let context = Context::new(no_alloc);
            let mut tensors: Vec<*mut GgmlTensor> = Vec::new();
            let mut owners = Vec::new();
            for record in &records[..result_index] {
                assert_eq!(record.metadata.op, 0, "{label}: initial source operation");
                // SAFETY: root owners use the original declared allocation dtype;
                // NONE views borrow only earlier, complete context allocations.
                let tensor = unsafe {
                    if record.view < 0 {
                        assert!(record.initial_kind >= 0);
                        let tensor = ggml_new_tensor(
                            context.0,
                            record.initial_kind,
                            4,
                            record.metadata.ne.as_ptr(),
                        );
                        assert!(!tensor.is_null(), "{label}: {}", error());
                        (*tensor).type_ = record.metadata.type_;
                        (*tensor).nb = record.metadata.nb;
                        (*tensor).flags = record.metadata.flags;
                        crate::ggml_ops::set_name(&mut *tensor, record.name);
                        if !record.initial.is_empty() {
                            assert!(!no_alloc);
                            let mut guard = Guard::new(record.initial, record.initial.len());
                            (*tensor).data = guard.pointer().cast();
                            owners.push(guard);
                        }
                        tensor
                    } else {
                        assert_eq!(record.initial_kind, -1);
                        assert!((record.view as usize) < tensors.len());
                        crate::ggml_alias_constructors::ggml_view_tensor(
                            context.0,
                            tensors[record.view as usize],
                        )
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
            // SAFETY: source descriptors, view owners and context are all live.
            let output = unsafe { construct(&context, kind, &sources) };
            assert!(!output.is_null(), "{label}: {}", error());
            assert_eq!(
                context.used() - before,
                allocation,
                "{label}: output allocation delta"
            );
            tensors.push(output);
            assert_eq!(context.tensors(), tensors, "{label}: creation order");
            // SAFETY: only captured raw fields are replayed. A fresh output gets
            // its captured initial span; inplace output retains its actual alias.
            unsafe {
                if let Some(strides) = strides {
                    (*output).nb = strides;
                }
                for (index, value) in raw {
                    (*output).op_params[index] = value;
                }
                if !no_alloc
                    && kind != Kind::RelativeInplace
                    && !records[result_index].initial.is_empty()
                {
                    let initial = records[result_index].initial;
                    let mut guard = Guard::new(initial, initial.len());
                    (*output).data = guard.pointer().cast();
                    owners.push(guard);
                }
                for (record, &tensor) in records.iter().zip(&tensors) {
                    record.check(tensor, &tensors, false, label);
                    if !no_alloc {
                        assert_eq!(
                            physical(tensor),
                            record.initial,
                            "{label}: initial physical bytes"
                        );
                        initial_bytes += record.initial.len();
                    }
                }
            }
            descriptors += records.len();
            let graph = context.graph(output);
            // SAFETY: graph node indices and records refer to this live context.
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
                numerical_cases += 1;
            }
            if !compute {
                assert!(no_alloc);
                continue;
            }
            let before = owners
                .iter()
                .map(|owner| owner.bytes().to_vec())
                .collect::<Vec<_>>();
            let mut writable = std::collections::BTreeSet::new();
            if !no_alloc {
                // SAFETY: the output descriptor and complete physical span live.
                let value = unsafe { &*output };
                if !value.ne.contains(&0) {
                    let width = scalar_size(value.type_);
                    let base = value.data as usize;
                    for offset in offsets(value) {
                        writable.extend(base + offset..base + offset + width);
                    }
                }
            }
            // SAFETY: numerical owners remain live; empty no_alloc outputs read no payload.
            unsafe {
                assert_eq!(
                    ggml_graph_compute_with_ctx(context.0, graph, 1),
                    0,
                    "{label}: {}",
                    error()
                );
            }
            for (owner, saved) in owners.iter().zip(before) {
                let base = owner.0.as_ptr() as usize;
                for (index, (&actual, expected)) in owner.bytes().iter().zip(saved).enumerate() {
                    if !writable.contains(&(base + index)) {
                        assert_eq!(
                            actual, expected,
                            "{label}: untouched input/guard/padding at {index}"
                        );
                    }
                }
            }
            // SAFETY: execution may not change any post-build descriptor fields.
            unsafe {
                for (record, &tensor) in records.iter().zip(&tensors) {
                    record.check(tensor, &tensors, true, label);
                }
            }
            assert_eq!(
                context.tensors(),
                tensors,
                "{label}: compute creation order"
            );
            if no_alloc {
                empty_computes += 1;
                assert!(records[result_index].metadata.ne.contains(&0));
                assert!(expected_physical.is_empty());
                continue;
            }
            for (record, &tensor) in records.iter().zip(&tensors) {
                // SAFETY: all captured source/result spans remain owned and live.
                let actual = unsafe { logical(tensor) };
                assert_eq!(actual, record.logical, "{label}: original logical words");
                compared += actual.len();
            }
            // SAFETY: the complete destination span, including padding, is live.
            assert_eq!(
                unsafe { physical(output) },
                expected_physical,
                "{label}: original destination span"
            );
            physical_bytes += expected_physical.len();
        }
        assert_eq!(reader.at, data.len());
        assert_eq!(
            (
                metadata_cases,
                numerical_cases,
                empty_computes,
                descriptors,
                initial_bytes,
                compared,
                physical_bytes
            ),
            (60, 56, 9, 492, 23_686, 23_224, 6_856)
        );
    }
}
