//! Exact public constructor/graph captures and checked extraction boundaries.
use super::*;
use crate::GgmlInitParams;
use crate::ggml::*;
use llama_tensor::{DType, Graph, Tensor, TensorDesc};
use std::ffi::CStr;

fn error() -> String {
    // SAFETY: this thread's diagnostic remains live until the next ABI call.
    unsafe { CStr::from_ptr(crate::llama_rust_last_error()) }
        .to_string_lossy()
        .into_owned()
}

struct Context(*mut GgmlContext);
impl Context {
    fn new(no_alloc: bool) -> Self {
        // SAFETY: the test exclusively owns a new bounded context.
        let pointer = unsafe {
            ggml_init(GgmlInitParams {
                mem_size: 1_048_576,
                mem_buffer: ptr::null_mut(),
                no_alloc: u8::from(no_alloc),
            })
        };
        assert!(!pointer.is_null(), "{}", error());
        Self(pointer)
    }
    fn tensor(&self, kind: i32, shape: [i64; 4]) -> *mut GgmlTensor {
        // SAFETY: live dimensions and the exclusively owned context.
        let tensor = unsafe { ggml_new_tensor(self.0, kind, 4, shape.as_ptr()) };
        assert!(!tensor.is_null(), "{}", error());
        tensor
    }
    fn used(&self) -> usize {
        // SAFETY: the context is live and exclusively borrowed.
        unsafe { ggml_used_mem(self.0) }
    }
    fn tensors(&self) -> Vec<*mut GgmlTensor> {
        let mut result = Vec::new();
        // SAFETY: the context and all its descriptors remain live.
        unsafe {
            let mut tensor = ggml_get_first_tensor(self.0);
            while !tensor.is_null() {
                assert!(!result.contains(&tensor) && result.len() < 64);
                result.push(tensor);
                tensor = ggml_get_next_tensor(self.0, tensor);
            }
        }
        result
    }
    fn graph(&self, tensor: *mut GgmlTensor) -> *mut crate::ggml_graph::GgmlGraph {
        // SAFETY: every transitive source remains live through the test.
        unsafe {
            crate::llama_rust_clear_error();
            let graph = ggml_new_graph_custom(self.0, 64, 0);
            assert!(!graph.is_null(), "{}", error());
            ggml_build_forward_expand(graph, tensor);
            assert!(error().is_empty(), "{}", error());
            graph
        }
    }
    fn compute(&self, tensor: *mut GgmlTensor) -> i32 {
        let graph = self.graph(tensor);
        // SAFETY: descriptors and complete payloads outlive synchronous execution.
        unsafe { ggml_graph_compute_with_ctx(self.0, graph, 1) }
    }
}
impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: this is the sole context owner and all test borrows have ended.
        unsafe { ggml_free(self.0) }
    }
}

struct Reader {
    bytes: &'static [u8],
    at: usize,
}
impl Reader {
    fn take(&mut self, size: usize) -> &'static [u8] {
        let result = &self.bytes[self.at..self.at + size];
        self.at += size;
        result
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
    fn u64(&mut self) -> usize {
        usize::try_from(u64::from_le_bytes(self.take(8).try_into().unwrap())).unwrap()
    }
    fn i64(&mut self) -> i64 {
        i64::from_le_bytes(self.take(8).try_into().unwrap())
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
}

struct Record {
    kind: i32,
    shape: [i64; 4],
    strides: [usize; 4],
    code: i32,
    params: [i32; 16],
    flags: i32,
    name: &'static [u8],
    sources: [i32; 10],
    view: i32,
    offset: usize,
    data_owner: i32,
    data_offset: usize,
}
impl Record {
    fn read(r: &mut Reader) -> Self {
        Self {
            kind: r.i32(),
            shape: std::array::from_fn(|_| r.i64()),
            strides: std::array::from_fn(|_| r.u64()),
            code: r.i32(),
            params: std::array::from_fn(|_| r.i32()),
            flags: r.i32(),
            name: r.blob(),
            sources: std::array::from_fn(|_| r.i32()),
            view: r.i32(),
            offset: r.u64(),
            data_owner: r.i32(),
            data_offset: r.u64(),
        }
    }
    unsafe fn check(&self, pointer: *mut GgmlTensor, tensors: &[*mut GgmlTensor], label: &str) {
        // SAFETY: the caller supplies a live test-owned tensor and context list.
        let t = unsafe { &*pointer };
        let resolve = |i: i32| {
            if i < 0 {
                ptr::null_mut()
            } else {
                tensors[i as usize]
            }
        };
        assert_eq!(t.type_, self.kind, "{label} dtype");
        assert_eq!(t.ne, self.shape, "{label} shape");
        assert_eq!(t.nb, self.strides, "{label} strides");
        assert_eq!(t.op, self.code, "{label} opcode");
        assert_eq!(t.op_params, self.params, "{label} raw parameters");
        assert_eq!(t.flags, self.flags, "{label} flags");
        assert_eq!(
            crate::ggml_ops::name(t).unwrap(),
            self.name,
            "{label} name bytes"
        );
        assert_eq!(t.src, self.sources.map(resolve), "{label} source roles");
        assert_eq!(
            t.view_src,
            resolve(self.view),
            "{label} canonical view owner"
        );
        assert_eq!(t.view_offs, self.offset, "{label} view offset");
        assert!(
            t.buffer.is_null() && t.extra.is_null(),
            "{label} storage metadata"
        );
        let expected: *mut std::ffi::c_void = if self.data_owner < 0 {
            ptr::null_mut()
        } else {
            // SAFETY: the recorded zero-based offset belongs to this live owner.
            unsafe {
                (*resolve(self.data_owner))
                    .data
                    .cast::<u8>()
                    .add(self.data_offset)
                    .cast()
            }
        };
        assert_eq!(t.data, expected, "{label} data owner/offset");
    }
}

unsafe fn construct(
    context: &Context,
    api: &str,
    sources: &[*mut GgmlTensor],
    p: &[i64],
    shape: Option<[i64; 4]>,
) -> *mut GgmlTensor {
    let a = sources[0];
    let b = sources.get(1).copied().unwrap_or(ptr::null_mut());
    let i = |n: usize| i32::try_from(p[n]).unwrap();
    // SAFETY: exact signatures, live test-owned context, descriptors and extents.
    unsafe {
        match api {
            "conv_1d" => ggml_conv_1d(context.0, a, b, i(0), i(1), i(2)),
            "conv_1d_ph" => ggml_conv_1d_ph(context.0, a, b, i(0), i(1)),
            "conv_1d_dw" => ggml_conv_1d_dw(context.0, a, b, i(0), i(1), i(2)),
            "conv_1d_dw_ph" => ggml_conv_1d_dw_ph(context.0, a, b, i(0), i(1)),
            "conv_2d" => ggml_conv_2d(context.0, a, b, i(0), i(1), i(2), i(3), i(4), i(5)),
            "conv_2d_sk_p0" => ggml_conv_2d_sk_p0(context.0, a, b),
            "conv_2d_s1_ph" => ggml_conv_2d_s1_ph(context.0, a, b),
            "conv_2d_dw" => ggml_conv_2d_dw(context.0, a, b, i(0), i(1), i(2), i(3), i(4), i(5)),
            "conv_3d" => ggml_conv_3d(
                context.0,
                a,
                b,
                p[0],
                i(1),
                i(2),
                i(3),
                i(4),
                i(5),
                i(6),
                i(7),
                i(8),
                i(9),
            ),
            "im2col_3d" => ggml_im2col_3d(
                context.0,
                a,
                b,
                p[0],
                i(1),
                i(2),
                i(3),
                i(4),
                i(5),
                i(6),
                i(7),
                i(8),
                i(9),
                i(10),
            ),
            "im2col_back" => ggml_im2col_back(
                context.0,
                a,
                b,
                shape.unwrap().as_ptr(),
                i(0),
                i(1),
                i(2),
                i(3),
                i(4),
                i(5),
                u8::try_from(p[6]).unwrap(),
            ),
            "col2im_1d" => ggml_col2im_1d(context.0, a, i(0), i(1), i(2)),
            _ => panic!("unknown retained constructor {api}"),
        }
    }
}

unsafe fn packed(tensor: *mut GgmlTensor) -> Vec<u8> {
    // SAFETY: live descriptor and complete declared payload owned by the test.
    unsafe { crate::ggml_memory::snapshot(tensor) }
        .unwrap()
        .to_bytes()
        .unwrap()
}

#[test]
fn original_public_composite_graphs_preserve_allocation_metadata_and_every_payload() {
    let bytes = include_bytes!("../tests/fixtures/ggml-conv-composites-original.bin");
    let mut r = Reader { bytes, at: 0 };
    assert_eq!(r.take(8), b"GGCC0001");
    assert_eq!(r.u32(), 92);
    let mut metadata_count = 0;
    let mut computed_count = 0;
    let mut compared_bytes = 0;
    for _ in 0..92 {
        let label = r.string();
        let api = r.string();
        let no_alloc = r.u8() != 0;
        let n = r.u32();
        let parameters: Vec<_> = (0..n).map(|_| r.i64()).collect();
        let shape = (r.u8() != 0).then(|| std::array::from_fn(|_| r.i64()));
        let context = Context::new(no_alloc);
        let source_count = r.u32();
        let mut sources = Vec::new();
        let mut guards = Vec::<Vec<u64>>::new();
        for _ in 0..source_count {
            let kind = r.i32();
            let dims = std::array::from_fn(|_| r.i64());
            let name = r.blob();
            let strides = (r.u8() != 0).then(|| std::array::from_fn(|_| r.u64()));
            let view = r.u8() != 0;
            let data = r.blob();
            let mut tensor = context.tensor(kind, dims);
            // SAFETY: all inputs remain live; external guards are aligned and
            // independent, and their vectors keep stable allocations.
            unsafe {
                crate::ggml_ops::set_name(&mut *tensor, name);
                if let Some(nb) = strides {
                    (*tensor).nb = nb;
                }
                if !data.is_empty() {
                    let mut storage = vec![0xa5a5_a5a5_a5a5_a5a5_u64; data.len().div_ceil(8) + 2];
                    (*tensor).data = storage.as_mut_ptr().add(1).cast();
                    ptr::copy_nonoverlapping(data.as_ptr(), (*tensor).data.cast(), data.len());
                    guards.push(storage);
                }
                if view {
                    tensor = crate::ggml_alias_constructors::ggml_view_tensor(context.0, tensor);
                    assert!(!tensor.is_null(), "{label}: {}", error());
                }
            }
            sources.push(tensor);
        }
        let expected_inputs = r.indices();
        let expected_result = r.u32() as usize;
        let allocation = r.u64();
        let count = r.u32();
        let records: Vec<_> = (0..count).map(|_| Record::read(&mut r)).collect();
        let graph_order = r.indices();
        let count = r.u32();
        let payloads: Vec<_> = (0..count).map(|_| r.blob()).collect();
        let before = context.used();
        // SAFETY: complete fixture operands and constructor parameters are live.
        let result = unsafe { construct(&context, api, &sources, &parameters, shape) };
        assert!(!result.is_null(), "{label}: {}", error());
        assert_eq!(
            context.used() - before,
            allocation,
            "{label} arena allocation delta"
        );
        let tensors = context.tensors();
        assert_eq!(tensors.len(), records.len(), "{label} tensor count");
        assert_eq!(
            result, tensors[expected_result],
            "{label} result creation index"
        );
        assert_eq!(
            sources,
            expected_inputs
                .iter()
                .map(|&i| tensors[i])
                .collect::<Vec<_>>(),
            "{label} source creation indices"
        );
        for (index, record) in records.iter().enumerate() {
            // SAFETY: retained context tensor indices are bounded and live.
            unsafe { record.check(tensors[index], &tensors, &format!("{label} tensor {index}")) };
        }
        if no_alloc {
            assert!(payloads.is_empty() && graph_order.is_empty());
            metadata_count += 1;
            continue;
        }
        let saved = guards.clone();
        let graph = context.graph(result);
        // SAFETY: the graph and all its source/storage owners remain live.
        unsafe {
            assert_eq!(
                ggml_graph_n_nodes(graph) as usize,
                graph_order.len(),
                "{label} graph size"
            );
            for (index, &expected) in graph_order.iter().enumerate() {
                assert_eq!(
                    ggml_graph_node(graph, index as i32),
                    tensors[expected],
                    "{label} graph order"
                );
            }
            assert_eq!(
                ggml_graph_compute_with_ctx(context.0, graph, 1),
                0,
                "{label}: {}",
                error()
            );
        }
        assert_eq!(saved, guards, "{label} full source storage and guards");
        assert_eq!(
            context.tensors(),
            tensors,
            "{label} compute retains context tensor table"
        );
        assert_eq!(payloads.len(), tensors.len());
        for (&tensor, &expected) in tensors.iter().zip(&payloads) {
            // SAFETY: all complete tensor payloads and canonical owners are live.
            assert_eq!(
                unsafe { packed(tensor) },
                expected,
                "{label} intermediate/final bytes"
            );
            compared_bytes += expected.len();
        }
        computed_count += 1;
    }
    assert_eq!(r.at, bytes.len());
    assert_eq!((metadata_count, computed_count), (48, 44));
    assert_eq!(compared_bytes, 88_760);
}

#[test]
fn metadata_only_back_and_three_dimensional_extraction_defer_execution_checks() {
    let context = Context::new(true);
    let a = context.tensor(26, [2, 2, 2, 3]);
    let b = context.tensor(30, [4, 3, 3, 5]);
    // SAFETY: constructors read descriptor metadata; BACK stores even null roles.
    unsafe {
        let t = ggml_im2col_3d(context.0, a, b, 2, 1, 2, 1, 0, 1, 0, 1, 1, 1, 26);
        assert!(!t.is_null(), "{}", error());
        assert_eq!((*t).ne, [16, 3, 2, 4]);
        assert_eq!((*t).type_, 26);
        let shape = [2, 3, 4, 1];
        let t = ggml_im2col_back(
            context.0,
            ptr::null_mut(),
            ptr::null_mut(),
            shape.as_ptr(),
            -7,
            0,
            9,
            -8,
            0,
            0,
            1,
        );
        assert!(!t.is_null(), "{}", error());
        let value = &*t;
        assert_eq!(value.ne, shape);
        assert_eq!(value.type_, 0);
        assert_eq!(&value.op_params[..7], &[-7, 0, 9, -8, 0, 0, 1]);
        assert!(value.src.iter().all(|p| p.is_null()));
        assert!(value.data.is_null());
    }
}

#[test]
fn undefined_signed_geometry_and_foreign_arguments_fail_before_tensor_creation() {
    let context = Context::new(true);
    let a = context.tensor(0, [3, 2, 2, 1]);
    let b = context.tensor(0, [5, 2, 1, 1]);
    let before = context.used();
    // SAFETY: descriptors are live; the invalid arguments are metadata-only.
    unsafe {
        assert!(ggml_conv_1d(context.0, a, b, 0, 0, 1).is_null());
        assert!(ggml_conv_1d(context.0, a, b, 1, i32::MAX, 1).is_null());
        assert!(ggml_im2col_3d(context.0, a, b, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0).is_null());
        assert!(ggml_im2col_back(context.0, a, b, ptr::null(), 1, 1, 0, 0, 1, 1, 1).is_null());
        assert!(ggml_im2col_back(context.0, a, b, [1; 4].as_ptr(), 1, 1, 0, 0, 1, 1, 2).is_null());
        (*a).ne[0] = i64::MAX;
        assert!(ggml_conv_1d(context.0, a, b, 1, 0, 2).is_null());
        assert!(ggml_conv_1d(context.0, ptr::null_mut(), b, 1, 0, 1).is_null());
    }
    assert_eq!(context.used(), before);
}

#[test]
fn col2im_checks_constructor_matrix_dtype_parameters_and_complete_channel_blocks() {
    let context = Context::new(true);
    let a = context.tensor(0, [6, 3, 1, 1]);
    let before = context.used();
    // SAFETY: all mutations are to test-owned descriptors, with no payload reads.
    unsafe {
        for p in [
            [0, 2, 1],
            [1, 0, 0],
            [1, 2, -1],
            [1, 4, 0],
            [1, 2, i32::MAX],
        ] {
            assert!(ggml_col2im_1d(context.0, a, p[0], p[1], p[2]).is_null());
        }
        (*a).type_ = 26;
        assert!(ggml_col2im_1d(context.0, a, 1, 2, 0).is_null());
        (*a).type_ = 0;
        (*a).nb[1] += 4;
        assert!(ggml_col2im_1d(context.0, a, 1, 2, 0).is_null());
        (*a).nb[1] -= 4;
        (*a).ne[2] = 2;
        assert!(ggml_col2im_1d(context.0, a, 1, 2, 0).is_null());
    }
    assert_eq!(context.used(), before);
}

unsafe fn primitive(context: &Context, code: OpCode) -> (Vec<*mut GgmlTensor>, *mut GgmlTensor) {
    let a = context.tensor(0, [1, 1, 1, 1]);
    let b = context.tensor(
        0,
        if code == OpCode::IM2COL_BACK {
            [1, 2, 1, 1]
        } else {
            [2, 1, 1, 1]
        },
    );
    // SAFETY: test-owned sources, metadata and context remain live.
    let (sources, output) = unsafe {
        match code {
            OpCode::IM2COL => (
                vec![a, b],
                extract2d(context.0, a, b, [1, 0, 0, 0, 1, 0], false, 0).unwrap(),
            ),
            OpCode::IM2COL_3D => (
                vec![a, b],
                ggml_im2col_3d(context.0, a, b, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0),
            ),
            OpCode::IM2COL_BACK => (
                vec![b, a],
                ggml_im2col_back(context.0, b, a, [2, 1, 1, 1].as_ptr(), 1, 0, 0, 0, 1, 0, 0),
            ),
            OpCode::COL2IM_1D => (vec![b], ggml_col2im_1d(context.0, b, 1, 1, 0)),
            _ => unreachable!(),
        }
    };
    assert!(!output.is_null(), "{}", error());
    (sources, output)
}

#[test]
fn every_extraction_output_source_alias_is_rejected_without_payload_writes() {
    for code in [
        OpCode::IM2COL,
        OpCode::IM2COL_BACK,
        OpCode::IM2COL_3D,
        OpCode::COL2IM_1D,
    ] {
        let source_count = if code == OpCode::COL2IM_1D { 1 } else { 2 };
        for slot in 0..source_count {
            let context = Context::new(false);
            // SAFETY: descriptors and wide guard buffers are owned exclusively.
            unsafe {
                let (sources, output) = primitive(&context, code);
                let mut storage: Vec<Vec<u64>> = sources
                    .iter()
                    .map(|_| vec![0x3f80_0000_3f80_0000; 32])
                    .collect();
                for (&source, data) in sources.iter().zip(storage.iter_mut()) {
                    (*source).data = data.as_mut_ptr().add(1).cast();
                }
                (*output).data = (*sources[slot]).data;
                let saved = storage.clone();
                assert_ne!(context.compute(output), 0, "{code:?} alias slot {slot}");
                assert!(error().contains("overlap"), "{}", error());
                assert_eq!(saved, storage);
            }
        }
    }
}

#[test]
fn flat_extraction_outputs_reject_active_padding_and_overlap_without_writes() {
    for code in [
        OpCode::IM2COL,
        OpCode::IM2COL_BACK,
        OpCode::IM2COL_3D,
        OpCode::COL2IM_1D,
    ] {
        let context = Context::new(false);
        // SAFETY: complete source storage and padded output guard belong to test.
        unsafe {
            let (_, output) = primitive(&context, code);
            let mut storage = vec![0xa5a5_a5a5_a5a5_a5a5_u64; 16];
            (*output).data = storage.as_mut_ptr().add(1).cast();
            let value = &*output;
            let active = value.ne.iter().position(|&n| n > 1).unwrap();
            for stride in [0, 8] {
                (*output).nb[active] = stride;
                let saved = storage.clone();
                assert_ne!(context.compute(output), 0, "{code:?} stride {stride}");
                let diagnostic = error();
                if active == 0 && stride == 0 {
                    assert!(
                        diagnostic.contains("axis-0 block stride is smaller than its storage size"),
                        "{diagnostic}"
                    );
                } else {
                    assert!(diagnostic.contains("contiguous"), "{diagnostic}");
                }
                assert_eq!(saved, storage);
            }
        }
    }
}

#[test]
fn inactive_singleton_strides_are_preserved_but_back_always_checks_nb0() {
    let context = Context::new(false);
    // SAFETY: descriptors and payloads are test-owned; unused strides are not addressed.
    unsafe {
        let (sources, output) = primitive(&context, OpCode::IM2COL);
        ptr::copy_nonoverlapping([2.0_f32, -3.0].as_ptr(), (*sources[1]).data.cast(), 2);
        (*output).nb[0] = 12;
        (*output).nb[2] = 888;
        (*output).nb[3] = 1232;
        assert_eq!(context.compute(output), 0, "{}", error());
        assert_eq!(
            packed(output),
            [2.0_f32, -3.0]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        );
        let a = context.tensor(0, [1, 1, 1, 1]);
        let back = ggml_im2col_back(context.0, a, a, [1; 4].as_ptr(), 1, 0, 0, 0, 1, 0, 0);
        assert!(!back.is_null());
        (*back).nb[0] = 8;
        assert_ne!(context.compute(back), 0);
        assert!(error().contains("contiguous"), "{}", error());
    }
}

#[test]
fn empty_public_extraction_nodes_skip_raw_dtype_parameters_and_missing_sources() {
    for code in [
        OpCode::IM2COL,
        OpCode::IM2COL_BACK,
        OpCode::IM2COL_3D,
        OpCode::COL2IM_1D,
    ] {
        let context = Context::new(true);
        let output = context.tensor(26, [0, 3, 1, 1]);
        // SAFETY: zero-size output has no addressed payload or input dependency.
        unsafe {
            (*output).op = code.id() as i32;
            (*output).op_params = [i32::MIN; 16];
            (*output).nb = [0; 4];
            assert_eq!(context.compute(output), 0, "{code:?}: {}", error());
            assert!((*output).data.is_null());
        }
    }
}

#[test]
fn empty_col2im_source_still_obeys_frozen_source_contiguity_at_execution() {
    let context = Context::new(false);
    let source = context.tensor(0, [10, 0, 1, 1]);
    // SAFETY: the source is zero-span and the nonempty output storage is live.
    unsafe {
        let output = ggml_col2im_1d(context.0, source, 2, 2, 1);
        assert!(!output.is_null(), "{}", error());
        assert_eq!(context.compute(output), 0, "{}", error());
        let mut bytes = [0xa5a5_a5a5_a5a5_a5a5_u64; 3];
        (*output).data = bytes.as_mut_ptr().add(1).cast();
        (*source).nb[1] = 0;
        let saved = bytes;
        assert_ne!(context.compute(output), 0);
        assert!(
            error().contains("source requires frozen GGML contiguous"),
            "{}",
            error()
        );
        assert_eq!(saved, bytes);
    }
}

#[test]
fn shared_three_dimensional_floor_and_zero_column_admission_keep_numeric_loops() {
    let params = Conv3dParams {
        stride: [1; 3],
        padding: [0; 3],
        dilation: [1; 3],
    };
    let mut graph = Graph::new();
    let kernel = graph.input(Tensor::from_f32([1, 1, 1, 3], &[0.0; 3]).unwrap());
    let image = graph.input(Tensor::from_f32([1, 1, 1, 5], &[1.0, 2.0, 3.0, 4.0, 99.0]).unwrap());
    let output = graph
        .op(
            Op::Im2col3d {
                params,
                input_channels: 2,
                dtype: DType::F32,
            },
            &[kernel, image],
        )
        .unwrap();
    let actual = graph.evaluate(output).unwrap();
    assert_eq!(actual.shape(), [2, 1, 1, 2]);
    assert_eq!(
        actual.to_bytes().unwrap(),
        [1.0_f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>()
    );
    let image = graph.input(Tensor::from_f32([1; 4], &[1.0]).unwrap());
    let output = graph
        .op(
            Op::Im2col3d {
                params,
                input_channels: 2,
                dtype: DType::F32,
            },
            &[kernel, image],
        )
        .unwrap();
    assert!(graph.evaluate(output).is_err());
    for dtype in [DType::F32, DType::F16, DType::BF16] {
        let empty = graph.input(
            Tensor::from_bytes(
                TensorDesc::contiguous(dtype, [10, 0, 1, 1]).unwrap(),
                vec![],
            )
            .unwrap(),
        );
        let output = graph
            .op(
                Op::Col2im1d {
                    stride: 2,
                    output_channels: 2,
                    padding: 1,
                },
                &[empty],
            )
            .unwrap();
        let result = graph.evaluate(output).unwrap();
        assert_eq!(result.shape(), [1, 2, 1, 1]);
        assert_eq!(result.to_bytes().unwrap(), vec![0; 2 * dtype.type_size()]);
    }
}

#[test]
fn extraction_core_lowering_round_trips_roles_types_and_raw_parameter_slots() {
    let context = Context::new(true);
    let a = context.tensor(0, [2, 2, 2, 3]);
    let b = context.tensor(0, [4, 3, 3, 5]);
    let op = Op::Im2col3d {
        params: Conv3dParams {
            stride: [1, 2, 1],
            padding: [0, 1, 0],
            dilation: [1; 3],
        },
        input_channels: 2,
        dtype: DType::F16,
    };
    // SAFETY: source metadata and context are live; no payload is inspected.
    unsafe {
        let out = crate::ggml_ops::from_core(
            &mut *context.0,
            &op,
            TensorDesc::contiguous(DType::F16, [16, 3, 2, 4]).unwrap(),
            &[a, b],
            None,
        )
        .unwrap();
        let lowered = crate::ggml_ops::lower(&*out).unwrap();
        assert_eq!(lowered.sources, [a, b]);
        match lowered.op {
            Op::Im2col3d {
                params,
                input_channels,
                dtype,
            } => {
                assert_eq!(params.stride, [1, 2, 1]);
                assert_eq!(params.padding, [0, 1, 0]);
                assert_eq!(params.dilation, [1; 3]);
                assert_eq!(input_channels, 2);
                assert_eq!(dtype, DType::F16);
            }
            _ => panic!("lost 3D extraction operation"),
        }
        let a = context.tensor(30, [6, 3, 1, 1]);
        let out = crate::ggml_ops::from_core(
            &mut *context.0,
            &Op::Col2im1d {
                stride: 2,
                output_channels: 2,
                padding: 1,
            },
            TensorDesc::contiguous(DType::BF16, [5, 2, 1, 1]).unwrap(),
            &[a],
            None,
        )
        .unwrap();
        let lowered = crate::ggml_ops::lower(&*out).unwrap();
        assert_eq!(lowered.sources, [a]);
        assert!(matches!(
            lowered.op,
            Op::Col2im1d {
                stride: 2,
                output_channels: 2,
                padding: 1
            }
        ));
        let mut value = GgmlTensor::default();
        assert!(
            encode(
                &mut value,
                &Op::Col2im1d {
                    stride: i32::MAX as usize + 1,
                    output_channels: 1,
                    padding: 0
                }
            )
            .is_err()
        );
    }
}

struct FixtureTensor {
    kind: i32,
    shape: [i64; 4],
    strides: Option<[usize; 4]>,
    bytes: &'static [u8],
}
fn fixture_tensor(r: &mut Reader, strided: bool) -> FixtureTensor {
    let kind = r.u32() as i32;
    let shape = std::array::from_fn(|_| r.u64() as i64);
    let strides = strided.then(|| std::array::from_fn(|_| r.u64()));
    let size = r.u64();
    FixtureTensor {
        kind,
        shape,
        strides,
        bytes: r.take(size),
    }
}

#[test]
fn retained_original_extraction_fixture_covers_104_additional_cases() {
    let corpora: [&[u8]; 3] = [
        include_bytes!("../../tensor/tests/fixtures/cpu-convolution-reference.bin"),
        include_bytes!("../../tensor/tests/fixtures/cpu-convolution-edges-reference.bin"),
        include_bytes!("../../tensor/tests/fixtures/cpu-convolution-corners-reference.bin"),
    ];
    let mut compared = 0;
    let mut compared_bytes = 0;
    for bytes in corpora {
        let mut r = Reader { bytes, at: 0 };
        assert_eq!(r.take(8), b"GGTR0002");
        let cases = r.u32();
        for _ in 0..cases {
            let label = r.string();
            let tag = r.string();
            assert_eq!(r.u32(), 0);
            let n = r.u32();
            let p: Vec<_> = (0..n).map(|_| r.i64()).collect();
            let n = r.u32();
            r.take(n as usize * 4);
            let n = r.u32();
            let inputs: Vec<_> = (0..n).map(|_| fixture_tensor(&mut r, true)).collect();
            let expected = fixture_tensor(&mut r, false);
            if !matches!(tag, "im2col" | "im2col_back" | "im2col_3d" | "col2im_1d") {
                continue;
            }
            let context = Context::new(false);
            let mut storage: Vec<Vec<u64>> = Vec::new();
            let mut sources = Vec::new();
            // SAFETY: source and output descriptors/payloads belong to this case.
            unsafe {
                for input in &inputs {
                    let tensor = context.tensor(input.kind, input.shape);
                    let mut data =
                        vec![0xa5a5_a5a5_a5a5_a5a5_u64; input.bytes.len().div_ceil(8) + 2];
                    (*tensor).nb = input.strides.unwrap();
                    (*tensor).data = data.as_mut_ptr().add(1).cast();
                    ptr::copy_nonoverlapping(
                        input.bytes.as_ptr(),
                        (*tensor).data.cast(),
                        input.bytes.len(),
                    );
                    storage.push(data);
                    sources.push(tensor);
                }
                let split = p.len() - 4;
                let output = if tag == "im2col" {
                    extract2d(
                        context.0,
                        sources[0],
                        sources[1],
                        std::array::from_fn(|i| p[i] as i32),
                        p[6] != 0,
                        p[7] as i32,
                    )
                    .unwrap()
                } else if tag == "im2col_back" {
                    construct(
                        &context,
                        tag,
                        &sources,
                        &p[..7],
                        Some(std::array::from_fn(|i| p[7 + i])),
                    )
                } else {
                    construct(&context, tag, &sources, &p[..split], None)
                };
                assert!(!output.is_null(), "{label}: {}", error());
                assert_eq!((*output).type_, expected.kind, "{label} dtype");
                assert_eq!((*output).ne, expected.shape, "{label} shape");
                assert_eq!(
                    (*output).nb,
                    std::array::from_fn(|i| p[split + i] as usize),
                    "{label} output strides"
                );
                let saved = storage.clone();
                assert_eq!(context.compute(output), 0, "{label}: {}", error());
                assert_eq!(packed(output), expected.bytes, "{label} exact bytes");
                assert_eq!(saved, storage, "{label} complete source storage/guards");
            }
            compared += 1;
            compared_bytes += expected.bytes.len();
        }
        assert_eq!(r.at, bytes.len());
    }
    assert_eq!((compared, compared_bytes), (104, 253_358));
}
