//! Allocation expectations are observed from the frozen ggml-alloc.c, using
//! the adjacent handoff's C observer and a 32-byte-aligned F32 CPU adapter.
//! Functional compute checks separately exercise this crate's real executor.

use super::*;
use crate::ggml_backend::{ggml_backend_buffer_get_type, ggml_backend_cpu_buffer_type};

struct Fixture {
    // Graph nodes retain raw tensor pointers, so each allocation needs a stable address.
    #[allow(clippy::vec_box)]
    tensors: Vec<Box<GgmlTensor>>,
    graph: GgmlGraph,
}

impl Fixture {
    fn new(count: usize, elements: i64) -> Self {
        let stride = usize::try_from(elements).unwrap() * 4;
        let tensors = (0..count)
            .map(|_| {
                Box::new(GgmlTensor {
                    ne: [elements, 1, 1, 1],
                    nb: [4, stride, stride, stride],
                    ..GgmlTensor::default()
                })
            })
            .collect();
        Self {
            tensors,
            graph: GgmlGraph::new(count.max(1), false).unwrap(),
        }
    }

    fn pointer(&mut self, index: usize) -> *mut GgmlTensor {
        &mut *self.tensors[index]
    }

    fn leaf(&mut self, index: usize) {
        let pointer = self.pointer(index);
        self.graph.leaves.push(pointer);
    }

    fn node(&mut self, index: usize, op: OpCode, sources: &[usize]) {
        let mut pointers = [ptr::null_mut(); 10];
        for (slot, &source) in sources.iter().enumerate() {
            pointers[slot] = self.pointer(source);
        }
        self.tensors[index].op = op.id() as i32;
        // These raw fixture nodes represent an active forward graph. Public
        // build_forward_expand supplies the same source-required bit.
        self.tensors[index].flags |= crate::ggml_types::FLAG_COMPUTE;
        self.tensors[index].src = pointers;
        let pointer = self.pointer(index);
        self.graph.nodes.push(pointer);
    }

    fn chain(elements: i64) -> Self {
        let mut f = Self::new(4, elements);
        f.leaf(0);
        f.leaf(1);
        f.node(2, OpCode::MUL, &[0, 1]);
        f.node(3, OpCode::SQRT, &[2]);
        f
    }

    fn snapshot(&self) -> Snapshot {
        unsafe { Snapshot::read(&self.graph).unwrap() }
    }

    fn assert_unbound(&self) {
        for tensor in &self.tensors {
            assert!(tensor.data.is_null());
            assert!(tensor.buffer.is_null());
        }
    }

    fn assert_offsets(&self, allocator: &GgmlGallocr, expected: &[Option<usize>]) {
        for (tensor, expected) in self.tensors.iter().zip(expected) {
            match expected {
                Some(offset) => {
                    let buffer = allocator
                        .pools
                        .iter()
                        .filter_map(|pool| pool.buffer.as_ref())
                        .find(|buffer| CpuBuffer::handle(buffer) == tensor.buffer)
                        .unwrap();
                    assert_eq!(buffer.usage(), 2);
                    if buffer.len() == 0 {
                        assert!(!tensor.data.is_null());
                        assert_eq!(*offset, 0);
                    } else {
                        assert_eq!(tensor.data as usize - buffer.data() as usize, *offset);
                    }
                }
                None => assert!(tensor.buffer.is_null()),
            }
        }
    }
}

fn cpu_type() -> *mut GgmlBufferType {
    unsafe { ggml_backend_cpu_buffer_type() }
}

fn single() -> Box<GgmlGallocr> {
    GgmlGallocr::new(&[cpu_type()]).unwrap()
}

fn reserve(allocator: &mut GgmlGallocr, f: &Fixture) {
    allocator
        .reserve_snapshot(f.snapshot(), None, None, false)
        .unwrap();
}

fn bind(allocator: &mut GgmlGallocr, f: &Fixture) {
    unsafe { allocator.allocate_graph(&f.graph).unwrap() };
}

fn write_f32(tensor: &GgmlTensor, values: &[f32]) {
    assert_eq!(tensor_nbytes(tensor).unwrap(), values.len() * 4);
    unsafe {
        ptr::copy_nonoverlapping(values.as_ptr(), tensor.data.cast::<f32>(), values.len());
    }
}

fn read_f32(tensor: &GgmlTensor) -> Vec<f32> {
    unsafe {
        std::slice::from_raw_parts(
            tensor.data.cast::<f32>(),
            tensor_nbytes(tensor).unwrap() / 4,
        )
    }
    .to_vec()
}

#[test]
fn gallocr_reservation_measures_without_binding_and_chain_reuses_storage() {
    let f = Fixture::chain(4);
    let mut allocator = single();
    reserve(&mut allocator, &f);
    f.assert_unbound();
    assert_eq!(allocator.buffer_size(0).unwrap(), 64);
    bind(&mut allocator, &f);
    f.assert_offsets(&allocator, &[Some(0), Some(32), Some(0), Some(0)]);
}

#[test]
fn gallocr_input_storage_reuse_executes_a_real_graph() {
    let mut f = Fixture::chain(4);
    f.tensors[0].flags = FLAG_INPUT;
    f.tensors[1].flags = FLAG_INPUT;
    let mut allocator = single();
    bind(&mut allocator, &f); // exercises automatic single-buffer reservation
    f.assert_offsets(&allocator, &[Some(0), Some(32), Some(0), Some(0)]);
    write_f32(&f.tensors[0], &[4.0, 9.0, 16.0, 25.0]);
    write_f32(&f.tensors[1], &[1.0, 4.0, 9.0, 16.0]);
    unsafe { f.graph.compute().unwrap() };
    assert_eq!(read_f32(&f.tensors[3]), [2.0, 6.0, 12.0, 20.0]);
    // INPUT prevents overlap at input initialization, but does not preserve
    // input bytes after their last use. Only OUTPUT forbids lifetime reuse.
    assert_eq!(f.tensors[0].data, f.tensors[3].data);
    assert_eq!(read_f32(&f.tensors[0]), [2.0, 6.0, 12.0, 20.0]);
}

#[test]
fn gallocr_output_flags_preserve_inputs_through_execution() {
    let mut f = Fixture::chain(4);
    f.tensors[0].flags = FLAG_OUTPUT;
    f.tensors[1].flags = FLAG_OUTPUT;
    let mut allocator = single();
    bind(&mut allocator, &f);
    assert_eq!(allocator.buffer_size(0).unwrap(), 96);
    f.assert_offsets(&allocator, &[Some(0), Some(32), Some(64), Some(64)]);
    write_f32(&f.tensors[0], &[4.0, 9.0, 16.0, 25.0]);
    write_f32(&f.tensors[1], &[1.0, 4.0, 9.0, 16.0]);
    unsafe { f.graph.compute().unwrap() };
    assert_eq!(read_f32(&f.tensors[0]), [4.0, 9.0, 16.0, 25.0]);
    assert_eq!(read_f32(&f.tensors[1]), [1.0, 4.0, 9.0, 16.0]);
    assert_eq!(read_f32(&f.tensors[3]), [2.0, 6.0, 12.0, 20.0]);
}

#[test]
fn gallocr_branch_keeps_parents_live_until_last_use() {
    let mut f = Fixture::new(5, 4);
    f.leaf(0);
    f.leaf(1);
    f.node(2, OpCode::MUL, &[0, 1]);
    f.node(3, OpCode::ADD, &[0, 1]);
    f.node(4, OpCode::ADD, &[2, 3]);
    let mut allocator = single();
    bind(&mut allocator, &f);
    assert_eq!(allocator.buffer_size(0).unwrap(), 96);
    f.assert_offsets(
        &allocator,
        &[Some(0), Some(32), Some(64), Some(0), Some(64)],
    );
    write_f32(&f.tensors[0], &[2.0, 3.0, 4.0, 5.0]);
    write_f32(&f.tensors[1], &[4.0, 5.0, 6.0, 7.0]);
    unsafe { f.graph.compute().unwrap() };
    assert_eq!(read_f32(&f.tensors[4]), [14.0, 23.0, 34.0, 47.0]);
}

#[test]
fn gallocr_noninplace_output_reuses_a_dead_earlier_allocation() {
    let mut f = Fixture::new(3, 4);
    f.leaf(0);
    f.node(1, OpCode::DUP, &[0]);
    f.node(2, OpCode::DUP, &[1]);
    let mut allocator = single();
    bind(&mut allocator, &f);
    assert_eq!(allocator.buffer_size(0).unwrap(), 64);
    f.assert_offsets(&allocator, &[Some(0), Some(32), Some(0)]);
}

#[test]
fn gallocr_view_holds_source_until_its_last_consumer() {
    let mut f = Fixture::new(4, 16);
    f.leaf(0);
    for index in [1, 3] {
        f.tensors[index].ne[0] = 8;
        f.tensors[index].nb = [4, 32, 32, 32];
    }
    f.tensors[1].view_src = f.pointer(0);
    f.tensors[1].view_offs = 16;
    f.node(1, OpCode::VIEW, &[0]);
    f.node(2, OpCode::DUP, &[0]);
    f.node(3, OpCode::DUP, &[1]);
    let mut allocator = single();
    bind(&mut allocator, &f);
    assert_eq!(allocator.buffer_size(0).unwrap(), 160);
    f.assert_offsets(&allocator, &[Some(0), Some(16), Some(64), Some(128)]);
    write_f32(
        &f.tensors[0],
        &(0..16).map(|x| x as f32).collect::<Vec<_>>(),
    );
    unsafe { f.graph.compute().unwrap() };
    assert_eq!(
        read_f32(&f.tensors[3]),
        (4..12).map(|x| x as f32).collect::<Vec<_>>()
    );
}

#[test]
fn gallocr_external_storage_is_not_owned_or_overwritten_by_binding() {
    let mut external = [1.0f32, 2.0, 3.0, 4.0];
    let mut f = Fixture::new(2, 4);
    f.leaf(0);
    f.tensors[0].data = external.as_mut_ptr().cast();
    f.node(1, OpCode::DUP, &[0]);
    let mut allocator = single();
    bind(&mut allocator, &f);
    assert_eq!(allocator.buffer_size(0).unwrap(), 32);
    f.assert_offsets(&allocator, &[None, Some(0)]);
    assert_eq!(f.tensors[0].data, external.as_mut_ptr().cast());
    unsafe { f.graph.compute().unwrap() };
    assert_eq!(read_f32(&f.tensors[1]), external);
}

#[test]
fn gallocr_explicit_input_node_is_placed_before_execution_allocations() {
    let mut f = Fixture::new(4, 4);
    f.leaf(0);
    f.node(1, OpCode::DUP, &[0]);
    f.node(2, OpCode::NONE, &[]);
    f.node(3, OpCode::ADD, &[1, 2]);
    f.tensors[2].flags = FLAG_INPUT;
    let mut allocator = single();
    bind(&mut allocator, &f);
    assert_eq!(allocator.buffer_size(0).unwrap(), 96);
    f.assert_offsets(&allocator, &[Some(0), Some(64), Some(32), Some(64)]);
}

#[test]
fn gallocr_duplicate_types_share_storage_and_report_size_once() {
    let f = Fixture::chain(4);
    let kind = cpu_type();
    let mut allocator = GgmlGallocr::new(&[kind, kind]).unwrap();
    assert!(unsafe { allocator.allocate_graph(&f.graph) }.is_err());
    f.assert_unbound();
    allocator
        .reserve_snapshot(f.snapshot(), Some(&[1, 0]), Some(&[0, 1]), false)
        .unwrap();
    assert_eq!(allocator.plan.sizes, [64]);
    assert_eq!(allocator.buffer_size(0).unwrap(), 64);
    assert_eq!(allocator.buffer_size(1).unwrap(), 0);
    bind(&mut allocator, &f);
    f.assert_offsets(&allocator, &[Some(0), Some(32), Some(0), Some(0)]);
}

#[test]
fn gallocr_distinct_cpu_types_preserve_inplace_parent_type() {
    let f = Fixture::chain(4);
    let mapped_tag_owner = CpuBuffer::allocate_with_kind(0, 1, CpuBufferKind::MappedType).unwrap();
    let mapped = unsafe { ggml_backend_buffer_get_type(CpuBuffer::handle(&mapped_tag_owner)) };
    let mut allocator = GgmlGallocr::new(&[cpu_type(), mapped]).unwrap();
    allocator
        .reserve_snapshot(f.snapshot(), Some(&[1, 0]), Some(&[0, 1]), false)
        .unwrap();
    bind(&mut allocator, &f);
    assert_eq!(
        (
            allocator.buffer_size(0).unwrap(),
            allocator.buffer_size(1).unwrap()
        ),
        (32, 32)
    );
    f.assert_offsets(&allocator, &[Some(0), Some(0), Some(0), Some(0)]);
    assert_eq!(f.tensors[0].buffer, f.tensors[2].buffer);
    assert_ne!(f.tensors[0].buffer, f.tensors[1].buffer);
}

#[test]
fn gallocr_measurement_writes_duplicate_sizes_without_reading_output() {
    let mut f = Fixture::chain(4);
    let kind = cpu_type();
    let types = [kind, kind];
    let mut sizes = std::mem::MaybeUninit::<[usize; 2]>::uninit();
    unsafe {
        let allocator = ggml_gallocr_new_n(types.as_ptr(), 2);
        assert!(!allocator.is_null());
        ggml_gallocr_reserve_n_size(
            allocator,
            &mut f.graph,
            ptr::null(),
            ptr::null(),
            sizes.as_mut_ptr().cast(),
        );
        assert_eq!(sizes.assume_init(), [64, 64]);
        assert_eq!(ggml_gallocr_get_buffer_size(allocator, 0), 0);
        f.assert_unbound();
        assert!(ggml_gallocr_reserve(allocator, &mut f.graph));
        assert!(ggml_gallocr_alloc_graph(allocator, &mut f.graph));
        assert_eq!(ggml_gallocr_get_buffer_size(allocator, 0), 64);
        assert_eq!(ggml_gallocr_get_buffer_size(allocator, 1), 0);
        ggml_gallocr_free(allocator);
        ggml_gallocr_free(ptr::null_mut());
    }
}

#[test]
fn gallocr_worst_case_reservation_is_retained_for_smaller_graphs() {
    let large = Fixture::chain(16);
    let small = Fixture::chain(4);
    let mut allocator = single();
    reserve(&mut allocator, &large);
    let original = allocator.pools[0].buffer.as_ref().unwrap().data();
    assert_eq!(allocator.buffer_size(0).unwrap(), 128);
    allocator
        .reserve_snapshot(small.snapshot(), None, None, true)
        .unwrap();
    assert_eq!(allocator.plan.sizes, [64]);
    assert_eq!(allocator.buffer_size(0).unwrap(), 128);
    bind(&mut allocator, &small);
    assert_eq!(allocator.pools[0].buffer.as_ref().unwrap().data(), original);
    small.assert_offsets(&allocator, &[Some(0), Some(32), Some(0), Some(0)]);
}

#[test]
fn gallocr_growth_measurement_drops_small_backing_and_single_alloc_recovers() {
    let small = Fixture::chain(4);
    let large = Fixture::chain(16);
    let mut allocator = single();
    reserve(&mut allocator, &small);
    allocator
        .reserve_snapshot(large.snapshot(), None, None, true)
        .unwrap();
    assert_eq!(allocator.plan.sizes, [128]);
    assert_eq!(allocator.buffer_size(0).unwrap(), 0);
    // Defensive extension: source asserts when bindings follow no-alloc growth
    // without a reserve. Single-buffer Rust use safely allocates the backing.
    bind(&mut allocator, &large);
    assert_eq!(allocator.buffer_size(0).unwrap(), 128);
}

#[test]
fn gallocr_multibuffer_growth_requires_explicit_reservation() {
    let small = Fixture::chain(4);
    let large = Fixture::chain(16);
    let kind = cpu_type();
    let mut allocator = GgmlGallocr::new(&[kind, kind]).unwrap();
    reserve(&mut allocator, &small);
    assert!(unsafe { allocator.allocate_graph(&large.graph) }.is_err());
    large.assert_unbound();
    assert_eq!(allocator.buffer_size(0).unwrap(), 64);
    reserve(&mut allocator, &large);
    bind(&mut allocator, &large);
    assert_eq!(allocator.buffer_size(0).unwrap(), 128);
}

#[test]
fn gallocr_empty_graph_and_zero_span_leaf_are_supported() {
    let f = Fixture::new(0, 0);
    let mut allocator = single();
    bind(&mut allocator, &f);
    assert_eq!(allocator.buffer_size(0).unwrap(), 0);
    let mut zero = Fixture::new(1, 0);
    zero.leaf(0);
    bind(&mut allocator, &zero);
    assert_eq!(allocator.buffer_size(0).unwrap(), 0);
    zero.assert_offsets(&allocator, &[Some(0)]);
}

#[test]
fn gallocr_external_view_only_needs_no_owned_payload() {
    let mut f = Fixture::new(2, 4);
    let external = CpuBuffer::allocate(32, 32).unwrap();
    CpuBuffer::bind_tensor(&external, &mut f.tensors[0], 0).unwrap();
    f.tensors[1].ne[0] = 2;
    f.tensors[1].nb = [4, 8, 8, 8];
    f.tensors[1].view_src = f.pointer(0);
    f.tensors[1].view_offs = 4;
    f.node(1, OpCode::VIEW, &[]);
    let mut allocator = single();
    reserve(&mut allocator, &f);
    assert_eq!(allocator.buffer_size(0).unwrap(), 0);
    bind(&mut allocator, &f);
    assert_eq!(f.tensors[1].buffer, CpuBuffer::handle(&external));
    assert_eq!(f.tensors[1].data as usize - external.data() as usize, 4);
    assert_eq!(allocator.buffer_size(0).unwrap(), 0);
}

#[test]
fn gallocr_zero_span_release_preserves_source_best_fit_address() {
    let mut pool = DynamicPool::default();
    let zero = pool.allocate(0).unwrap();
    let live = pool.allocate(64).unwrap();
    pool.release(zero, 0).unwrap();
    let again = pool.allocate(0).unwrap();
    assert_eq!((zero, live, again, pool.peak), (0, 0, 0, 64));
}

#[test]
fn gallocr_invalid_ids_preserve_old_reservation_and_graph() {
    let f = Fixture::chain(4);
    let mut allocator = single();
    reserve(&mut allocator, &f);
    let original = allocator.pools[0].buffer.as_ref().unwrap().data();
    assert!(
        allocator
            .reserve_snapshot(f.snapshot(), Some(&[0, -1]), None, false)
            .is_err()
    );
    assert!(
        allocator
            .reserve_snapshot(f.snapshot(), None, Some(&[0, 1]), false)
            .is_err()
    );
    assert!(
        allocator
            .reserve_snapshot(f.snapshot(), Some(&[0]), None, false)
            .is_err()
    );
    assert_eq!(allocator.buffer_size(0).unwrap(), 64);
    assert_eq!(allocator.pools[0].buffer.as_ref().unwrap().data(), original);
    f.assert_unbound();
    assert!(allocator.buffer_size(-1).is_err());
    assert!(allocator.buffer_size(1).is_err());
}

#[test]
fn gallocr_bad_view_does_not_partially_publish_other_bindings() {
    let mut f = Fixture::new(2, 4);
    f.leaf(0);
    f.tensors[1].view_src = f.pointer(0);
    f.tensors[1].view_offs = 16;
    f.node(1, OpCode::VIEW, &[0]);
    let mut allocator = single();
    reserve(&mut allocator, &f);
    assert!(unsafe { allocator.allocate_graph(&f.graph) }.is_err());
    f.assert_unbound();
}

#[test]
fn gallocr_unknown_types_and_oversized_metadata_fail_before_allocation() {
    assert!(GgmlGallocr::new(&[]).is_err());
    assert!(GgmlGallocr::new(&[ptr::null_mut()]).is_err());
    let mut f = Fixture::new(1, MAX_GRAPH_BYTES as i64 / 4 + 1);
    f.leaf(0);
    assert!(unsafe { Snapshot::read(&f.graph) }.is_err());
    f.assert_unbound();
    let mut pool = DynamicPool::default();
    assert!(pool.allocate(MAX_GRAPH_BYTES + 1).is_err());
    assert!(!pool.used);
    unsafe {
        assert!(ggml_gallocr_new_n(ptr::null(), -1).is_null());
        assert!(!ggml_gallocr_alloc_graph(ptr::null_mut(), &mut f.graph));
    }
}
