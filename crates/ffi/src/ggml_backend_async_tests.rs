//! Saved synchronous CPU observations reused through the source-proven async
//! fallback. The two assertion observations compare completed prefix writes;
//! Rust reports a checked error instead of performing the original abort.
//! Async-only boundary controls below are source-derived, not new captures.

use super::*;
use std::ffi::CStr;

struct BufferFixture {
    mapped: bool,
    bytes: &'static str,
}

struct TensorFixture {
    dtype: i32,
    ne: [i64; 4],
    nb: [usize; 4],
    span: usize,
    buffer: Option<usize>,
    data: Option<(usize, usize)>,
    view: Option<usize>,
    view_offset: usize,
    sources: [Option<usize>; 10],
}

struct HostFixture {
    bytes: &'static str,
    guard_before: &'static str,
    guard_after: &'static str,
}

#[derive(Clone, Copy)]
enum RecordedOp {
    Rows {
        set: bool,
        tensor: usize,
        host: usize,
        offset: usize,
        bytes: usize,
        copies: usize,
        tensor_stride: usize,
        data_stride: usize,
    },
    Copy {
        source: usize,
        destination: usize,
    },
}

struct StepFixture {
    op: RecordedOp,
    failed: bool,
    buffers: &'static [&'static str],
    hosts: &'static [&'static str],
}

struct CaseFixture {
    name: &'static str,
    buffers: &'static [BufferFixture],
    tensors: &'static [TensorFixture],
    hosts: &'static [HostFixture],
    steps: &'static [StepFixture],
}

#[path = "ggml_backend_async_fixtures.rs"]
mod recorded;

fn hex(value: &str) -> Vec<u8> {
    assert_eq!(value.len() % 2, 0);
    value
        .as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| {
            let digit = |byte: u8| match byte {
                b'0'..=b'9' => byte - b'0',
                b'a'..=b'f' => byte - b'a' + 10,
                _ => panic!("invalid retained hex digit"),
            };
            digit(pair[0]) * 16 + digit(pair[1])
        })
        .collect()
}

fn error() -> String {
    // SAFETY: thread-local diagnostic storage is live and NUL terminated.
    unsafe { CStr::from_ptr(crate::llama_rust_last_error()) }
        .to_string_lossy()
        .into_owned()
}

fn call(expected_error: bool, action: impl FnOnce()) {
    crate::set_error("");
    action();
    let message = error();
    assert_eq!(!message.is_empty(), expected_error, "{message}");
}

struct TestBuffer {
    owner: Arc<CpuBuffer>,
    // Field drop order releases a mapped handle before its backing allocation.
    _mapped_backing: Option<Arc<CpuBuffer>>,
}

impl TestBuffer {
    fn new(fixture: &BufferFixture) -> Self {
        let bytes = hex(fixture.bytes);
        let backing = CpuBuffer::from_bytes(&bytes, bytes.len()).unwrap();
        if fixture.mapped {
            // SAFETY: aligned backing remains owned until after owner is dropped.
            let owner = unsafe { CpuBuffer::mapped(backing.data(), backing.len()) }.unwrap();
            Self {
                owner,
                _mapped_backing: Some(backing),
            }
        } else {
            Self {
                owner: backing,
                _mapped_backing: None,
            }
        }
    }
}

struct TestHost {
    guarded: Vec<u8>,
    prefix: usize,
    bytes: usize,
}

impl TestHost {
    fn new(fixture: &HostFixture) -> Self {
        let mut guarded = hex(fixture.guard_before);
        let prefix = guarded.len();
        let bytes = hex(fixture.bytes);
        guarded.extend_from_slice(&bytes);
        guarded.extend_from_slice(&hex(fixture.guard_after));
        Self {
            guarded,
            prefix,
            bytes: bytes.len(),
        }
    }

    fn data(&mut self) -> *mut c_void {
        self.guarded.as_mut_ptr().wrapping_add(self.prefix).cast()
    }

    fn check(&self, expected: &str, fixture: &HostFixture) {
        assert_eq!(&self.guarded[..self.prefix], hex(fixture.guard_before));
        assert_eq!(
            &self.guarded[self.prefix..self.prefix + self.bytes],
            hex(expected)
        );
        assert_eq!(
            &self.guarded[self.prefix + self.bytes..],
            hex(fixture.guard_after)
        );
    }
}

/// # Safety
/// Each test retains all handles and disjoint row payloads through this call.
unsafe fn invoke_rows(
    set: bool,
    backend: *mut GgmlBackend,
    tensor: *mut GgmlTensor,
    data: *mut c_void,
    rows: CpuTransferRows,
) {
    if set {
        unsafe {
            ggml_backend_tensor_set_2d_async(
                backend,
                tensor,
                data,
                rows.offset,
                rows.bytes,
                rows.copies,
                rows.tensor_stride,
                rows.data_stride,
            )
        };
    } else {
        unsafe {
            ggml_backend_tensor_get_2d_async(
                backend,
                tensor,
                data,
                rows.offset,
                rows.bytes,
                rows.copies,
                rows.tensor_stride,
                rows.data_stride,
            )
        };
    }
}

fn run_recorded(index: usize, scalar_rows: bool, parent_buffer_only: bool) {
    let fixture = &recorded::CASES[index];
    let buffers: Vec<_> = fixture.buffers.iter().map(TestBuffer::new).collect();
    let mut hosts: Vec<_> = fixture.hosts.iter().map(TestHost::new).collect();
    // Complete the vector before taking pointers; its allocation never moves.
    let mut tensors: Vec<_> = fixture
        .tensors
        .iter()
        .map(|record| GgmlTensor {
            type_: record.dtype,
            ne: record.ne,
            nb: record.nb,
            view_offs: record.view_offset,
            ..GgmlTensor::default()
        })
        .collect();
    let tensor_base = tensors.as_mut_ptr();
    for (index, record) in fixture.tensors.iter().enumerate() {
        let tensor = &mut tensors[index];
        if let Some(owner) = record.buffer {
            tensor.buffer = CpuBuffer::handle(&buffers[owner].owner);
        }
        if let Some((owner, offset)) = record.data {
            assert!(offset <= buffers[owner].owner.len());
            tensor.data = buffers[owner].owner.data().wrapping_add(offset).cast();
        }
        if let Some(parent) = record.view {
            assert!(parent < fixture.tensors.len());
            tensor.view_src = tensor_base.wrapping_add(parent);
            if parent_buffer_only {
                tensor.buffer = ptr::null_mut();
            }
        }
        tensor.src = record
            .sources
            .map(|source| source.map_or(ptr::null_mut(), |index| tensor_base.wrapping_add(index)));
        assert_eq!(
            tensor_nbytes(tensor).unwrap(),
            record.span,
            "{}",
            fixture.name
        );
    }
    let descriptor_fields = |tensor: &GgmlTensor| {
        (
            tensor.type_,
            tensor.ne,
            tensor.nb,
            tensor.buffer,
            tensor.data,
            tensor.view_src,
            tensor.view_offs,
            tensor.src,
        )
    };
    let descriptors_before: Vec<_> = tensors.iter().map(descriptor_fields).collect();
    // Transfer APIs do not impose the graph scheduler's one-worker admission.
    let mut backend = GgmlBackend { threads: 8 };
    let mut second_backend = GgmlBackend { threads: 3 };
    for step in fixture.steps {
        call(step.failed, || {
            // SAFETY: fixtures retain every allocation and descriptor; each
            // individual recorded copy is disjoint, including view payloads.
            unsafe {
                match step.op {
                    RecordedOp::Rows {
                        set,
                        tensor,
                        host,
                        offset,
                        bytes,
                        copies,
                        tensor_stride,
                        data_stride,
                    } => {
                        let tensor = tensor_base.wrapping_add(tensor);
                        let data = hosts[host].data();
                        if scalar_rows {
                            for row in 0..copies {
                                let data = data.cast::<u8>().wrapping_add(row * data_stride).cast();
                                if set {
                                    ggml_backend_tensor_set_async(
                                        &mut backend,
                                        tensor,
                                        data,
                                        offset + row * tensor_stride,
                                        bytes,
                                    );
                                } else {
                                    ggml_backend_tensor_get_async(
                                        &mut backend,
                                        tensor,
                                        data,
                                        offset + row * tensor_stride,
                                        bytes,
                                    );
                                }
                                if !error().is_empty() {
                                    break;
                                }
                            }
                        } else {
                            invoke_rows(
                                set,
                                &mut backend,
                                tensor,
                                data,
                                CpuTransferRows {
                                    offset,
                                    bytes,
                                    copies,
                                    tensor_stride,
                                    data_stride,
                                },
                            );
                        }
                    }
                    RecordedOp::Copy {
                        source,
                        destination,
                    } => {
                        let (source_backend, destination_backend) = if source == destination {
                            // Source identity returns before either backend check.
                            (ptr::null_mut(), ptr::null_mut())
                        } else {
                            (&mut backend as *mut _, &mut second_backend as *mut _)
                        };
                        ggml_backend_tensor_copy_async(
                            source_backend,
                            destination_backend,
                            tensor_base.wrapping_add(source),
                            tensor_base.wrapping_add(destination),
                        );
                    }
                }
            }
        });
        for (owner, expected) in buffers.iter().zip(step.buffers) {
            // SAFETY: no callback or background worker can mutate these bytes.
            assert_eq!(
                unsafe { owner.owner.snapshot() }.unwrap(),
                hex(expected),
                "{}",
                fixture.name
            );
        }
        for ((host, expected), source) in hosts.iter().zip(step.hosts).zip(fixture.hosts) {
            host.check(expected, source);
        }
        assert_eq!(
            tensors.iter().map(descriptor_fields).collect::<Vec<_>>(),
            descriptors_before
        );
    }
}

macro_rules! original_case {
    ($name:ident, $index:expr) => {
        #[test]
        fn $name() {
            run_recorded($index, false, false);
        }
    };
}

original_case!(original_008_set_2d_strided_owned, 0);
original_case!(original_009_get_2d_strided_owned, 1);
original_case!(original_010_set_2d_strided_mapped, 2);
original_case!(original_011_get_2d_strided_mapped, 3);
original_case!(original_012_set_2d_view, 4);
original_case!(original_014_get_2d_view, 5);
original_case!(original_024_copy_owned_mapped_strided, 6);
original_case!(original_025_copy_views, 7);
original_case!(original_026_copy_self_unallocated, 8);
original_case!(original_027_copy_zero_buffer_only, 9);
original_case!(original_031_copy_raw_q4_0, 10);
original_case!(original_032_copy_raw_q8_0, 11);
original_case!(original_033_copy_raw_f16, 12);
original_case!(original_034_copy_raw_bf16, 13);
original_case!(original_042_set_third_row_preserves_prefix, 14);
original_case!(original_044_get_third_row_preserves_prefix, 15);

#[test]
fn scalar_set_reuses_saved_owned_mapped_view_and_failure_observations() {
    for index in [0, 2, 4, 14] {
        run_recorded(index, true, false);
    }
}

#[test]
fn scalar_get_reuses_saved_owned_mapped_view_and_failure_observations() {
    for index in [1, 3, 5, 15] {
        run_recorded(index, true, false);
    }
}

#[test]
fn view_rows_select_parent_buffer_even_if_local_handle_is_unset() {
    for index in [4, 5] {
        run_recorded(index, false, true);
        run_recorded(index, true, true);
    }
}

fn allocated_tensor() -> (Arc<CpuBuffer>, GgmlTensor) {
    let fixture = &recorded::CASES[0];
    let bytes = hex(fixture.buffers[0].bytes);
    let owner = CpuBuffer::from_bytes(&bytes, bytes.len()).unwrap();
    let source = &fixture.tensors[0];
    let mut tensor = GgmlTensor {
        type_: source.dtype,
        ne: source.ne,
        nb: source.nb,
        ..GgmlTensor::default()
    };
    CpuBuffer::bind_tensor(&owner, &mut tensor, source.data.unwrap().1).unwrap();
    (owner, tensor)
}

#[test]
fn zero_copy_rows_validate_backend_and_data_without_selecting_buffer_or_bounds() {
    let (_owner, mut tensor) = allocated_tensor();
    let mut backend = GgmlBackend { threads: 2 };
    tensor.buffer = ptr::null_mut();
    for set in [false, true] {
        let rows = || CpuTransferRows {
            offset: usize::MAX,
            bytes: usize::MAX,
            copies: 0,
            tensor_stride: usize::MAX,
            data_stride: usize::MAX,
        };
        // SAFETY: zero copies never dereference host bytes or a selected buffer.
        call(false, || unsafe {
            invoke_rows(set, &mut backend, &mut tensor, ptr::null_mut(), rows())
        });
        call(true, || unsafe {
            invoke_rows(set, ptr::null_mut(), &mut tensor, ptr::null_mut(), rows())
        });
        let data = tensor.data;
        tensor.data = ptr::null_mut();
        call(true, || unsafe {
            invoke_rows(set, &mut backend, &mut tensor, ptr::null_mut(), rows())
        });
        tensor.data = data;
        call(true, || unsafe {
            invoke_rows(set, &mut backend, ptr::null_mut(), ptr::null_mut(), rows())
        });
    }
}

#[test]
fn zero_byte_scalar_checks_bounds_allocation_and_selected_buffer() {
    let (owner, mut tensor) = allocated_tensor();
    let mut backend = GgmlBackend { threads: 2 };
    let span = tensor_nbytes(&tensor).unwrap();
    let original = unsafe { owner.snapshot() }.unwrap();
    for set in [false, true] {
        let scalar = |backend, tensor, offset| unsafe {
            if set {
                ggml_backend_tensor_set_async(backend, tensor, ptr::null(), offset, 0);
            } else {
                ggml_backend_tensor_get_async(backend, tensor, ptr::null_mut(), offset, 0);
            }
        };
        call(false, || scalar(&mut backend, &mut tensor, span));
        call(true, || scalar(&mut backend, &mut tensor, span + 1));
        call(true, || scalar(ptr::null_mut(), &mut tensor, 0));
        let data = tensor.data;
        tensor.data = ptr::null_mut();
        call(true, || scalar(&mut backend, &mut tensor, 0));
        tensor.data = data;
        let buffer = tensor.buffer;
        tensor.buffer = ptr::null_mut();
        call(true, || scalar(&mut backend, &mut tensor, 0));
        tensor.buffer = buffer;
    }
    assert_eq!(unsafe { owner.snapshot() }.unwrap(), original);
}

#[test]
fn zero_byte_rows_check_later_offsets_instead_of_returning_early() {
    let (owner, mut tensor) = allocated_tensor();
    let mut backend = GgmlBackend { threads: 2 };
    let span = tensor_nbytes(&tensor).unwrap();
    let original = unsafe { owner.snapshot() }.unwrap();
    for set in [false, true] {
        for (copies, expected_error) in [(2, false), (3, true)] {
            call(expected_error, || unsafe {
                invoke_rows(
                    set,
                    &mut backend,
                    &mut tensor,
                    ptr::null_mut(),
                    CpuTransferRows {
                        offset: 0,
                        bytes: 0,
                        copies,
                        tensor_stride: span,
                        data_stride: 0,
                    },
                )
            });
        }
    }
    assert_eq!(unsafe { owner.snapshot() }.unwrap(), original);
}

#[test]
fn copy_validates_layout_and_both_backends_before_any_payload_write() {
    let (source_owner, source) = allocated_tensor();
    let (destination_owner, mut destination) = allocated_tensor();
    let original = unsafe { destination_owner.snapshot() }.unwrap();
    let mut backend = GgmlBackend { threads: 2 };
    destination.ne[0] -= 1;
    call(true, || unsafe {
        ggml_backend_tensor_copy_async(ptr::null_mut(), ptr::null_mut(), &source, &mut destination)
    });
    assert!(error().contains("different layouts"));
    destination.ne = source.ne;
    call(true, || unsafe {
        ggml_backend_tensor_copy_async(ptr::null_mut(), &mut backend, &source, &mut destination)
    });
    call(true, || unsafe {
        ggml_backend_tensor_copy_async(&mut backend, ptr::null_mut(), &source, &mut destination)
    });
    assert_eq!(unsafe { destination_owner.snapshot() }.unwrap(), original);
    assert_eq!(unsafe { source_owner.snapshot() }.unwrap(), original);
}

#[test]
fn overflowing_scalar_and_row_requests_leave_retained_bytes_unchanged() {
    let (owner, mut tensor) = allocated_tensor();
    let mut backend = GgmlBackend { threads: 2 };
    let original = unsafe { owner.snapshot() }.unwrap();
    call(true, || unsafe {
        ggml_backend_tensor_set_async(&mut backend, &mut tensor, ptr::null(), usize::MAX, 1)
    });
    call(true, || unsafe {
        ggml_backend_tensor_get_async(&mut backend, &tensor, ptr::null_mut(), usize::MAX, 1)
    });
    for set in [false, true] {
        call(true, || unsafe {
            invoke_rows(
                set,
                &mut backend,
                &mut tensor,
                ptr::null_mut(),
                CpuTransferRows {
                    offset: 0,
                    bytes: 0,
                    copies: 3,
                    tensor_stride: 0,
                    data_stride: usize::MAX,
                },
            )
        });
    }
    assert_eq!(unsafe { owner.snapshot() }.unwrap(), original);
}

#[test]
fn excessive_row_counts_are_checked_before_any_transfer() {
    let (owner, mut tensor) = allocated_tensor();
    let mut backend = GgmlBackend { threads: 2 };
    let original = unsafe { owner.snapshot() }.unwrap();
    for set in [false, true] {
        call(true, || unsafe {
            invoke_rows(
                set,
                &mut backend,
                &mut tensor,
                ptr::null_mut(),
                CpuTransferRows {
                    offset: 0,
                    bytes: 0,
                    copies: crate::MAX_FOREIGN_ELEMENTS + 1,
                    tensor_stride: 0,
                    data_stride: 0,
                },
            )
        });
    }
    assert_eq!(unsafe { owner.snapshot() }.unwrap(), original);
}
