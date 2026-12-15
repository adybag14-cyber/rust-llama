//! Complete original-only buffer/header observations from a frozen-header C++ caller.
use super::reference_tests::{
    array, cbytes, clean, compare_snapshot, error, field, number, okay, set, string, unhex,
};
use super::*;
use llama_behavior::json::{self, Value};
use std::collections::BTreeMap;

const REQUESTS: &str = include_str!("../../../fixtures/ffi/gguf-buffer/requests.tsv");
const REFERENCE: &str = include_str!("../../../fixtures/ffi/gguf-buffer/reference.json");

struct Owner(*mut GgufContext);
impl Drop for Owner {
    fn drop(&mut self) {
        unsafe { gguf_free(self.0) };
    }
}
pub(super) unsafe fn snapshot(ctx: *const GgufContext, label: &str, expected: &Value) {
    unsafe { compare_snapshot(ctx, label, expected) };
    assert_eq!(
        unsafe { gguf_get_n_tensors(ctx) },
        number(expected, "n_tensors")
    );
    for (id, row) in array(field(expected, "tensors")).iter().enumerate() {
        let id = id as i64;
        let name = unsafe { gguf_get_tensor_name(ctx, id) };
        assert_eq!(
            unsafe { CStr::from_ptr(name) }.to_bytes(),
            unhex(string(row, "name"))
        );
        assert_eq!(unsafe { gguf_find_tensor(ctx, name) }, number(row, "find"));
        assert_eq!(
            unsafe { gguf_get_tensor_type(ctx, id) } as i64,
            number(row, "type")
        );
        assert_eq!(
            unsafe { gguf_get_tensor_offset(ctx, id) } as u64,
            field(row, "offset").as_u64().unwrap()
        );
        assert_eq!(
            unsafe { gguf_get_tensor_size(ctx, id) } as u64,
            field(row, "size").as_u64().unwrap()
        );
        let ne = unsafe { gguf_get_tensor_ne(ctx, id) };
        assert!(!ne.is_null());
        assert_eq!(
            (ne as usize).is_multiple_of(8),
            field(row, "aligned8").as_bool().unwrap()
        );
        let actual = unsafe { slice::from_raw_parts(ne, 4) };
        let expected: Vec<_> = array(field(row, "ne"))
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect();
        assert_eq!(actual, expected);
    }
    assert_eq!(
        unsafe { gguf_find_tensor(ctx, c"__missing_tensor__".as_ptr()) },
        number(expected, "missing_tensor")
    );
    okay();
}

#[test]
#[cfg(all(target_pointer_width = "64", target_endian = "little"))]
fn frozen_c_buffer_requests_and_complete_header_bytes() {
    clean();
    let fixture = json::parse(REFERENCE).unwrap();
    let layout = field(&fixture, "init_params_layout");
    assert_eq!(size_of::<GgufInitParams>() as i64, number(layout, "size"));
    assert_eq!(
        align_of::<GgufInitParams>() as i64,
        number(layout, "alignment")
    );
    assert_eq!(
        std::mem::offset_of!(GgufInitParams, no_alloc) as i64,
        number(layout, "no_alloc")
    );
    assert_eq!(
        std::mem::offset_of!(GgufInitParams, ctx) as i64,
        number(layout, "ctx")
    );
    assert_eq!(number(&fixture, "max_dims"), 4);
    assert_eq!(number(&fixture, "type_count"), 44);
    let expected = array(field(&fixture, "records"));
    let mut observations = 0;
    let mut requests = 0;
    let mut contexts = BTreeMap::<usize, Owner>::new();
    for line in REQUESTS
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
    {
        requests += 1;
        let v: Vec<_> = line.split('\t').collect();
        let id: usize = v[1].parse().unwrap();
        if matches!(v[0], "load" | "probe") {
            let no_alloc: u8 = v[2].parse().unwrap();
            let mut bytes = unhex(v[3]);
            let padded: usize = v.get(4).map_or(0, |value| value.parse().unwrap());
            if padded != 0 {
                assert!(padded >= bytes.len() && padded <= 64 * 1024 * 1024);
                bytes.resize(padded, 0);
            }
            let prefix: usize = v.get(5).map_or(0, |value| value.parse().unwrap());
            assert!(prefix <= 1);
            if prefix == 1 {
                bytes.insert(0, 0xab);
            }
            let data = if bytes.is_empty() {
                ptr::null()
            } else {
                unsafe { bytes.as_ptr().add(prefix) }.cast()
            };
            let ctx = unsafe {
                gguf_init_from_buffer(
                    data,
                    bytes.len() - prefix,
                    GgufInitParams {
                        no_alloc,
                        ctx: ptr::null_mut(),
                    },
                )
            };
            // No input lifetime may escape the constructor.
            bytes.fill(0xee);
            let record = &expected[observations];
            observations += 1;
            assert_eq!(string(record, "operation"), v[0]);
            assert_eq!(number(record, "context"), id as i64);
            assert_eq!(field(record, "no_alloc").as_bool().unwrap(), no_alloc == 1);
            assert!(!field(record, "allocated_context").as_bool().unwrap());
            assert_eq!(
                !ctx.is_null(),
                field(record, "accepted").as_bool().unwrap(),
                "buffer request {id}: {}",
                error()
            );
            if ctx.is_null() {
                assert!(!error().is_empty());
                clean();
            } else {
                okay();
                let owner = Owner(ctx);
                unsafe { snapshot(ctx, &format!("loaded-{id}"), &expected[observations]) };
                observations += 1;
                if v[0] == "load" {
                    assert!(contexts.insert(id, owner).is_none());
                }
            }
        } else if v[0] == "new" {
            let ctx = unsafe { gguf_init_empty() };
            assert!(!ctx.is_null());
            assert!(contexts.insert(id, Owner(ctx)).is_none());
        } else if v[0] == "free" {
            assert!(contexts.remove(&id).is_some());
        } else {
            let ctx = contexts[&id].0;
            match v[0] {
                "dump" => {
                    unsafe { snapshot(ctx, v[2], &expected[observations]) };
                    observations += 1;
                }
                "copy" => {
                    let source: usize = v[2].parse().unwrap();
                    unsafe { gguf_set_kv(ctx, contexts[&source].0) };
                }
                "set" => {
                    let mut key = cbytes(v[2]);
                    let mut value = unhex(v[4]);
                    unsafe { set(ctx, key.as_ptr().cast(), v[3].parse().unwrap(), &value) };
                    key.fill(0xee);
                    value.fill(0xee);
                }
                "remove" => {
                    let key = cbytes(v[2]);
                    let record = &expected[observations];
                    observations += 1;
                    assert_eq!(string(record, "operation"), "remove");
                    assert_eq!(number(record, "context"), id as i64);
                    assert_eq!(unhex(string(record, "key")), &key[..key.len() - 1]);
                    assert_eq!(
                        unsafe { gguf_remove_key(ctx, key.as_ptr().cast()) },
                        number(record, "result")
                    );
                }
                _ => panic!("unknown buffer corpus operation"),
            }
        }
        okay();
    }
    assert!(contexts.is_empty());
    assert_eq!(observations, expected.len());
    assert_eq!(requests, number(&fixture, "requests"));
    assert_eq!(number(&fixture, "helpers"), 53);
}

#[test]
fn allocation_requests_and_invalid_foreign_ranges_are_checked() {
    clean();
    for no_alloc in [0, 1] {
        let sentinel = ptr::dangling_mut::<u64>().cast::<c_void>();
        let mut output = sentinel;
        let ctx = unsafe {
            gguf_init_from_buffer(
                ptr::null(),
                0,
                GgufInitParams {
                    no_alloc,
                    ctx: &mut output,
                },
            )
        };
        assert!(ctx.is_null());
        assert_eq!(output, sentinel);
        assert!(error().contains("params.ctx must be null"));
        clean();
    }
    let invalid_flag = unsafe {
        gguf_init_from_buffer(
            ptr::null(),
            0,
            GgufInitParams {
                no_alloc: 2,
                ctx: ptr::null_mut(),
            },
        )
    };
    assert!(invalid_flag.is_null());
    assert!(error().contains("C bool"));
    clean();
    let null = unsafe {
        gguf_init_from_buffer(
            ptr::null(),
            1,
            GgufInitParams {
                no_alloc: 1,
                ctx: ptr::null_mut(),
            },
        )
    };
    assert!(null.is_null());
    assert!(error().contains("non-null"));
    clean();
    let too_large = unsafe {
        gguf_init_from_buffer(
            ptr::dangling::<u8>().cast(),
            usize::MAX,
            GgufInitParams {
                no_alloc: 0,
                ctx: ptr::null_mut(),
            },
        )
    };
    assert!(too_large.is_null());
    assert!(error().contains("addressable"));
    clean();
    let owner = Owner(unsafe { gguf_init_empty() });
    assert_eq!(unsafe { gguf_get_n_tensors(owner.0) }, 0);
    assert_eq!(unsafe { gguf_find_tensor(owner.0, c"absent".as_ptr()) }, -1);
    okay();
    for id in [-1, 0, i64::MAX] {
        assert!(unsafe { gguf_get_tensor_name(owner.0, id) }.is_null());
        assert!(!error().is_empty());
        clean();
        assert!(unsafe { gguf_get_tensor_ne(owner.0, id) }.is_null());
        assert!(!error().is_empty());
        clean();
        assert_eq!(unsafe { gguf_get_tensor_type(owner.0, id) }, 44);
        assert!(!error().is_empty());
        clean();
        assert_eq!(unsafe { gguf_get_tensor_offset(owner.0, id) }, 0);
        assert!(!error().is_empty());
        clean();
        assert_eq!(unsafe { gguf_get_tensor_size(owner.0, id) }, 0);
        assert!(!error().is_empty());
        clean();
    }
}

#[test]
fn failed_loaded_copy_preserves_wire_values_and_tensor_layout() {
    // Select the independently supplied loaded destination, not generated data.
    let fields: Vec<_> = REQUESTS
        .lines()
        .find(|line| line.starts_with("load\t"))
        .unwrap()
        .split('\t')
        .collect();
    let bytes = unhex(fields[3]);
    let keys = u64::from_le_bytes(bytes[16..24].try_into().unwrap()) as usize;
    let limits = llama_gguf::Limits {
        max_metadata_entries: keys,
        ..llama_gguf::Limits::default()
    };
    let mut loaded = MetadataContext::from_buffer_with_limits(&bytes, limits).unwrap();
    let before = loaded.metadata_bytes().unwrap();
    let properties = (
        loaded.version(),
        loaded.alignment(),
        loaded.data_offset(),
        loaded.tensors().len(),
    );
    let mut source = MetadataContext::new();
    source
        .set(b"new-key-exceeding-limit", RawValue::U8(3))
        .unwrap();
    assert!(loaded.copy_from(&source).is_err());
    assert_eq!(loaded.metadata_bytes().unwrap(), before);
    assert_eq!(
        (
            loaded.version(),
            loaded.alignment(),
            loaded.data_offset(),
            loaded.tensors().len()
        ),
        properties
    );
    // Loading a nonempty wire key with an empty C prefix is valid; using it
    // through the native setter/copy boundary asserts in the original library.
    // Keep the checked Rust rejection transactional, including existing values.
    let cases = json::parse(include_str!("../../../fixtures/ffi/gguf-buffer/cases.json")).unwrap();
    let raw_case = array(field(&cases, "cases"))
        .iter()
        .find(|case| string(case, "label") == "prefix-empty-key")
        .unwrap();
    let id = number(raw_case, "id").to_string();
    let raw_fields: Vec<_> = REQUESTS
        .lines()
        .filter(|line| line.starts_with("probe\t"))
        .map(|line| line.split('\t').collect::<Vec<_>>())
        .find(|fields| fields[1] == id)
        .unwrap();
    let raw_source = MetadataContext::from_buffer(&unhex(raw_fields[3])).unwrap();
    assert!(raw_source.find(b"").is_some());
    assert!(loaded.copy_from(&raw_source).is_err());
    assert_eq!(loaded.metadata_bytes().unwrap(), before);
    assert!(loaded.set(b"\0discard", RawValue::U8(1)).is_err());
    assert_eq!(loaded.metadata_bytes().unwrap(), before);
    let copy_case =
        include_str!("../../../fixtures/ffi/gguf-buffer/abort-nul-prefix-string-copy.tsv");
    let late_fields: Vec<_> = copy_case
        .lines()
        .find(|line| line.starts_with("load\t"))
        .unwrap()
        .split('\t')
        .collect();
    let late_source = MetadataContext::from_buffer(&unhex(late_fields[3])).unwrap();
    assert_eq!(late_source.entries().len(), 2);
    // The first incoming entry replaces an existing key; the second has an
    // empty C prefix. Neither replacement nor any layout change may escape.
    assert!(
        loaded
            .copy_from(&late_source)
            .unwrap_err()
            .to_string()
            .contains("must not be empty")
    );
    assert_eq!(loaded.metadata_bytes().unwrap(), before);
    assert_eq!(
        (
            loaded.version(),
            loaded.alignment(),
            loaded.data_offset(),
            loaded.tensors().len()
        ),
        properties
    );
    let no_tensors = llama_gguf::Limits {
        max_tensors: 0,
        ..llama_gguf::Limits::default()
    };
    assert!(MetadataContext::from_buffer_with_limits(&bytes, no_tensors).is_err());
}
