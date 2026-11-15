//! Replay captured by an independent C++ caller compiled against frozen gguf.h.
use super::*;
use llama_behavior::json::{self, Value};
use std::collections::BTreeMap;

const REQUESTS: &str = include_str!("../../../fixtures/ffi/gguf-metadata/requests.tsv");
const REFERENCE: &str = include_str!("../../../fixtures/ffi/gguf-metadata/reference.json");

pub(super) fn field<'a>(value: &'a Value, name: &str) -> &'a Value {
    value.get(name).unwrap()
}
pub(super) fn array(value: &Value) -> &[Value] {
    value.as_array().unwrap()
}
pub(super) fn number(value: &Value, name: &str) -> i64 {
    field(value, name).as_i64().unwrap()
}
pub(super) fn string<'a>(value: &'a Value, name: &str) -> &'a str {
    field(value, name).as_str().unwrap()
}
pub(super) fn unhex(value: &str) -> Vec<u8> {
    if value == "-" {
        return Vec::new();
    }
    assert!(value.len().is_multiple_of(2));
    value
        .as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| {
            let digit = |byte: u8| match byte {
                b'0'..=b'9' => byte - b'0',
                b'a'..=b'f' => byte - b'a' + 10,
                _ => panic!("non-hex fixture"),
            };
            digit(pair[0]) * 16 + digit(pair[1])
        })
        .collect()
}
pub(super) fn cbytes(value: &str) -> Vec<u8> {
    let mut bytes = unhex(value);
    bytes.push(0);
    bytes
}
pub(super) fn clean() {
    unsafe { llama_rust_clear_error() };
}
pub(super) fn error() -> String {
    unsafe { CStr::from_ptr(llama_rust_last_error()) }
        .to_string_lossy()
        .into_owned()
}
pub(super) fn okay() {
    assert!(error().is_empty(), "{}", error());
}
struct Owner(*mut GgufContext);
impl Owner {
    fn new() -> Self {
        let ctx = unsafe { gguf_init_empty() };
        assert!(!ctx.is_null());
        Self(ctx)
    }
}
impl Drop for Owner {
    fn drop(&mut self) {
        unsafe { gguf_free(self.0) };
    }
}

pub(super) unsafe fn set(ctx: *mut GgufContext, key: *const c_char, kind: i32, bytes: &[u8]) {
    macro_rules! scalar {
        ($function:ident, $ty:ty) => {
            unsafe { $function(ctx, key, <$ty>::from_ne_bytes(bytes.try_into().unwrap())) }
        };
    }
    match kind {
        0 => scalar!(gguf_set_val_u8, u8),
        1 => scalar!(gguf_set_val_i8, i8),
        2 => scalar!(gguf_set_val_u16, u16),
        3 => scalar!(gguf_set_val_i16, i16),
        4 => scalar!(gguf_set_val_u32, u32),
        5 => scalar!(gguf_set_val_i32, i32),
        6 => scalar!(gguf_set_val_f32, f32),
        7 => scalar!(gguf_set_val_bool, u8),
        8 => {
            let mut value = bytes.to_vec();
            value.push(0);
            unsafe { gguf_set_val_str(ctx, key, value.as_ptr().cast()) };
            value.fill(0xee);
        }
        10 => scalar!(gguf_set_val_u64, u64),
        11 => scalar!(gguf_set_val_i64, i64),
        12 => scalar!(gguf_set_val_f64, f64),
        _ => panic!("fixture scalar type"),
    }
}
unsafe fn scalar_bytes(ctx: *const GgufContext, id: i64, kind: i32) -> Vec<u8> {
    macro_rules! scalar {
        ($function:ident) => {
            unsafe { $function(ctx, id) }.to_ne_bytes().to_vec()
        };
    }
    match kind {
        0 => scalar!(gguf_get_val_u8),
        1 => scalar!(gguf_get_val_i8),
        2 => scalar!(gguf_get_val_u16),
        3 => scalar!(gguf_get_val_i16),
        4 => scalar!(gguf_get_val_u32),
        5 => scalar!(gguf_get_val_i32),
        6 => scalar!(gguf_get_val_f32),
        7 => vec![u8::from(unsafe { gguf_get_val_bool(ctx, id) })],
        8 => unsafe { CStr::from_ptr(gguf_get_val_str(ctx, id)) }
            .to_bytes()
            .to_vec(),
        10 => scalar!(gguf_get_val_u64),
        11 => scalar!(gguf_get_val_i64),
        12 => scalar!(gguf_get_val_f64),
        _ => panic!("fixture scalar type"),
    }
}
unsafe fn bytes_at<'a>(pointer: *const c_void, length: usize) -> &'a [u8] {
    if length == 0 {
        &[]
    } else {
        assert!(!pointer.is_null());
        unsafe { slice::from_raw_parts(pointer.cast::<u8>(), length) }
    }
}
unsafe fn metadata(ctx: *const GgufContext) -> Vec<u8> {
    let size = unsafe { gguf_get_meta_size(ctx) };
    let mut bytes = vec![0xa5; size + 16];
    unsafe { gguf_get_meta_data(ctx, bytes.as_mut_ptr().add(7).cast()) };
    okay();
    assert_eq!(&bytes[..7], &[0xa5; 7]);
    assert_eq!(&bytes[7 + size..], &[0xa5; 9]);
    bytes[7..7 + size].to_vec()
}
pub(super) unsafe fn compare_snapshot(ctx: *const GgufContext, label: &str, expected: &Value) {
    assert_eq!(string(expected, "label"), label);
    assert_eq!(
        unsafe { gguf_get_version(ctx) } as i64,
        number(expected, "version")
    );
    assert_eq!(
        unsafe { gguf_get_alignment(ctx) } as i64,
        number(expected, "alignment")
    );
    assert_eq!(
        unsafe { gguf_get_data_offset(ctx) } as i64,
        number(expected, "data_offset")
    );
    assert_eq!(unsafe { gguf_get_n_kv(ctx) }, number(expected, "n_kv"));
    for (id, row) in array(field(expected, "entries")).iter().enumerate() {
        let id = id as i64;
        let key = unsafe { gguf_get_key(ctx, id) };
        assert_eq!(
            unsafe { CStr::from_ptr(key) }.to_bytes(),
            unhex(string(row, "key"))
        );
        assert_eq!(unsafe { gguf_find_key(ctx, key) }, number(row, "find"));
        let kind = unsafe { gguf_get_kv_type(ctx, id) };
        assert_eq!(kind as i64, number(row, "kind"));
        let element = if kind == 9 {
            unsafe { gguf_get_arr_type(ctx, id) }
        } else {
            kind
        };
        assert_eq!(element as i64, number(row, "element"));
        let count = unsafe { gguf_get_arr_n(ctx, id) };
        assert_eq!(count as i64, number(row, "n"));
        if element == 8 {
            for (index, value) in array(field(row, "strings")).iter().enumerate() {
                let actual = unsafe { gguf_get_arr_str(ctx, id, index) };
                assert_eq!(
                    unsafe { CStr::from_ptr(actual) }.to_bytes(),
                    unhex(value.as_str().unwrap())
                );
            }
        } else {
            let raw = unhex(string(row, "raw"));
            let pointer = unsafe { gguf_get_arr_data(ctx, id) };
            assert_eq!(pointer.is_null(), field(row, "null").as_bool().unwrap());
            assert_eq!(
                (pointer as usize).is_multiple_of(8),
                field(row, "aligned8").as_bool().unwrap()
            );
            assert_eq!(unsafe { bytes_at(pointer, raw.len()) }, raw);
            if count == 1 {
                let actual = unsafe { gguf_get_val_data(ctx, id) };
                assert_eq!(
                    unsafe { bytes_at(actual, raw.len()) },
                    unhex(string(row, "val_raw"))
                );
            }
        }
        if count == 1 {
            assert_eq!(
                unsafe { scalar_bytes(ctx, id, element) },
                unhex(string(row, "scalar"))
            );
        }
    }
    let bytes = unsafe { metadata(ctx) };
    assert_eq!(bytes.len() as i64, number(expected, "meta_size"));
    assert_eq!(bytes, unhex(string(expected, "meta")), "snapshot {label}");
    assert!(field(expected, "guard").as_bool().unwrap());
}

#[test]
#[cfg(all(target_pointer_width = "64", target_endian = "little"))]
fn frozen_c_metadata_requests_and_complete_bytes() {
    clean();
    let fixture = json::parse(REFERENCE).unwrap();
    for (index, expected) in array(field(&fixture, "types")).iter().enumerate() {
        let actual = unsafe { gguf_type_name(index as i32 - 1) };
        match expected.as_str() {
            Some(expected) => assert_eq!(
                unsafe { CStr::from_ptr(actual) }.to_bytes(),
                expected.as_bytes()
            ),
            None => assert!(actual.is_null()),
        }
    }
    let mut contexts = BTreeMap::<usize, Owner>::new();
    let expected = array(field(&fixture, "records"));
    let mut index = 0;
    let mut requests = 0;
    for line in REQUESTS
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
    {
        requests += 1;
        let values: Vec<_> = line.split('\t').collect();
        let id: usize = values[1].parse().unwrap();
        if values[0] == "new" {
            assert!(contexts.insert(id, Owner::new()).is_none());
        } else if values[0] == "free_null" {
            unsafe { gguf_free(ptr::null_mut()) };
        } else if values[0] == "free" {
            assert!(contexts.remove(&id).is_some());
        } else {
            let ctx = contexts[&id].0;
            if values[0] == "dump" {
                unsafe { compare_snapshot(ctx, values[2], &expected[index]) };
                index += 1;
            } else if values[0] == "copy" {
                let source: usize = values[2].parse().unwrap();
                unsafe { gguf_set_kv(ctx, contexts[&source].0) };
            } else {
                let mut key = cbytes(values[2]);
                match values[0] {
                    "set" => {
                        let mut value = unhex(values[4]);
                        unsafe {
                            set(ctx, key.as_ptr().cast(), values[3].parse().unwrap(), &value)
                        };
                        value.fill(0xee);
                    }
                    "array" => {
                        let mut bytes = unhex(values[5]);
                        let pointer = if bytes.is_empty() {
                            ptr::null()
                        } else {
                            bytes.as_ptr().cast()
                        };
                        unsafe {
                            gguf_set_arr_data(
                                ctx,
                                key.as_ptr().cast(),
                                values[3].parse().unwrap(),
                                pointer,
                                values[4].parse().unwrap(),
                            )
                        };
                        bytes.fill(0xee);
                    }
                    "strings" => {
                        let count: usize = values[3].parse().unwrap();
                        let mut strings: Vec<_> = if count == 0 {
                            Vec::new()
                        } else {
                            values[4].split(',').map(cbytes).collect()
                        };
                        let pointers: Vec<_> = strings
                            .iter()
                            .map(|value| value.as_ptr().cast::<c_char>())
                            .collect();
                        let pointer = if pointers.is_empty() {
                            ptr::null()
                        } else {
                            pointers.as_ptr()
                        };
                        unsafe { gguf_set_arr_str(ctx, key.as_ptr().cast(), pointer, count) };
                        for value in &mut strings {
                            value.fill(0xee);
                        }
                    }
                    "find" | "remove" => {
                        let row = &expected[index];
                        assert_eq!(string(row, "operation"), values[0]);
                        assert_eq!(number(row, "context"), id as i64);
                        assert_eq!(
                            unsafe { CStr::from_ptr(key.as_ptr().cast()) }.to_bytes(),
                            unhex(string(row, "key"))
                        );
                        let actual = unsafe {
                            if values[0] == "find" {
                                gguf_find_key(ctx, key.as_ptr().cast())
                            } else {
                                gguf_remove_key(ctx, key.as_ptr().cast())
                            }
                        };
                        assert_eq!(actual, number(row, "result"));
                        index += 1;
                    }
                    _ => panic!("unknown fixture request"),
                }
                key.fill(0xee);
            }
        }
        okay();
    }
    assert!(contexts.is_empty());
    assert_eq!(index, expected.len());
    assert_eq!(requests, number(&fixture, "requests"));
    assert_eq!(number(&fixture, "helpers"), 45);
}

#[test]
fn checked_errors_and_oversized_arrays_do_not_mutate_context() {
    clean();
    let context = Owner::new();
    unsafe { gguf_set_val_u32(context.0, c"kept".as_ptr(), 1234) };
    let original = unsafe { metadata(context.0) };
    let excessive = llama_gguf::Limits::default().max_array_values + 1;
    unsafe { gguf_set_arr_data(context.0, c"kept".as_ptr(), 12, ptr::null(), excessive) };
    assert!(error().contains("limit"));
    clean();
    unsafe { gguf_set_arr_str(context.0, c"kept".as_ptr(), ptr::null(), excessive) };
    assert!(error().contains("limit"));
    clean();
    unsafe { gguf_set_val_bool(context.0, c"kept".as_ptr(), 2) };
    assert!(error().contains("C bool"));
    clean();
    unsafe { gguf_set_val_u32(context.0, c"general.alignment".as_ptr(), 3) };
    assert!(error().contains("power-of-two"));
    clean();
    unsafe { gguf_set_kv(context.0, context.0) };
    assert!(error().contains("distinct"));
    clean();
    assert!(unsafe { gguf_get_key(context.0, -1) }.is_null());
    assert!(error().contains("negative"));
    clean();
    assert_eq!(unsafe { gguf_get_val_i32(context.0, 0) }, 0);
    assert!(error().contains("mismatch"));
    clean();
    assert_eq!(unsafe { metadata(context.0) }, original);
}

#[test]
fn unaligned_numeric_input_is_copied_to_owned_aligned_storage() {
    clean();
    let context = Owner::new();
    let value = 0x0123456789abcdef_u64;
    let mut input = vec![0xaa];
    input.extend_from_slice(&value.to_ne_bytes());
    unsafe {
        gguf_set_arr_data(
            context.0,
            c"unaligned".as_ptr(),
            10,
            input.as_ptr().add(1).cast(),
            1,
        )
    };
    okay();
    input.fill(0xee);
    let pointer = unsafe { gguf_get_arr_data(context.0, 0) };
    assert!((pointer as usize).is_multiple_of(8));
    assert_eq!(unsafe { pointer.cast::<u64>().read() }, value);
    assert_eq!(unsafe { gguf_get_val_u64(context.0, 0) }, value);
    okay();
}
