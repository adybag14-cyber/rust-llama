//! Original C callback traces and complete owned-header observations.
use super::buffer_reference_tests::snapshot;
use super::reference_tests::{array, clean, error, field, number, okay, string, unhex};
use super::*;
use llama_behavior::json::{self, Value};
use std::cell::Cell;
use std::collections::BTreeMap;

const REQUESTS: &str = include_str!("../../../fixtures/ffi/gguf-io/requests.tsv");
const MSVC: &str = include_str!("../../../fixtures/ffi/gguf-io/reference-msvc.json");
const GNU: &str = include_str!("../../../fixtures/ffi/gguf-io/reference-gnu.json");
const INVALID_REQUESTS: &str = include_str!("../../../fixtures/ffi/gguf-io/invalid-callback.tsv");
const INVALID_REFERENCE: &str = include_str!("../../../fixtures/ffi/gguf-io/invalid-callback.json");
const UNSUPPORTED_WRITER: &str =
    include_str!("../../../fixtures/ffi/gguf-io/unsupported-write_filename.tsv");

struct Owner(*mut GgufContext);
impl Drop for Owner {
    fn drop(&mut self) {
        unsafe { gguf_free(self.0) };
    }
}

struct CallbackState {
    bytes: Vec<u8>,
    calls: Vec<[u64; 3]>,
    short_call: i64,
    short_cap: usize,
    over_return: bool,
    failed: bool,
}
thread_local! {
    static NULL_USERDATA: Cell<*mut CallbackState> = const { Cell::new(ptr::null_mut()) };
}
struct NullUserdata;
impl Drop for NullUserdata {
    fn drop(&mut self) {
        NULL_USERDATA.set(ptr::null_mut());
    }
}

unsafe extern "C" fn callback(
    userdata: *mut c_void,
    output: *mut c_void,
    offset: u64,
    length: usize,
) -> usize {
    let pointer = if userdata.is_null() {
        NULL_USERDATA.get()
    } else {
        userdata.cast()
    };
    if pointer.is_null() {
        return 0;
    }
    let state = unsafe { &mut *pointer };
    if state.failed
        || output.is_null()
        || length == 0
        || length > 4 * 1024 * 1024
        || state.calls.len() >= 100_000
        || state.calls.try_reserve(1).is_err()
    {
        state.failed = true;
        return 0;
    }
    let start = usize::try_from(offset).unwrap_or(usize::MAX);
    let mut count = length.min(state.bytes.len().saturating_sub(start));
    if state.calls.len() as i64 == state.short_call {
        count = count.min(state.short_cap);
    }
    let returned = if state.over_return { length + 1 } else { count };
    state.calls.push([offset, length as u64, returned as u64]);
    if count != 0 {
        // SAFETY: count is bounded by both the supplied output length and the
        // available fixture span. The test owns disjoint source/output storage.
        unsafe { ptr::copy_nonoverlapping(state.bytes.as_ptr().add(start), output.cast(), count) };
    }
    returned
}

fn rows(text: &str) -> impl Iterator<Item = Vec<&str>> {
    text.lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(|line| line.split('\t').collect())
}

fn replay_callback(row: &[&str], expected: &Value) -> usize {
    assert_eq!(row.len(), 11);
    assert_eq!(row[0], "callback");
    let id: i64 = row[1].parse().unwrap();
    let no_alloc: u8 = row[2].parse().unwrap();
    assert_eq!(number(expected, "id"), id);
    assert_eq!(string(expected, "operation"), "callback");
    assert_eq!(
        field(expected, "no_alloc").as_bool().unwrap(),
        no_alloc == 1
    );
    let mut state = CallbackState {
        bytes: unhex(row[3]),
        calls: Vec::new(),
        short_call: row[6].parse().unwrap(),
        short_cap: row[7].parse().unwrap(),
        over_return: row[10] == "1",
        failed: false,
    };
    assert!(NULL_USERDATA.get().is_null());
    NULL_USERDATA.set(&mut state);
    let guard = NullUserdata;
    let userdata = if row[8] == "1" {
        ptr::null_mut()
    } else {
        (&mut state as *mut CallbackState).cast()
    };
    let ctx = unsafe {
        gguf_init_from_callback(
            if row[9] == "1" { None } else { Some(callback) },
            userdata,
            row[4].parse().unwrap(),
            row[5].parse().unwrap(),
            GgufInitParams {
                no_alloc,
                ctx: ptr::null_mut(),
            },
        )
    };
    drop(guard);
    assert!(!state.failed, "callback fixture guard failed: {id}");
    let expected_calls: Vec<[u64; 3]> = array(field(expected, "trace"))
        .iter()
        .map(|value| {
            let values = array(value);
            assert_eq!(values.len(), 3);
            [
                values[0].as_u64().unwrap(),
                values[1].as_u64().unwrap(),
                values[2].as_u64().unwrap(),
            ]
        })
        .collect();
    assert_eq!(
        state.calls, expected_calls,
        "callback trace differs for {id}"
    );
    assert_eq!(
        !ctx.is_null(),
        field(expected, "accepted").as_bool().unwrap(),
        "callback {id}: {}",
        error()
    );
    // Constructor output must not borrow either the source bytes or userdata.
    state.bytes.fill(0xee);
    let calls = state.calls.len();
    drop(state);
    if ctx.is_null() {
        assert!(!error().is_empty(), "missing failure diagnostic: {id}");
        clean();
    } else {
        okay();
        let _owner = Owner(ctx);
        unsafe { snapshot(ctx, &format!("io-{id}"), field(expected, "snapshot")) };
    }
    okay();
    calls
}

#[test]
#[cfg(all(target_pointer_width = "64", target_endian = "little"))]
fn frozen_c_callback_traces_and_owned_headers() {
    clean();
    let msvc = json::parse(MSVC).unwrap();
    let gnu = json::parse(GNU).unwrap();
    for fixture in [&msvc, &gnu] {
        assert_eq!(number(fixture, "helpers"), 58);
        assert_eq!(number(fixture, "requests"), 1498);
        assert_eq!(
            number(fixture, "params_size"),
            size_of::<GgufInitParams>() as i64
        );
        assert_eq!(
            number(fixture, "params_alignment"),
            align_of::<GgufInitParams>() as i64
        );
    }
    let expected: BTreeMap<_, _> = array(field(&msvc, "records"))
        .iter()
        .map(|value| (number(value, "id"), value))
        .collect();
    let other: BTreeMap<_, _> = array(field(&gnu, "records"))
        .iter()
        .map(|value| (number(value, "id"), value))
        .collect();
    assert_eq!(expected.len(), 1498);
    assert_eq!(other.len(), 1498);
    assert_eq!(rows(REQUESTS).count(), 1498);
    let mut count = 0;
    let mut calls = 0;
    for row in rows(REQUESTS).filter(|row| row[0] == "callback") {
        let id = row[1].parse::<i64>().unwrap();
        assert_eq!(
            expected[&id], other[&id],
            "original callback profiles differ: {id}"
        );
        calls += replay_callback(&row, expected[&id]);
        count += 1;
    }
    assert_eq!(count, 896);
    assert_eq!(calls, 52_300);
    println!("GGUF callback original replay: {count} requests, {calls} exact source calls");
}

#[test]
#[cfg(all(target_pointer_width = "64", target_endian = "little"))]
fn frozen_c_callback_over_return_is_checked() {
    clean();
    let fixture = json::parse(INVALID_REFERENCE).unwrap();
    let expected = array(field(&fixture, "records"));
    let requests: Vec<_> = rows(INVALID_REQUESTS).collect();
    assert_eq!(requests.len(), 2);
    assert_eq!(expected.len(), requests.len());
    for (row, record) in requests.iter().zip(expected) {
        assert_eq!(row[10], "1");
        assert!(!field(record, "accepted").as_bool().unwrap());
        assert_eq!(replay_callback(row, record), 1);
    }
    println!(
        "GGUF invalid callback replay: {} checked over-returns",
        requests.len()
    );
}

#[test]
fn invalid_callback_flags_and_output_context_are_rejected_before_callback() {
    clean();
    let mut state = CallbackState {
        bytes: Vec::new(),
        calls: Vec::new(),
        short_call: -1,
        short_cap: 0,
        over_return: false,
        failed: false,
    };
    let sentinel = ptr::dangling_mut::<u64>().cast::<c_void>();
    let mut output = sentinel;
    for no_alloc in [0, 1, 2] {
        let ctx = unsafe {
            gguf_init_from_callback(
                Some(callback),
                (&mut state as *mut CallbackState).cast(),
                0,
                u64::MAX,
                GgufInitParams {
                    no_alloc,
                    ctx: if no_alloc == 2 {
                        ptr::null_mut()
                    } else {
                        &mut output
                    },
                },
            )
        };
        assert!(ctx.is_null());
        assert!(!error().is_empty());
        assert!(state.calls.is_empty());
        assert_eq!(output, sentinel);
        clean();
    }
}

#[test]
#[cfg(all(target_pointer_width = "64", target_endian = "little"))]
fn tensor_payload_writes_are_rejected_before_file_mutation() {
    clean();
    let request = rows(UNSUPPORTED_WRITER).next().unwrap();
    let bytes = unhex(request[3]);
    let ctx = unsafe {
        gguf_init_from_buffer(
            bytes.as_ptr().cast(),
            bytes.len(),
            GgufInitParams {
                no_alloc: 1,
                ctx: ptr::null_mut(),
            },
        )
    };
    assert!(!ctx.is_null(), "{}", error());
    let _owner = Owner(ctx);
    assert!(unsafe { gguf_get_n_tensors(ctx) } > 0);
    let tag = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!(
        "llama-gguf-storage-{}-{tag}.gguf",
        std::process::id()
    ));
    let mut file = std::fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&path)
        .unwrap();
    use std::io::Write;
    file.write_all(b"existing unrelated bytes").unwrap();
    drop(file);
    let name = CString::new(path.to_str().unwrap()).unwrap();
    assert!(!unsafe { gguf_write_to_file(ctx, name.as_ptr(), 0) });
    assert!(error().contains("payload-backed tensor storage"));
    clean();
    assert_eq!(std::fs::read(&path).unwrap(), b"existing unrelated bytes");
    assert!(!unsafe { gguf_write_to_file_ptr(ctx, ptr::null_mut(), 0) });
    assert!(error().contains("payload-backed tensor storage"));
    clean();
    std::fs::remove_file(path).unwrap();
}
