//! Replays complete independent native tensor/storage observations.
use super::buffer_reference_tests::snapshot;
use super::reference_tests::{array, cbytes, clean, error, field, number, okay, string, unhex};
use super::*;
use llama_behavior::json::{self, Value};
use std::collections::BTreeMap;

const REQUESTS: &str = include_str!("../../../fixtures/ffi/gguf-tensor-storage/requests.tsv");
const REFERENCE: &str = include_str!("../../../fixtures/ffi/gguf-tensor-storage/reference.json");
const LAYOUT: &str = include_str!("../../../fixtures/ffi/gguf-tensor-storage/layout.json");
const LOADED_REQUESTS: &str = include_str!("../../../fixtures/ffi/gguf-tensor-loaded/requests.tsv");
const LOADED_REFERENCE: &str =
    include_str!("../../../fixtures/ffi/gguf-tensor-loaded/reference.json");
const LOADED_MANIFEST: &str =
    include_str!("../../../fixtures/ffi/gguf-tensor-loaded/input-manifest.json");

struct Slot {
    descriptor: Option<Box<GgmlTensor>>,
    expected: GgmlTensor,
    data: [Vec<u8>; 2],
    seeds: [u8; 2],
}
fn pattern(index: usize, seed: u8) -> u8 {
    seed.wrapping_add((29 * index + (index >> 4)) as u8)
}
fn fill(bytes: &mut [u8], seed: u8) {
    for (index, byte) in bytes.iter_mut().enumerate() {
        *byte = pattern(index, seed);
    }
}
impl Slot {
    fn pointer(&mut self, which: &str) -> *mut c_void {
        match which {
            "null" => ptr::null_mut(),
            "a" => self.data[0].as_mut_ptr().cast(),
            "b" => self.data[1].as_mut_ptr().cast(),
            _ => panic!("unknown fixture payload selector"),
        }
    }
    fn check(&self) {
        if let Some(tensor) = &self.descriptor {
            assert_eq!(**tensor, self.expected, "caller descriptor changed");
        }
        for (data, seed) in self.data.iter().zip(self.seeds) {
            for (index, &byte) in data.iter().enumerate() {
                assert_eq!(byte, pattern(index, seed), "caller payload changed");
            }
        }
    }
}
struct Replay {
    context: *mut GgufContext,
    slots: BTreeMap<usize, Slot>,
}
impl Default for Replay {
    fn default() -> Self {
        Self {
            context: ptr::null_mut(),
            slots: BTreeMap::new(),
        }
    }
}
impl Drop for Replay {
    fn drop(&mut self) {
        unsafe { gguf_free(self.context) };
    }
}
fn four<T: std::str::FromStr>(text: &str) -> [T; 4]
where
    T::Err: std::fmt::Debug,
{
    let values: Vec<_> = text.split(',').map(|v| v.parse::<T>().unwrap()).collect();
    values.try_into().ok().expect("four fixture components")
}
impl Replay {
    fn apply(&mut self, row: &[&str]) {
        match row[0] {
            "new" => {
                assert!(self.context.is_null() && self.slots.is_empty());
                self.context = if row[3] == "empty" {
                    unsafe { gguf_init_empty() }
                } else {
                    assert_eq!(row[3], "buffer");
                    let mut bytes = unhex(row[4]);
                    let context = unsafe {
                        gguf_init_from_buffer(
                            bytes.as_ptr().cast(),
                            bytes.len(),
                            GgufInitParams {
                                no_alloc: 1,
                                ctx: ptr::null_mut(),
                            },
                        )
                    };
                    bytes.fill(0xee);
                    context
                };
                assert!(!self.context.is_null(), "{}", error());
            }
            "add" => {
                let key = row[3].parse::<usize>().unwrap();
                assert!(!self.slots.contains_key(&key));
                let size = row[8].parse::<usize>().unwrap();
                assert!((1..=65536).contains(&size));
                let seeds = [row[9].parse().unwrap(), row[10].parse().unwrap()];
                let mut data = [vec![0; size], vec![0; size]];
                for (bytes, seed) in data.iter_mut().zip(seeds) {
                    fill(bytes, seed);
                }
                let mut tensor = GgmlTensor {
                    dtype: row[5].parse().unwrap(),
                    ne: four(row[6]),
                    nb: four(row[7]),
                    flags: 1,
                    ..GgmlTensor::default()
                };
                let name = unhex(row[4]);
                assert!(name.len() < tensor.name.len());
                for (out, byte) in tensor.name.iter_mut().zip(name) {
                    *out = byte as c_char;
                }
                for (index, value) in tensor.op_params.iter_mut().enumerate() {
                    *value = (17 * index + seeds[0] as usize) as i32;
                }
                let mut slot = Slot {
                    descriptor: None,
                    expected: tensor,
                    data,
                    seeds,
                };
                tensor.data = slot.pointer(row[11]);
                slot.expected = tensor;
                slot.descriptor = Some(Box::new(tensor));
                self.slots.insert(key, slot);
                let tensor = self.slots[&key].descriptor.as_deref().unwrap();
                unsafe { gguf_add_tensor(self.context, tensor) };
            }
            "add_null" => unsafe { gguf_add_tensor(self.context, ptr::null()) },
            "reload" => {
                assert!(!self.context.is_null());
                assert!(matches!(
                    row[3],
                    "buffer" | "file" | "file_ptr" | "callback"
                ));
                let mut bytes = unhex(row[4]);
                assert!(!bytes.is_empty() && bytes.len() <= 16384);
                // This unit replay exercises the shared parsed owner. The
                // independent native caller uses each recorded constructor.
                let loaded = unsafe {
                    gguf_init_from_buffer(
                        bytes.as_ptr().cast(),
                        bytes.len(),
                        GgufInitParams {
                            no_alloc: 1,
                            ctx: ptr::null_mut(),
                        },
                    )
                };
                assert!(!loaded.is_null(), "{}", error());
                bytes.fill(0xee);
                unsafe { gguf_free(self.context) };
                self.context = loaded;
            }
            "poison" | "drop" => {
                let slot = self
                    .slots
                    .get_mut(&row[3].parse::<usize>().unwrap())
                    .unwrap();
                assert!(slot.descriptor.is_some());
                if row[0] == "drop" {
                    slot.descriptor = None;
                } else {
                    let mut tensor = GgmlTensor::default();
                    tensor.ne[0] = 99;
                    for (out, &byte) in tensor.name.iter_mut().zip(b"changed-source") {
                        *out = byte as c_char;
                    }
                    *slot.descriptor.as_deref_mut().unwrap() = tensor;
                    slot.expected = tensor;
                }
            }
            "mutate" => {
                let slot = self
                    .slots
                    .get_mut(&row[3].parse::<usize>().unwrap())
                    .unwrap();
                let which = usize::from(row[4] == "b");
                slot.seeds[which] = row[5].parse().unwrap();
                fill(&mut slot.data[which], slot.seeds[which]);
            }
            "set_type" => {
                let name = cbytes(row[3]);
                unsafe {
                    gguf_set_tensor_type(
                        self.context,
                        name.as_ptr().cast(),
                        row[4].parse().unwrap(),
                    )
                };
            }
            "set_data" => {
                let name = cbytes(row[3]);
                let data = self
                    .slots
                    .get_mut(&row[4].parse::<usize>().unwrap())
                    .unwrap()
                    .pointer(row[5]);
                unsafe { gguf_set_tensor_data(self.context, name.as_ptr().cast(), data) };
            }
            "align" => unsafe {
                gguf_set_val_u32(
                    self.context,
                    c"general.alignment".as_ptr(),
                    row[3].parse().unwrap(),
                )
            },
            "remove_alignment" => {
                unsafe { gguf_remove_key(self.context, c"general.alignment".as_ptr()) };
            }
            "free" => {
                unsafe { gguf_free(self.context) };
                self.context = ptr::null_mut();
                self.slots.clear();
            }
            _ => panic!("unexpected non-writer operation: {}", row[0]),
        }
        for slot in self.slots.values() {
            slot.check();
        }
    }
    fn metadata(&self) -> Vec<u8> {
        assert!(!self.context.is_null());
        unsafe { &*self.context }.inner.metadata_bytes().unwrap()
    }
    fn write(&self, row: &[&str], expected: &Value) -> usize {
        let mut bytes = unhex(row[row.len() - 1]);
        let filename = row[0] == "write_file";
        let readonly = !filename && row[4] == "readonly";
        let actual = unsafe { &*self.context };
        let prepared = prepare_write(actual, row[3] == "1").unwrap();
        if readonly {
            assert!(!field(expected, "result").as_bool().unwrap());
            let mut attempted = 0;
            let result = unsafe {
                prepared.emit(|_| {
                    attempted += 1;
                    Err("read-only fixture stream".into())
                })
            };
            assert!(result.is_err());
            assert_eq!(attempted, 1);
        } else {
            assert!(field(expected, "result").as_bool().unwrap());
            let mut offset = if filename {
                bytes.clear();
                0
            } else if row[4] == "append" {
                bytes.len()
            } else {
                row[5].parse::<usize>().unwrap()
            };
            unsafe {
                prepared
                    .emit(|part| {
                        let end = offset.checked_add(part.len()).unwrap();
                        bytes.resize(bytes.len().max(end), 0);
                        bytes[offset..end].copy_from_slice(part);
                        offset = end;
                        Ok(())
                    })
                    .unwrap()
            };
            if !filename {
                assert_eq!(offset as u64, field(expected, "after").as_u64().unwrap());
            }
        }
        assert_eq!(
            bytes,
            unhex(string(expected, "bytes")),
            "complete writer bytes differ at {}",
            row[1]
        );
        for slot in self.slots.values() {
            slot.check();
        }
        bytes.len()
    }
}

#[test]
#[cfg(all(target_pointer_width = "64", target_endian = "little"))]
fn frozen_public_tensor_layout_and_type_geometry() {
    let fixture = json::parse(LAYOUT).unwrap();
    let layout = field(&fixture, "tensor_layout");
    assert_eq!(size_of::<GgmlTensor>() as i64, number(layout, "size"));
    assert_eq!(align_of::<GgmlTensor>() as i64, number(layout, "alignment"));
    let offsets = field(layout, "offsets");
    let widths = field(layout, "field_bytes");
    let descriptor = GgmlTensor::default();
    macro_rules! offset {
        ($field:ident, $name:literal) => {
            assert_eq!(
                std::mem::offset_of!(GgmlTensor, $field) as i64,
                number(offsets, $name)
            );
            assert_eq!(
                std::mem::size_of_val(&descriptor.$field) as i64,
                number(widths, $name)
            );
        };
    }
    offset!(dtype, "type");
    offset!(buffer, "buffer");
    offset!(ne, "ne");
    offset!(nb, "nb");
    offset!(op, "op");
    offset!(op_params, "op_params");
    offset!(flags, "flags");
    offset!(src, "src");
    offset!(view_src, "view_src");
    offset!(view_offs, "view_offs");
    offset!(data, "data");
    offset!(name, "name");
    offset!(extra, "extra");
    offset!(padding, "padding");
    assert_eq!(size_of::<usize>() as i64, number(layout, "size_t_bytes"));
    assert_eq!(
        size_of::<*mut c_void>() as i64,
        number(layout, "pointer_bytes")
    );
    assert_eq!(descriptor.ne.len() as i64, number(layout, "max_dims"));
    assert_eq!(descriptor.src.len() as i64, number(layout, "max_src"));
    assert_eq!(descriptor.name.len() as i64, number(layout, "max_name"));
    assert_eq!(
        std::mem::size_of_val(&descriptor.op_params) as i64,
        number(layout, "max_op_params")
    );
    let mut active = 0;
    for row in array(field(layout, "types")) {
        let result = llama_quant::DType::from_id(number(row, "type") as u32);
        if number(row, "block") == 0 {
            assert!(result.is_err());
        } else {
            let dtype = result.unwrap();
            assert_eq!(dtype.block_size() as i64, number(row, "block"));
            assert_eq!(dtype.type_size() as i64, number(row, "bytes"));
            active += 1;
        }
    }
    assert_eq!(active, 36);
}

#[test]
#[cfg(all(target_pointer_width = "64", target_endian = "little"))]
fn frozen_c_tensor_mutations_and_complete_payload_bytes() {
    replay_original(
        REQUESTS,
        REFERENCE,
        (6410, 588, 5822, 7406, 2212, 1407622),
        "GGUF tensor originals",
    );
}

#[test]
#[cfg(all(target_pointer_width = "64", target_endian = "little"))]
fn frozen_c_loaded_tensor_setters_and_metadata() {
    // The frozen parser leaves its backend pointer indeterminate; only the
    // source-defined metadata writer path is used for these original rows.
    replay_original(
        LOADED_REQUESTS,
        LOADED_REFERENCE,
        (936, 36, 900, 2736, 252, 58194),
        "GGUF loaded metadata originals",
    );
}

fn replay_original(
    request_text: &str,
    reference_text: &str,
    census: (usize, usize, usize, usize, usize, usize),
    label: &str,
) {
    clean();
    let fixture = json::parse(reference_text).unwrap();
    let records = array(field(&fixture, "records"));
    assert_eq!(records.len(), census.0);
    let lines: Vec<_> = request_text
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .collect();
    assert_eq!(lines.len(), records.len());
    let mut replay = Replay::default();
    let mut requests = 0;
    let mut snapshots = 0;
    let mut views = 0;
    let mut writers = 0;
    let mut bytes = 0;
    let mut cases = 0;
    for (line, expected) in lines.into_iter().zip(records) {
        requests += 1;
        let row: Vec<_> = line.split('\t').collect();
        assert_eq!(number(expected, "id") as usize, requests);
        assert_eq!(unhex(string(expected, "request_hex")), line.as_bytes());
        assert_eq!(string(expected, "operation"), row[0]);
        if row[0].starts_with("write_") {
            writers += 1;
            bytes += replay.write(&row, expected);
        } else {
            if row[0] == "new" {
                cases += 1;
            }
            replay.apply(&row);
            okay();
        }
        if !replay.context.is_null() {
            let expected = field(expected, "snapshot");
            unsafe { snapshot(replay.context, &format!("step-{requests}"), expected) };
            snapshots += 1;
            views += array(field(expected, "tensors")).len();
        }
    }
    assert!(replay.context.is_null() && replay.slots.is_empty());
    assert_eq!((requests, cases, snapshots, views, writers, bytes), census);
    println!(
        "{label}: {requests} requests, {snapshots} snapshots, {views} tensor views, {writers} complete file observations, {bytes} bytes"
    );
    okay();
}

#[test]
#[cfg(all(target_pointer_width = "64", target_endian = "little"))]
fn safe_parsed_payload_roundtrips_frozen_original_files() {
    // This is a deterministic Rust safety contract, separate from original
    // parsed full writes, whose backend pointer is not initialized by C.
    clean();
    let original = json::parse(REFERENCE).unwrap();
    let records = array(field(&original, "records"));
    let manifest = json::parse(LOADED_MANIFEST).unwrap();
    let seeds = array(field(&manifest, "seed_files"));
    assert_eq!(seeds.len(), 4);
    let mut files = 0;
    let mut writes = 0;
    let mut rejected = 0;
    for seed in seeds {
        let id = number(seed, "record_id");
        let observed = records.iter().find(|row| number(row, "id") == id).unwrap();
        assert_eq!(string(observed, "operation"), "write_file");
        assert!(field(observed, "result").as_bool().unwrap());
        let frozen = unhex(string(observed, "bytes"));
        assert_eq!(frozen.len() as i64, number(field(seed, "file"), "bytes"));
        let mut input = frozen.clone();
        let context = unsafe {
            gguf_init_from_buffer(
                input.as_ptr().cast(),
                input.len(),
                GgufInitParams {
                    no_alloc: 1,
                    ctx: ptr::null_mut(),
                },
            )
        };
        assert!(!context.is_null(), "{}", error());
        let mut owner = Replay {
            context,
            slots: BTreeMap::new(),
        };
        let metadata = owner.metadata();
        let origin = unsafe { gguf_get_data_offset(context) };
        let entries: Vec<_> = {
            let header = unsafe { &*context }.metadata();
            assert_eq!(header.alignment() as i64, number(seed, "alignment"));
            header
                .tensors()
                .iter()
                .map(|entry| {
                    (
                        CString::from_vec_with_nul(entry.name_c_bytes().to_vec()).unwrap(),
                        origin + entry.offset(),
                        entry.size(),
                    )
                })
                .collect()
        };
        assert_eq!(entries.len(), 3);
        let mut payloads: Vec<_> = entries
            .iter()
            .map(|(_, offset, size)| frozen[*offset..offset + size].to_vec())
            .collect();
        input.fill(0xee);
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "llama-gguf-parsed-{}-{stamp}-{id}.gguf",
            std::process::id()
        ));
        let mut output = std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&path)
            .unwrap();
        use std::io::Write;
        output
            .write_all(b"preserve uninitialized destination")
            .unwrap();
        drop(output);
        let filename = CString::new(path.to_str().unwrap()).unwrap();
        assert!(!unsafe { gguf_write_to_file(context, filename.as_ptr(), 0) });
        assert!(error().contains("payload-backed tensor storage"));
        clean();
        rejected += 1;
        assert_eq!(
            std::fs::read(&path).unwrap(),
            b"preserve uninitialized destination"
        );
        for ((name, _, _), data) in entries.iter().zip(payloads.iter_mut()).take(2) {
            unsafe { gguf_set_tensor_data(context, name.as_ptr(), data.as_mut_ptr().cast()) };
            okay();
        }
        assert!(!unsafe { gguf_write_to_file(context, filename.as_ptr(), 0) });
        assert!(error().contains("payload-backed tensor storage"));
        clean();
        rejected += 1;
        assert_eq!(
            std::fs::read(&path).unwrap(),
            b"preserve uninitialized destination"
        );
        unsafe {
            gguf_set_tensor_data(
                context,
                entries[2].0.as_ptr(),
                payloads[2].as_mut_ptr().cast(),
            )
        };
        okay();
        assert!(
            unsafe { gguf_write_to_file(context, filename.as_ptr(), 0) },
            "{}",
            error()
        );
        okay();
        assert_eq!(std::fs::read(&path).unwrap(), frozen);
        writes += 1;
        unsafe { gguf_set_tensor_data(context, entries[0].0.as_ptr(), ptr::null()) };
        okay();
        assert!(!unsafe { gguf_write_to_file(context, filename.as_ptr(), 0) });
        assert!(error().contains("payload-backed tensor storage"));
        clean();
        rejected += 1;
        assert_eq!(std::fs::read(&path).unwrap(), frozen);
        let mut replacement = payloads[0].clone();
        unsafe {
            gguf_set_tensor_data(
                context,
                entries[0].0.as_ptr(),
                replacement.as_mut_ptr().cast(),
            )
        };
        okay();
        replacement[0] ^= 0x5a;
        payloads[0][0] ^= 0xee;
        let mut expected = frozen.clone();
        expected[entries[0].1] ^= 0x5a;
        assert!(
            unsafe { gguf_write_to_file(context, filename.as_ptr(), 0) },
            "{}",
            error()
        );
        okay();
        assert_eq!(std::fs::read(&path).unwrap(), expected);
        writes += 1;
        for (index, ((_, offset, size), data)) in entries.iter().zip(&payloads).enumerate() {
            let mut expected = frozen[*offset..offset + size].to_vec();
            if index == 0 {
                expected[0] ^= 0xee;
            }
            assert_eq!(data, &expected, "writer changed caller-owned payload");
        }
        assert_eq!(
            replacement,
            expected[entries[0].1..entries[0].1 + entries[0].2]
        );
        assert_eq!(
            owner.metadata(),
            metadata,
            "pointer replacement changed retained metadata"
        );
        owner.apply(&["free"]);
        okay();
        std::fs::remove_file(path).unwrap();
        files += 1;
    }
    assert_eq!((files, writes, rejected), (4, 8, 12));
    println!(
        "GGUF safe parsed roundtrips: {files} frozen original files, {writes} complete writes, {rejected} preflight rejections"
    );
    okay();
}

#[test]
fn source_assertion_requests_are_checked_without_partial_mutation() {
    const INPUTS: [&str; 11] = [
        include_str!("../../../fixtures/ffi/gguf-tensor-storage/assert-duplicate-name.tsv"),
        include_str!("../../../fixtures/ffi/gguf-tensor-storage/assert-missing-set-data.tsv"),
        include_str!("../../../fixtures/ffi/gguf-tensor-storage/assert-missing-set-type.tsv"),
        include_str!("../../../fixtures/ffi/gguf-tensor-storage/assert-noncontiguous-file.tsv"),
        include_str!("../../../fixtures/ffi/gguf-tensor-storage/assert-noncontiguous-ptr.tsv"),
        include_str!("../../../fixtures/ffi/gguf-tensor-storage/assert-null-data-file.tsv"),
        include_str!("../../../fixtures/ffi/gguf-tensor-storage/assert-null-data-ptr.tsv"),
        include_str!("../../../fixtures/ffi/gguf-tensor-storage/assert-null-descriptor.tsv"),
        include_str!("../../../fixtures/ffi/gguf-tensor-storage/assert-row-not-divisible.tsv"),
        include_str!("../../../fixtures/ffi/gguf-tensor-storage/assert-zero-null-data-file.tsv"),
        include_str!("../../../fixtures/ffi/gguf-tensor-storage/assert-zero-null-data-ptr.tsv"),
    ];
    let cases = json::parse(include_str!(
        "../../../fixtures/ffi/gguf-tensor-storage/cases.json"
    ))
    .unwrap();
    let boundaries = array(field(&cases, "boundaries"));
    for text in INPUTS {
        clean();
        let mut replay = Replay::default();
        let lines: Vec<_> = text
            .lines()
            .filter(|line| !line.is_empty() && !line.starts_with('#'))
            .collect();
        let name = lines[0].split('\t').nth(2).unwrap();
        let boundary = boundaries
            .iter()
            .find(|row| string(row, "name") == name)
            .unwrap();
        let rejected = number(boundary, "assertion_id") as usize;
        for (index, line) in lines.iter().enumerate() {
            let row: Vec<_> = line.split('\t').collect();
            let before = if replay.context.is_null() {
                Vec::new()
            } else {
                replay.metadata()
            };
            if index + 1 == rejected {
                if row[0].starts_with("write_") {
                    assert!(prepare_write(unsafe { &*replay.context }, row[3] == "1").is_err());
                } else {
                    replay.apply(&row);
                    assert!(!error().is_empty(), "missing checked rejection: {name}");
                    clean();
                }
                assert_eq!(
                    before,
                    replay.metadata(),
                    "rejected request changed metadata: {name}"
                );
                break;
            }
            replay.apply(&row);
            okay();
        }
    }
    clean();
}
