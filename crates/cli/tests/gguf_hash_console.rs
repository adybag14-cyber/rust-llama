//! Frozen Windows console cells and raw pipe output. Each run owns an isolated
//! child console; changing its code page never changes the invoking console.
#![cfg(all(windows, target_env = "msvc"))]

use llama_behavior::json::{self, Value};
use llama_platform_loader::native_args::{active_windows_code_page, label_bytes};
use std::ffi::c_void;
use std::fs::{self, File};
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::os::windows::process::CommandExt;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Coord {
    x: i16,
    y: i16,
}
#[repr(C)]
#[derive(Default)]
struct Rect {
    left: i16,
    top: i16,
    right: i16,
    bottom: i16,
}
#[repr(C)]
#[derive(Default)]
struct Info {
    size: Coord,
    cursor: Coord,
    attributes: u16,
    window: Rect,
    maximum: Coord,
}
#[repr(C)]
struct SecurityAttributes {
    length: u32,
    descriptor: *mut c_void,
    inherit: i32,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateConsoleScreenBuffer(
        access: u32,
        share: u32,
        security: *const SecurityAttributes,
        flags: u32,
        data: *mut c_void,
    ) -> *mut c_void;
    fn SetConsoleScreenBufferSize(handle: *mut c_void, size: Coord) -> i32;
    fn SetConsoleCursorPosition(handle: *mut c_void, position: Coord) -> i32;
    fn FillConsoleOutputCharacterW(
        handle: *mut c_void,
        character: u16,
        length: u32,
        position: Coord,
        written: *mut u32,
    ) -> i32;
    fn GetConsoleScreenBufferInfo(handle: *mut c_void, info: *mut Info) -> i32;
    fn ReadConsoleOutputCharacterW(
        handle: *mut c_void,
        buffer: *mut u16,
        length: u32,
        position: Coord,
        read: *mut u32,
    ) -> i32;
    fn GetConsoleProcessList(processes: *mut u32, capacity: u32) -> u32;
    fn GetConsoleOutputCP() -> u32;
    fn SetConsoleOutputCP(code_page: u32) -> i32;
}

fn check(value: i32) {
    assert_ne!(value, 0, "{}", std::io::Error::last_os_error());
}
fn unhex(text: &str) -> Vec<u8> {
    assert!(text.len().is_multiple_of(2));
    text.as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| {
            let digit = |b: u8| match b {
                b'0'..=b'9' => b - b'0',
                b'a'..=b'f' => b - b'a' + 10,
                _ => panic!("bad fixture hex"),
            };
            (digit(pair[0]) << 4) | digit(pair[1])
        })
        .collect()
}
fn replace(bytes: &[u8], from: &[u8], to: &[u8]) -> Vec<u8> {
    assert!(!from.is_empty());
    let mut result = Vec::new();
    let mut cursor = 0;
    while cursor < bytes.len() {
        if bytes[cursor..].starts_with(from) {
            result.extend_from_slice(to);
            cursor += from.len();
        } else {
            result.push(bytes[cursor]);
            cursor += 1;
        }
    }
    result
}
fn field<'a>(value: &'a Value, name: &str) -> &'a str {
    value.get(name).and_then(Value::as_str).unwrap()
}

struct Directory(PathBuf);
impl Drop for Directory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
struct CodePage(u32);
impl Drop for CodePage {
    fn drop(&mut self) {
        // SAFETY: only this explicitly created child console is affected.
        unsafe {
            SetConsoleOutputCP(self.0);
        }
    }
}
struct Buffer(OwnedHandle);
impl Buffer {
    fn new() -> Self {
        let security = SecurityAttributes {
            length: u32::try_from(std::mem::size_of::<SecurityAttributes>()).unwrap(),
            descriptor: std::ptr::null_mut(),
            inherit: 1,
        };
        // SAFETY: security has the documented ABI layout, no private buffer is
        // requested, and the successful return is one uniquely owned handle.
        let handle = unsafe {
            CreateConsoleScreenBuffer(0xc000_0000, 3, &security, 1, std::ptr::null_mut())
        };
        assert!(
            !handle.is_null() && handle != (-1isize) as *mut c_void,
            "{}",
            std::io::Error::last_os_error()
        );
        // SAFETY: the API returned a valid owned console buffer handle.
        let result = Self(unsafe { OwnedHandle::from_raw_handle(handle) });
        // SAFETY: result keeps the handle alive and the positive dimensions fit.
        check(unsafe {
            SetConsoleScreenBufferSize(result.0.as_raw_handle(), Coord { x: 512, y: 128 })
        });
        result
    }
    fn clear(&self) {
        let mut written = 0;
        // SAFETY: the handle is live, written is a writable DWORD, and the
        // requested fill is exactly the allocated 512x128 console cells.
        check(unsafe {
            FillConsoleOutputCharacterW(
                self.0.as_raw_handle(),
                32,
                512 * 128,
                Coord::default(),
                &mut written,
            )
        });
        assert_eq!(written, 512 * 128);
        // SAFETY: (0,0) is inside the live buffer.
        check(unsafe { SetConsoleCursorPosition(self.0.as_raw_handle(), Coord::default()) });
    }
    fn output(&self) -> Stdio {
        Stdio::from(File::from(self.0.try_clone().unwrap()))
    }
    fn read(&self) -> (Vec<u8>, [i16; 2]) {
        let mut info = Info::default();
        // SAFETY: the live handle is retained and info is a writable ABI struct.
        check(unsafe { GetConsoleScreenBufferInfo(self.0.as_raw_handle(), &mut info) });
        assert_eq!(info.size.x, 512);
        assert_eq!(info.size.y, 128);
        assert!((0..512).contains(&info.cursor.x));
        assert!((0..128).contains(&info.cursor.y));
        let count =
            usize::try_from(info.cursor.y).unwrap() * 512 + usize::try_from(info.cursor.x).unwrap();
        let mut cells = vec![0u16; count];
        let mut read = 0;
        if count != 0 {
            // SAFETY: cells has count writable WCHARs; count is bounded by the
            // checked console dimensions, and read is a live DWORD.
            check(unsafe {
                ReadConsoleOutputCharacterW(
                    self.0.as_raw_handle(),
                    cells.as_mut_ptr(),
                    u32::try_from(count).unwrap(),
                    Coord::default(),
                    &mut read,
                )
            });
            assert_eq!(usize::try_from(read).unwrap(), count);
        }
        let mut normalized = Vec::new();
        for (index, row) in cells.chunks(512).enumerate() {
            if index != 0 {
                normalized.push(10u16);
            }
            let end = row.iter().rposition(|&v| v != 32).map_or(0, |n| n + 1);
            normalized.extend_from_slice(&row[..end]);
        }
        (
            normalized.into_iter().flat_map(u16::to_le_bytes).collect(),
            [info.cursor.x, info.cursor.y],
        )
    }
}

#[test]
#[ignore = "requires the independently captured Windows MSVC ACP-1252 console profile"]
fn frozen_windows_native_console_and_pipe_output() {
    const MARKER: &str = "RUST_LLAMA_HASH_PRIVATE_CONSOLE";
    if std::env::var_os(MARKER).is_none() {
        let output = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "frozen_windows_native_console_and_pipe_output",
                "--ignored",
                "--nocapture",
            ])
            .env(MARKER, "1")
            .creation_flags(0x10) // CREATE_NEW_CONSOLE; never mutate the caller's.
            .stdin(Stdio::null())
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    assert_eq!(active_windows_code_page(), 1252);
    let mut client = 0u32;
    // SAFETY: client is one writable DWORD; the API writes at most capacity
    // entries and returns the total client count. Check the count before the
    // value. An inherited environment marker alone must never authorize
    // mutation of another process's console.
    let clients = unsafe { GetConsoleProcessList(&mut client, 1) };
    assert_eq!(
        clients, 1,
        "expected an isolated console before changing its code page"
    );
    assert_eq!(client, std::process::id());
    // SAFETY: reads the code page of this process's private child console.
    let _code_page = CodePage(unsafe { GetConsoleOutputCP() });
    assert_ne!(_code_page.0, 0);
    let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/gguf-hash");
    let definition =
        json::parse(&fs::read_to_string(fixtures.join("windows-console.json")).unwrap()).unwrap();
    let unique_name = format!(
        "rust-llama-hash-console-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let folder = Directory(std::env::temp_dir().join(unique_name));
    fs::create_dir(&folder.0).unwrap();
    for name in ["all-types.gguf", "raw-names.gguf"] {
        fs::copy(fixtures.join(name), folder.0.join(name)).unwrap();
    }
    fs::write(
        folder.0.join("café.txt"),
        unhex(field(&definition, "manifest_hex")),
    )
    .unwrap();
    let executable = env!("CARGO_BIN_EXE_llama-gguf-hash");
    let executable_bytes = label_bytes(executable.as_ref()).unwrap();
    let cases = definition.get("cases").and_then(Value::as_array).unwrap();
    assert_eq!(cases.len(), 15);
    for case in cases {
        let name = field(case, "name");
        let code_page = u32::try_from(
            case.get("console_output_code_page")
                .and_then(Value::as_u64)
                .unwrap(),
        )
        .unwrap();
        assert!([437, 1252, 65001].contains(&code_page));
        // SAFETY: mutates only this test's separately created console.
        check(unsafe { SetConsoleOutputCP(code_page) });
        let buffer = Buffer::new();
        buffer.clear();
        let args: Vec<_> = case
            .get("args")
            .and_then(Value::as_array)
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        let mut command = Command::new(executable);
        command
            .args(args)
            .current_dir(&folder.0)
            .stdin(Stdio::null());
        let stdout = field(case, "stream") == "stdout";
        if stdout {
            command.stdout(buffer.output());
        } else {
            command.stderr(buffer.output());
        }
        let output = command.output().unwrap();
        let (screen, cursor) = buffer.read();
        let expected = case.get("original").unwrap();
        assert_eq!(
            output.status.code().map(i64::from),
            expected.get("exit_code").and_then(Value::as_i64),
            "{name}/{code_page}"
        );
        assert_eq!(
            screen,
            unhex(field(expected, "screen_utf16le_hex")),
            "{name}/{code_page}"
        );
        let expected_cursor = expected.get("cursor").and_then(Value::as_array).unwrap();
        assert_eq!(
            cursor.map(i64::from),
            [
                expected_cursor[0].as_i64().unwrap(),
                expected_cursor[1].as_i64().unwrap()
            ],
            "{name}/{code_page}"
        );
        let pipe = if stdout { output.stderr } else { output.stdout };
        assert_eq!(
            replace(&pipe, &executable_bytes, b"<EXE>"),
            unhex(field(expected, "opposite_pipe_hex")),
            "{name}/{code_page}"
        );
    }
    let cases = definition.get("pipes").and_then(Value::as_array).unwrap();
    assert_eq!(cases.len(), 5);
    for case in cases {
        let args: Vec<_> = case
            .get("args")
            .and_then(Value::as_array)
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        let output = Command::new(executable)
            .args(args)
            .current_dir(&folder.0)
            .output()
            .unwrap();
        let expected = case.get("original").unwrap();
        assert_eq!(
            output.status.code().map(i64::from),
            expected.get("exit_code").and_then(Value::as_i64),
            "{}",
            field(case, "name")
        );
        for (stream, name) in [
            (&output.stdout, "stdout_hex"),
            (&output.stderr, "stderr_hex"),
        ] {
            assert_eq!(
                replace(stream, &executable_bytes, b"<EXE>"),
                unhex(field(expected, name)),
                "{}/{}",
                field(case, "name"),
                name
            );
        }
    }
}
