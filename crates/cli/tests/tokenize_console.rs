//! Frozen Windows console cells and raw pipe output. Each run owns an isolated
//! child console; changing its code page never changes the invoking console.
#![cfg(all(windows, target_env = "msvc"))]

use llama_behavior::json::{self, Value};
use llama_conformance::digest::sha256;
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
    fn read(&self) -> (Vec<u8>, [i16; 2], u32) {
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
            // Console characters can occupy multiple cells. The API reports
            // the WCHARs actually copied, which may be fewer than cell count.
            assert!(usize::try_from(read).unwrap() <= count);
            cells.truncate(usize::try_from(read).unwrap());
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
            read,
        )
    }
}

#[test]
#[ignore = "requires the Windows native console profile"]
fn frozen_tokenizer_console_cells_and_codepage() {
    const MARKER: &str = "RUST_LLAMA_TOKENIZE_PRIVATE_CONSOLE";
    if std::env::var_os(MARKER).is_none() {
        let output = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "frozen_tokenizer_console_cells_and_codepage",
                "--ignored",
                "--nocapture",
            ])
            .env(MARKER, "1")
            .creation_flags(0x10)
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
    let mut client = 0u32;
    // SAFETY: one writable DWORD, and count is checked before its value. This
    // child owns the only attached process before any code-page mutation.
    let clients = unsafe { GetConsoleProcessList(&mut client, 1) };
    assert_eq!(clients, 1, "must own an isolated child console");
    assert_eq!(client, std::process::id());
    // SAFETY: read the current private console's page; restore it on drop.
    let _page = CodePage(unsafe { GetConsoleOutputCP() });
    assert_ne!(_page.0, 0);
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let definition = json::parse(
        &fs::read_to_string(root.join("fixtures/tokenize-cli/windows-console.json")).unwrap(),
    )
    .unwrap();
    let models = definition.get("models").unwrap();
    let Value::Object(model_map) = models else {
        panic!("model map")
    };
    for model in model_map.values() {
        let data = fs::read(root.join(field(model, "path"))).unwrap();
        assert_eq!(sha256(&data), field(model, "sha256"));
    }
    let folder = Directory(std::env::temp_dir().join(format!(
            "rust-tokenize-console-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        )));
    fs::create_dir(&folder.0).unwrap();
    let Value::Object(files) = definition.get("files").unwrap() else {
        panic!("file map")
    };
    for (name, data) in files {
        assert!(!name.contains(['/', '\\']));
        fs::write(folder.0.join(name), unhex(data.as_str().unwrap())).unwrap();
    }
    let cases = definition.get("cases").and_then(Value::as_array).unwrap();
    assert_eq!(cases.len(), 36);
    for case in cases {
        let name = field(case, "name");
        let initial = u32::try_from(
            case.get("initial_code_page")
                .and_then(Value::as_u64)
                .unwrap(),
        )
        .unwrap();
        assert!([437, 1252, 65001].contains(&initial));
        // SAFETY: mutation is confined to this test's owned child console.
        check(unsafe { SetConsoleOutputCP(initial) });
        let buffer = Buffer::new();
        buffer.clear();
        let args: Vec<_> = case
            .get("args")
            .and_then(Value::as_array)
            .unwrap()
            .iter()
            .map(|arg| arg.as_str().unwrap())
            .collect();
        let mut command = Command::new(env!("CARGO_BIN_EXE_llama-tokenize"));
        for (name, _) in std::env::vars_os() {
            if name.to_string_lossy().starts_with("LLAMA_ARG_") {
                command.env_remove(name);
            }
        }
        let output = command
            .arg("-m")
            .arg(root.join(field(models.get(field(case, "model")).unwrap(), "path")))
            .args(args)
            .current_dir(&folder.0)
            .stdin(Stdio::null())
            .stdout(buffer.output())
            .output()
            .unwrap();
        assert_eq!(
            output.status.code().map(i64::from),
            case.get("exit").and_then(Value::as_i64),
            "{name}/{initial}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let (screen, cursor, read_units) = buffer.read();
        assert_eq!(
            u64::from(read_units),
            case.get("read_utf16_units")
                .and_then(Value::as_u64)
                .unwrap(),
            "{name}/{initial}"
        );
        assert_eq!(
            screen,
            unhex(field(case, "screen_utf16le_hex")),
            "{name}/{initial}"
        );
        let expected = case.get("cursor").and_then(Value::as_array).unwrap();
        assert_eq!(
            cursor.map(i64::from),
            [expected[0].as_i64().unwrap(), expected[1].as_i64().unwrap()],
            "{name}/{initial}"
        );
        // SAFETY: queries only this still-owned child console.
        assert_eq!(
            u64::from(unsafe { GetConsoleOutputCP() }),
            case.get("final_code_page").and_then(Value::as_u64).unwrap()
        );
    }
}
