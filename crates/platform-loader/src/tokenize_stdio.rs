//! Standard streams used by the frozen tokenizer command.
//!
//! Unix streams are byte oriented. Windows uses CRT text input/output, except
//! that valid UTF-8 token pieces are written through WriteConsoleW when stdout
//! is a console. Invalid console pieces are rendered as hexadecimal bytes.
//! These are OS/CRT boundaries; no original llama/ggml code is linked.
use std::io::{self, Read, Write};

pub struct Input;
pub struct Output;

pub fn initialize() {
    #[cfg(windows)]
    windows::initialize();
}

impl Read for Input {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        #[cfg(windows)]
        {
            windows::read(output)
        }
        #[cfg(not(windows))]
        {
            io::stdin().read(output)
        }
    }
}
impl Write for Output {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        #[cfg(windows)]
        {
            windows::write(bytes)
        }
        #[cfg(not(windows))]
        {
            io::stdout().write(bytes)
        }
    }
    fn flush(&mut self) -> io::Result<()> {
        #[cfg(windows)]
        {
            windows::flush()
        }
        #[cfg(not(windows))]
        {
            io::stdout().flush()
        }
    }
}
impl Output {
    /// Match printf("%s"): token-piece display ends at its first NUL. The
    /// tokenization input and ID list remain byte preserving.
    /// Returns true only for a Windows console UTF-8 decoding failure.
    pub fn piece(&mut self, bytes: &[u8]) -> io::Result<bool> {
        let bytes = &bytes[..bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len())];
        #[cfg(windows)]
        {
            windows::piece(bytes)
        }
        #[cfg(not(windows))]
        {
            self.write_all(bytes)?;
            Ok(false)
        }
    }
}

/// Frozen Windows model loading interprets narrow argv bytes as UTF-8 in
/// ggml_fopen, whereas the prompt's ifstream path uses the active ANSI page.
#[cfg(windows)]
pub fn model_path(bytes: &[u8]) -> io::Result<std::path::PathBuf> {
    windows::model_path(bytes)
}

#[cfg(windows)]
mod windows {
    use super::*;
    use std::ffi::{c_int, c_void};
    use std::ptr;

    unsafe extern "C" {
        fn __acrt_iob_func(index: u32) -> *mut c_void;
        fn fread(bytes: *mut c_void, size: usize, count: usize, stream: *mut c_void) -> usize;
        fn fwrite(bytes: *const c_void, size: usize, count: usize, stream: *mut c_void) -> usize;
        fn fflush(stream: *mut c_void) -> c_int;
        fn ferror(stream: *mut c_void) -> c_int;
        fn _get_errno(value: *mut c_int) -> c_int;
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetStdHandle(kind: u32) -> *mut c_void;
        fn GetConsoleMode(handle: *mut c_void, mode: *mut u32) -> i32;
        fn SetConsoleCP(page: u32) -> i32;
        fn SetConsoleOutputCP(page: u32) -> i32;
        fn WriteConsoleW(
            handle: *mut c_void,
            bytes: *const u16,
            count: u32,
            written: *mut u32,
            reserved: *mut c_void,
        ) -> i32;
        fn MultiByteToWideChar(
            page: u32,
            flags: u32,
            bytes: *const u8,
            count: i32,
            wide: *mut u16,
            capacity: i32,
        ) -> i32;
    }
    fn stream(index: u32) -> io::Result<*mut c_void> {
        // SAFETY: private callers pass 0 or 1, the CRT's process-owned standard
        // streams. This module never closes, retains or exposes their pointers.
        let stream = unsafe { __acrt_iob_func(index) };
        if stream.is_null() {
            Err(io::Error::other("C runtime standard stream is unavailable"))
        } else {
            Ok(stream)
        }
    }
    fn error(operation: &str) -> io::Error {
        let mut errno = 0;
        // SAFETY: errno is a live, writable C int; no pointer is retained.
        let _ = unsafe { _get_errno(&mut errno) };
        io::Error::other(format!("{operation} failed (CRT errno {errno})"))
    }
    pub fn initialize() {
        // SAFETY: these APIs have no pointers. Match common_init's UTF-8 console
        // setup; unattached/redirected processes may report failure harmlessly.
        unsafe {
            SetConsoleOutputCP(65001);
            SetConsoleCP(65001);
        }
    }
    pub fn read(output: &mut [u8]) -> io::Result<usize> {
        if output.is_empty() {
            return Ok(0);
        }
        let stream = stream(0)?;
        // SAFETY: output owns count writable bytes and the CRT owns the stream.
        // fread applies its text mode, CRLF and Ctrl-Z behavior and stream lock.
        let count = unsafe { fread(output.as_mut_ptr().cast(), 1, output.len(), stream) };
        if count > output.len() {
            return Err(io::Error::other("invalid CRT read count"));
        }
        // SAFETY: the stream remains live throughout this operation.
        if count == 0 && unsafe { ferror(stream) } != 0 {
            Err(error("standard-input read"))
        } else {
            Ok(count)
        }
    }
    pub fn write(bytes: &[u8]) -> io::Result<usize> {
        if bytes.is_empty() {
            return Ok(0);
        }
        let stream = stream(1)?;
        // SAFETY: bytes covers count readable bytes and stream is CRT-owned.
        let count = unsafe { fwrite(bytes.as_ptr().cast(), 1, bytes.len(), stream) };
        if count == 0 {
            Err(error("standard-output write"))
        } else if count > bytes.len() {
            Err(io::Error::other("invalid CRT write count"))
        } else {
            Ok(count)
        }
    }
    pub fn flush() -> io::Result<()> {
        let stream = stream(1)?;
        // SAFETY: stream is the process-owned stdout and is never closed here.
        if unsafe { fflush(stream) } == 0 {
            Ok(())
        } else {
            Err(error("standard-output flush"))
        }
    }
    pub fn piece(bytes: &[u8]) -> io::Result<bool> {
        // SAFETY: constant STD_OUTPUT_HANDLE; mode is valid writable storage.
        let handle = unsafe { GetStdHandle((-11_i32) as u32) };
        let mut mode = 0;
        if handle.is_null()
            || handle as isize == -1
            || unsafe { GetConsoleMode(handle, &mut mode) } == 0
        {
            Output.write_all(bytes)?;
            return Ok(false);
        }
        if bytes.is_empty() {
            return Ok(false);
        }
        let Ok(text) = std::str::from_utf8(bytes) else {
            Output.write_all(b"<")?;
            for (index, byte) in bytes.iter().enumerate() {
                if index != 0 {
                    Output.write_all(b" ")?;
                }
                write!(Output, "{byte:02x}")?;
            }
            Output.write_all(b">")?;
            return Ok(true);
        };
        let mut wide = Vec::new();
        wide.try_reserve_exact(text.len())
            .map_err(io::Error::other)?;
        wide.extend(text.encode_utf16());
        let mut offset = 0;
        while offset < wide.len() {
            let count = u32::try_from(wide.len() - offset)
                .map_err(|_| io::Error::other("console token piece exceeds u32"))?;
            let mut written = 0;
            // SAFETY: the UTF-16 slice is initialized for count units; handle
            // was identified as a console, written is writable, reserved is null.
            let success = unsafe {
                WriteConsoleW(
                    handle,
                    wide[offset..].as_ptr(),
                    count,
                    &mut written,
                    ptr::null_mut(),
                )
            };
            if success == 0 {
                return Err(io::Error::last_os_error());
            }
            if written == 0 || written > count {
                return Err(io::Error::other("invalid console write count"));
            }
            offset += written as usize;
        }
        Ok(false)
    }
    pub fn model_path(bytes: &[u8]) -> io::Result<std::path::PathBuf> {
        use std::os::windows::ffi::OsStringExt;
        if bytes.is_empty() {
            return Ok(std::path::PathBuf::new());
        }
        let count = i32::try_from(bytes.len()).map_err(io::Error::other)?;
        // SAFETY: readable slice for count bytes, null/zero requests only size.
        // Flags=0 retains the original ggml_fopen replacement behavior.
        let size =
            unsafe { MultiByteToWideChar(65001, 0, bytes.as_ptr(), count, ptr::null_mut(), 0) };
        if size <= 0 {
            return Err(io::Error::last_os_error());
        }
        let mut wide = Vec::new();
        wide.try_reserve_exact(size as usize)
            .map_err(io::Error::other)?;
        wide.resize(size as usize, 0);
        // SAFETY: disjoint owned source/destination, exact queried capacity.
        let written = unsafe {
            MultiByteToWideChar(65001, 0, bytes.as_ptr(), count, wide.as_mut_ptr(), size)
        };
        if written != size {
            return Err(io::Error::last_os_error());
        }
        Ok(std::ffi::OsString::from_wide(&wide).into())
    }
}
