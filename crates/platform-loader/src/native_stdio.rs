//! Byte-oriented standard streams with the Windows C runtime's console and
//! text-mode behavior. The runtime owns these streams for the process lifetime.
//!
//! This boundary does not change a code page, locale, buffering mode or handle.
//! It is for compatibility tools that already supply native narrow bytes.
use std::ffi::{c_int, c_void};
use std::io::{self, Write};

unsafe extern "C" {
    fn __acrt_iob_func(index: u32) -> *mut c_void;
    fn fwrite(bytes: *const c_void, size: usize, count: usize, stream: *mut c_void) -> usize;
    fn fflush(stream: *mut c_void) -> c_int;
    fn _get_errno(value: *mut c_int) -> c_int;
}

/// A borrowed C runtime standard output stream. It never closes the stream.
///
/// Each operation reacquires the runtime-owned FILE and uses the runtime's
/// stream locking. Redirection with freopen and its text/binary mode therefore
/// remain observable. This type does not retain or expose the FILE pointer.
pub struct NativeOutput {
    index: u32,
}

pub fn stdout() -> NativeOutput {
    NativeOutput { index: 1 }
}

pub fn stderr() -> NativeOutput {
    NativeOutput { index: 2 }
}

fn crt_error(operation: &str) -> io::Error {
    let mut errno = 0;
    // SAFETY: errno is a live, properly aligned writable int. _get_errno copies
    // the calling thread's CRT error value; no pointer is retained.
    let status = unsafe { _get_errno(&mut errno) };
    if status == 0 {
        // CRT errno values are not Win32 error codes. Do not reinterpret this
        // value with io::Error::from_raw_os_error or GetLastError.
        io::Error::other(format!("{operation} failed (CRT errno {errno})"))
    } else {
        io::Error::other(format!("{operation} failed"))
    }
}

impl Write for NativeOutput {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.is_empty() {
            return Ok(0);
        }
        // SAFETY: private constructors restrict index to stdout/stderr. The CRT
        // owns the returned FILE; it is used only during this locked CRT call.
        let stream = unsafe { __acrt_iob_func(self.index) };
        if stream.is_null() {
            return Err(io::Error::other("C runtime standard stream is unavailable"));
        }
        // SAFETY: the slice covers count readable bytes, each item has size one,
        // and the runtime-owned stream stays valid. fwrite locks its FILE.
        let written = unsafe { fwrite(bytes.as_ptr().cast(), 1, bytes.len(), stream) };
        if written == 0 {
            Err(crt_error("standard-stream write"))
        } else if written > bytes.len() {
            Err(io::Error::other(
                "C runtime returned an invalid write count",
            ))
        } else {
            Ok(written)
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        // SAFETY: stdout/stderr are runtime-owned and never closed by this type.
        let stream = unsafe { __acrt_iob_func(self.index) };
        if stream.is_null() {
            return Err(io::Error::other("C runtime standard stream is unavailable"));
        }
        // SAFETY: stream is a live CRT FILE. fflush performs CRT stream locking
        // and flushes buffered bytes without changing the stream's mode.
        if unsafe { fflush(stream) } == 0 {
            Ok(())
        } else {
            Err(crt_error("standard-stream flush"))
        }
    }
}
