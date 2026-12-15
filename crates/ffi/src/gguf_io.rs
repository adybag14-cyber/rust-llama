//! GGUF FILE* operations use the caller's CRT stream directly and borrow it.
//! Only filename entry points own a stream. No FILE layout or OS handle is read.
use crate::Result;
use llama_gguf::context::MetadataContext;
use std::ffi::{CStr, c_void};
use std::io;

pub(crate) struct Stream {
    pointer: *mut c_void,
    owned: bool,
}

impl Stream {
    /// The caller supplies a live platform CRT FILE*, exclusive for this call.
    pub(crate) unsafe fn borrow(pointer: *mut c_void) -> Result<Self> {
        if pointer.is_null() {
            return Err("null GGUF FILE pointer".into());
        }
        Ok(Self {
            pointer,
            owned: false,
        })
    }
    pub(crate) fn open(name: &CStr, write: bool) -> Result<Self> {
        // SAFETY: CStr is terminated and remains live through the open call.
        let pointer = unsafe { platform::open(name, write)? };
        if pointer.is_null() {
            return Err("unable to open GGUF filename".into());
        }
        Ok(Self {
            pointer,
            owned: true,
        })
    }
    fn remaining(&mut self) -> u64 {
        // Match the original CRT probes, including their EOF/error effects.
        let Ok(start) = (unsafe { platform::position(self.pointer) }) else {
            return 0;
        };
        if unsafe { platform::seek(self.pointer, 0, 2) } != 0 {
            let _ = unsafe { platform::seek(self.pointer, start, 0) };
            return 0;
        }
        let end = unsafe { platform::position(self.pointer) };
        let _ = unsafe { platform::seek(self.pointer, start, 0) };
        end.map_or(0, |end| end.wrapping_sub(start) as u64)
    }
    pub(crate) fn read_header(&mut self) -> Result<MetadataContext> {
        // The parser aligns relative to this start; native getters retain the
        // absolute data offset. Alignment never consumes padding through fread.
        let origin = unsafe { platform::position(self.pointer)? } as u64;
        let maximum = self.remaining();
        let mut physical_offset = origin;
        let pointer = self.pointer;
        MetadataContext::from_source_with_limits(
            |relative, output| {
                let absolute = origin.checked_add(relative).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "GGUF FILE offset overflow")
                })?;
                if physical_offset != absolute {
                    if absolute > i64::MAX as u64
                        || unsafe { platform::seek(pointer, absolute as i64, 0) } != 0
                    {
                        return Ok(0);
                    }
                    physical_offset = absolute;
                }
                // SAFETY: the stream is live/exclusive and output is writable
                // for the requested length. No pointer escapes this call.
                let received = unsafe { platform::read(pointer, output) };
                physical_offset =
                    physical_offset
                        .checked_add(received as u64)
                        .ok_or_else(|| {
                            io::Error::new(io::ErrorKind::InvalidData, "GGUF FILE cursor overflow")
                        })?;
                Ok(received)
            },
            0,
            maximum,
            origin,
            crate::gguf::registry::limits(),
        )
        .map_err(|error| error.to_string())
    }
    pub(crate) fn write_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        // SAFETY: this stream is live and exclusive; bytes remain live. A short
        // write is an error, without retrying, seeking, flushing or closing it.
        unsafe { platform::write(self.pointer, bytes) }
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if self.owned {
            // Filename wrappers close their own stream. Like the original,
            // their result describes writes before fclose's implicit flush.
            unsafe { platform::close(self.pointer) };
        }
    }
}

#[cfg(any(
    target_os = "windows",
    all(target_os = "linux", target_env = "gnu", target_pointer_width = "64")
))]
mod platform {
    use super::*;
    #[cfg(target_os = "linux")]
    use std::ffi::c_char;

    unsafe extern "C" {
        fn fread(output: *mut c_void, size: usize, count: usize, stream: *mut c_void) -> usize;
        fn fwrite(input: *const c_void, size: usize, count: usize, stream: *mut c_void) -> usize;
        fn fclose(stream: *mut c_void) -> i32;
        #[cfg(target_os = "windows")]
        fn _ftelli64(stream: *mut c_void) -> i64;
        #[cfg(target_os = "windows")]
        fn _fseeki64(stream: *mut c_void, offset: i64, origin: i32) -> i32;
        #[cfg(target_os = "windows")]
        fn _wfopen(name: *const u16, mode: *const u16) -> *mut c_void;
        #[cfg(target_os = "linux")]
        fn ftello(stream: *mut c_void) -> i64;
        #[cfg(target_os = "linux")]
        fn fseeko(stream: *mut c_void, offset: i64, origin: i32) -> i32;
        #[cfg(target_os = "linux")]
        fn fopen(name: *const c_char, mode: *const c_char) -> *mut c_void;
    }
    pub(super) unsafe fn position(stream: *mut c_void) -> Result<i64> {
        #[cfg(target_os = "windows")]
        let position = unsafe { _ftelli64(stream) };
        #[cfg(target_os = "linux")]
        let position = unsafe { ftello(stream) };
        if position < 0 {
            Err("unable to obtain GGUF FILE position".into())
        } else {
            Ok(position)
        }
    }
    pub(super) unsafe fn seek(stream: *mut c_void, offset: i64, origin: i32) -> i32 {
        #[cfg(target_os = "windows")]
        {
            unsafe { _fseeki64(stream, offset, origin) }
        }
        #[cfg(target_os = "linux")]
        {
            unsafe { fseeko(stream, offset, origin) }
        }
    }
    pub(super) unsafe fn open(name: &CStr, write: bool) -> Result<*mut c_void> {
        #[cfg(target_os = "windows")]
        {
            let text = name
                .to_str()
                .map_err(|_| "GGUF Windows filename is not UTF-8")?;
            let count = text
                .encode_utf16()
                .count()
                .checked_add(1)
                .ok_or("GGUF filename length overflow")?;
            let mut wide = Vec::new();
            wide.try_reserve_exact(count)
                .map_err(|_| "GGUF filename allocation failed")?;
            wide.extend(text.encode_utf16());
            wide.push(0);
            let mode = [
                u16::from(if write { b'w' } else { b'r' }),
                u16::from(b'b'),
                0,
            ];
            Ok(unsafe { _wfopen(wide.as_ptr(), mode.as_ptr()) })
        }
        #[cfg(target_os = "linux")]
        {
            let mode = if write { c"wb" } else { c"rb" };
            Ok(unsafe { fopen(name.as_ptr(), mode.as_ptr()) })
        }
    }
    pub(super) unsafe fn read(stream: *mut c_void, output: &mut [u8]) -> usize {
        unsafe { fread(output.as_mut_ptr().cast(), 1, output.len(), stream) }
    }
    pub(super) unsafe fn write(stream: *mut c_void, input: &[u8]) -> Result<()> {
        let written = unsafe { fwrite(input.as_ptr().cast(), 1, input.len(), stream) };
        if written == input.len() {
            Ok(())
        } else {
            Err("unable to write complete GGUF metadata to FILE".into())
        }
    }
    pub(super) unsafe fn close(stream: *mut c_void) {
        let _ = unsafe { fclose(stream) };
    }
}

#[cfg(not(any(
    target_os = "windows",
    all(target_os = "linux", target_env = "gnu", target_pointer_width = "64")
)))]
mod platform {
    use super::*;
    const UNSUPPORTED: &str =
        "GGUF FILE operations require the measured MSVC or 64-bit GNU CRT profile";
    pub(super) unsafe fn position(_: *mut c_void) -> Result<i64> {
        Err(UNSUPPORTED.into())
    }
    pub(super) unsafe fn seek(_: *mut c_void, _: i64, _: i32) -> i32 {
        -1
    }
    pub(super) unsafe fn open(_: &CStr, _: bool) -> Result<*mut c_void> {
        Err(UNSUPPORTED.into())
    }
    pub(super) unsafe fn read(_: *mut c_void, _: &mut [u8]) -> usize {
        0
    }
    pub(super) unsafe fn write(_: *mut c_void, _: &[u8]) -> Result<()> {
        Err(UNSUPPORTED.into())
    }
    pub(super) unsafe fn close(_: *mut c_void) {}
}
