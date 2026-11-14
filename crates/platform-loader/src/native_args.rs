//! Byte labels used by the frozen native command-line programs.
//!
//! Unix labels retain the exact argument bytes. Windows labels use the active
//! ANSI code page, matching narrow CRT argv; path opening can still use the
//! original OsStr independently. No locale or code-page setting is changed.

use std::borrow::Cow;
use std::ffi::OsStr;
use std::io;

/// Return bytes for a native narrow-argv label without changing its path.
///
/// This may substitute or best-fit characters on Windows, exactly as the
/// system's narrow argument conversion does. Do not use the result to reopen
/// a path that was supplied as an OsStr.
pub fn label_bytes(value: &OsStr) -> io::Result<Cow<'_, [u8]>> {
    #[cfg(windows)]
    {
        windows::encode(value).map(Cow::Owned)
    }
    #[cfg(not(windows))]
    {
        Ok(Cow::Borrowed(value.as_encoded_bytes()))
    }
}

/// The code page used for narrow Windows argv labels in this process.
#[cfg(windows)]
pub fn active_windows_code_page() -> u32 {
    windows::code_page()
}

/// Resolve the path represented by narrow Windows CRT argument bytes.
///
/// This preserves active-code-page best-fit mappings used by narrow stdio.
#[cfg(windows)]
pub fn windows_narrow_path(value: &OsStr) -> io::Result<std::ffi::OsString> {
    windows::decode(&windows::encode(value)?)
}

#[cfg(windows)]
mod windows {
    use super::*;
    use std::os::windows::ffi::OsStrExt;
    use std::ptr;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetACP() -> u32;
        fn MultiByteToWideChar(
            code_page: u32,
            flags: u32,
            bytes: *const u8,
            byte_count: i32,
            wide: *mut u16,
            wide_count: i32,
        ) -> i32;
        fn WideCharToMultiByte(
            code_page: u32,
            flags: u32,
            wide: *const u16,
            wide_count: i32,
            bytes: *mut u8,
            byte_count: i32,
            default_character: *const u8,
            used_default_character: *mut i32,
        ) -> i32;
    }

    pub fn code_page() -> u32 {
        // SAFETY: GetACP has no arguments, output pointers or preconditions.
        unsafe { GetACP() }
    }

    pub fn encode(value: &OsStr) -> io::Result<Vec<u8>> {
        let count = value.encode_wide().count();
        if count == 0 {
            return Ok(Vec::new());
        }
        let wide_count = i32::try_from(count)
            .map_err(|_| io::Error::other("Windows argument exceeds the native length range"))?;
        let mut wide = Vec::new();
        wide.try_reserve_exact(count).map_err(io::Error::other)?;
        wide.extend(value.encode_wide());
        let page = code_page();
        // SAFETY: wide owns wide_count initialized UTF-16 code units. A null
        // destination with capacity zero requests only the necessary size;
        // default-character pointers may be null for every admitted code page.
        let size = unsafe {
            WideCharToMultiByte(
                page,
                0,
                wide.as_ptr(),
                wide_count,
                ptr::null_mut(),
                0,
                ptr::null(),
                ptr::null_mut(),
            )
        };
        if size <= 0 {
            return Err(io::Error::last_os_error());
        }
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(size as usize)
            .map_err(io::Error::other)?;
        bytes.resize(size as usize, 0);
        // SAFETY: both slices remain owned and disjoint, source length is
        // unchanged and the destination has exactly the queried capacity.
        let written = unsafe {
            WideCharToMultiByte(
                page,
                0,
                wide.as_ptr(),
                wide_count,
                bytes.as_mut_ptr(),
                size,
                ptr::null(),
                ptr::null_mut(),
            )
        };
        if written <= 0 {
            return Err(io::Error::last_os_error());
        }
        if written != size {
            return Err(io::Error::other(
                "Windows argument conversion changed its required length",
            ));
        }
        Ok(bytes)
    }
    pub fn decode(bytes: &[u8]) -> io::Result<std::ffi::OsString> {
        use std::os::windows::ffi::OsStringExt;
        if bytes.is_empty() {
            return Ok(std::ffi::OsString::new());
        }
        let byte_count = i32::try_from(bytes.len())
            .map_err(|_| io::Error::other("Windows path exceeds the native length range"))?;
        let page = code_page();
        // SAFETY: bytes owns byte_count initialized bytes. A null destination
        // with zero capacity requests a size; no storage is written.
        let size =
            unsafe { MultiByteToWideChar(page, 0, bytes.as_ptr(), byte_count, ptr::null_mut(), 0) };
        if size <= 0 {
            return Err(io::Error::last_os_error());
        }
        let mut wide = Vec::new();
        wide.try_reserve_exact(size as usize)
            .map_err(io::Error::other)?;
        wide.resize(size as usize, 0);
        // SAFETY: source and destination remain owned and disjoint; the
        // destination has the capacity returned by the first call.
        let written = unsafe {
            MultiByteToWideChar(page, 0, bytes.as_ptr(), byte_count, wide.as_mut_ptr(), size)
        };
        if written <= 0 {
            return Err(io::Error::last_os_error());
        }
        if written != size {
            return Err(io::Error::other(
                "Windows path conversion changed its required length",
            ));
        }
        Ok(std::ffi::OsString::from_wide(&wide))
    }
}
