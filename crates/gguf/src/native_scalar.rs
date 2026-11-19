//! Frozen x64 scalar metadata string policies, implemented entirely in Rust.
//!
//! Extracted without arithmetic changes from the independently qualified FFI
//! policy. Its existing complete original IEEE-pattern tests exercise this
//! shared implementation through the FFI re-export. This is C-locale C++17
//! std::to_string behavior, not shortest decimal display.
use std::fmt::Write;

type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    Msvc,
    Gnu,
}

/// The two frozen native ABI profiles for which original evidence is retained.
pub fn current_profile() -> Option<Profile> {
    if cfg!(all(
        target_arch = "x86_64",
        target_os = "windows",
        target_env = "msvc"
    )) {
        Some(Profile::Msvc)
    } else if cfg!(all(
        target_arch = "x86_64",
        target_os = "linux",
        target_env = "gnu"
    )) {
        Some(Profile::Gnu)
    } else {
        None
    }
}

pub fn format_f32(value: f32, profile: Profile) -> Result<String> {
    // std::to_string(float) promotes to double; that conversion quiets sNaNs.
    // Preserve this explicitly instead of relying on target FP exceptions.
    let bits = value.to_bits();
    if value.is_nan() {
        let negative = bits >> 31 != 0;
        return Ok(if profile == Profile::Msvc && bits == 0xffc0_0000 {
            "-nan(ind)"
        } else if negative {
            "-nan"
        } else {
            "nan"
        }
        .into());
    }
    format_f64(value as f64, profile)
}
pub fn format_f64(value: f64, profile: Profile) -> Result<String> {
    let bits = value.to_bits();
    if value.is_nan() {
        let sign = if bits >> 63 != 0 { "-" } else { "" };
        let spelling = if profile == Profile::Msvc {
            if bits == 0xfff8_0000_0000_0000 {
                return Ok("-nan(ind)".into());
            }
            if bits & (1 << 51) == 0 {
                "nan(snan)"
            } else {
                "nan"
            }
        } else {
            "nan"
        };
        return Ok(format!("{sign}{spelling}"));
    }
    let mut text = String::new();
    text.try_reserve_exact(317)
        .map_err(|_| "metadata float formatting allocation")?;
    write!(text, "{value:.6}").map_err(|_| "metadata float formatting failed")?;
    if text.len() > 317 {
        return Err("metadata float format exceeds its IEEE bound".into());
    }
    Ok(text)
}
