//! Streaming digests shared by model utilities and validation infrastructure.
#![forbid(unsafe_code)]
mod sha1;
mod sha256;
mod xxh64;
pub use sha1::Sha1;
pub use sha256::{Sha256, crc32, hash_reader, hex, sha256};
pub use xxh64::Xxh64;
