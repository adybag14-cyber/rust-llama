//! Admission shared by the native FILE* entry point and the offset replay.
//! GgufSet has already adjusted every shard's data_offset for the container
//! prefix. Do not add it again. This is a compatibility check, not an mmap.
use crate::Result;
use llama_gguf::GgufSet;

pub(crate) fn check_auto(mode: i32, set: &GgufSet) -> Result<()> {
    if mode == -1 {
        let offset = set
            .shard_info(0)
            .ok_or("missing FILE GGUF layout")?
            .data_offset;
        if !offset.is_multiple_of(32) {
            return Err("FILE GGUF data must be 32-byte aligned in AUTO load mode".into());
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod capture {
    use super::*;
    use llama_behavior::json;
    use std::fs::File;
    use std::io::Write;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};

    pub struct Embedded(pub PathBuf);
    impl Drop for Embedded {
        fn drop(&mut self) {
            std::fs::remove_file(&self.0).unwrap();
        }
    }

    pub fn embedded(data: &[u8], prefix: usize, suffix: bool) -> Embedded {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "llama-stream-oracle-{}-{}.bin",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let storage = File::create_new(&path).unwrap();
        let owned = Embedded(path);
        let mut file = storage;
        file.write_all(&vec![0xa7; prefix]).unwrap();
        file.write_all(data).unwrap();
        if suffix {
            file.write_all(&(0_u8..64).collect::<Vec<_>>()).unwrap();
        }
        drop(file);
        owned
    }

    #[test]
    fn measured_file_stream_prefixes_select_alignment_only_in_auto_mode() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/ffi");
        let inputs = [
            ("llama", "adapters/inputs/model-four.gguf"),
            ("bert", "encoder/plain.gguf"),
        ];
        for text in [
            include_str!("../../../fixtures/ffi/file-pointer/gnu-reference.json"),
            include_str!("../../../fixtures/ffi/file-pointer/msvc-reference.json"),
        ] {
            let reference = json::parse(text).unwrap();
            let cases = reference.get("models").unwrap().as_array().unwrap();
            assert_eq!(cases.len(), 48);
            let mut seen = std::collections::BTreeSet::new();
            let mut rejected = 0;
            for (family, filename) in inputs {
                let input = std::fs::read(root.join(filename)).unwrap();
                let origin = GgufSet::from_bytes(input.clone(), Default::default()).unwrap();
                let offset = origin.shard_info(0).unwrap().data_offset;
                for prefix in [0usize, 1, 16, 31, 32, 64, 77] {
                    let temporary = embedded(&input, prefix, true);
                    let file = File::open(&temporary.0).unwrap();
                    let set =
                        GgufSet::from_file_at(file, prefix as u64, Default::default()).unwrap();
                    assert_eq!(
                        set.shard_info(0).unwrap().data_offset,
                        offset + prefix as u64
                    );
                    // A double-counted 16-byte prefix would masquerade as aligned.
                    if prefix == 16 {
                        assert!(check_auto(-1, &set).is_err());
                        assert!(check_auto(0, &set).is_ok());
                        continue;
                    }
                    for c in cases {
                        if c.get("family").unwrap().as_str() != Some(family)
                            || c.get("prefix").unwrap().as_u64() != Some(prefix as u64)
                        {
                            continue;
                        }
                        let mode = i32::try_from(c.get("mode").unwrap().as_i64().unwrap()).unwrap();
                        assert!(matches!(mode, -1 | 0));
                        let vocab = c.get("vocab_only").unwrap().as_bool().unwrap();
                        assert!(seen.insert((family, prefix, mode, vocab)));
                        let loaded = c.get("loaded").unwrap().as_bool().unwrap();
                        assert_eq!(check_auto(mode, &set).is_ok(), loaded);
                        rejected += usize::from(!loaded);
                    }
                }
            }
            assert_eq!((seen.len(), rejected), (48, 12));
        }
    }
}
