use llama_gguf::{Endian, GgufSet, Limits, RawGguf, ShardLimits, endian::swap_blocks};
use llama_quant::DType;
use std::io::Cursor;

const LE: &[u8] = include_bytes!("../../../fixtures/gguf/endian/all28.le.gguf");
const BE: &[u8] = include_bytes!("../../../fixtures/gguf/endian/all28.be.gguf");

#[test]
fn all_supported_payloads_match_independent_python_conversion() {
    let mut little = RawGguf::read(Cursor::new(LE), Limits::default()).unwrap();
    let mut big = RawGguf::read(Cursor::new(BE), Limits::default()).unwrap();
    assert_eq!(little.endian, Endian::Little);
    assert_eq!(big.endian, Endian::Big);
    assert_eq!(little.tensors, big.tensors);
    assert_eq!(little.tensors.len(), 28);
    let mut owned = GgufSet::from_bytes(BE.to_vec(), ShardLimits::default()).unwrap();
    for i in 0..little.tensors.len() {
        let dtype = little.tensors[i].dtype;
        let label = little.tensors[i].name.clone();
        let name = std::str::from_utf8(&label).unwrap();
        let raw = little.read_tensor_by_index(i).unwrap();
        let encoded = big.read_tensor_by_index(i).unwrap();
        assert_eq!(raw.len(), 21 * dtype.type_size());
        let mut swapped = raw.clone();
        swap_blocks(dtype, &mut swapped).unwrap();
        assert_eq!(swapped, encoded, "{dtype:?}");
        swap_blocks(dtype, &mut swapped).unwrap();
        assert_eq!(swapped, raw);
        assert_eq!(owned.read_tensor(name).unwrap(), encoded);
        assert_eq!(owned.read_tensor_le(name).unwrap(), raw);
        // The corpus intentionally includes arbitrary float bit patterns, including NaNs.
        // Compare words, not PartialEq or numerical tolerances.
        let words = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        let expected = little.read_f32(name.as_bytes()).unwrap();
        let actual = big.read_f32(name.as_bytes()).unwrap();
        assert_eq!(words(actual), words(expected), "{name}");
    }
}

#[test]
fn unsupported_or_partial_blocks_never_mutate_the_callers_buffer() {
    let mut total = 0;
    for dtype in DType::supported() {
        let width = dtype.type_size();
        let mut buf: Vec<u8> = (0..2 * width).map(|i| i as u8).collect();
        let original = buf.clone();
        if width != 1 {
            assert!(swap_blocks(dtype, &mut buf[..2 * width - 1]).is_err());
            assert_eq!(buf, original);
        }
        if let Err(e) = swap_blocks(dtype, &mut buf) {
            assert!(matches!(e, llama_gguf::Error::Unsupported(_)));
            assert_eq!(buf, original);
            total += 1;
        }
    }
    assert_eq!(total, 9);
}

#[test]
fn whole_files_match_byte_for_byte_including_noncanonical_header_bits() {
    for (src, target, expected) in [
        (LE, Endian::Big, BE),
        (BE, Endian::Little, LE),
        (LE, Endian::Little, LE),
        (BE, Endian::Big, BE),
    ] {
        let mut out = Vec::new();
        let result = llama_gguf::endian::convert(Cursor::new(src), &mut out, target).unwrap();
        assert_eq!(result.tensors, 28);
        assert_eq!(result.bytes, 29387);
        assert_eq!(result.target, target);
        assert!(
            out == expected,
            "first difference at {:?}",
            out.iter().zip(expected).position(|(a, b)| a != b)
        );
    }
    // The wire transfers must not depend on a v3 writer's layout.
    let mut v2 = LE.to_vec();
    v2[4..8].copy_from_slice(&2u32.to_le_bytes());
    let mut expected = BE.to_vec();
    expected[4..8].copy_from_slice(&2u32.to_be_bytes());
    let mut out = Vec::new();
    llama_gguf::endian::convert(Cursor::new(v2), &mut out, Endian::Big).unwrap();
    assert_eq!(out, expected);
}

#[test]
fn unsupported_final_tensor_and_short_sources_are_rejected_before_write() {
    use llama_gguf::{TensorData, write};
    let mut data = Vec::new();
    write(
        &mut data,
        &Default::default(),
        &[
            TensorData {
                name: "ok",
                dimensions: &[32],
                dtype: DType::Q4_0,
                data: &[1; 18],
            },
            TensorData {
                name: "reject",
                dimensions: &[32],
                dtype: DType::Q8_1,
                data: &[2; 36],
            },
        ],
    )
    .unwrap();
    let mut out = Vec::new();
    let error = llama_gguf::endian::convert(Cursor::new(&data), &mut out, Endian::Big).unwrap_err();
    assert!(matches!(error, llama_gguf::Error::Unsupported(_)));
    assert!(out.is_empty());
    let error =
        llama_gguf::endian::convert(Cursor::new(&LE[..LE.len() - 200]), &mut out, Endian::Big)
            .unwrap_err();
    assert!(matches!(error, llama_gguf::Error::Invalid(_)));
    assert!(out.is_empty());
    let mut full = [0u8; 23];
    assert!(matches!(
        llama_gguf::endian::convert(Cursor::new(LE), &mut full[..], Endian::Big),
        Err(llama_gguf::Error::Io(_))
    ));
}

#[test]
fn streaming_crosses_non_block_aligned_buffer_boundaries() {
    let n = 17_013;
    let mut input = Vec::new();
    let blocks: Vec<u8> = (0..n * 22).map(|i| (i * 23) as u8).collect();
    llama_gguf::write(
        &mut input,
        &Default::default(),
        &[llama_gguf::TensorData {
            name: "packed",
            dimensions: &[32, n as u64],
            dtype: DType::Q5_0,
            data: &blocks,
        }],
    )
    .unwrap();
    let mut output = Vec::new();
    llama_gguf::endian::convert(Cursor::new(&input), &mut output, Endian::Big).unwrap();
    let mut decoded = RawGguf::read(Cursor::new(&output), Limits::default()).unwrap();
    let data = decoded.read_tensor(b"packed").unwrap();
    assert_eq!(data.len(), blocks.len());
    for (a, b) in blocks
        .as_chunks::<22>()
        .0
        .iter()
        .zip(data.as_chunks::<22>().0)
    {
        assert_eq!(&[a[1], a[0], a[5], a[4], a[3], a[2]], &b[..6]);
        assert_eq!(&a[6..], &b[6..]);
    }
}

#[test]
fn cli_never_overwrites_source_or_existing_target_even_through_aliases() {
    use std::{fs, path::PathBuf, process::Command};
    struct Scratch(PathBuf);
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let dir = std::env::temp_dir().join(format!("gguf-endian-cli-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let tmp = Scratch(dir);
    let input = tmp.0.join("in.gguf");
    let output = tmp.0.join("out.gguf");
    let alias = tmp.0.join("alias.gguf");
    fs::write(&input, LE).unwrap();
    fs::hard_link(&input, &alias).unwrap();
    let bin = env!("CARGO_BIN_EXE_gguf-convert-endian");
    let dry = Command::new(bin)
        .arg("--dry-run")
        .arg(&input)
        .arg("big")
        .output()
        .unwrap();
    assert!(dry.status.success());
    assert!(String::from_utf8_lossy(&dry.stdout).contains("28 tensors, 29387 bytes"));
    assert_eq!(fs::read_dir(&tmp.0).unwrap().count(), 2);
    for path in [&input, &alias] {
        let result = Command::new(bin)
            .arg(&input)
            .arg("big")
            .arg(path)
            .output()
            .unwrap();
        assert!(!result.status.success());
        assert_eq!(fs::read(path).unwrap(), LE);
    }
    let first = Command::new(bin)
        .arg(&input)
        .arg("big")
        .arg(&output)
        .output()
        .unwrap();
    assert!(first.status.success(), "{:?}", first.stderr);
    let second = Command::new(bin)
        .arg(&input)
        .arg("little")
        .arg(&output)
        .output()
        .unwrap();
    assert!(!second.status.success());
    assert_eq!(fs::read(&input).unwrap(), LE);
    assert_eq!(fs::read(&output).unwrap(), BE);
    assert_eq!(fs::read_dir(&tmp.0).unwrap().count(), 3);
}
