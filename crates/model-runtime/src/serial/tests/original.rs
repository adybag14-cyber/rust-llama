//! Matching-host replay of every independently captured original rotary row.
//!
//! Install as `serial/tests/original.rs` only with the complete original corpus,
//! generated SHA catalogue and activation patch. Missing files are failures.
//! The matrices used to construct the validated model are test scaffolding and
//! are never evaluated here. All rotary operands/parameters come from the
//! pinned original capture; the call is the actual inference adapter.
use super::*;
use llama_digest::sha256;
use std::{collections::BTreeSet, fs, path::Path};

struct Case {
    name: &'static str,
    architecture: &'static str,
    architecture_id: usize,
    model_bytes: u64,
    model_sha256: &'static str,
    msvc_logits_bytes: u64,
    msvc_logits_sha256: &'static str,
    msvc_rope_bytes: u64,
    msvc_rope_sha256: &'static str,
    gnu_logits_bytes: u64,
    gnu_logits_sha256: &'static str,
    gnu_rope_bytes: u64,
    gnu_rope_sha256: &'static str,
}

// Generated only from the two successful original-provider reports. There is
// deliberately no empty fallback, environment override, or ignored test.
include!("data/serial_original_cases.rs");

#[derive(Clone, Copy)]
enum Profile {
    Msvc,
    Gnu,
}
impl Profile {
    fn current() -> Self {
        if cfg!(all(
            target_arch = "x86_64",
            target_os = "windows",
            target_env = "msvc"
        )) {
            Self::Msvc
        } else if cfg!(all(
            target_arch = "x86_64",
            target_os = "linux",
            target_env = "gnu"
        )) {
            Self::Gnu
        } else {
            panic!("serial original profiles require x86_64 MSVC or GNU/Linux");
        }
    }
    fn name(self) -> &'static str {
        match self {
            Self::Msvc => "msvc",
            Self::Gnu => "gnu",
        }
    }
    fn rope_pin(self, case: &Case) -> (u64, &'static str) {
        match self {
            Self::Msvc => (case.msvc_rope_bytes, case.msvc_rope_sha256),
            Self::Gnu => (case.gnu_rope_bytes, case.gnu_rope_sha256),
        }
    }
}

fn check_digest(digest: &str) {
    assert!(
        digest.len() == 64
            && digest
                .bytes()
                .all(|value| value.is_ascii_digit() || (b'a'..=b'f').contains(&value)),
        "complete lowercase original SHA-256 required"
    );
}

fn pinned(path: &Path, count: u64, digest: &str) -> Vec<u8> {
    check_digest(digest);
    assert!((1..=8 * 1024 * 1024).contains(&count));
    let metadata = fs::metadata(path)
        .unwrap_or_else(|error| panic!("required original {}: {error}", path.display()));
    assert!(metadata.is_file(), "{} is not a file", path.display());
    assert_eq!(metadata.len(), count, "{} original size", path.display());
    let bytes = fs::read(path)
        .unwrap_or_else(|error| panic!("required original {}: {error}", path.display()));
    assert_eq!(bytes.len() as u64, count, "{} read size", path.display());
    assert_eq!(
        sha256(&bytes),
        digest,
        "{} original SHA-256",
        path.display()
    );
    bytes
}

struct Reader<'a> {
    bytes: &'a [u8],
    position: usize,
}
impl<'a> Reader<'a> {
    fn take(&mut self, count: usize) -> &'a [u8] {
        let end = self.position.checked_add(count).expect("capture offset");
        let value = self
            .bytes
            .get(self.position..end)
            .expect("complete original capture record");
        self.position = end;
        value
    }
    fn word(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().unwrap())
    }
    fn count(&mut self) -> usize {
        self.word() as usize
    }
    fn flag(&mut self) -> bool {
        match self.word() {
            0 => false,
            1 => true,
            _ => panic!("original boolean outside 0/1"),
        }
    }
    fn float(&mut self) -> f32 {
        let value = f32::from_bits(self.word());
        assert!(value.is_finite(), "finite original rotary operand");
        value
    }
    fn floats(&mut self, count: usize) -> Vec<f32> {
        assert!(count <= 512, "bounded original rotary vector");
        (0..count).map(|_| self.float()).collect()
    }
    fn finish(self) {
        assert_eq!(
            self.position,
            self.bytes.len(),
            "exact original capture EOF"
        );
    }
}

#[derive(Debug, Clone, Copy)]
struct Geometry {
    width: usize,
    vocabulary: usize,
    layers: usize,
    heads: usize,
    kv_heads: usize,
    feed_forward: usize,
}
impl Geometry {
    fn read(reader: &mut Reader<'_>) -> Self {
        let geometry = Self {
            width: reader.count(),
            vocabulary: reader.count(),
            layers: reader.count(),
            heads: reader.count(),
            kv_heads: reader.count(),
            feed_forward: reader.count(),
        };
        assert!((2..=256).contains(&geometry.width));
        assert_eq!(geometry.vocabulary, 512);
        assert!((1..=5).contains(&geometry.layers));
        assert!((1..=8).contains(&geometry.heads));
        assert!((1..=geometry.heads).contains(&geometry.kv_heads));
        assert!(geometry.width.is_multiple_of(geometry.heads));
        assert!(geometry.heads.is_multiple_of(geometry.kv_heads));
        assert!((geometry.width / geometry.heads).is_multiple_of(2));
        assert!((1..=512).contains(&geometry.feed_forward));
        geometry
    }
}

#[derive(Debug, PartialEq, Eq)]
struct RotaryIdentity {
    original_context: usize,
    yarn: bool,
    base: u32,
    frequency_scale: u32,
    metadata_gain: u32,
    context_gain: u32,
    factors: Vec<u32>,
}
impl RotaryIdentity {
    fn read(reader: &mut Reader<'_>, head: usize, family: SerialFamily) -> Self {
        let original_context = reader.count();
        let yarn = reader.flag();
        let base = reader.float().to_bits();
        let frequency_scale = reader.float().to_bits();
        let metadata_gain = reader.float().to_bits();
        let context_gain = reader.float().to_bits();
        let factor_count = reader.count();
        assert!(factor_count == 0 || factor_count == head / 2);
        assert!(factor_count == 0 || family.permits_factors());
        let factors = reader.floats(factor_count);
        assert!(factors.iter().all(|value| *value != 0.0));
        Self {
            original_context,
            yarn,
            base,
            frequency_scale,
            metadata_gain,
            context_gain,
            factors: bits(&factors),
        }
    }
    fn model(&self, family: SerialFamily, geometry: Geometry, enabled: bool) -> SerialModel {
        let mut c = config(family);
        c.vocabulary = geometry.vocabulary;
        c.width = geometry.width;
        c.feed_forward = geometry.feed_forward;
        c.heads = geometry.heads;
        c.kv_heads = geometry.kv_heads;
        c.max_context = 64;
        c.rope = SerialRope {
            dimensions: geometry.width / geometry.heads,
            base: f32::from_bits(self.base),
            frequency_scale: f32::from_bits(self.frequency_scale),
            attention_factor: f32::from_bits(self.metadata_gain),
            original_context: self.original_context,
            yarn: self.yarn,
        };
        c.rope_enabled = enabled;
        let mut w = weights(&c, geometry.layers);
        w.rope_factors = (!self.factors.is_empty()).then(|| {
            self.factors
                .iter()
                .map(|&word| f32::from_bits(word))
                .collect()
        });
        SerialModel::new(c, w).expect("original rotary geometry and owned parameters")
    }
}

#[derive(Default)]
struct Metrics {
    traces: usize,
    words: usize,
    disabled_traces: usize,
    disabled_words: usize,
}

fn replay(case: &Case, family: SerialFamily, profile: Profile, root: &Path) -> Metrics {
    // Bind the helper capture to the same immutable model used by the separate
    // complete-model test. Drop model bytes before reading the helper file.
    drop(pinned(
        &root.join("models").join(format!("{}.gguf", case.name)),
        case.model_bytes,
        case.model_sha256,
    ));
    let (size, digest) = profile.rope_pin(case);
    let bytes = pinned(
        &root
            .join(profile.name())
            .join(format!("{}.rope.bin", case.name)),
        size,
        digest,
    );
    let mut reader = Reader {
        bytes: &bytes,
        position: 0,
    };
    assert_eq!(reader.take(8), b"SER9RP1\0", "{} magic", case.name);
    assert_eq!(reader.count(), case.architecture_id, "{} family", case.name);
    let geometry = Geometry::read(&mut reader);
    let head = geometry.width / geometry.heads;
    let helper_layers: &[usize] = if family == SerialFamily::SmolLM3 {
        assert_eq!(geometry.layers, 5, "all SmolLM3 originals have five layers");
        &[0, 3, 4]
    } else {
        &[0]
    };
    assert_eq!(reader.count(), helper_layers.len() * 3);
    let expected_mode = if matches!(
        family,
        SerialFamily::Exaone | SerialFamily::Orion | SerialFamily::CodeShell
    ) {
        2
    } else {
        0
    };
    let mut first: Option<RotaryIdentity> = None;
    let mut actual_model: Option<SerialModel> = None;
    let mut metrics = Metrics::default();
    for &layer in helper_layers {
        for position in [3, 19, 47] {
            assert_eq!(reader.count(), layer, "{} ordered layer", case.name);
            assert_eq!(reader.count(), head, "{} head geometry", case.name);
            assert_eq!(reader.count(), 2, "{} input heads", case.name);
            assert_eq!(reader.count(), position, "{} absolute position", case.name);
            let enabled = reader.flag();
            assert_eq!(reader.word(), expected_mode, "{} pairing", case.name);
            let identity = RotaryIdentity::read(&mut reader, head, family);
            if let Some(first) = &first {
                assert_eq!(first, &identity, "{} shared rotary owner", case.name);
            } else {
                // Every first trace is layer zero, where only Granite can be
                // globally disabled. SmolLM3's later skip is derived by policy.
                assert!(enabled || family == SerialFamily::Granite);
                actual_model = Some(identity.model(family, geometry, enabled));
                first = Some(identity);
            }
            let model = actual_model.as_ref().unwrap();
            assert_eq!(
                model.policy.rotates(layer),
                enabled,
                "{} skip rule",
                case.name
            );
            assert_eq!(model.policy.rotary_mode as u32, expected_mode);
            assert_eq!(
                model
                    .config()
                    .rope
                    .options(model.policy.rotary_mode)
                    .attention_factor
                    .to_bits(),
                first.as_ref().unwrap().context_gain,
                "{} {} source context gain",
                case.name,
                profile.name(),
            );
            let count = head * 2;
            assert_eq!(reader.count(), count, "{} input length", case.name);
            let input = reader.floats(count);
            assert_eq!(input[0].to_bits(), (-0.0f32).to_bits());
            assert_eq!(input[3].to_bits(), 0.0f32.to_bits());
            assert_eq!(reader.count(), count, "{} output length", case.name);
            let expected = reader.floats(count);
            let input_bits = bits(&input);
            let expected_bits = bits(&expected);
            let before_factors = model.weights().rope_factors.as_deref().map(bits);
            let actual = model
                .rotary_projection(layer, &input, position)
                .unwrap_or_else(|error| {
                    panic!(
                        "{} {} layer {layer} position {position}: {error}",
                        case.name,
                        profile.name()
                    )
                });
            assert_eq!(bits(&input), input_bits, "{} immutable input", case.name);
            assert_eq!(
                model.weights().rope_factors.as_deref().map(bits),
                before_factors,
                "{} immutable shared factors",
                case.name,
            );
            assert_eq!(
                bits(&actual),
                expected_bits,
                "{} {} layer {layer} position {position}: actual inference adapter",
                case.name,
                profile.name(),
            );
            if !enabled {
                assert_eq!(
                    expected_bits, input_bits,
                    "{} original NoPE bits",
                    case.name
                );
                metrics.disabled_traces += 1;
                metrics.disabled_words += count;
            }
            metrics.traces += 1;
            metrics.words += count;
        }
    }
    reader.finish();
    metrics
}

#[test]
fn frozen_original_rotary_rows_match_actual_adapter_bits() {
    // Frozen cases.json SHA-256:
    // 7a98908a57776fb0d259e28208c11f8f1b2d25014e8d47ed9528106aa77ec4f7
    assert_eq!(CASES.len(), 119);
    let profile = Profile::current();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/inference/serial");
    let mut names = BTreeSet::new();
    let mut family_counts = [0; 9];
    let mut total = Metrics::default();
    for case in CASES {
        assert!(
            !case.name.is_empty()
                && case.name.bytes().all(|value| value.is_ascii_lowercase()
                    || value.is_ascii_digit()
                    || value == b'-')
        );
        assert!(names.insert(case.name), "unique original case name");
        let family_index = FAMILIES
            .iter()
            .position(|family| family.name() == case.architecture)
            .expect("closed original architecture name");
        let family = FAMILIES[family_index];
        assert_eq!(case.architecture_id, family.architecture_index());
        assert!(case.name.starts_with(&format!("{}-", family.name())));
        assert!((1..=8 * 1024 * 1024).contains(&case.model_bytes));
        assert_eq!(case.msvc_logits_bytes, 33004);
        assert_eq!(case.gnu_logits_bytes, 33004);
        assert_eq!(case.msvc_rope_bytes, case.gnu_rope_bytes);
        assert!((40..=1024 * 1024).contains(&case.msvc_rope_bytes));
        for digest in [
            case.model_sha256,
            case.msvc_logits_sha256,
            case.msvc_rope_sha256,
            case.gnu_logits_sha256,
            case.gnu_rope_sha256,
        ] {
            check_digest(digest);
        }
        let metrics = replay(case, family, profile, &root);
        family_counts[family_index] += 1;
        total.traces += metrics.traces;
        total.words += metrics.words;
        total.disabled_traces += metrics.disabled_traces;
        total.disabled_words += metrics.disabled_words;
    }
    assert_eq!(family_counts, [15, 10, 17, 11, 17, 15, 12, 10, 12]);
    assert_eq!(total.traces, 423);
    assert_eq!(total.words, 6900);
    assert_eq!(total.disabled_traces, 36);
    assert_eq!(total.disabled_words, 588);
}
