//! Hybrid conversion fixtures share the same independent eight-token
//! logits-and-hidden comparison. The two model generators remain separate.
#[path = "../../../inference/tests/support/ssm_profile.rs"]
mod ssm_profile;
use super::support;
use llama_conformance::digest::{Sha256, sha256};
use llama_convert::Conversion;
use std::{io, path::Path};

pub fn check(
    cases: &[&str],
    name: &str,
    source: fn(&Path, &str),
    convert: fn(&Path, &str) -> llama_convert::Result<Conversion>,
    table: &str,
    cpu: &str,
) {
    use llama_gguf::{GgufSet, ShardLimits};
    use llama_inference::{LoadOptions, Model};
    use llama_model_runtime::{BatchToken, Context, ContextOptions};
    let tmp = support::Scratch::new();
    let tokens = [1, 4, 5, 11, 3, 7, 4, 15]
        .into_iter()
        .enumerate()
        .map(|(i, id)| BatchToken::token(0, i, id))
        .collect::<Vec<_>>();
    let host = ssm_profile::host();
    for &case in cases {
        let path = tmp.0.join(case).join(name);
        source(&path, case);
        for mode in ["vocab", "f32", "f16", "bf16", "q8"] {
            let output = convert(&path, mode).unwrap();
            let mut raw = Vec::new();
            output.write_to(&mut raw).unwrap();
            let key = format!("{case}\t{mode}\t{}\t{}", raw.len(), sha256(&raw));
            assert_eq!(table.lines().filter(|&l| l == key).count(), 1, "{key}");
            if mode == "vocab" {
                continue;
            }
            let files = GgufSet::from_bytes(raw, ShardLimits::default()).unwrap();
            let model = Model::load_from_gguf(
                files,
                &LoadOptions {
                    context_length: 512,
                    ..Default::default()
                },
            )
            .unwrap();
            let mut context =
                Context::new(model.runtime_model().unwrap(), ContextOptions::default()).unwrap();
            let rows = context.decode_batch(&tokens).unwrap();
            let values = rows
                .iter()
                .flat_map(|r| r.logits.as_ref().unwrap())
                .chain(rows.iter().flat_map(|r| r.embedding.as_ref().unwrap()));
            let bytes = values
                .flat_map(|x| {
                    assert!(x.is_finite());
                    x.to_le_bytes()
                })
                .collect::<Vec<_>>();
            assert_eq!(bytes.len(), 4 * 8 * (50257 + 32));
            if let Some(host) = host {
                let key = format!("{case}\t{mode}\t{host}\t{}", sha256(&bytes));
                assert_eq!(cpu.lines().filter(|&l| l == key).count(), 1, "{key}");
            }
        }
    }
}

#[derive(Default)]
pub struct StreamHash(pub u64, pub Sha256);
impl io::Write for StreamHash {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0 += bytes.len() as u64;
        self.1.update(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
