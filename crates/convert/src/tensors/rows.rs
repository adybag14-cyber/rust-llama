//! A large embedding need not allocate a second, decoded copy of the
//! entire table. Cast at complete row boundaries; packed blocks never
//! span rows. Leave composite transforms on the whole-component path.
use super::{SourceProfile, SourceType, Tensor, WorkBudget, codec};
use crate::{Error, Limits, Result};
use llama_checkpoint::Checkpoint;
use std::io::{Read, Write};
impl Tensor {
    pub(crate) fn write_payload(
        &self,
        out: &mut impl Write,
        checkpoint: &Checkpoint,
        profile: SourceProfile,
        limits: &Limits,
    ) -> Result<()> {
        if let [p] = self.parts.as_slice()
            && p.input_bytes >= 2 * 1024 * 1024
            && p.input_bytes == p.stored_bytes
            && p.shape == self.shape
            && self.shape.len() == 2
            && p.heads.is_none()
            && p.stripe.is_none()
            && p.scale.is_none()
            && !p.shift_norm
            && p.transform.is_identity()
            && matches!(
                p.source,
                SourceType::F16 | SourceType::Bf16 | SourceType::F32
            )
            && codec::working_type(p.source)? == self.work
        {
            return self.write_rows(out, checkpoint, profile, limits);
        }
        let encoded = self.encode(checkpoint, profile, limits)?;
        out.write_all(&encoded)?;
        Ok(())
    }
    fn write_rows(
        &self,
        out: &mut impl Write,
        checkpoint: &Checkpoint,
        profile: SourceProfile,
        limits: &Limits,
    ) -> Result<()> {
        let p = &self.parts[0];
        let rows = usize::try_from(self.shape[0]).map_err(|_| Error::Limit("row count"))?;
        let width = usize::try_from(self.shape[1]).map_err(|_| Error::Limit("row width"))?;
        let size = || Error::Limit("row conversion size");
        let input = width
            .checked_mul(p.source.bits() as usize / 8)
            .ok_or_else(size)?;
        let (work, prepared) = codec::prepared_len(p.source, input, false)?;
        let encoded = codec::encoded_len(work, prepared, width, self.dtype)?;
        if input == 0
            || rows == 0
            || rows.checked_mul(input) != Some(p.stored_bytes)
            || rows.checked_mul(encoded) != Some(self.encoded_bytes)
        {
            return Err(Error::Invalid("row conversion geometry"));
        }
        let per_row = input
            .checked_add(prepared)
            .and_then(|n| n.checked_add(encoded))
            .ok_or_else(size)?;
        // Do not split a target block or force half-to-float promotion. In
        // particular a Linux Torch F16 cat can have a profile-specific NaN
        // tail that would change if independently promoted in each chunk.
        let chunk = rows
            .min((1024 * 1024 / input).max(1))
            .min(limits.max_working_bytes / per_row);
        if chunk == 0 {
            return Err(Error::Limit("row conversion working allocations"));
        }
        let mut budget = WorkBudget {
            allocated: 0,
            max: limits.max_working_bytes,
        };
        let mut raw = budget.buffer(input * chunk)?;
        let mut tmp = budget.buffer(prepared * chunk)?;
        let mut output = budget.buffer(encoded * chunk)?;
        let mut reader = checkpoint
            .file(p.file)
            .ok_or(Error::Invalid("row tensor owner"))?
            .1
            .reader(p.tensor)?;
        if reader.len() != p.stored_bytes as u64 {
            return Err(Error::Invalid("typed source range changed"));
        }
        for first in (0..rows).step_by(chunk) {
            let n = chunk.min(rows - first);
            let raw = &mut raw[..n * input];
            let tmp = &mut tmp[..n * prepared];
            let data = &mut output[..n * encoded];
            reader.read_exact(raw)?;
            codec::prepare_into_with_profile(p.source, raw, false, profile, tmp)?;
            let result =
                codec::encode_into_with_profile(work, tmp, width, self.dtype, profile, data);
            match result {
                Err(codec::CodecError::UnverifiedNonfiniteProfile { index }) => {
                    return Err(codec::CodecError::UnverifiedNonfiniteProfile {
                        index: first * width + index,
                    }
                    .into());
                }
                other => other?,
            }
            out.write_all(data)?;
        }
        Ok(())
    }
}
