//! Share ABI metadata owners rather than maintaining a second, incompatible
//! class of handles for the virtual-model path.
pub(super) use crate::GgufContext as Metadata;
pub(super) use crate::gguf::registry::limits;
use crate::{GgufContext as MetadataHandle, Result};
use std::sync::Arc;

pub(super) fn get<T>(p: *mut T) -> Result<Arc<Metadata>> {
    let metadata = crate::gguf::registry::get(p.cast::<MetadataHandle>())?;
    // A native header may retain embedded NULs on the wire. Model lookup
    // must never interpret two distinct wire keys as the same C string.
    if metadata.fields().iter().any(|(key, _)| key.contains(&0)) {
        return Err("embedded NUL in user metadata key".into());
    }
    if metadata.metadata().tensors().iter().any(|entry| {
        let name = entry.name_c_bytes();
        name[..name.len() - 1].contains(&0)
    }) {
        return Err("embedded NUL in tensor name".into());
    }
    Ok(metadata)
}
