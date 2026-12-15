//! Rust GGUF handles, shared across the C metadata API and virtual model construction.
//! A reader clones a lease, never a raw handle. A writer needs exclusive ownership;
//! no registry lock spans a caller callback, a model build, or FILE I/O.
use super::*;
use llama_gguf::{Error, Limits};
use std::{
    collections::BTreeMap,
    ops::{Deref, DerefMut},
    sync::{Arc, Mutex, MutexGuard},
};

pub(crate) fn limits() -> Limits {
    Limits {
        max_metadata_bytes: 32 * 1024 * 1024,
        max_tensors: 8192,
        max_metadata_entries: 32768,
        max_total_values: 1_000_000,
        ..Limits::default()
    }
}

type Handles = BTreeMap<usize, Arc<GgufContext>>;
static HANDLES: Mutex<Handles> = Mutex::new(BTreeMap::new());
const UNKNOWN: &str = "unknown Rust GGUF metadata handle";
fn registry() -> Result<MutexGuard<'static, Handles>> {
    HANDLES
        .lock()
        .map_err(|_| "GGUF registry unavailable".into())
}

pub(super) fn register(context: GgufContext) -> Result<*mut GgufContext> {
    let owned = Arc::new(context);
    let handle = Arc::as_ptr(&owned).cast_mut();
    registry()?.insert(handle.addr(), owned);
    Ok(handle)
}

pub(super) fn free(handle: *mut GgufContext) -> Result<()> {
    if !handle.is_null() {
        let owned = registry()?.remove(&handle.addr()).ok_or(UNKNOWN)?;
        // Readers hold their own leases; any outstanding model build stays valid.
        drop(owned);
    }
    Ok(())
}

pub(crate) fn get(handle: *const GgufContext) -> Result<Arc<GgufContext>> {
    registry()?
        .get(&handle.addr())
        .cloned()
        .ok_or_else(|| UNKNOWN.into())
}

/// The map cannot change between checking ownership and dropping this guard.
pub(super) struct Edit {
    lock: MutexGuard<'static, Handles>,
    key: usize,
}

impl Deref for Edit {
    type Target = GgufContext;
    fn deref(&self) -> &Self::Target {
        &self.lock[&self.key]
    }
}
impl DerefMut for Edit {
    fn deref_mut(&mut self) -> &mut Self::Target {
        Arc::get_mut(
            self.lock
                .get_mut(&self.key)
                .expect("guarded handle remains registered"),
        )
        .expect("guarded handle remains exclusive")
    }
}

pub(super) fn edit(handle: *mut GgufContext) -> Result<Edit> {
    let mut lock = registry()?;
    let key = handle.addr();
    let owner = lock.get_mut(&key).ok_or(UNKNOWN)?;
    Arc::get_mut(owner)
        .ok_or("cannot modify GGUF metadata during model construction or while reading")?;
    Ok(Edit { lock, key })
}

#[derive(Default, Clone, Copy)]
pub(super) struct Budget {
    bytes: usize,
    values: usize,
}

impl Budget {
    fn charge(self, key: &[u8], value: &RawValue) -> llama_gguf::Result<Self> {
        let values = value.as_array().unwrap_or_else(|| slice::from_ref(value));
        let count = values.len();
        let bytes = values
            .iter()
            .try_fold(key.len() + 24, |n, v| {
                n.checked_add(8 + v.as_bytes().map_or(0, |s| s.len()))
            })
            .and_then(|extra| self.bytes.checked_add(extra))
            .ok_or_else(|| Error::Limit("GGUF setter size overflow".into()))?;
        let total = self
            .values
            .checked_add(count)
            .ok_or_else(|| Error::Limit("GGUF setter count overflow".into()))?;
        let cap = limits();
        if bytes > cap.max_metadata_bytes as usize
            || total > cap.max_total_values
            || count > cap.max_array_values
        {
            return Err(Error::Limit(
                "cumulative GGUF setter budget exceeded".into(),
            ));
        }
        Ok(Self {
            bytes,
            values: total,
        })
    }
}

impl GgufContext {
    pub(super) fn set(&mut self, key: &[u8], value: RawValue) -> llama_gguf::Result<()> {
        let budget = self.budget.charge(key, &value)?;
        self.inner.set(key, value)?;
        self.budget = budget;
        Ok(())
    }
    pub(super) fn copy_from(&mut self, source: &Self) -> llama_gguf::Result<()> {
        let mut budget = self.budget;
        for entry in source.inner.entries() {
            let key = entry.key_c_bytes();
            budget = budget.charge(&key[..key.len() - 1], entry.value())?;
        }
        self.inner.copy_from(&source.inner)?;
        self.budget = budget;
        Ok(())
    }
    pub(super) fn entry(&self, key_id: i64) -> Result<&MetadataEntry> {
        let index = usize::try_from(key_id).map_err(|_| "negative GGUF key index")?;
        gguf(self.inner.entry(index))
    }
    pub(super) fn tensor(&self, tensor_id: i64) -> Result<&TensorEntry> {
        let index = usize::try_from(tensor_id).map_err(|_| "negative GGUF tensor index")?;
        gguf(self.inner.tensor(index))
    }
    pub(crate) fn value(&self, key: &str) -> Option<&RawValue> {
        self.inner
            .find(key.as_bytes())
            .map(|index| self.inner.entries()[index].value())
    }
    pub(crate) fn dtype(&self, name: &str) -> llama_quant::DType {
        self.inner
            .find_tensor(name.as_bytes())
            .map_or(llama_quant::DType::F32, |i| self.inner.tensors()[i].dtype())
    }
    pub(crate) fn fields(&self) -> Vec<(&[u8], &RawValue)> {
        self.inner
            .entries()
            .iter()
            .map(|entry| {
                let key = entry.key_c_bytes();
                (&key[..key.len() - 1], entry.value())
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn foreign_and_released_handles_fail_without_dereference() {
        let foreign = ptr::dangling_mut::<GgufContext>();
        assert!(get(foreign).is_err());
        assert!(edit(foreign).is_err());
        assert!(free(foreign).is_err());
        let handle = register(GgufContext::new(MetadataContext::new()).unwrap()).unwrap();
        let lease = get(handle).unwrap();
        assert!(edit(handle).is_err());
        free(handle).unwrap();
        // This allocation is still leased, so its address cannot have been reused.
        assert!(get(handle).is_err());
        assert!(edit(handle).is_err());
        assert!(free(handle).is_err());
        assert!(lease.fields().is_empty());
    }

    #[test]
    fn failed_replacements_and_cross_handle_copies_do_not_consume_budget() {
        let mut source = GgufContext::new(MetadataContext::new()).unwrap();
        source.set(b"source", RawValue::U64(7)).unwrap();
        let mut target = GgufContext::new(MetadataContext::new()).unwrap();
        target.set(b"k", RawValue::U32(3)).unwrap();
        target.budget.values = limits().max_total_values - 1;
        assert!(target.set(b"", RawValue::U32(99)).is_err());
        target.set(b"k", RawValue::U32(4)).unwrap();
        assert!(target.set(b"k", RawValue::U32(5)).is_err());
        assert!(target.copy_from(&source).is_err());
        assert_eq!(target.value("k").and_then(RawValue::as_u64), Some(4));
        assert!(target.value("source").is_none());
    }
}
