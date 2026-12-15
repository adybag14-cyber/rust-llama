//! Releasable ownership of the frozen IQ1/IQ2/IQ3 quantization tables.
//!
//! The original serializes initialization and freeing with one critical section.
//! These immutable tables use the same six cache entries, including the shared
//! IQ1_S/IQ1_M entry. An encoder holds an Arc while reading a table, so freeing
//! cached ownership cannot invalidate a row already being encoded.
use crate::{DType, QuantError, encode_iq3::Grid, iq_lattice::Grid8};
use std::sync::{Arc, Mutex, MutexGuard};

struct Tables {
    iq12: [Option<Arc<Grid8>>; 4],
    iq3: [Option<Arc<Grid>>; 2],
}

impl Tables {
    const fn empty() -> Self {
        Self {
            iq12: [None, None, None, None],
            iq3: [None, None],
        }
    }
}

struct QuantizationCache {
    tables: Mutex<Tables>,
}

impl QuantizationCache {
    const fn new() -> Self {
        Self {
            tables: Mutex::new(Tables::empty()),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Tables> {
        match self.tables.lock() {
            Ok(guard) => guard,
            Err(poisoned) => {
                // A builder publishes only a complete immutable Arc. Removing
                // an entry also preserves the invariant; a panic can leave
                // either the previous complete entry or None, never a partial
                // table. Recovery therefore does not invent a usable table.
                let guard = poisoned.into_inner();
                self.tables.clear_poison();
                guard
            }
        }
    }

    fn iq12(&self, dtype: DType) -> Result<Arc<Grid8>, QuantError> {
        let index = match dtype {
            DType::IQ2_XXS => 0,
            DType::IQ2_XS => 1,
            DType::IQ1_S | DType::IQ1_M => 2,
            DType::IQ2_S => 3,
            _ => return Err(QuantError::UnsupportedQuantization(dtype)),
        };
        let mut tables = self.lock();
        if let Some(grid) = &tables.iq12[index] {
            return Ok(Arc::clone(grid));
        }
        let grid = Arc::new(crate::iq_lattice::build_grid(dtype)?);
        tables.iq12[index] = Some(Arc::clone(&grid));
        Ok(grid)
    }

    fn iq3(&self, dtype: DType) -> Result<Arc<Grid>, QuantError> {
        let index = match dtype {
            DType::IQ3_XXS => 0,
            DType::IQ3_S => 1,
            _ => return Err(QuantError::UnsupportedQuantization(dtype)),
        };
        let mut tables = self.lock();
        if let Some(grid) = &tables.iq3[index] {
            return Ok(Arc::clone(grid));
        }
        let grid = Arc::new(crate::encode_iq3::build_grid(dtype)?);
        tables.iq3[index] = Some(Arc::clone(&grid));
        Ok(grid)
    }

    fn initialize(&self, dtype: DType) -> Result<(), QuantError> {
        match dtype {
            DType::IQ2_XXS | DType::IQ2_XS | DType::IQ2_S | DType::IQ1_S | DType::IQ1_M => {
                drop(self.iq12(dtype)?);
            }
            DType::IQ3_XXS | DType::IQ3_S => {
                drop(self.iq3(dtype)?);
            }
            // These formats have no dynamically initialized quantization table
            // in the frozen ggml_quantize_init switch.
            _ => {}
        }
        Ok(())
    }

    fn free(&self) {
        // Clear every entry at the same synchronization point. Drop detached
        // ownership outside the mutex; active immutable reader leases stay live
        // until their rows finish, and a later acquisition builds a fresh table.
        let detached = std::mem::replace(&mut *self.lock(), Tables::empty());
        drop(detached);
    }
}

static CACHE: QuantizationCache = QuantizationCache::new();

/// Initialize the frozen type's quantization search table, if it has one.
/// Repeated calls reuse the same table until [`free_quantization`] is called.
/// Ordinary row encoders acquire these same tables automatically.
pub fn initialize_quantization(dtype: DType) -> Result<(), QuantError> {
    CACHE.initialize(dtype)
}

/// Release all cached quantization search tables.
/// An already active encoder retains its immutable table until its row ends;
/// subsequent acquisitions initialize new tables. Repeated freeing is harmless.
pub fn free_quantization() {
    CACHE.free();
}

pub(super) fn iq12(dtype: DType) -> Result<Arc<Grid8>, QuantError> {
    CACHE.iq12(dtype)
}

pub(super) fn iq3(dtype: DType) -> Result<Arc<Grid>, QuantError> {
    CACHE.iq3(dtype)
}

#[cfg(test)]
#[path = "lifecycle_tests.rs"]
mod tests;
